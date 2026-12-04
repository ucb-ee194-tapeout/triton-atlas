#include "deployment_adapter.h"


#include <limits.h>
#include <string.h>

enum { ATLAS_HALTED = 1, ATLAS_HALT_REASON_SHIFT = 1, ATLAS_ECALL = 2 };

/* Compiler atomics may emit only FENCE rw,rw on RV64. Atlas MMIO needs the
 * device I/O domains as well as host memory ordered at publication/consumption. */
static void atlas_host_fence(void) {
#if defined(__riscv)
  __asm__ __volatile__("fence iorw, iorw" ::: "memory");
#else
  __sync_synchronize();
#endif
}

uint32_t atlas_host_direct_read32(void *context, uintptr_t address) {
  (void)context;
  atlas_host_fence();
  return *(volatile const uint32_t *)address;
}

void atlas_host_direct_write32(void *context, uintptr_t address, uint32_t word) {
  (void)context;
  *(volatile uint32_t *)address = word;
  atlas_host_fence();
}

int atlas_host_direct_memory_write(void *context, uintptr_t address,
                                   const uint8_t *source, size_t bytes) {
  (void)context;
  if (bytes && (!address || !source || bytes > UINTPTR_MAX - address)) return -1;
  atlas_host_fence();
  if (bytes) memcpy((void *)address, source, bytes);
  atlas_host_fence();
  return 0;
}

int atlas_host_direct_memory_read(void *context, uintptr_t address,
                                  uint8_t *destination, size_t bytes) {
  (void)context;
  if (bytes && (!address || !destination || bytes > UINTPTR_MAX - address)) return -1;
  atlas_host_fence();
  if (bytes) memcpy(destination, (const void *)address, bytes);
  atlas_host_fence();
  return 0;
}

atlas_host_result atlas_host_init(atlas_host *host, atlas_host_map map, atlas_host_mmio mmio,
                                  atlas_host_memory memory) {
  if (!host || !mmio.read32 || !mmio.write32 || (map.imem_base & 3) || (map.csr_base & 3) ||
      map.imem_capacity_bytes < 4 || (map.imem_capacity_bytes & 3) ||
      map.imem_capacity_bytes > UINTPTR_MAX - map.imem_base || map.csr_base > UINTPTR_MAX - ATLAS_CSR_EXEC_CONTROL ||
      (!memory.coherent && !memory.sync))
    return ATLAS_HOST_INVALID;
  *host = (atlas_host){0};
  host->map = map;
  host->mmio = mmio;
  host->memory = memory;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_set_clock(atlas_host *host,
                                      atlas_host_read_clock clock, void *context) {
  if (!host) return ATLAS_HOST_INVALID;
  if (host->active) return ATLAS_HOST_BUSY;
  host->clock = clock;
  host->clock_context = context;
  host->timings = (atlas_host_timings){0};
  return ATLAS_HOST_OK;
}

static uint64_t clock_now(atlas_host *host) {
  return host && host->clock ? host->clock(host->clock_context) : 0;
}

static void drop_images(atlas_host *host) {
  host->image_slot_count = 0;
  host->image_slot_end = 2;
  host->image_selected = 0;
}

uint32_t atlas_host_entry_jump(size_t entry_word) {
  uint32_t immediate = (uint32_t)entry_word * 2u;
  return (((immediate >> 20) & 1u) << 31) | (((immediate >> 1) & 1023u) << 21) |
         (((immediate >> 11) & 1u) << 20) | (((immediate >> 12) & 255u) << 12) | 0x6fu;
}

atlas_host_result atlas_host_keep_images(atlas_host *host, uint32_t *copy, size_t copy_words,
                                         atlas_host_image_slot *slots, size_t slot_capacity) {
  if (!host)
    return ATLAS_HOST_INVALID;
  int release = !copy && !copy_words && !slots && !slot_capacity;
  if (!release && (!copy || !slots || !slot_capacity || copy_words < 3 ||
      copy_words > host->map.imem_capacity_bytes / sizeof(*copy) || copy_words > 0x7ffffu))
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (release && !host->image_slots)
    return ATLAS_HOST_OK;
  atlas_host_result result = atlas_host_invalidate_program(host);
  if (result) return result;
  host->imem_copy = copy;
  host->imem_copy_words = copy_words;
  host->image_slots = slots;
  host->image_slot_capacity = slot_capacity;
  drop_images(host);
  return ATLAS_HOST_OK;
}

static void write_word(atlas_host *host, size_t index, uint32_t word) {
  host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * index, word);
  host->imem_copy[index] = word;
  ++host->imem_words_written;
}

static int same_words(const uint32_t *lhs, const uint32_t *rhs, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (lhs[i] != rhs[i]) return 0;
  return 1;
}

/* The host copy holds every word written since the image was placed, so it
 * proves the slot's IMEM words without reading IMEM back. */
static atlas_host_result place_image(atlas_host *host, const uint32_t *words, size_t count) {
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (!words || !count || count > host->imem_copy_words - 2)
    return ATLAS_HOST_INVALID;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  uint64_t use = host->image_loads + host->image_reuses;
  atlas_host_image_slot *slot = 0, *oldest = 0;
  for (size_t i = 0; i < host->image_slot_count && !slot; ++i) {
    atlas_host_image_slot *candidate = &host->image_slots[i];
    if (candidate->word_count != count) continue;
    if (same_words(host->imem_copy + candidate->offset, words, count)) slot = candidate;
    else if (!oldest || candidate->last_use < oldest->last_use) oldest = candidate;
  }
  if (slot) {
    ++host->image_reuses;
  } else if (oldest) {
    slot = oldest;
    for (size_t i = 0; i < count; ++i)
      if (host->imem_copy[slot->offset + i] != words[i]) write_word(host, slot->offset + i, words[i]);
    ++host->image_loads;
  } else {
    if (host->image_slot_count == host->image_slot_capacity ||
        count > host->imem_copy_words - host->image_slot_end)
      drop_images(host);
    slot = &host->image_slots[host->image_slot_count++];
    *slot = (atlas_host_image_slot){host->image_slot_end, count, 0};
    host->image_slot_end += count;
    for (size_t i = 0; i < count; ++i) write_word(host, slot->offset + i, words[i]);
    ++host->image_loads;
  }
  slot->last_use = use;
  if (host->image_selected != slot->offset) {
    write_word(host, 1, 0x00000013u);
    write_word(host, 0, atlas_host_entry_jump(slot->offset));
    host->image_selected = slot->offset;
  }
  host->program_loaded = 1;
  return ATLAS_HOST_OK;
}

static atlas_host_result load_program(atlas_host *host, const uint32_t *words,
                                  size_t word_count) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (host->image_slots)
    return place_image(host, words, word_count);
  /* A failed replacement must not leave the previous program launchable. */
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (!words || !word_count ||
      word_count > host->map.imem_capacity_bytes / sizeof(uint32_t))
    return ATLAS_HOST_INVALID;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  for (size_t index = 0; index < word_count; ++index)
    host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * index, words[index]);
  host->program_loaded = 1;
  ++host->image_loads;
  host->imem_words_written += word_count;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_load(atlas_host *host, const uint32_t *words,
                                  size_t word_count) {
  uint64_t begin = clock_now(host);
  atlas_host_result result = load_program(host, words, word_count);
  if (host && host->clock) host->timings.load_ticks += clock_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_ensure_loaded(atlas_host *host,
                                         const uint32_t *words, size_t count) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (host->image_slots)
    return atlas_host_load(host, words, count);
  if (words && count && count <= host->map.imem_capacity_bytes / sizeof(*words) &&
      host->program_loaded && !host->raw_completion && host->resident_words &&
      host->resident_word_count == count &&
      same_words(host->resident_words, words, count)) {
    if (!(host->mmio.read32(host->mmio.context,
                           host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
      return ATLAS_HOST_NOT_READY;
    ++host->image_reuses;
    return ATLAS_HOST_OK;
  }
  atlas_host_result result = atlas_host_load(host, words, count);
  if (result == ATLAS_HOST_OK) {
    host->resident_words = words;
    host->resident_word_count = count;
  }
  return result;
}

/* No allocation or tensor wrapper: retain original PCs and extend the terminal
 * epilogue in place. These standard CSR encodings match Atlas scalar decode. */
static atlas_host_result load_raw_program(atlas_host *host, const uint32_t *words, size_t word_count) {
  static const uint32_t epilogue[] = {
      0x00000013u,              /* NOP: also separates a preceding DELAY from CSR read. */
      0xc1102ff3u,              /* CSRRS x31, DBG1, x0 */
      0x00000013u, 0xc10f9073u, /* CSRRW x0, DBG0, x31 */
      0x00000013u, 0x00000073u,
  };
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->raw_completion = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  if (host->image_slots) drop_images(host);
  size_t capacity = host->map.imem_capacity_bytes / sizeof(uint32_t);
  if (!words || !word_count || capacity < 6 || word_count > capacity - 5 || words[word_count - 1] != 0x00000073u)
    return ATLAS_HOST_INVALID;
  for (size_t index = 0; index < word_count - 1; ++index) {
    uint32_t word = words[index];
    if (word == 0x00000073u || word == 0x00100073u)
      return ATLAS_HOST_INVALID;
    if ((word & 0x7fu) == 0x73u) {
      unsigned csr = word >> 20, kind = (word >> 12) & 7u;
      unsigned source = (word >> 15) & 31u;
      int writes = kind == 1 || kind == 5 || (kind && source);
      if ((csr == 0xc10u || csr == 0xc11u) && writes)
        return ATLAS_HOST_INVALID;
    }
  }
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  for (size_t index = 0; index < word_count - 1; ++index)
    host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * index, words[index]);
  for (size_t index = 0; index < sizeof epilogue / sizeof epilogue[0]; ++index)
    host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * (word_count - 1 + index), epilogue[index]);
  host->program_loaded = 1;
  host->raw_completion = 1;
  ++host->image_loads;
  host->imem_words_written += word_count + 5;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_load_raw(atlas_host *host, const uint32_t *words,
                                      size_t word_count) {
  uint64_t begin = clock_now(host);
  atlas_host_result result = load_raw_program(host, words, word_count);
  if (host && host->clock) host->timings.load_ticks += clock_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_invalidate_program(atlas_host *host) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (host->image_slots) drop_images(host);
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_reset_completed(atlas_host *host) {
  if (!host)
    return ATLAS_HOST_INVALID;
  /* This acknowledges the owner's completed reset; it does not reset hardware. */
  host->active = 0;
  host->launch_acknowledged = 0;
  host->active_buffers = 0;
  host->active_buffer_count = 0;
  return atlas_host_invalidate_program(host);
}

static atlas_host_result start_program(atlas_host *host,
                                      const atlas_host_buffer *buffers,
                                      size_t buffer_count) {
  if (!host || (buffer_count && !buffers))
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (!host->program_loaded)
    return ATLAS_HOST_NOT_READY;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  for (size_t index = 0; index < buffer_count; ++index) {
    const atlas_host_buffer *buffer = &buffers[index];
    uintptr_t limit = host->raw_completion ? UINTPTR_MAX : UINT32_MAX;
    if (!buffer->size_bytes || buffer->address > limit || buffer->size_bytes - 1 > limit - buffer->address ||
        buffer->access < ATLAS_HOST_DEVICE_READ || buffer->access > ATLAS_HOST_DEVICE_READ_WRITE)
      return ATLAS_HOST_INVALID;
  }
  if (host->raw_completion && host->invocation_sequence == UINT32_MAX)
    return ATLAS_HOST_NOT_READY;
  if (!host->memory.coherent) {
    for (size_t index = 0; index < buffer_count; ++index)
      if (host->memory.sync(host->memory.context, &buffers[index], 1))
        return ATLAS_HOST_CACHE_ERROR;
  }
  host->active_buffers = buffers;
  host->active_buffer_count = buffer_count;
  host->active = 1;
  host->launch_acknowledged = 0;
  if (host->raw_completion) {
    ++host->invocation_sequence;
    host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG0, 0);
    host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG1, host->invocation_sequence);
  } else {
    /* Atlas is halted, so this count holds until the start write takes effect. */
    host->start_retired = host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_RETIRED);
  }
  atlas_host_fence();
  host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_EXEC_CONTROL, 1);
  ++host->launches;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_start(atlas_host *host,
                                   const atlas_host_buffer *buffers,
                                   size_t buffer_count) {
  uint64_t begin = clock_now(host);
  atlas_host_result result = start_program(host, buffers, buffer_count);
  if (host && host->clock) host->timings.start_ticks += clock_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_poll(atlas_host *host) {
  if (!host || !host->active)
    return ATLAS_HOST_NOT_READY;
  /* Marker first: a status sample preceding publication could be the old
   * invocation's ECALL while the new invocation is still in its epilogue. */
  uint32_t marker =
      host->raw_completion ? host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG0) : 0;
  uint32_t status = host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS);
  if (!(status & ATLAS_HALTED)) {
    host->launch_acknowledged = 1;
    return ATLAS_HOST_BUSY;
  }
  unsigned reason = (status >> ATLAS_HALT_REASON_SHIFT) & 3;
  if (!reason) {
    host->launch_acknowledged = 1;
    return ATLAS_HOST_BUSY;
  }
  /* A previous ECALL may remain visible until the start write reaches CSRFile.
   * Raw streams publish their invocation marker before ECALL. Legacy streams
   * acknowledge retirement, then consume the following status read. */
  if (host->raw_completion) {
    if (marker != host->invocation_sequence) {
      /* A terminal fault is diagnosable after start was observed; absent
       * that evidence an old halt remains indistinguishable from a new one. */
      if (!host->launch_acknowledged || reason == ATLAS_ECALL)
        return ATLAS_HOST_BUSY;
    }
  } else if (!host->launch_acknowledged) {
    host->launch_acknowledged =
        (host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_RETIRED) != host->start_retired);
    return ATLAS_HOST_BUSY;
  }
  if (reason != ATLAS_ECALL) {
    /* A scalar fault is not a drain: raw ownership remains retained. */
    if (host->raw_completion)
      return ATLAS_HOST_BAD_HALT;
    host->active = 0;
    host->launch_acknowledged = 0;
    host->active_buffers = 0;
    host->active_buffer_count = 0;
    return ATLAS_HOST_BAD_HALT;
  }
  atlas_host_fence();
  if (!host->memory.coherent) {
    for (size_t index = 0; index < host->active_buffer_count; ++index)
      if (host->active_buffers[index].access != ATLAS_HOST_DEVICE_READ &&
          host->memory.sync(host->memory.context, &host->active_buffers[index], 0))
        return ATLAS_HOST_CACHE_ERROR;
  }
  host->active = 0;
  host->launch_acknowledged = 0;
  host->active_buffers = 0;
  host->active_buffer_count = 0;
  return ATLAS_HOST_OK;
}

static atlas_host_result wait_program(atlas_host *host, size_t max_polls) {
  if (!host || !host->active)
    return ATLAS_HOST_NOT_READY;
  for (size_t poll = 0; poll < max_polls; ++poll) {
    atlas_host_result result = atlas_host_poll(host);
    if (result != ATLAS_HOST_BUSY)
      return result;
  }
  return ATLAS_HOST_TIMEOUT;
}

atlas_host_result atlas_host_wait(atlas_host *host, size_t max_polls) {
  uint64_t begin = clock_now(host);
  atlas_host_result result = wait_program(host, max_polls);
  if (host && host->clock) host->timings.wait_ticks += clock_now(host) - begin;
  return result;
}
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int atlas_phase_0(void *, const void *const *, void *const *);
int atlas_phase_1(void *, const void *const *, void *const *);
static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,
                          void *workspace, size_t capacity) {
  (void)context; (void)inputs; (void)outputs; (void)workspace; (void)capacity;
  if (!outputs || !inputs || !inputs[0] || !inputs[1] || !inputs[2] || !outputs[0]) return -1;
  if (!workspace || capacity < 81936u || (uintptr_t)workspace % 16u) return -1;
  unsigned char *scratch = workspace;
  int status;
  if ((status = atlas_phase_0(context, (const void *[]){inputs[0]}, (void *[]){scratch + 0u, scratch + 16384u}))) return status;
  if ((status = atlas_phase_1(context, (const void *[]){scratch + 0u, scratch + 16384u, inputs[1], inputs[2]}, (void *[]){scratch + 16400u}))) return status;
  memmove(outputs[0], scratch + 16400u, 65536u);
  return 0;
}

typedef struct {
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
  uint8_t operand[1024];
  uint16_t result[1024];
} atlas_authored_context;
static inline float atlas_float(uint32_t bits) {
  float result;
  memcpy(&result, &bits, sizeof result);
  return result;
}
static inline uint16_t atlas_bf16(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

#ifndef ATLAS_IMAGE_498E994BDC330EFA08C1EBA42A8152899E9AFC2DF0754CBFE811C330106724E7
#define ATLAS_IMAGE_498E994BDC330EFA08C1EBA42A8152899E9AFC2DF0754CBFE811C330106724E7
#ifndef ATLAS_IMAGE_STORAGE
#ifdef ATLAS_IMAGE_SECTIONS
#define ATLAS_IMAGE_STORAGE __attribute__((section(".atlas_images")))
#else
#define ATLAS_IMAGE_STORAGE
#endif
#endif
static const uint32_t atlas_image_498e994bdc330efa08c1eba42a8152899e9afc2df0754cbfe811c330106724e7[] ATLAS_IMAGE_STORAGE = {0x0000007fu,0x900043b7u,0x40000493u,0x00020237u,0x0093827bu,0x00020237u,0x900003b7u,0x20020213u,0x0093927bu,0x900053b7u,0x00020237u,0x80038393u,0x40020213u,0x0093a27bu,0x900013b7u,0x00020237u,0x80038393u,0x60020213u,0x0093b27bu,0x00021237u,0x900053b7u,0x80020213u,0x0093c27bu,0x00021237u,0x900013b7u,0xa0020213u,0x0093d27bu,0x900063b7u,0x00021237u,0x80038393u,0xc0020213u,0x0093e27bu,0x900023b7u,0x00021237u,0x80038393u,0xe0020213u,0x40000113u,0x00100093u,0x0200007fu,0x0093f27bu,0x00020237u,0x00020587u,0x900183b7u,0x02001067u,0x02016077u,0x0200107fu,0x0093827bu,0x00020237u,0x20020213u,0x00020707u,0x900143b7u,0x02001067u,0x1601c077u,0x0200207fu,0x0093927bu,0x00020237u,0x40020213u,0x00020487u,0x900193b7u,0x80038393u,0x01f01067u,0x02012077u,0x0200307fu,0x0093a27bu,0x00020237u,0x60020213u,0x00020607u,0x900153b7u,0x80038393u,0x01f01067u,0x1a018077u,0x0200407fu,0x0093b27bu,0x00021237u,0x80020213u,0x00020007u,0x00021237u,0x900193b7u,0x01f01067u,0x00022007u,0x00021237u,0x80020213u,0x01d01067u,0x02000077u,0x0200507fu,0x0093c27bu,0x00021237u,0xa0020213u,0x00020687u,0x900153b7u,0x02001067u,0x1a01a077u,0x0200607fu,0x0093d27bu,0x00021237u,0xc0020213u,0x00020007u,0x9001a3b7u,0x80038393u,0x01f01067u,0x02000077u,0x0200707fu,0x0093e27bu,0x00021237u,0xe0020213u,0x00020507u,0x900163b7u,0x80038393u,0x01f01067u,0x1a014077u,0x01e01067u,0x12001c77u,0x0200007fu,0x0093f27bu,0x00020237u,0x00020087u,0x00021237u,0x10020213u,0x000014b7u,0x900283b7u,0x80048493u,0x01c01067u,0x00022087u,0x00020237u,0x0200107fu,0x0093827bu,0x00020237u,0x20020213u,0x900063b7u,0x40000493u,0x01901067u,0x00020087u,0x00021237u,0x20020213u,0x01f01067u,0x00022087u,0x00020237u,0x20020213u,0x0200207fu,0x0093927bu,0x900073b7u,0x80038393u,0x0200307fu,0x0200407fu,0x0200507fu,0x0200607fu,0x0200707fu,0x0200007fu,0x01301067u,0x0200107fu,0x00020187u,0x01f01067u,0x0093927bu,0x900073b7u,0x02006077u,0x01e01067u,0x1601c077u,0x0200107fu,0x00020087u,0x01f01067u,0x0093927bu,0x900083b7u,0x80038393u,0x02002077u,0x01e01067u,0x1a018077u,0x0200107fu,0x00020207u,0x01f01067u,0x0093927bu,0x9001a3b7u,0x02008077u,0x01e01067u,0x1a01a077u,0x0200107fu,0x00020107u,0x01f01067u,0x0093927bu,0x00020237u,0x40020213u,0x00020287u,0x00021237u,0x30020213u,0x9001b3b7u,0x80038393u,0x02004077u,0x01c01067u,0x00022287u,0x00020237u,0x40020213u,0x0093a27bu,0x00020237u,0x60020213u,0x9001b3b7u,0x1a014077u,0x01901067u,0x00020287u,0x00021237u,0x40020213u,0x00101067u,0x12001877u,0x01c01067u,0x00022287u,0x00020237u,0x60020213u,0x0093b27bu,0x00021237u,0x80020213u,0x9001c3b7u,0x80038393u,0x01901067u,0x00020287u,0x00021237u,0x50020213u,0x01f01067u,0x00022287u,0x00021237u,0x80020213u,0x0093c27bu,0x00021237u,0xa0020213u,0x900293b7u,0x000014b7u,0x80038393u,0x80048493u,0x01701067u,0x00020287u,0x00021237u,0x60020213u,0x01f01067u,0x00022287u,0x00021237u,0xa0020213u,0x0093d27bu,0x00021237u,0xc0020213u,0x900083b7u,0x40000493u,0x01901067u,0x00020287u,0x00021237u,0x70020213u,0x01f01067u,0x00022287u,0x00021237u,0xc0020213u,0x0093e27bu,0x900093b7u,0x80038393u,0x0200107fu,0x0200207fu,0x0200307fu,0x0200407fu,0x0200507fu,0x01501067u,0x0200607fu,0x00020287u,0x01f01067u,0x0093e27bu,0x900093b7u,0x0200a077u,0x01e01067u,0x1601c077u,0x0200607fu,0x00020307u,0x01f01067u,0x0093e27bu,0x9000a3b7u,0x80038393u,0x0200c077u,0x01e01067u,0x1a018077u,0x0200607fu,0x00020387u,0x01f01067u,0x0093e27bu,0x9001c3b7u,0x0200e077u,0x01e01067u,0x1a01a077u,0x0200607fu,0x00020407u,0x01f01067u,0x0093e27bu,0x00021237u,0xe0020213u,0x00020787u,0x00022237u,0x80020213u,0x9001d3b7u,0x80038393u,0x02010077u,0x01c01067u,0x00022787u,0x00021237u,0xe0020213u,0x0093f27bu,0x00020237u,0x9001d3b7u,0x1a014077u,0x01a01067u,0x00021007u,0x00020237u,0x10020213u,0x00001067u,0x12001377u,0x01d01067u,0x00021087u,0x00022237u,0x90020213u,0x01a01067u,0x00023007u,0x00022237u,0xa0020213u,0x01f01067u,0x00023087u,0x00020237u,0x0093827bu,0x00020237u,0x20020213u,0x9001e3b7u,0x80038393u,0x01a01067u,0x00020787u,0x00022237u,0xb0020213u,0x01f01067u,0x00022787u,0x00020237u,0x20020213u,0x0093927bu,0x00020237u,0x40020213u,0x000014b7u,0x900293b7u,0x80048493u,0x01801067u,0x00020787u,0x00022237u,0xc0020213u,0x01f01067u,0x00022787u,0x00020237u,0x40020213u,0x0093a27bu,0x00020237u,0x60020213u,0x9000a3b7u,0x40000493u,0x01901067u,0x00020787u,0x00022237u,0xd0020213u,0x01f01067u,0x00022787u,0x00020237u,0x60020213u,0x0093b27bu,0x9000b3b7u,0x80038393u,0x0200607fu,0x0200707fu,0x0200007fu,0x0200107fu,0x0200207fu,0x01501067u,0x0200307fu,0x00020787u,0x01f01067u,0x0093b27bu,0x9000b3b7u,0x0201e077u,0x01e01067u,0x1601c077u,0x0200307fu,0x00020807u,0x01f01067u,0x0093b27bu,0x9000c3b7u,0x80038393u,0x02020077u,0x01e01067u,0x1a018077u,0x0200307fu,0x00020887u,0x01f01067u,0x0093b27bu,0x9001e3b7u,0x02022077u,0x01e01067u,0x1a01a077u,0x0200307fu,0x00020907u,0x01f01067u,0x0093b27bu,0x00021237u,0x80020213u,0x00020987u,0x00022237u,0xe0020213u,0x9001f3b7u,0x80038393u,0x02024077u,0x01c01067u,0x00022987u,0x00021237u,0x80020213u,0x0093c27bu,0x00021237u,0xa0020213u,0x9001f3b7u,0x1a014077u,0x01901067u,0x00021007u,0x00021237u,0xb0020213u,0x00101067u,0x12001477u,0x01c01067u,0x00021087u,0x00022237u,0xf0020213u,0x01a01067u,0x00023007u,0x00022237u,0x02001067u,0x00023087u,0x00021237u,0xa0020213u,0x0093d27bu,0x00021237u,0xc0020213u,0x900203b7u,0x80038393u,0x01901067u,0x00020987u,0x00022237u,0x10020213u,0x01f01067u,0x00022987u,0x00021237u,0xc0020213u,0x0093e27bu,0x00021237u,0xe0020213u,0x9002a3b7u,0x000014b7u,0x80038393u,0x80048493u,0x01701067u,0x00020987u,0x00022237u,0x20020213u,0x01f01067u,0x00022987u,0x00021237u,0xe0020213u,0x0093f27bu,0x00020237u,0x9000c3b7u,0x40000493u,0x01a01067u,0x00020987u,0x00022237u,0x30020213u,0x01f01067u,0x00022987u,0x00020237u,0x0093827bu,0x9000d3b7u,0x80038393u,0x0200307fu,0x0200407fu,0x0200507fu,0x0200607fu,0x0200707fu,0x01601067u,0x0200007fu,0x00020987u,0x01f01067u,0x0093827bu,0x9000d3b7u,0x02026077u,0x01e01067u,0x1601c077u,0x0200007fu,0x00020a07u,0x01f01067u,0x0093827bu,0x9000e3b7u,0x80038393u,0x02028077u,0x01e01067u,0x1a018077u,0x0200007fu,0x00020a87u,0x01f01067u,0x0093827bu,0x900203b7u,0x0202a077u,0x01e01067u,0x1a01a077u,0x0200007fu,0x00020b07u,0x01f01067u,0x0093827bu,0x00020237u,0x20020213u,0x00020b87u,0x00022237u,0x40020213u,0x900213b7u,0x80038393u,0x0202c077u,0x01c01067u,0x00022b87u,0x00020237u,0x20020213u,0x0093927bu,0x00020237u,0x40020213u,0x900213b7u,0x1a014077u,0x01901067u,0x00021007u,0x00020237u,0x50020213u,0x00101067u,0x12001577u,0x01c01067u,0x00021087u,0x00022237u,0x50020213u,0x01a01067u,0x00023007u,0x00022237u,0x60020213u,0x01f01067u,0x00023087u,0x00020237u,0x40020213u,0x0093a27bu,0x00020237u,0x60020213u,0x900223b7u,0x80038393u,0x01901067u,0x00020b87u,0x00022237u,0x70020213u,0x01f01067u,0x00022b87u,0x00020237u,0x60020213u,0x0093b27bu,0x00021237u,0x80020213u,0x000014b7u,0x9002a3b7u,0x80048493u,0x01801067u,0x00020b87u,0x00023237u,0x80020213u,0x01f01067u,0x00022b87u,0x00021237u,0x80020213u,0x0093c27bu,0x00021237u,0xa0020213u,0x9000e3b7u,0x40000493u,0x01901067u,0x00020b87u,0x00023237u,0x90020213u,0x01f01067u,0x00022b87u,0x00021237u,0xa0020213u,0x0093d27bu,0x9000f3b7u,0x80038393u,0x0200007fu,0x0200107fu,0x0200207fu,0x0200307fu,0x0200407fu,0x01501067u,0x0200507fu,0x00020b87u,0x01f01067u,0x0093d27bu,0x9000f3b7u,0x0202e077u,0x01e01067u,0x1601c077u,0x0200507fu,0x00020c07u,0x01f01067u,0x0093d27bu,0x900103b7u,0x80038393u,0x02030077u,0x01e01067u,0x1a018077u,0x0200507fu,0x00020c87u,0x01f01067u,0x0093d27bu,0x900223b7u,0x02032077u,0x01e01067u,0x1a01a077u,0x0200507fu,0x00020d07u,0x01f01067u,0x0093d27bu,0x00021237u,0xc0020213u,0x00020d87u,0x00023237u,0xa0020213u,0x900233b7u,0x80038393u,0x02034077u,0x01c01067u,0x00022d87u,0x00021237u,0xc0020213u,0x0093e27bu,0x00021237u,0xe0020213u,0x900233b7u,0x1a014077u,0x01901067u,0x00021007u,0x00021237u,0xf0020213u,0x00101067u,0x12001677u,0x01c01067u,0x00021087u,0x00023237u,0xb0020213u,0x01a01067u,0x00023007u,0x00023237u,0xc0020213u,0x01f01067u,0x00023087u,0x00021237u,0xe0020213u,0x0093f27bu,0x00020237u,0x900243b7u,0x80038393u,0x01a01067u,0x00020d87u,0x00023237u,0xd0020213u,0x01f01067u,0x00022d87u,0x00020237u,0x0093827bu,0x00020237u,0x20020213u,0x9002b3b7u,0x000014b7u,0x80038393u,0x80048493u,0x01801067u,0x00020d87u,0x00023237u,0xe0020213u,0x01f01067u,0x00022d87u,0x00020237u,0x20020213u,0x0093927bu,0x00020237u,0x40020213u,0x900103b7u,0x40000493u,0x01901067u,0x00020d87u,0x00023237u,0xf0020213u,0x01f01067u,0x00022d87u,0x00020237u,0x40020213u,0x0093a27bu,0x900113b7u,0x80038393u,0x0200507fu,0x0200607fu,0x0200707fu,0x0200007fu,0x0200107fu,0x01501067u,0x0200207fu,0x00020d87u,0x01f01067u,0x0093a27bu,0x900113b7u,0x02036077u,0x01e01067u,0x1601c077u,0x0200207fu,0x00020e07u,0x01f01067u,0x0093a27bu,0x900123b7u,0x80038393u,0x02038077u,0x01e01067u,0x1a018077u,0x0200207fu,0x00020e87u,0x01f01067u,0x0093a27bu,0x900243b7u,0x0203a077u,0x01e01067u,0x1a01a077u,0x0200207fu,0x00020f07u,0x01f01067u,0x0093a27bu,0x00020237u,0x60020213u,0x00020f87u,0x00023237u,0x900253b7u,0x80038393u,0x0203c077u,0x01d01067u,0x00022f87u,0x00020237u,0x60020213u,0x0093b27bu,0x00021237u,0x80020213u,0x900253b7u,0x1a014077u,0x01901067u,0x00021007u,0x00021237u,0x90020213u,0x00101067u,0x12001977u,0x01c01067u,0x00021087u,0x00023237u,0x10020213u,0x01a01067u,0x00023007u,0x00023237u,0x20020213u,0x01f01067u,0x00023087u,0x00021237u,0x80020213u,0x0093c27bu,0x00021237u,0xa0020213u,0x900263b7u,0x80038393u,0x01901067u,0x00020f87u,0x00023237u,0x30020213u,0x01f01067u,0x00022f87u,0x00021237u,0xa0020213u,0x0093d27bu,0x00021237u,0xc0020213u,0x000014b7u,0x9002b3b7u,0x80048493u,0x01801067u,0x00020f87u,0x00023237u,0x40020213u,0x01f01067u,0x00022f87u,0x00021237u,0xc0020213u,0x0093e27bu,0x00021237u,0xe0020213u,0x900123b7u,0x40000493u,0x01901067u,0x00020f87u,0x00023237u,0x50020213u,0x01f01067u,0x00022f87u,0x00021237u,0xe0020213u,0x0093f27bu,0x900133b7u,0x80038393u,0x0200207fu,0x0200307fu,0x0200407fu,0x0200507fu,0x0200607fu,0x01501067u,0x0200707fu,0x00020f87u,0x01f01067u,0x0093f27bu,0x900133b7u,0x0203e077u,0x01e01067u,0x1601c077u,0x0200707fu,0x01a01067u,0x00020707u,0x01f01067u,0x0093f27bu,0x900143b7u,0x0201c077u,0x80038393u,0x01d01067u,0x1a018077u,0x01e01067u,0x02016077u,0x0200707fu,0x01a01067u,0x00020587u,0x01f01067u,0x0093f27bu,0x900263b7u,0x020160f7u,0x01e01067u,0x1a09a077u,0x0200707fu,0x00020607u,0x01f01067u,0x0093f27bu,0x00020237u,0x020180f7u,0x900273b7u,0x80038393u,0x01c01067u,0x1a094077u,0x01e01067u,0x020120f7u,0x00020487u,0x00023237u,0x60020213u,0x12001a77u,0x01e01067u,0x00022487u,0x00020237u,0x0093827bu,0x00020237u,0x20020213u,0x900273b7u,0x01b01067u,0x00021007u,0x00020237u,0x30020213u,0x01f01067u,0x00021087u,0x00023237u,0x70020213u,0x01a01067u,0x00023007u,0x00024237u,0x80020213u,0x01f01067u,0x00023087u,0x00020237u,0x20020213u,0x0093927bu,0x00020237u,0x40020213u,0x900283b7u,0x80038393u,0x01901067u,0x00020487u,0x00024237u,0x90020213u,0x01f01067u,0x00022487u,0x00020237u,0x40020213u,0x0093a27bu,0x00020237u,0x60020213u,0x9002c3b7u,0x000014b7u,0x80038393u,0x80048493u,0x01701067u,0x00020487u,0x00024237u,0xa0020213u,0x01f01067u,0x00022487u,0x00020237u,0x60020213u,0x0093b27bu,0x00021237u,0x80020213u,0x900023b7u,0x40000493u,0x01901067u,0x00020487u,0x00024237u,0xb0020213u,0x01f01067u,0x00022487u,0x00021237u,0x80020213u,0x0093c27bu,0x900033b7u,0x80038393u,0x0200707fu,0x0200007fu,0x0200107fu,0x0200207fu,0x0200307fu,0x01501067u,0x0200407fu,0x00020487u,0x00021237u,0x02001067u,0x00020507u,0x00021237u,0x80020213u,0x0093c27bu,0x16012077u,0x900033b7u,0x01d01067u,0x02014077u,0x0200407fu,0x01a01067u,0x00020507u,0x01f01067u,0x0093c27bu,0x900043b7u,0x1a094077u,0x80038393u,0x01d01067u,0x020000f7u,0x0200407fu,0x01a01067u,0x00020007u,0x01f01067u,0x0093c27bu,0x900163b7u,0x1a000077u,0x01e01067u,0x02006077u,0x01e01067u,0x160120f7u,0x01e01067u,0x02008077u,0x0200407fu,0x00020187u,0x00024237u,0xc0020213u,0x01f01067u,0x1a086077u,0x01e01067u,0x020020f7u,0x12001b77u,0x01d01067u,0x1a0940f7u,0x01e01067u,0x1a0000f7u,0x0200e0f7u,0x01e01067u,0x02004077u,0x01e01067u,0x1a0060f7u,0x01e01067u,0x0200a077u,0x12081777u,0x01d01067u,0x16012077u,0x01e01067u,0x0200c077u,0x01e01067u,0x1a014077u,0x01e01067u,0x02010077u,0x1a080077u,0x01e01067u,0x1a006077u,0x020220f7u,0x01d01067u,0x12001277u,0x0201e077u,0x01e01067u,0x160120f7u,0x01e01067u,0x02020077u,0x01e01067u,0x1a0140f7u,0x01e01067u,0x02024077u,0x1a0800f7u,0x01e01067u,0x1a0060f7u,0x0202a0f7u,0x01d01067u,0x12081177u,0x02026077u,0x01e01067u,0x16012077u,0x01e01067u,0x02028077u,0x01e01067u,0x1a014077u,0x01e01067u,0x0202c077u,0x1a080077u,0x01e01067u,0x1a006077u,0x020320f7u,0x01d01067u,0x12001077u,0x0202e077u,0x01e01067u,0x160120f7u,0x01e01067u,0x02030077u,0x01e01067u,0x1a0140f7u,0x01e01067u,0x02034077u,0x1a0800f7u,0x01e01067u,0x1a0060f7u,0x020160f7u,0x01d01067u,0x12081d77u,0x02036077u,0x01e01067u,0x16012077u,0x00023d07u,0x00024237u,0xd0020213u,0x01b01067u,0x02038077u,0x00201067u,0x00023d87u,0x00024237u,0xe0020213u,0x01801067u,0x1a014077u,0x01e01067u,0x0203a077u,0x01e01067u,0x1a000077u,0x01e01067u,0x0203c077u,0x01e01067u,0x1a006077u,0x01e01067u,0x0203e077u,0x12001d77u,0x01d01067u,0x160120f7u,0x00001067u,0x00023d07u,0x00024237u,0xf0020213u,0x01a01067u,0x0201c077u,0x00301067u,0x00023d87u,0x00021237u,0x10020213u,0x01701067u,0x1a0140f7u,0x01e01067u,0x1a0800f7u,0x00020007u,0x02018077u,0x00021237u,0x20020213u,0x01c01067u,0x0a070077u,0x01e01067u,0x020000f7u,0x00020007u,0x1a0060f7u,0x00021237u,0x30020213u,0x01c01067u,0x12081c77u,0x00001067u,0x1a080077u,0x00020007u,0x00024237u,0x01b01067u,0x00023c07u,0x00024237u,0x10020213u,0x0a0600f7u,0x01e01067u,0x00023c87u,0x00021237u,0x02000077u,0x50020213u,0x01d01067u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00021237u,0x70020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a080077u,0x00020007u,0x00022237u,0xb0020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12001e77u,0x00001067u,0x0a04c077u,0x01e01067u,0x02000077u,0x00020007u,0x00022237u,0xc0020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00022237u,0xd0020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00022237u,0xe0020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a0800f7u,0x00020007u,0x00022237u,0x10020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12081d77u,0x00001067u,0x0a0500f7u,0x01e01067u,0x02000077u,0x00020007u,0x00022237u,0x20020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00022237u,0x30020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00022237u,0x40020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a080077u,0x00020007u,0x00022237u,0x70020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12001c77u,0x00001067u,0x0a054077u,0x01e01067u,0x02000077u,0x00020007u,0x00023237u,0x80020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00023237u,0x90020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00023237u,0xa0020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a0800f7u,0x00020007u,0x00023237u,0xd0020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12081877u,0x00001067u,0x0a0580f7u,0x01e01067u,0x02000077u,0x00020007u,0x00023237u,0xe0020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00023237u,0xf0020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00023237u,0x02001067u,0x1a000077u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a080077u,0x00020007u,0x00023237u,0x30020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12001677u,0x00001067u,0x0a064077u,0x01e01067u,0x02000077u,0x00020007u,0x00023237u,0x40020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00023237u,0x50020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00023237u,0x60020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x02000077u,0x00020007u,0x00022237u,0x80020213u,0x01f01067u,0x1a0800f7u,0x00020007u,0x00024237u,0x90020213u,0x01f01067u,0x1a0000f7u,0x00020007u,0x00021237u,0x20020213u,0x01b01067u,0x12081377u,0x00001067u,0x0a0680f7u,0x01e01067u,0x02000077u,0x00020007u,0x00024237u,0xa0020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00024237u,0xb0020213u,0x01f01067u,0x02000077u,0x00020007u,0x00021237u,0x40020213u,0x01f01067u,0x020000f7u,0x00020007u,0x00021237u,0xa0020213u,0x01f01067u,0x1a000077u,0x00020007u,0x00021237u,0x60020213u,0x01f01067u,0x00020087u,0x00022237u,0x80020213u,0x02000077u,0x01e01067u,0x1a082077u,0x00020087u,0x00021237u,0xe0020213u,0x01f01067u,0x1a002077u,0x00020087u,0x00021237u,0x20020213u,0x01b01067u,0x12001477u,0x00001067u,0x0a06c077u,0x00001067u,0x00020187u,0x00020237u,0x01b01067u,0x02002077u,0x00301067u,0x00020107u,0x00021237u,0x40020213u,0x01701067u,0x1a0060f7u,0x00601067u,0x00020187u,0x020040f7u,0x00020237u,0x20020213u,0x01e01067u,0x1a0860f7u,0x00020187u,0x00021237u,0x60020213u,0x01f01067u,0x00020207u,0x02006077u,0x00020237u,0x40020213u,0x01e01067u,0x1a0080f7u,0x00020207u,0x00022237u,0x80020213u,0x01f01067u,0x00020287u,0x02008077u,0x00021237u,0x10020213u,0x01e01067u,0x1a00a0f7u,0x00020287u,0x00021237u,0x30020213u,0x01b01067u,0x12081577u,0x00001067u,0x0a05c0f7u,0x01e01067u,0x0200a077u,0x00020287u,0x00022237u,0x90020213u,0x01f01067u,0x00021707u,0x00022237u,0xa0020213u,0x0200a0f7u,0x01e01067u,0x00021787u,0x00020237u,0x0093827bu,0x00020237u,0x20020213u,0x000014b7u,0x9002c3b7u,0x80048493u,0x01a01067u,0x07779957u,0x04001067u,0x00023907u,0x00020237u,0x30020213u,0x01f01067u,0x00023987u,0x00020237u,0x20020213u,0x01f01067u,0x029213fbu,0x00022237u,0xf0020213u,0x00021707u,0x00022237u,0x900173b7u,0x80038393u,0x40000493u,0x01d01067u,0x00021787u,0x00020237u,0x40020213u,0x0093a27bu,0x00021237u,0x80020213u,0x9002d3b7u,0x000014b7u,0x80038393u,0x80048493u,0x01801067u,0x07775957u,0x04001067u,0x00023907u,0x00021237u,0x90020213u,0x01f01067u,0x00023987u,0x00021237u,0x80020213u,0x01f01067u,0x029243fbu,0x00022237u,0x50020213u,0x00021707u,0x00022237u,0x60020213u,0x900173b7u,0x40000493u,0x01d01067u,0x00021787u,0x00021237u,0xa0020213u,0x0093d27bu,0x00021237u,0xe0020213u,0x000014b7u,0x9002d3b7u,0x80048493u,0x01901067u,0x07771957u,0x04001067u,0x00023907u,0x00021237u,0xf0020213u,0x01f01067u,0x00023987u,0x00021237u,0xe0020213u,0x01f01067u,0x029273fbu,0x00023237u,0xb0020213u,0x00021707u,0x00023237u,0xc0020213u,0x900183b7u,0x80038393u,0x40000493u,0x01c01067u,0x00021787u,0x00020237u,0x20020213u,0x01f01067u,0x07761957u,0x0200007fu,0x0200107fu,0x0093e27bu,0x00021237u,0x80020213u,0x9002e3b7u,0x000014b7u,0x80038393u,0x80048493u,0x0200207fu,0x03501067u,0x0200407fu,0x00023907u,0x00021237u,0x90020213u,0x01f01067u,0x00023987u,0x00021237u,0x80020213u,0x01f01067u,0x029213fbu,0x00023237u,0x10020213u,0x00021807u,0x00023237u,0x20020213u,0x9002e3b7u,0x01e01067u,0x00021887u,0x00023237u,0x70020213u,0x01f01067u,0x07859757u,0x00021807u,0x00024237u,0x80020213u,0x01f01067u,0x00021887u,0x00021237u,0xe0020213u,0x01f01067u,0x0784d657u,0x0200507fu,0x0200707fu,0x00023707u,0x00021237u,0xf0020213u,0x01f01067u,0x00023787u,0x00021237u,0xe0020213u,0x01f01067u,0x029243fbu,0x00020237u,0x00020287u,0x00021237u,0xc0020213u,0x9002f3b7u,0x80038393u,0x01d01067u,0x00021307u,0x00021237u,0xd0020213u,0x1a00a077u,0x01e01067u,0x00021387u,0x00021237u,0x50020213u,0x01f01067u,0x07351757u,0x00020387u,0x00020237u,0x01b01067u,0x00023607u,0x00020237u,0x10020213u,0x01d01067u,0x0200e077u,0x00001067u,0x00023687u,0x00020237u,0x02001067u,0x029203fbu,0x00021237u,0xc0020213u,0x00023707u,0x00021237u,0xd0020213u,0x9002f3b7u,0x01e01067u,0x00023787u,0x00021237u,0xc0020213u,0x01f01067u,0x029273fbu,0x00020237u,0x60020213u,0x00021407u,0x00020237u,0x70020213u,0x900303b7u,0x80038393u,0x01d01067u,0x00021487u,0x00020237u,0x40020213u,0x01f01067u,0x07455657u,0x00020307u,0x00021237u,0x70020213u,0x01f01067u,0x00020407u,0x00020237u,0x40020213u,0x1a08c077u,0x01901067u,0x00023607u,0x00020237u,0x50020213u,0x01f01067u,0x00023687u,0x00020237u,0x40020213u,0x01f01067u,0x029223fbu,0x00021237u,0xa0020213u,0x00020387u,0x00022237u,0xb0020213u,0x900303b7u,0x01e01067u,0x1a00e077u,0x01e01067u,0x02010077u,0x00020407u,0x00022237u,0xd0020213u,0x01f01067u,0x00020487u,0x00020237u,0x020100f7u,0x20020213u,0x01d01067u,0x1a08a0f7u,0x0200607fu,0x00020407u,0x00022237u,0xc0020213u,0x01f01067u,0x1a010077u,0x01e01067u,0x02012077u,0x00020487u,0x00022237u,0x90020213u,0x12001577u,0x01a01067u,0x0a048077u,0x00201067u,0x00021607u,0x00022237u,0xa0020213u,0x01801067u,0x020120f7u,0x00501067u,0x00021687u,0x00022237u,0xe0020213u,0x01501067u,0x1a08c0f7u,0x00801067u,0x07655757u,0x00020487u,0x00020237u,0x20020213u,0x01101067u,0x1a00e0f7u,0x020020f7u,0x01e01067u,0x02012077u,0x00901067u,0x00023707u,0x00020237u,0x30020213u,0x01101067u,0x1a0100f7u,0x00c01067u,0x00023787u,0x00020237u,0x20020213u,0x00e01067u,0x12081277u,0x00001067u,0x0a0440f7u,0x00d01067u,0x029233fbu,0x00022237u,0x10020213u,0x00020487u,0x00022237u,0x20020213u,0x900313b7u,0x80038393u,0x01d01067u,0x02012077u,0x00020487u,0x00022237u,0x30020213u,0x01b01067u,0x1a00a077u,0x01e01067u,0x02012077u,0x00020487u,0x00022237u,0xf0020213u,0x01b01067u,0x1a00c077u,0x00201067u,0x00021507u,0x00022237u,0x01901067u,0x02012077u,0x00501067u,0x00021587u,0x00022237u,0x40020213u,0x01501067u,0x1a00e077u,0x00801067u,0x07549657u,0x00020487u,0x00020237u,0x60020213u,0x01f01067u,0x02012077u,0x01c01067u,0x00023607u,0x00020237u,0x70020213u,0x1a010077u,0x01e01067u,0x00023687u,0x00020237u,0x60020213u,0x12001177u,0x0a040077u,0x01d01067u,0x029253fbu,0x00022237u,0x70020213u,0x00020487u,0x00023237u,0x80020213u,0x900313b7u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0x90020213u,0x01b01067u,0x1a00a0f7u,0x01e01067u,0x02012077u,0x00020487u,0x00022237u,0x50020213u,0x01b01067u,0x1a00c0f7u,0x00201067u,0x00021207u,0x00022237u,0x60020213u,0x01801067u,0x02012077u,0x00501067u,0x00021287u,0x00023237u,0xa0020213u,0x01501067u,0x1a00e0f7u,0x00801067u,0x07245557u,0x00020487u,0x00021237u,0xa0020213u,0x01f01067u,0x02012077u,0x01c01067u,0x00023507u,0x00021237u,0xb0020213u,0x1a0100f7u,0x01e01067u,0x00023587u,0x00021237u,0xa0020213u,0x12081177u,0x01d01067u,0x0200107fu,0x029263fbu,0x00023237u,0xd0020213u,0x00020487u,0x00023237u,0xe0020213u,0x900323b7u,0x80038393u,0x01d01067u,0x02012077u,0x00020487u,0x00023237u,0xf0020213u,0x01b01067u,0x1a00a077u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0xb0020213u,0x01b01067u,0x1a00c077u,0x00201067u,0x00021207u,0x00023237u,0xc0020213u,0x01801067u,0x02012077u,0x00501067u,0x00021287u,0x00024237u,0xc0020213u,0x01501067u,0x1a00e077u,0x00801067u,0x07245057u,0x00021107u,0x00024237u,0xd0020213u,0x01f01067u,0x00021187u,0x00023237u,0x02001067u,0x00020487u,0x00023237u,0x30020213u,0x0a0440f7u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0x40020213u,0x01b01067u,0x1a010077u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0x50020213u,0x12001277u,0x01a01067u,0x1a00a0f7u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0x10020213u,0x01b01067u,0x1a00c0f7u,0x00201067u,0x00021507u,0x00023237u,0x20020213u,0x01801067u,0x02012077u,0x00501067u,0x00021587u,0x00024237u,0xe0020213u,0x01501067u,0x1a00e0f7u,0x00801067u,0x07549157u,0x00021207u,0x00024237u,0xf0020213u,0x01f01067u,0x00021287u,0x00023237u,0x60020213u,0x01f01067u,0x00020487u,0x00024237u,0x90020213u,0x0a048077u,0x01e01067u,0x02012077u,0x00020487u,0x00024237u,0xa0020213u,0x01b01067u,0x1a0100f7u,0x01e01067u,0x02012077u,0x00020487u,0x00024237u,0xb0020213u,0x12081577u,0x01a01067u,0x1a00a077u,0x01e01067u,0x02012077u,0x00020487u,0x00023237u,0x70020213u,0x01b01067u,0x1a00c077u,0x00201067u,0x00021607u,0x00024237u,0x80020213u,0x01801067u,0x02012077u,0x00501067u,0x00021687u,0x00024237u,0x01601067u,0x1a00e077u,0x00801067u,0x07655257u,0x00021507u,0x00024237u,0x10020213u,0x01101067u,0x02000077u,0x00c01067u,0x00021587u,0x00021237u,0x80020213u,0x00e01067u,0x1a010077u,0x00a01067u,0x00023007u,0x00021237u,0x90020213u,0x01001067u,0x0a0540f7u,0x00d01067u,0x00023087u,0x00021237u,0x80020213u,0x00d01067u,0x02004077u,0x1a08a0f7u,0x00f01067u,0x12001077u,0x00d01067u,0x1a00c0f7u,0x020060f7u,0x01e01067u,0x02008077u,0x1a08e0f7u,0x01e01067u,0x1a0100f7u,0x0200407fu,0x029213fbu,0x00021237u,0xe0020213u,0x00023107u,0x00021237u,0xf0020213u,0x900323b7u,0x01e01067u,0x00023187u,0x00021237u,0xe0020213u,0x01f01067u,0x07341157u,0x03e01067u,0x12081077u,0x0200007fu,0x029243fbu,0x00020237u,0x00023207u,0x00020237u,0x10020213u,0x900333b7u,0x80038393u,0x01d01067u,0x00023287u,0x00020237u,0x01f01067u,0x0200707fu,0x029203fbu,0x00021237u,0xc0020213u,0x00023107u,0x00021237u,0xd0020213u,0x900333b7u,0x01e01067u,0x00023187u,0x00021237u,0xc0020213u,0x01f01067u,0x07441157u,0x0200207fu,0x029273fbu,0x00020237u,0x40020213u,0x900343b7u,0x80038393u,0x03a01067u,0x00023107u,0x00020237u,0x50020213u,0x01f01067u,0x00023187u,0x00020237u,0x40020213u,0x01e01067u,0x0200307fu,0x029223fbu,0x0200507fu,0x0200607fu,0x0200107fu,0x0200407fu,0x0200007fu,0x0200707fu,0x0200207fu,0xc1009073u,0x00000073u};
#endif
#define tile_image_0 atlas_image_498e994bdc330efa08c1eba42a8152899e9afc2df0754cbfe811c330106724e7

static const atlas_host_buffer tile_buffers_0[] = {{2415919104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415921152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415923200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415925248u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415927296u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415929344u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415931392u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415933440u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415935488u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415937536u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415939584u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415941632u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415943680u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415945728u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415947776u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415949824u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415951872u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415953920u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415955968u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415958016u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415960064u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415962112u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415964160u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415966208u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415968256u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415970304u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415972352u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415974400u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415976448u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415978496u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415980544u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415982592u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415984640u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415986688u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415988736u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415990784u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415992832u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415994880u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415996928u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415998976u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416001024u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416003072u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416005120u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416007168u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416009216u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416011264u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416013312u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416015360u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416017408u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416019456u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416021504u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416023552u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416025600u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416027648u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416029696u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416031744u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416033792u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416035840u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416037888u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416039936u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416041984u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416044032u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416046080u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416048128u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416050176u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416052224u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416054272u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416056320u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416058368u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416060416u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416062464u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416064512u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416066560u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416068608u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416070656u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416072704u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416074752u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416076800u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416078848u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416080896u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416082944u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416084992u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416087040u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416089088u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416091136u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416093184u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416095232u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416097280u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416099328u, 32768u, ATLAS_HOST_DEVICE_WRITE}};
#include <stddef.h>
#include <stdint.h>
static int atlas_phase_0_range(const void *p,size_t n) { return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }
static int atlas_phase_0_overlap(const void *a,size_t an,const void *b,size_t bn) { return (uintptr_t)a<(uintptr_t)b+bn && (uintptr_t)b<(uintptr_t)a+an; }
int atlas_phase_0(void *context,const void *const *inputs,void *const *outputs) {
  (void)context;
  if (!inputs || !outputs) return 1;
  const uint8_t *x=inputs[0]; uint8_t *codes=outputs[0]; void *exponent=outputs[1];
  if (!atlas_phase_0_range(x,32768u) || !atlas_phase_0_range(codes,16384u) || !atlas_phase_0_range(exponent,4u) ||
      atlas_phase_0_overlap(x,32768u,codes,16384u) || atlas_phase_0_overlap(x,32768u,exponent,4u) ||
      atlas_phase_0_overlap(codes,16384u,exponent,4u)) return 1;
  for (size_t group = 0; group < 1u; ++group) {
    const size_t begin = group * 16384u;
    int32_t scale = -7;
    __builtin_memcpy((uint8_t *)exponent + 4u * group, &scale, 4u);
    const int32_t shift = scale < -127 ? -127 : scale > 127 ? 127 : scale;
    for (size_t i = begin; i < begin + 16384u; ++i) {
      uint16_t value; __builtin_memcpy(&value,x+2u*i,2u); uint32_t b=value;
      uint32_t sign=b>>15,e=(b>>7)&255u,mant=b&127u,sat=sign?254u:126u;
      uint32_t trunc=(128u|mant)>>4,tail=(128u|mant)&15u;
      uint32_t rounded=trunc+(tail>8u || (tail==8u && (trunc&1u))),carry=rounded==16u;
      int64_t final=(int64_t)e-127-shift+(int64_t)carry;
      uint32_t code=(sign<<7)|(((uint32_t)(final+7)&15u)<<3)|(carry?0u:((rounded-8u)&7u));
      if ((code&127u)==127u) code=sat;
      if (final>8) code=sat; else if (final< -6) code=0u;
      if (e==255u && !mant) code=sat;
      if (!e || (e==255u && mant)) code=0u;
      codes[i]=(uint8_t)code;
    }
  }
  return 0;
}


typedef struct { uint8_t fp8_tile, arg, transposed, vector; int16_t block[4], valid[4];
                 int32_t offset, row_stride, col_stride, offset_pid[3], valid_pid[4][3]; uint16_t other; uint8_t fast; } atlas_slot;
static const atlas_slot atlas_region_slots_0[] = {
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, 0, 64, 128}, 0, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -32, 64, 96}, 32, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -64, 64, 64}, 64, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -96, 64, 32}, 96, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, 0, 32, 128}, 8192, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -32, 32, 96}, 8224, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -64, 32, 64}, 8256, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -96, 32, 32}, 8288, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 0, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 64, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 96, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8192, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8224, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8256, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8288, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16384, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16416, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16448, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16480, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24576, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24608, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24640, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24672, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32768, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32800, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32832, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32864, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 40960, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 40992, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41024, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41056, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49152, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49184, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49216, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49248, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57344, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57376, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57408, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57440, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, 0, 64, 128}, 128, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -32, 64, 96}, 160, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -64, 64, 64}, 192, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {0, -96, 64, 32}, 224, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, 0, 32, 128}, 8320, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -32, 32, 96}, 8352, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -64, 32, 64}, 8384, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 0, 0, 0, {0, 0, 32, 32}, {-32, -96, 32, 32}, 8416, 256, 1, {16384, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 128, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 160, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 192, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 224, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8320, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8352, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8384, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 8416, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16512, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16544, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16576, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 16608, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24704, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24736, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24768, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 24800, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32896, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32928, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32960, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 32992, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41088, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41120, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41152, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 41184, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49280, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49312, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49344, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 49376, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57472, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57504, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57536, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {1, 1, 0, 0, {0, 0, 32, 32}, {0, 0, 32, 32}, 57568, 256, 1, {0, 65536, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 0, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 32, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 64, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 96, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 128, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 160, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 192, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 2, 0, 2, {0, 0, 32, 1}, {0, 0, 32, 1}, 224, 1, 1, {0, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, 0, 64, 256}, 0, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -32, 64, 224}, 32, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -64, 64, 192}, 64, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -96, 64, 160}, 96, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -128, 64, 128}, 128, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -160, 64, 96}, 160, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -192, 64, 64}, 192, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {0, -224, 64, 32}, 224, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, 0, 32, 256}, 16384, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -32, 32, 224}, 16416, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -64, 32, 192}, 16448, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -96, 32, 160}, 16480, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -128, 32, 128}, 16512, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -160, 32, 96}, 16544, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -192, 32, 64}, 16576, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0},
  {0, 4, 0, 0, {0, 0, 32, 32}, {-32, -224, 32, 32}, 16608, 512, 1, {32768, 256, 0}, {{0, 0, 0}, {0, 0, 0}, {-64, 0, 0}, {0, 0, 0}}, 0, 0}
};
static inline __attribute__((always_inline)) uint16_t atlas_region_elem(unsigned mode, const void *host, int64_t i) {
  if (mode == 2) return ((const uint16_t *)host)[i];
  const uint8_t code = ((const uint8_t *)host)[i];
  if (mode == 0) return code;
  const unsigned e = (code >> 3) & 15u, mant = code & 7u, sign = (unsigned)(code & 0x80u) << 8;
  return e ? (uint16_t)(sign | ((e + 120u) << 7) | (mant << 4)) : (uint16_t)sign;
}
/* The slot as program `p` sees it: offset and valid are affine in the program ids, valid clamped to block. */
static void atlas_region_cell(const atlas_slot *s, const int32_t *p, int64_t *offset, int32_t *valid) {
  *offset = s->offset;
  for (int j = 0; j < 3; ++j) *offset += (int64_t)s->offset_pid[j] * p[j];
  for (int f = 0; f < 4; ++f) {
    int64_t v = s->valid[f];
    for (int j = 0; j < 3; ++j) v += (int64_t)s->valid_pid[f][j] * p[j];
    valid[f] = (int32_t)v;
  }
  if (valid[0] < s->block[0]) valid[0] = s->block[0];
  if (valid[2] > s->block[2]) valid[2] = s->block[2];
  if (valid[1] < s->block[1]) valid[1] = s->block[1];
  if (valid[3] > s->block[3]) valid[3] = s->block[3];
  if (valid[2] < valid[0]) valid[2] = valid[0];
  if (valid[3] < valid[1]) valid[3] = valid[1];
}
static int atlas_region_pack(uint8_t *bytes, const atlas_slot *s, const int32_t *p, const void *host,
                             unsigned mode, int64_t count) {
  static uint16_t tile[1024], moved[1024];
  int64_t offset;
  int32_t valid[4];
  atlas_region_cell(s, p, &offset, valid);
  if (s->fast) {
    /* Publish decided this FP8 slot's bytes are one contiguous 1 KiB run of the host buffer (checked in Python). */
    if (offset < 0 || offset + 1024 > count) return -3;
    memcpy(bytes, (const uint8_t *)host + offset, 1024);
    return 0;
  }
  if (!(s->vector && !s->transposed && !s->fp8_tile)) memset(tile, 0, sizeof tile);
  if (!s->vector) {
    for (int r = s->block[0]; r < s->block[2]; ++r)
      for (int c = s->block[1]; c < s->block[3]; ++c) tile[r * 32 + c] = s->other;
    for (int r = valid[0]; r < valid[2]; ++r)
      for (int c = valid[1]; c < valid[3]; ++c) {
        const int64_t i = offset + (int64_t)r * s->row_stride + (int64_t)c * s->col_stride;
        if (i < 0 || i >= count) return -3;
        tile[r * 32 + c] = atlas_region_elem(mode, host, i);
      }
  } else {
    uint16_t lane[32];
    for (int i = 0; i < 32; ++i) lane[i] = (s->block[0] <= i && i < s->block[2]) ? s->other : 0;
    for (int i = valid[0]; i < valid[2]; ++i) {
      const int64_t j = offset + (int64_t)i * s->row_stride;
      if (j < 0 || j >= count) return -3;
      lane[i] = atlas_region_elem(mode, host, j);
    }
    if (!s->transposed && !s->fp8_tile) {
      /* BF16 vector tile, no transpose: build the split-half layout directly (rows: lane[r] across; cols: lane row). */
      if (s->vector == 2) {
        /* cols: every row of a half is the same 16 lanes; build row 0 once and copy it down. */
        for (int h = 0; h < 2; ++h) {
          uint8_t *first = bytes + (size_t)h * 1024u;
          for (int j = 0; j < 16; ++j) {
            first[2 * j] = (uint8_t)lane[h * 16 + j];
            first[2 * j + 1] = (uint8_t)(lane[h * 16 + j] >> 8);
          }
          for (int r = 1; r < 32; ++r) memcpy(first + (size_t)r * 32u, first, 32u);
        }
      } else {
        for (int h = 0; h < 2; ++h)
          for (int r = 0; r < 32; ++r) {
            uint8_t *row = bytes + (size_t)h * 1024u + (size_t)r * 32u;
            for (int j = 0; j < 16; ++j) { row[2 * j] = (uint8_t)lane[r]; row[2 * j + 1] = (uint8_t)(lane[r] >> 8); }
          }
      }
      return 0;
    }
    for (int r = 0; r < 32; ++r)
      for (int c = 0; c < 32; ++c) tile[r * 32 + c] = lane[s->vector == 1 ? r : c];
  }
  if (s->transposed) {
    memcpy(moved, tile, sizeof tile);
    for (int r = 0; r < 32; ++r)
      for (int c = 0; c < 32; ++c) tile[r * 32 + c] = moved[c * 32 + r];
  }
  for (int r = 0; r < 32; ++r)
    for (int c = 0; c < 32; ++c) {
      if (s->fp8_tile) { bytes[r * 32 + c] = (uint8_t)tile[r * 32 + c]; continue; }
      const size_t at = (size_t)(c / 16) * 1024u + ((size_t)r * 16u + (size_t)(c % 16)) * 2u;
      bytes[at] = (uint8_t)tile[r * 32 + c];
      bytes[at + 1] = (uint8_t)(tile[r * 32 + c] >> 8);
    }
  return 0;
}
static __attribute__((unused)) int atlas_region_unpack(uint16_t *result, int64_t count, const atlas_slot *s, const int32_t *p,
                               const uint8_t *window) {
  int64_t offset;
  int32_t valid[4];
  atlas_region_cell(s, p, &offset, valid);
  if (valid[0] == 0 && valid[1] == 0 && valid[2] == 32 && valid[3] == 32 && s->col_stride == 1 && !s->transposed) {
    /* Whole 32x32 tile, unit column stride: each row is two 16-element halves of the split-half window. */
    if (offset < 0 || offset + 31 * (int64_t)s->row_stride + 32 > count) return -3;
    for (int r = 0; r < 32; ++r) {
      memcpy(result + offset + (int64_t)r * s->row_stride, window + (size_t)r * 32u, 32u);
      memcpy(result + offset + (int64_t)r * s->row_stride + 16, window + 1024u + (size_t)r * 32u, 32u);
    }
    return 0;
  }
  for (int r = valid[0]; r < valid[2]; ++r)
    for (int c = valid[1]; c < valid[3]; ++c) {
      const int64_t i = offset + (int64_t)r * s->row_stride + (int64_t)c * s->col_stride;
      if (i < 0 || i >= count) return -3;
      const size_t at = (size_t)(c / 16) * 1024u + ((size_t)r * 16u + (size_t)(c % 16)) * 2u;
      result[i] = (uint16_t)(window[at] | (window[at + 1] << 8));
    }
  return 0;
}

int atlas_phase_1(void *context, const void *const *inputs, void *const *outputs) {
  atlas_authored_context *ctx = context;
  static uint16_t scale[512];
  static uint8_t window[2048];
  const int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  for (size_t c = 0; c < 512u; ++c) {
    const int64_t exponent = (int64_t)sx + sw[c];
    if (exponent < -126 || exponent > 127) return -4;
    scale[c] = (uint16_t)(((uint32_t)(exponent + 127) << 23) >> 16);
  }
  const void *host[3] = {inputs[0], inputs[2], scale};
  const unsigned mode[3] = {0, 0, 2};
  const int64_t count[3] = {16384, 131072, 512};
  for (int32_t pz = 0; pz < 1; ++pz)
    for (int32_t py = 0; py < 2; ++py)
      for (int32_t px = 0; px < 1; ++px) {
        const int32_t cell[3] = {px, py, pz};
        for (unsigned i = 0; i < 88u; ++i) {
          const atlas_slot *slot = &atlas_region_slots_0[i];



          const int status = atlas_region_pack(window, slot, cell, host[slot->arg], mode[slot->arg], count[slot->arg]);
          if (status) return status;
          if (ctx->io.write(ctx->io.context, 2415919104u + i * 2048u, window,
                            slot->fp8_tile ? 1024u : 2048u)) return -2;
        }
        int status = atlas_host_ensure_loaded(ctx->host, tile_image_0, sizeof(tile_image_0) / sizeof(uint32_t));
        if (!status) status = atlas_host_start(ctx->host, tile_buffers_0, 89u);
        if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
        if (status) return status;
        for (unsigned o = 0; o < 16u; ++o) {
          if (ctx->io.read(ctx->io.context, 2416099328u + o * 2048u, window,
                           2048u)) return -2;
          status = atlas_region_unpack(outputs[0], 32768, &atlas_region_slots_0[88 + o], cell, window);
          if (status) return status;
        }
      }
  return 0;
}

static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {
  {2416246848u, 65536u, "op1_0", "public_output"}
};
const size_t merlin_deployment_hash_count = 1u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = atlas_host_keep_images(host, NULL, 0, NULL, 0);
  if (status) return status;
  driver.host = host;
  driver.io = io;
  driver.polls = polls;
  return 0;
}
int merlin_deployment_run(void) {
  if (!driver.host || driver.host->active) return -1;
  const void *inputs[] = {(void *)(uintptr_t)UINT64_C(2416214080), (void *)(uintptr_t)UINT64_C(2416312384), (void *)(uintptr_t)UINT64_C(2416443456)};
  void *outputs[] = {(void *)(uintptr_t)UINT64_C(2416246848)};
  return merlin_forward(&driver, inputs, outputs, (void *)(uintptr_t)UINT64_C(2416132096), 81936u);
}
