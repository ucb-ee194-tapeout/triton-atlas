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
  if (!workspace || capacity < 104016u || (uintptr_t)workspace % 16u) return -1;
  unsigned char *scratch = workspace;
  int status;
  if ((status = atlas_phase_0(context, (const void *[]){inputs[0]}, (void *[]){scratch + 0u, scratch + 62400u}))) return status;
  if ((status = atlas_phase_1(context, (const void *[]){scratch + 0u, scratch + 62400u, inputs[1], inputs[2]}, (void *[]){scratch + 62416u}))) return status;
  memmove(outputs[0], scratch + 62416u, 41600u);
  return 0;
}

typedef struct {
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
  uint8_t operand[1024];
  uint16_t result[1024];
} atlas_authored_context;
static void atlas_panel(uint8_t *dst, const uint8_t *src, size_t stride, size_t offset,
                        size_t active_rows, size_t tile_rows) {
  const size_t width = 32u;
  const size_t valid = stride - offset < width ? stride - offset : width;
  if (active_rows < tile_rows || valid < width) memset(dst, 0, tile_rows * width);
  for (size_t row = 0; row < active_rows; ++row)
    memcpy(dst + row * width, src + row * stride + offset, valid);
}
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

#ifndef ATLAS_IMAGE_4AA9F03FE79DD2D5FDA596FF7CB318917503DACEB52DC763A3063A10F4715338
#define ATLAS_IMAGE_4AA9F03FE79DD2D5FDA596FF7CB318917503DACEB52DC763A3063A10F4715338
#ifndef ATLAS_IMAGE_STORAGE
#ifdef ATLAS_IMAGE_SECTIONS
#define ATLAS_IMAGE_STORAGE __attribute__((section(".atlas_images")))
#else
#define ATLAS_IMAGE_STORAGE
#endif
#endif
static const uint32_t atlas_image_4aa9f03fe79dd2d5fda596ff7cb318917503daceb52dc763a3063a10f4715338[] ATLAS_IMAGE_STORAGE = {0x0000007fu,0x40000113u,0x00000313u,0x900000b7u,0x0020837bu,0x0200007fu,0x00030007u,0x20000313u,0x900010b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x16000077u,0x40000313u,0x900010b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x60000313u,0x900020b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x80030313u,0x900020b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xa0030313u,0x900030b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0xc0030313u,0x900030b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xe0030313u,0x900040b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x900040b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00001337u,0x20030313u,0x900050b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x40030313u,0x900050b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0x60030313u,0x900060b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x80030313u,0x900060b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xa0030313u,0x900070b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0xc0030313u,0x900070b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xe0030313u,0x900080b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x900080b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00002337u,0x20030313u,0x900090b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x40030313u,0x900090b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0x60030313u,0x9000a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x80030313u,0x9000a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xa0030313u,0x9000b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0xc0030313u,0x9000b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xe0030313u,0x9000c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x9000c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00003337u,0x20030313u,0x9000d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x40030313u,0x9000d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0x60030313u,0x9000e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x80030313u,0x9000e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xa0030313u,0x9000f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0xc0030313u,0x9000f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xe0030313u,0x900100b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x900100b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00004337u,0x20030313u,0x900110b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x40030313u,0x900110b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0x60030313u,0x900120b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x80030313u,0x900120b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xa0030313u,0x900130b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0xc0030313u,0x900130b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xe0030313u,0x900140b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x900140b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00005337u,0x20030313u,0x900150b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x40030313u,0x900150b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0x60030313u,0x900160b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x80030313u,0x900160b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xa0030313u,0x900170b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0xc0030313u,0x900170b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xe0030313u,0x900180b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x900180b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00006337u,0x20030313u,0x900190b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x40030313u,0x900190b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0x60030313u,0x9001a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x80030313u,0x9001a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xa0030313u,0x9001b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0xc0030313u,0x9001b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xe0030313u,0x9001c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x9001c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00007337u,0x20030313u,0x9001d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x40030313u,0x9001d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0x60030313u,0x9001e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x01e01067u,0x12001077u,0x00010437u,0x01e01067u,0x00043007u,0x9001e1b7u,0x02001067u,0x022411fbu,0x0200107fu,0x00010437u,0x10040413u,0x00043087u,0x9001e1b7u,0x40018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00100093u,0xc1009073u,0x00000073u};
#endif
#define tile_image_0 atlas_image_4aa9f03fe79dd2d5fda596ff7cb318917503daceb52dc763a3063a10f4715338

static const atlas_host_buffer tile_buffers_0[] = {{2415919104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415921152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415923200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415925248u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415927296u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415929344u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415931392u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415933440u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415935488u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415937536u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415939584u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415941632u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415943680u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415945728u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415947776u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415949824u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415951872u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415953920u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415955968u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415958016u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415960064u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415962112u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415964160u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415966208u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415968256u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415970304u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415972352u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415974400u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415976448u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415978496u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415980544u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415982592u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415984640u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415986688u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415988736u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415990784u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415992832u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415994880u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415996928u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415998976u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416001024u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416003072u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416005120u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416007168u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416009216u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416011264u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416013312u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416015360u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416017408u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416019456u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416021504u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416023552u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416025600u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416027648u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416029696u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416031744u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416033792u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416035840u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416037888u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416039936u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416041984u, 2048u, ATLAS_HOST_DEVICE_WRITE}};

static int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows) {
  atlas_panel(ctx->operand, activation, stride, offset + 0u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415919104u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 0u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415921152u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 32u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415923200u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 32u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415925248u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 64u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415927296u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 64u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415929344u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 96u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415931392u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 96u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415933440u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 128u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415935488u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 128u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415937536u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 160u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415939584u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 160u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415941632u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 192u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415943680u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 192u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415945728u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 224u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415947776u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 224u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415949824u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 256u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415951872u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 256u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415953920u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 288u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415955968u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 288u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415958016u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 320u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415960064u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 320u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415962112u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 352u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415964160u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 352u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415966208u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 384u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415968256u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 384u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415970304u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 416u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415972352u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 416u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415974400u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 448u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415976448u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 448u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415978496u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 480u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415980544u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 480u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415982592u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 512u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415984640u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 512u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415986688u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 544u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415988736u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 544u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415990784u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 576u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415992832u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 576u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415994880u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 608u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415996928u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 608u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2415998976u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 640u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416001024u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 640u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416003072u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 672u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416005120u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 672u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416007168u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 704u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416009216u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 704u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416011264u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 736u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416013312u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 736u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416015360u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 768u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416017408u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 768u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416019456u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 800u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416021504u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 800u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416023552u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 832u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416025600u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 832u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416027648u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 864u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416029696u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 864u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416031744u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 896u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416033792u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 896u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416035840u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 928u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416037888u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 928u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416039936u, ctx->operand, 1024u)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_0, sizeof(tile_image_0) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_0, 61u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, 2416041984u, (uint8_t *)ctx->result, 2048u) ? -2 : 0;
}

#include <stddef.h>
#include <stdint.h>
static int atlas_phase_0_range(const void *p,size_t n) { return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }
static int atlas_phase_0_overlap(const void *a,size_t an,const void *b,size_t bn) { return (uintptr_t)a<(uintptr_t)b+bn && (uintptr_t)b<(uintptr_t)a+an; }
static const uint8_t atlas_phase_0_table[4864] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 136, 136, 136, 136, 136, 136, 136, 136, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 136, 136, 136, 136, 136, 136, 136, 136, 136, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 137, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 139, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 141, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 142, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 143, 144, 144, 144, 144, 144, 144, 144, 144, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 144, 144, 144, 144, 144, 144, 144, 144, 144, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 145, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 147, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 149, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 151, 152, 152, 152, 152, 152, 152, 152, 152, 24, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 32, 32, 32, 32, 32, 32, 32, 32, 152, 152, 152, 152, 152, 152, 152, 152, 152, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 153, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 155, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 157, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 158, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 159, 160, 160, 160, 160, 160, 160, 160, 160, 32, 32, 32, 32, 32, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 40, 40, 160, 160, 160, 160, 160, 160, 160, 160, 160, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 162, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 163, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 165, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 166, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 167, 168, 168, 168, 168, 168, 168, 168, 168, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 48, 48, 48, 48, 48, 48, 48, 48, 168, 168, 168, 168, 168, 168, 168, 168, 168, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 169, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 171, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 173, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 174, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 175, 176, 176, 176, 176, 176, 176, 176, 176, 48, 48, 48, 48, 48, 48, 48, 48, 48, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 53, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55, 56, 56, 56, 56, 56, 56, 56, 56, 176, 176, 176, 176, 176, 176, 176, 176, 176, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 177, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 178, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 179, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 181, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 182, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 183, 184, 184, 184, 184, 184, 184, 184, 184, 56, 56, 56, 56, 56, 56, 56, 56, 56, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 59, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 184, 184, 184, 184, 184, 184, 184, 184, 184, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 185, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 186, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 187, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 189, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 190, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 191, 192, 192, 192, 192, 192, 192, 192, 192, 64, 64, 64, 64, 64, 64, 64, 64, 64, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 72, 72, 72, 72, 72, 72, 72, 72, 192, 192, 192, 192, 192, 192, 192, 192, 192, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 194, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 195, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 196, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 198, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 199, 200, 200, 200, 200, 200, 200, 200, 200, 72, 72, 72, 72, 72, 72, 72, 72, 72, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 75, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 76, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 77, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 78, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 80, 80, 80, 80, 80, 80, 80, 80, 200, 200, 200, 200, 200, 200, 200, 200, 200, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 201, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 202, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 204, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 208, 208, 208, 208, 208, 208, 208, 208, 80, 80, 80, 80, 80, 80, 80, 80, 80, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 81, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 82, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 83, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 86, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 88, 88, 88, 88, 88, 88, 88, 88, 208, 208, 208, 208, 208, 208, 208, 208, 208, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 210, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 211, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 212, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 213, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 214, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 215, 216, 216, 216, 216, 216, 216, 216, 216, 88, 88, 88, 88, 88, 88, 88, 88, 88, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 92, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 93, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 94, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 95, 96, 96, 96, 96, 96, 96, 96, 96, 216, 216, 216, 216, 216, 216, 216, 216, 216, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 217, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 219, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 221, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 222, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 223, 224, 224, 224, 224, 224, 224, 224, 224, 96, 96, 96, 96, 96, 96, 96, 96, 96, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 97, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 101, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 102, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 103, 104, 104, 104, 104, 104, 104, 104, 104, 224, 224, 224, 224, 224, 224, 224, 224, 224, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 226, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 227, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 228, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 231, 232, 232, 232, 232, 232, 232, 232, 232, 104, 104, 104, 104, 104, 104, 104, 104, 104, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 105, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 108, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 109, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 111, 112, 112, 112, 112, 112, 112, 112, 112, 232, 232, 232, 232, 232, 232, 232, 232, 232, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 233, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 234, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 236, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 237, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 238, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 239, 240, 240, 240, 240, 240, 240, 240, 240, 112, 112, 112, 112, 112, 112, 112, 112, 112, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 113, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 115, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 117, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 120, 120, 120, 120, 120, 120, 120, 120, 240, 240, 240, 240, 240, 240, 240, 240, 240, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 242, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 243, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 244, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 245, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 246, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 247, 248, 248, 248, 248, 248, 248, 248, 248, 120, 120, 120, 120, 120, 120, 120, 120, 120, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 121, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 124, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 248, 248, 248, 248, 248, 248, 248, 248, 248, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 249, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 251, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254};
int atlas_phase_0(void *context,const void *const *inputs,void *const *outputs) {
  (void)context;
  if (!inputs || !outputs) return 1;
  const uint8_t *x=inputs[0]; uint8_t *codes=outputs[0]; void *exponent=outputs[1];
  if (!atlas_phase_0_range(x,124800u) || !atlas_phase_0_range(codes,62400u) || !atlas_phase_0_range(exponent,4u) ||
      atlas_phase_0_overlap(x,124800u,codes,62400u) || atlas_phase_0_overlap(x,124800u,exponent,4u) ||
      atlas_phase_0_overlap(codes,62400u,exponent,4u)) return 1;
  const int32_t scale = -7;
  __builtin_memcpy(exponent, &scale, 4u);
  for (size_t i = 0; i < 62400u; ++i) {
    uint16_t value; __builtin_memcpy(&value,x+2u*i,2u);
    const uint32_t b = value, e = (b >> 7) & 255u;
    const int32_t off = (int32_t)e - 112;
    uint32_t code;
    if ((uint32_t)off <= 18u) code = atlas_phase_0_table[((uint32_t)off << 8) | ((b >> 15) << 7) | (b & 127u)];
    else if (e == 255u) code = (b & 127u) ? 0u : ((b >> 15) ? 254u : 126u);
    else code = (int32_t)e > 130 ? ((b >> 15) ? 254u : 126u) : 0u;
    codes[i] = (uint8_t)code;
  }
  return 0;
}


int atlas_phase_1(void *context, const void *const *inputs, void *const *outputs) {
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  const uint16_t *bias = NULL;
  uint16_t *result = outputs[0];
  int status;

  for (size_t row = 0; row < 65u; row += 32u) {
    const size_t mr = 65u - row < 32u ? 65u - row : 32u;
    for (size_t col = 0; col < 320u; col += 32u) {
      const size_t nr = 320u - col < 32u ? 320u - col : 32u;
      status = atlas_tile_0(ctx, activation + row * 960u, weight + col * 960u,
                            960u, 0u, mr, nr);
      if (status) return status;
      for (size_t j = 0; j < nr; ++j) {
        const size_t channel = col + j;
        const int64_t exponent = (int64_t)sx + sw[channel];
        if (exponent < -126 || exponent > 127) return -3;
        const float scale = atlas_float((uint32_t)(exponent + 127) << 23);
        const float addend = bias ? atlas_float((uint32_t)bias[channel] << 16) : 0.0f;
        for (size_t i = 0; i < mr; ++i) {
          const size_t pixel = row + i;
          const size_t physical = (j / 16u) * 512u + i * 16u + j % 16u;
          const float accumulator = atlas_float((uint32_t)ctx->result[physical] << 16);
          const uint16_t scaled = atlas_bf16(accumulator * scale);
          result[pixel * 320u + channel] = bias ? atlas_bf16(atlas_float((uint32_t)scaled << 16) + addend) : scaled;
        }
      }
    }
  }
  return 0;
}

static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {
  {2416272896u, 41600u, "op1_0", "public_output"}
};
const size_t merlin_deployment_hash_count = 1u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = atlas_host_keep_images(host, NULL, 0, NULL, 0);
  if (status) return status;
  driver.host = host;
  driver.io = io;
  driver.polls = polls;
  status = atlas_host_ensure_loaded(host, tile_image_0, sizeof(tile_image_0) / sizeof(uint32_t));
  if (status) return status;
  return 0;
}
int merlin_deployment_run(void) {
  if (!driver.host || driver.host->active) return -1;
  const void *inputs[] = {(void *)(uintptr_t)UINT64_C(2416148096), (void *)(uintptr_t)UINT64_C(2416314496), (void *)(uintptr_t)UINT64_C(2416621696)};
  void *outputs[] = {(void *)(uintptr_t)UINT64_C(2416272896)};
  return merlin_forward(&driver, inputs, outputs, (void *)(uintptr_t)UINT64_C(2416044032), 104016u);
}
