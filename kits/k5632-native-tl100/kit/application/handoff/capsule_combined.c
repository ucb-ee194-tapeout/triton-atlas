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
void atlas_phase_2(const uint16_t *, uint16_t *);
static int merlin_forward(void *context, const void *const *inputs, void *const *outputs,
                          void *workspace, size_t capacity) {
  (void)context; (void)inputs; (void)outputs; (void)workspace; (void)capacity;
  if (!outputs || !inputs || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] || !outputs[0]) return -1;
  if (!workspace || capacity < 196624u || (uintptr_t)workspace % 16u) return -1;
  unsigned char *scratch = workspace;
  int status;
  if ((status = atlas_phase_0(context, (const void *[]){inputs[0]}, (void *[]){scratch + 0u, scratch + 180224u}))) return status;
  if ((status = atlas_phase_1(context, (const void *[]){scratch + 0u, scratch + 180224u, inputs[2], inputs[3], inputs[1]}, (void *[]){scratch + 180240u}))) return status;
  atlas_phase_2((const void *)(scratch + 180240u), (void *)(scratch + 0u));
  memmove(outputs[0], scratch + 0u, 16384u);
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

#ifndef ATLAS_IMAGE_013BD05A4E41AA207197FA8372AC81B84AE507C5C9D41FEDDF0DFE97BC88D822
#define ATLAS_IMAGE_013BD05A4E41AA207197FA8372AC81B84AE507C5C9D41FEDDF0DFE97BC88D822
#ifndef ATLAS_IMAGE_STORAGE
#ifdef ATLAS_IMAGE_SECTIONS
#define ATLAS_IMAGE_STORAGE __attribute__((section(".atlas_images")))
#else
#define ATLAS_IMAGE_STORAGE
#endif
#endif
static const uint32_t atlas_image_013bd05a4e41aa207197fa8372ac81b84ae507c5c9d41feddf0dfe97bc88d822[] ATLAS_IMAGE_STORAGE = {0x0000007fu,0x40000113u,0x00000313u,0x900000b7u,0x0020837bu,0x0200007fu,0x00030007u,0x20000313u,0x900010b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x16000077u,0x40000313u,0x900010b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x60000313u,0x900020b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x80030313u,0x900020b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xa0030313u,0x900030b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0xc0030313u,0x900030b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xe0030313u,0x900040b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x900040b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00001337u,0x20030313u,0x900050b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x40030313u,0x900050b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0x60030313u,0x900060b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x80030313u,0x900060b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xa0030313u,0x900070b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0xc0030313u,0x900070b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xe0030313u,0x900080b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x900080b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00002337u,0x20030313u,0x900090b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x40030313u,0x900090b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0x60030313u,0x9000a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x80030313u,0x9000a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xa0030313u,0x9000b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0xc0030313u,0x9000b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xe0030313u,0x9000c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x9000c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00003337u,0x20030313u,0x9000d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x40030313u,0x9000d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0x60030313u,0x9000e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x80030313u,0x9000e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xa0030313u,0x9000f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0xc0030313u,0x9000f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xe0030313u,0x900100b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x900100b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00004337u,0x20030313u,0x900110b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x40030313u,0x900110b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0x60030313u,0x900120b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x80030313u,0x900120b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xa0030313u,0x900130b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0xc0030313u,0x900130b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xe0030313u,0x900140b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x900140b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00005337u,0x20030313u,0x900150b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x40030313u,0x900150b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0x60030313u,0x900160b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x80030313u,0x900160b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xa0030313u,0x900170b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0xc0030313u,0x900170b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xe0030313u,0x900180b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x900180b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00006337u,0x20030313u,0x900190b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x40030313u,0x900190b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0x60030313u,0x9001a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x80030313u,0x9001a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xa0030313u,0x9001b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0xc0030313u,0x9001b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xe0030313u,0x9001c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x9001c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00007337u,0x20030313u,0x9001d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x40030313u,0x9001d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0x60030313u,0x9001e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x80030313u,0x9001e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xa0030313u,0x9001f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0xc0030313u,0x9001f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xe0030313u,0x900200b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x900200b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00008337u,0x20030313u,0x900210b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x40030313u,0x900210b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0x60030313u,0x900220b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x80030313u,0x900220b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xa0030313u,0x900230b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0xc0030313u,0x900230b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xe0030313u,0x900240b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x900240b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00009337u,0x20030313u,0x900250b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x40030313u,0x900250b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0x60030313u,0x900260b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x80030313u,0x900260b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xa0030313u,0x900270b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0xc0030313u,0x900270b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xe0030313u,0x900280b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x900280b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000a337u,0x20030313u,0x900290b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x40030313u,0x900290b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0x60030313u,0x9002a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x80030313u,0x9002a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xa0030313u,0x9002b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0xc0030313u,0x9002b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xe0030313u,0x9002c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x9002c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000b337u,0x20030313u,0x9002d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x40030313u,0x9002d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0x60030313u,0x9002e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x80030313u,0x9002e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xa0030313u,0x9002f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0xc0030313u,0x9002f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xe0030313u,0x900300b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x900300b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000c337u,0x20030313u,0x900310b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x40030313u,0x900310b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0x60030313u,0x900320b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x80030313u,0x900320b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0xa0030313u,0x900330b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0xc0030313u,0x900330b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0xe0030313u,0x900340b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x900340b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000d337u,0x20030313u,0x900350b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x40030313u,0x900350b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0x60030313u,0x900360b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x80030313u,0x900360b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0xa0030313u,0x900370b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0xc0030313u,0x900370b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0xe0030313u,0x900380b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x900380b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000e337u,0x20030313u,0x900390b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x40030313u,0x900390b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0x60030313u,0x9003a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x80030313u,0x9003a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0xa0030313u,0x9003b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0xc0030313u,0x9003b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0xe0030313u,0x9003c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x9003c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000f337u,0x20030313u,0x9003d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x40030313u,0x9003d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0x60030313u,0x9003e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00010337u,0x80030313u,0x9003e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00010337u,0xa0030313u,0x9003f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00010337u,0xc0030313u,0x9003f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00010337u,0xe0030313u,0x900400b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x01e01067u,0x12001077u,0x00010437u,0x01e01067u,0x00043007u,0x900401b7u,0x02001067u,0x022411fbu,0x0200107fu,0x00010437u,0x10040413u,0x00043087u,0x900401b7u,0x40018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00100093u,0xc1009073u,0x00000073u};
#endif
#define tile_image_0 atlas_image_013bd05a4e41aa207197fa8372ac81b84ae507c5c9d41feddf0dfe97bc88d822

static const atlas_host_buffer tile_buffers_0[] = {{2415919104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415921152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415923200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415925248u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415927296u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415929344u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415931392u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415933440u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415935488u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415937536u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415939584u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415941632u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415943680u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415945728u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415947776u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415949824u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415951872u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415953920u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415955968u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415958016u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415960064u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415962112u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415964160u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415966208u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415968256u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415970304u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415972352u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415974400u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415976448u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415978496u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415980544u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415982592u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415984640u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415986688u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415988736u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415990784u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415992832u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415994880u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415996928u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415998976u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416001024u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416003072u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416005120u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416007168u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416009216u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416011264u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416013312u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416015360u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416017408u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416019456u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416021504u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416023552u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416025600u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416027648u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416029696u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416031744u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416033792u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416035840u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416037888u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416039936u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416041984u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416044032u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416046080u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416048128u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416050176u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416052224u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416054272u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416056320u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416058368u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416060416u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416062464u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416064512u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416066560u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416068608u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416070656u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416072704u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416074752u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416076800u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416078848u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416080896u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416082944u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416084992u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416087040u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416089088u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416091136u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416093184u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416095232u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416097280u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416099328u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416101376u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416103424u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416105472u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416107520u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416109568u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416111616u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416113664u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416115712u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416117760u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416119808u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416121856u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416123904u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416125952u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416128000u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416130048u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416132096u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416134144u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416136192u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416138240u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416140288u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416142336u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416144384u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416146432u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416148480u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416150528u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416152576u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416154624u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416156672u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416158720u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416160768u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416162816u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416164864u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416166912u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416168960u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416171008u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416173056u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416175104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416177152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416179200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416181248u, 2048u, ATLAS_HOST_DEVICE_WRITE}};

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
  atlas_panel(ctx->operand, activation, stride, offset + 960u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416041984u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 960u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416044032u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 992u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416046080u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 992u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416048128u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1024u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416050176u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1024u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416052224u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1056u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416054272u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1056u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416056320u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1088u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416058368u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1088u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416060416u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1120u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416062464u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1120u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416064512u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1152u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416066560u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1152u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416068608u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1184u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416070656u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1184u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416072704u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1216u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416074752u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1216u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416076800u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1248u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416078848u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1248u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416080896u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1280u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416082944u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1280u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416084992u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1312u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416087040u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1312u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416089088u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1344u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416091136u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1344u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416093184u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1376u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416095232u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1376u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416097280u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1408u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416099328u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1408u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416101376u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1440u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416103424u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1440u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416105472u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1472u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416107520u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1472u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416109568u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1504u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416111616u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1504u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416113664u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1536u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416115712u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1536u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416117760u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1568u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416119808u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1568u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416121856u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1600u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416123904u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1600u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416125952u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1632u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416128000u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1632u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416130048u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1664u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416132096u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1664u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416134144u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1696u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416136192u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1696u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416138240u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1728u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416140288u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1728u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416142336u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1760u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416144384u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1760u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416146432u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1792u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416148480u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1792u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416150528u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1824u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416152576u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1824u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416154624u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1856u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416156672u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1856u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416158720u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1888u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416160768u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1888u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416162816u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1920u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416164864u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1920u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416166912u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1952u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416168960u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1952u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416171008u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1984u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416173056u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1984u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416175104u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 2016u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416177152u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 2016u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416179200u, ctx->operand, 1024u)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_0, sizeof(tile_image_0) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_0, 129u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, 2416181248u, (uint8_t *)ctx->result, 2048u) ? -2 : 0;
}

#ifndef ATLAS_IMAGE_D4D7491B3712DCDBD9C97C4B25917C7A4BB5A8664913E61B58123F711A79361D
#define ATLAS_IMAGE_D4D7491B3712DCDBD9C97C4B25917C7A4BB5A8664913E61B58123F711A79361D
#ifndef ATLAS_IMAGE_STORAGE
#ifdef ATLAS_IMAGE_SECTIONS
#define ATLAS_IMAGE_STORAGE __attribute__((section(".atlas_images")))
#else
#define ATLAS_IMAGE_STORAGE
#endif
#endif
static const uint32_t atlas_image_d4d7491b3712dcdbd9c97c4b25917c7a4bb5a8664913e61b58123f711a79361d[] ATLAS_IMAGE_STORAGE = {0x0000007fu,0x40000113u,0x00000313u,0x900000b7u,0x0020837bu,0x0200007fu,0x00030007u,0x20000313u,0x900010b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x00010337u,0xc0030313u,0x9003f0b7u,0x0020837bu,0x0200007fu,0x00031007u,0x00010337u,0xd0030313u,0x9003f0b7u,0x40008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00031087u,0x02101067u,0x0a040077u,0x01f01067u,0x1a000077u,0x40000313u,0x900010b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x60000313u,0x900020b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x80030313u,0x900020b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xa0030313u,0x900030b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0xc0030313u,0x900030b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xe0030313u,0x900040b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x900040b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00001337u,0x20030313u,0x900050b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x40030313u,0x900050b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0x60030313u,0x900060b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x80030313u,0x900060b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xa0030313u,0x900070b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0xc0030313u,0x900070b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xe0030313u,0x900080b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x900080b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00002337u,0x20030313u,0x900090b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x40030313u,0x900090b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0x60030313u,0x9000a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x80030313u,0x9000a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xa0030313u,0x9000b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0xc0030313u,0x9000b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xe0030313u,0x9000c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x9000c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00003337u,0x20030313u,0x9000d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x40030313u,0x9000d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0x60030313u,0x9000e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x80030313u,0x9000e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xa0030313u,0x9000f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0xc0030313u,0x9000f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xe0030313u,0x900100b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x900100b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00004337u,0x20030313u,0x900110b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x40030313u,0x900110b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0x60030313u,0x900120b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x80030313u,0x900120b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xa0030313u,0x900130b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0xc0030313u,0x900130b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xe0030313u,0x900140b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x900140b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00005337u,0x20030313u,0x900150b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x40030313u,0x900150b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0x60030313u,0x900160b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x80030313u,0x900160b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xa0030313u,0x900170b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0xc0030313u,0x900170b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xe0030313u,0x900180b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x900180b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00006337u,0x20030313u,0x900190b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x40030313u,0x900190b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0x60030313u,0x9001a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x80030313u,0x9001a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xa0030313u,0x9001b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0xc0030313u,0x9001b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xe0030313u,0x9001c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x9001c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00007337u,0x20030313u,0x9001d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x40030313u,0x9001d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0x60030313u,0x9001e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x80030313u,0x9001e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xa0030313u,0x9001f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0xc0030313u,0x9001f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xe0030313u,0x900200b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x900200b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00008337u,0x20030313u,0x900210b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x40030313u,0x900210b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0x60030313u,0x900220b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x80030313u,0x900220b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xa0030313u,0x900230b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0xc0030313u,0x900230b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xe0030313u,0x900240b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x900240b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00009337u,0x20030313u,0x900250b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x40030313u,0x900250b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0x60030313u,0x900260b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x80030313u,0x900260b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xa0030313u,0x900270b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0xc0030313u,0x900270b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xe0030313u,0x900280b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x900280b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000a337u,0x20030313u,0x900290b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x40030313u,0x900290b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0x60030313u,0x9002a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x80030313u,0x9002a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xa0030313u,0x9002b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0xc0030313u,0x9002b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xe0030313u,0x9002c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x9002c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000b337u,0x20030313u,0x9002d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x40030313u,0x9002d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0x60030313u,0x9002e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x80030313u,0x9002e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xa0030313u,0x9002f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0xc0030313u,0x9002f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xe0030313u,0x900300b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x900300b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000c337u,0x20030313u,0x900310b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x40030313u,0x900310b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0x60030313u,0x900320b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x80030313u,0x900320b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0xa0030313u,0x900330b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0xc0030313u,0x900330b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0xe0030313u,0x900340b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x900340b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000d337u,0x20030313u,0x900350b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000d337u,0x40030313u,0x900350b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000d337u,0x60030313u,0x900360b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x80030313u,0x900360b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0xa0030313u,0x900370b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0xc0030313u,0x900370b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0xe0030313u,0x900380b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x900380b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000e337u,0x20030313u,0x900390b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000e337u,0x40030313u,0x900390b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000e337u,0x60030313u,0x9003a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x80030313u,0x9003a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0xa0030313u,0x9003b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0xc0030313u,0x9003b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0xe0030313u,0x9003c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x9003c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000f337u,0x20030313u,0x9003d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000f337u,0x40030313u,0x9003d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000f337u,0x60030313u,0x9003e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00010337u,0x80030313u,0x9003e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00010337u,0xa0030313u,0x9003f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x01e01067u,0x12001077u,0x00010437u,0x01e01067u,0x00043007u,0x900401b7u,0x80018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00010437u,0x10040413u,0x00043087u,0x900401b7u,0xc0018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00100093u,0xc1009073u,0x00000073u};
#endif
#define tile_image_1 atlas_image_d4d7491b3712dcdbd9c97c4b25917c7a4bb5a8664913e61b58123f711a79361d

static const atlas_host_buffer tile_buffers_1[] = {{2415919104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415921152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415923200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415925248u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415927296u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415929344u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415931392u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415933440u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415935488u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415937536u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415939584u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415941632u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415943680u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415945728u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415947776u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415949824u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415951872u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415953920u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415955968u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415958016u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415960064u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415962112u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415964160u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415966208u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415968256u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415970304u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415972352u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415974400u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415976448u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415978496u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415980544u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415982592u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415984640u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415986688u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415988736u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415990784u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415992832u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415994880u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415996928u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415998976u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416001024u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416003072u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416005120u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416007168u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416009216u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416011264u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416013312u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416015360u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416017408u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416019456u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416021504u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416023552u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416025600u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416027648u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416029696u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416031744u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416033792u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416035840u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416037888u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416039936u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416041984u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416044032u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416046080u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416048128u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416050176u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416052224u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416054272u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416056320u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416058368u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416060416u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416062464u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416064512u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416066560u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416068608u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416070656u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416072704u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416074752u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416076800u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416078848u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416080896u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416082944u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416084992u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416087040u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416089088u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416091136u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416093184u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416095232u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416097280u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416099328u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416101376u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416103424u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416105472u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416107520u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416109568u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416111616u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416113664u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416115712u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416117760u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416119808u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416121856u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416123904u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416125952u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416128000u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416130048u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416132096u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416134144u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416136192u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416138240u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416140288u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416142336u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416144384u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416146432u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416148480u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416150528u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416152576u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416154624u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416156672u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416158720u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416160768u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416162816u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416164864u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416166912u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416168960u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416171008u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416173056u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416175104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416177152u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416179200u, 2048u, ATLAS_HOST_DEVICE_WRITE}};

static int atlas_tile_1(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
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
  atlas_panel(ctx->operand, activation, stride, offset + 960u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416041984u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 960u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416044032u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 992u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416046080u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 992u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416048128u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1024u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416050176u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1024u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416052224u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1056u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416054272u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1056u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416056320u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1088u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416058368u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1088u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416060416u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1120u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416062464u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1120u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416064512u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1152u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416066560u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1152u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416068608u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1184u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416070656u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1184u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416072704u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1216u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416074752u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1216u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416076800u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1248u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416078848u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1248u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416080896u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1280u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416082944u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1280u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416084992u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1312u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416087040u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1312u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416089088u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1344u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416091136u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1344u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416093184u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1376u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416095232u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1376u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416097280u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1408u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416099328u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1408u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416101376u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1440u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416103424u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1440u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416105472u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1472u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416107520u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1472u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416109568u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1504u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416111616u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1504u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416113664u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1536u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416115712u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1536u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416117760u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1568u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416119808u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1568u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416121856u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1600u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416123904u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1600u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416125952u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1632u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416128000u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1632u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416130048u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1664u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416132096u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1664u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416134144u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1696u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416136192u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1696u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416138240u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1728u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416140288u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1728u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416142336u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1760u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416144384u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1760u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416146432u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1792u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416148480u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1792u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416150528u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1824u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416152576u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1824u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416154624u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1856u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416156672u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1856u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416158720u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1888u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416160768u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1888u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416162816u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1920u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416164864u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1920u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416166912u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1952u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416168960u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1952u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416171008u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1984u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416173056u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1984u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416175104u, ctx->operand, 1024u)) return -2;
  if (ctx->io.write(ctx->io.context, 2416177152u, (const uint8_t *)ctx->result, 2048u)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_1, sizeof(tile_image_1) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_1, 128u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, 2416179200u, (uint8_t *)ctx->result, 2048u) ? -2 : 0;
}

#ifndef ATLAS_IMAGE_3113E685B7CDEF501FB666250A1D8A50C00C604B2FB71641AC99FF25995CBA35
#define ATLAS_IMAGE_3113E685B7CDEF501FB666250A1D8A50C00C604B2FB71641AC99FF25995CBA35
#ifndef ATLAS_IMAGE_STORAGE
#ifdef ATLAS_IMAGE_SECTIONS
#define ATLAS_IMAGE_STORAGE __attribute__((section(".atlas_images")))
#else
#define ATLAS_IMAGE_STORAGE
#endif
#endif
static const uint32_t atlas_image_3113e685b7cdef501fb666250a1d8a50c00c604b2fb71641ac99ff25995cba35[] ATLAS_IMAGE_STORAGE = {0x0000007fu,0x40000113u,0x00000313u,0x900000b7u,0x0020837bu,0x0200007fu,0x00030007u,0x20000313u,0x900010b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x0000c337u,0x40030313u,0x900310b7u,0x0020837bu,0x0200007fu,0x00031007u,0x0000c337u,0x50030313u,0x900310b7u,0x40008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00031087u,0x02101067u,0x0a040077u,0x01f01067u,0x1a000077u,0x40000313u,0x900010b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x60000313u,0x900020b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01c01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x80030313u,0x900020b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xa0030313u,0x900030b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0xc0030313u,0x900030b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0xe0030313u,0x900040b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x900040b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00001337u,0x20030313u,0x900050b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00001337u,0x40030313u,0x900050b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00001337u,0x60030313u,0x900060b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x80030313u,0x900060b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xa0030313u,0x900070b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0xc0030313u,0x900070b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0xe0030313u,0x900080b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x900080b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00002337u,0x20030313u,0x900090b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00002337u,0x40030313u,0x900090b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00002337u,0x60030313u,0x9000a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x80030313u,0x9000a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xa0030313u,0x9000b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0xc0030313u,0x9000b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0xe0030313u,0x9000c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x9000c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00003337u,0x20030313u,0x9000d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00003337u,0x40030313u,0x9000d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00003337u,0x60030313u,0x9000e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x80030313u,0x9000e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xa0030313u,0x9000f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0xc0030313u,0x9000f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0xe0030313u,0x900100b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x900100b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00004337u,0x20030313u,0x900110b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00004337u,0x40030313u,0x900110b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00004337u,0x60030313u,0x900120b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x80030313u,0x900120b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xa0030313u,0x900130b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0xc0030313u,0x900130b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0xe0030313u,0x900140b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x900140b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00005337u,0x20030313u,0x900150b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00005337u,0x40030313u,0x900150b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00005337u,0x60030313u,0x900160b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x80030313u,0x900160b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xa0030313u,0x900170b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0xc0030313u,0x900170b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0xe0030313u,0x900180b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x900180b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00006337u,0x20030313u,0x900190b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00006337u,0x40030313u,0x900190b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00006337u,0x60030313u,0x9001a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x80030313u,0x9001a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xa0030313u,0x9001b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0xc0030313u,0x9001b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0xe0030313u,0x9001c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x9001c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00007337u,0x20030313u,0x9001d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00007337u,0x40030313u,0x9001d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00007337u,0x60030313u,0x9001e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x80030313u,0x9001e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xa0030313u,0x9001f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0xc0030313u,0x9001f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0xe0030313u,0x900200b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x900200b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00008337u,0x20030313u,0x900210b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00008337u,0x40030313u,0x900210b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00008337u,0x60030313u,0x900220b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x80030313u,0x900220b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xa0030313u,0x900230b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0xc0030313u,0x900230b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0xe0030313u,0x900240b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x900240b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x00009337u,0x20030313u,0x900250b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x00009337u,0x40030313u,0x900250b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x00009337u,0x60030313u,0x900260b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x80030313u,0x900260b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xa0030313u,0x900270b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0xc0030313u,0x900270b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0xe0030313u,0x900280b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x900280b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000a337u,0x20030313u,0x900290b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000a337u,0x40030313u,0x900290b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000a337u,0x60030313u,0x9002a0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x80030313u,0x9002a0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xa0030313u,0x9002b0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0xc0030313u,0x9002b0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0xe0030313u,0x9002c0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x9002c0b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000b337u,0x20030313u,0x9002d0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000b337u,0x40030313u,0x9002d0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000b337u,0x60030313u,0x9002e0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x80030313u,0x9002e0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xa0030313u,0x9002f0b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0xc0030313u,0x9002f0b7u,0x0020837bu,0x0200007fu,0x01601067u,0x00030007u,0x0000c337u,0xe0030313u,0x900300b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x0000c337u,0x900300b7u,0x0020837bu,0x0200007fu,0x01701067u,0x00030007u,0x0000c337u,0x20030313u,0x900310b7u,0x80008093u,0x0020837bu,0x0200007fu,0x01b01067u,0x00030087u,0x02101067u,0x02002077u,0x01e01067u,0x1a000077u,0x01e01067u,0x12001077u,0x00010437u,0x01e01067u,0x00043007u,0x900321b7u,0x80018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00010437u,0x10040413u,0x00043087u,0x900321b7u,0xc0018193u,0x01f01067u,0x022411fbu,0x0200107fu,0x00100093u,0xc1009073u,0x00000073u};
#endif
#define tile_image_2 atlas_image_3113e685b7cdef501fb666250a1d8a50c00c604b2fb71641ac99ff25995cba35

static const atlas_host_buffer tile_buffers_2[] = {{2415919104u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415921152u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415923200u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415925248u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415927296u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415929344u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415931392u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415933440u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415935488u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415937536u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415939584u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415941632u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415943680u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415945728u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415947776u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415949824u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415951872u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415953920u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415955968u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415958016u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415960064u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415962112u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415964160u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415966208u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415968256u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415970304u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415972352u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415974400u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415976448u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415978496u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415980544u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415982592u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415984640u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415986688u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415988736u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415990784u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415992832u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415994880u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415996928u, 1024u, ATLAS_HOST_DEVICE_READ}, {2415998976u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416001024u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416003072u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416005120u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416007168u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416009216u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416011264u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416013312u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416015360u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416017408u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416019456u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416021504u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416023552u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416025600u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416027648u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416029696u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416031744u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416033792u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416035840u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416037888u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416039936u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416041984u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416044032u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416046080u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416048128u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416050176u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416052224u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416054272u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416056320u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416058368u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416060416u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416062464u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416064512u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416066560u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416068608u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416070656u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416072704u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416074752u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416076800u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416078848u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416080896u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416082944u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416084992u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416087040u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416089088u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416091136u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416093184u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416095232u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416097280u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416099328u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416101376u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416103424u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416105472u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416107520u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416109568u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416111616u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416113664u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416115712u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416117760u, 1024u, ATLAS_HOST_DEVICE_READ}, {2416119808u, 2048u, ATLAS_HOST_DEVICE_READ}, {2416121856u, 2048u, ATLAS_HOST_DEVICE_WRITE}};

static int atlas_tile_2(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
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
  atlas_panel(ctx->operand, activation, stride, offset + 960u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416041984u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 960u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416044032u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 992u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416046080u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 992u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416048128u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1024u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416050176u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1024u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416052224u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1056u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416054272u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1056u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416056320u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1088u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416058368u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1088u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416060416u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1120u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416062464u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1120u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416064512u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1152u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416066560u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1152u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416068608u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1184u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416070656u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1184u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416072704u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1216u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416074752u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1216u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416076800u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1248u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416078848u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1248u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416080896u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1280u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416082944u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1280u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416084992u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1312u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416087040u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1312u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416089088u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1344u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416091136u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1344u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416093184u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1376u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416095232u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1376u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416097280u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1408u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416099328u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1408u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416101376u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1440u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416103424u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1440u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416105472u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1472u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416107520u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1472u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416109568u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1504u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416111616u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1504u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416113664u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, activation, stride, offset + 1536u, activation_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416115712u, ctx->operand, 1024u)) return -2;
  atlas_panel(ctx->operand, weight, stride, offset + 1536u, weight_rows, 32u);
  if (ctx->io.write(ctx->io.context, 2416117760u, ctx->operand, 1024u)) return -2;
  if (ctx->io.write(ctx->io.context, 2416119808u, (const uint8_t *)ctx->result, 2048u)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_2, sizeof(tile_image_2) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_2, 100u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, 2416121856u, (uint8_t *)ctx->result, 2048u) ? -2 : 0;
}

#include <stddef.h>
#include <stdint.h>
static int atlas_phase_0_range(const void *p,size_t n) { return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }
static int atlas_phase_0_overlap(const void *a,size_t an,const void *b,size_t bn) { return (uintptr_t)a<(uintptr_t)b+bn && (uintptr_t)b<(uintptr_t)a+an; }
int atlas_phase_0(void *context,const void *const *inputs,void *const *outputs) {
  (void)context;
  if (!inputs || !outputs) return 1;
  const uint8_t *x=inputs[0]; uint8_t *codes=outputs[0]; void *exponent=outputs[1];
  if (!atlas_phase_0_range(x,360448u) || !atlas_phase_0_range(codes,180224u) || !atlas_phase_0_range(exponent,4u) ||
      atlas_phase_0_overlap(x,360448u,codes,180224u) || atlas_phase_0_overlap(x,360448u,exponent,4u) ||
      atlas_phase_0_overlap(codes,180224u,exponent,4u)) return 1;
  for (size_t group = 0; group < 1u; ++group) {
    const size_t begin = group * 180224u;
    int32_t scale = -7;
    __builtin_memcpy((uint8_t *)exponent + 4u * group, &scale, 4u);
    const int32_t shift = scale < -127 ? -127 : scale > 127 ? 127 : scale;
    for (size_t i = begin; i < begin + 180224u; ++i) {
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


int atlas_phase_1(void *context, const void *const *inputs, void *const *outputs) {
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  const uint16_t *bias = inputs[4];
  uint16_t *result = outputs[0];
  int status;

  for (size_t row = 0; row < 32u; row += 32u) {
    const size_t mr = 32u - row < 32u ? 32u - row : 32u;
    for (size_t col = 0; col < 256u; col += 32u) {
      const size_t nr = 256u - col < 32u ? 256u - col : 32u;
      status = atlas_tile_0(ctx, activation + row * 5632u, weight + col * 5632u,
                            5632u, 0u, mr, nr);
      if (status) return status;
      status = atlas_tile_1(ctx, activation + row * 5632u, weight + col * 5632u,
                            5632u, 2048u, mr, nr);
      if (status) return status;
      status = atlas_tile_2(ctx, activation + row * 5632u, weight + col * 5632u,
                            5632u, 4064u, mr, nr);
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
          result[pixel * 256u + channel] = bias ? atlas_bf16(atlas_float((uint32_t)scaled << 16) + addend) : scaled;
        }
      }
    }
  }
  return 0;
}

static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {
  {2416740416u, 16384u, "op3_0", "public_output"}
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
  const void *inputs[] = {(void *)(uintptr_t)UINT64_C(2416379968), (void *)(uintptr_t)UINT64_C(2416756800), (void *)(uintptr_t)UINT64_C(2416757312), (void *)(uintptr_t)UINT64_C(2418199104)};
  void *outputs[] = {(void *)(uintptr_t)UINT64_C(2416740416)};
  return merlin_forward(&driver, inputs, outputs, (void *)(uintptr_t)UINT64_C(2416183296), 196624u);
}
