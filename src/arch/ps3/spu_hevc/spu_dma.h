/*
 * Cell SPU MFC DMA Utilities (16-byte aligned, <= 16KB chunked transfers)
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#ifndef HEVC_SPU_DMA_H
#define HEVC_SPU_DMA_H

#include <stdint.h>
#include <string.h>
#include <spu_mfcio.h>

#define SPU_DMA_TAG       0
#define SPU_DMA_MAX_CHUNK 16384u

static inline void spu_dma_wait(uint32_t tag)
{
  mfc_write_tag_mask(1u << tag);
  mfc_read_tag_status_all();
}

static inline void spu_dma_wait_mask(uint32_t mask)
{
  if (mask != 0u) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
  }
}

static inline void spu_dma_get_async(void *ls, uint64_t ea, uint32_t bytes, uint32_t tag)
{
  uint8_t *p = (uint8_t *)ls;
  while (bytes > 0) {
    uint32_t chunk = bytes > SPU_DMA_MAX_CHUNK ? SPU_DMA_MAX_CHUNK : bytes;
    mfc_get(p, ea, chunk, tag, 0, 0);
    p     += chunk;
    ea    += chunk;
    bytes -= chunk;
  }
}

static inline void spu_dma_put_async(const void *ls, uint64_t ea, uint32_t bytes, uint32_t tag)
{
  const uint8_t *p = (const uint8_t *)ls;
  while (bytes > 0) {
    uint32_t chunk = bytes > SPU_DMA_MAX_CHUNK ? SPU_DMA_MAX_CHUNK : bytes;
    mfc_put((volatile void *)p, ea, chunk, tag, 0, 0);
    p     += chunk;
    ea    += chunk;
    bytes -= chunk;
  }
}

static inline void spu_dma_putb_async(const void *ls, uint64_t ea, uint32_t bytes, uint32_t tag)
{
  const uint8_t *p = (const uint8_t *)ls;
  while (bytes > 0) {
    uint32_t chunk = bytes > SPU_DMA_MAX_CHUNK ? SPU_DMA_MAX_CHUNK : bytes;
#ifdef __SPU__
    mfc_putb((volatile void *)p, ea, chunk, tag, 0, 0);
#else
    mfc_put((volatile void *)p, ea, chunk, tag, 0, 0);
#endif
    p     += chunk;
    ea    += chunk;
    bytes -= chunk;
  }
}

static inline void spu_dma_get_sync(void *ls, uint64_t ea, uint32_t bytes, uint32_t tag)
{
  spu_dma_get_async(ls, ea, bytes, tag);
  spu_dma_wait(tag);
}

static inline void spu_dma_put_sync(const void *ls, uint64_t ea, uint32_t bytes, uint32_t tag)
{
  spu_dma_put_async(ls, ea, bytes, tag);
  spu_dma_wait(tag);
}

static inline uint8_t *spu_dma_get_unaligned_async(uint8_t *ls_scratch, uint64_t ea, uint32_t len, uint32_t tag)
{
  uint32_t off = (uint32_t)(ea & 15u);
  uint64_t aligned_ea = ea & ~15ULL;
  uint32_t aligned_len = (off + len + 15u) & ~15u;
  spu_dma_get_async(ls_scratch, aligned_ea, aligned_len, tag);
  return ls_scratch + off;
}

/*
 * Fetches `len` bytes from an arbitrary main-memory EA into `ls_scratch` (16-byte aligned)
 * and returns the pointer inside `ls_scratch` where the requested bytes begin.
 * `ls_scratch` must be at least ((len + 31) & ~15) bytes.
 */
static inline uint8_t *spu_dma_get_unaligned(uint8_t *ls_scratch, uint64_t ea, uint32_t len, uint32_t tag)
{
  uint32_t off = (uint32_t)(ea & 15u);
  uint64_t aligned_ea = ea & ~15ULL;
  uint32_t aligned_len = (off + len + 15u) & ~15u;
  spu_dma_get_sync(ls_scratch, aligned_ea, aligned_len, tag);
  return ls_scratch + off;
}

/*
 * Writes `len` bytes from `src` to an arbitrary main-memory EA, using `ls_scratch`
 * for read-modify-write on unaligned head/tail 16-byte edges.
 * Safe when no concurrent writer touches the same 16-byte cache slice (row-partitioned).
 */
static inline void spu_dma_put_unaligned(uint8_t *ls_scratch, uint64_t ea, const uint8_t *src,
                                         uint32_t len, uint32_t tag)
{
  if (((ea | (uintptr_t)src | len) & 15u) == 0u) {
    spu_dma_put_sync(src, ea, len, tag);
    return;
  }
  uint32_t off = (uint32_t)(ea & 15u);
  uint64_t aligned_ea = ea & ~15ULL;
  uint32_t aligned_len = (off + len + 15u) & ~15u;
  spu_dma_get_sync(ls_scratch, aligned_ea, aligned_len, tag);
  memcpy(ls_scratch + off, src, len);
  spu_dma_put_sync(ls_scratch, aligned_ea, aligned_len, tag);
}

static inline uint32_t spu_dma_fetch_add32(uint64_t ea, uint32_t inc, void *ls_128b)
{
#ifdef __SPU__
  uint32_t *p = (uint32_t *)ls_128b;
  uint32_t old;
  do {
    mfc_getllar(ls_128b, ea, 0, 0);
    mfc_read_atomic_status();
    old = p[0];
    p[0] = old + inc;
    mfc_putllc(ls_128b, ea, 0, 0);
  } while (mfc_read_atomic_status() != 0u);
  return old;
#else
  (void)ls_128b;
  return __atomic_fetch_add((uint32_t *)(uintptr_t)ea, inc, __ATOMIC_SEQ_CST);
#endif
}

#endif /* HEVC_SPU_DMA_H */
