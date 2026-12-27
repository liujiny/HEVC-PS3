/*
 * Standalone Cell SPU HEVC Entropy Decoder (8-bit & 10-bit 4:2:0)
 *
 * Parses HEVC CTU slice data on Cell SPE (CABAC, Intra/Inter MVs + TMVP,
 * Merge/AMVP, TU residuals with Sparse fast-path, SAO params, Deblock QP/BS),
 * emitting native Pixel-SPE record streams (`hevc_rec_*_t`) and filter maps.
 * Compiles cleanly for both Cell SPU (`spu-gcc -Werror`) and Host (`gcc`).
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
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>

#include "hevc_ent_job.h"
#include "spu_dma.h"

#define ENT_MIN(a, b) ((a) < (b) ? (a) : (b))
#define ENT_MAX(a, b) ((a) > (b) ? (a) : (b))
#define ENT_ABS(v)    ((v) < 0 ? -(v) : (v))
#define ENT_SWAP(t, a, b) do { t _tmp = (a); (a) = (b); (b) = _tmp; } while (0)

static inline int32_t ent_clip3(int32_t v, int32_t lo, int32_t hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline int16_t ent_clip_i16(int32_t v)
{
  return (int16_t)ent_clip3(v, -32768, 32767);
}

static inline int8_t ent_clip_i8(int32_t v)
{
  return (int8_t)ent_clip3(v, -128, 127);
}

static inline int32_t ent_clip_intp2(int32_t a, unsigned p)
{
  if (((uint32_t)a + (1u << p)) & ~((2u << p) - 1u))
    return (a >> 31) ^ ((1 << p) - 1);
  return a;
}

static inline uint32_t ent_zero_extend(uint32_t val, uint32_t bits)
{
  return val & ((1u << bits) - 1u);
}

#define HEVC_CONTEXTS   199
#define HEVC_STAT_COEFFS 4
#define MAX_QP          51
#define MRG_MAX_NUM_CANDS 5

enum ScanType {
  SCAN_DIAG = 0,
  SCAN_HORIZ,
  SCAN_VERT,
};

enum PredMode {
  MODE_INTER = 0,
  MODE_INTRA,
  MODE_SKIP,
};

enum PartMode {
  PART_2Nx2N = 0,
  PART_2NxN  = 1,
  PART_Nx2N  = 2,
  PART_NxN   = 3,
  PART_2NxnU = 4,
  PART_2NxnD = 5,
  PART_nLx2N = 6,
  PART_nRx2N = 7,
};

enum InterPredIdc {
  PRED_L0 = 0,
  PRED_L1,
  PRED_BI,
};

enum IntraPredMode {
  INTRA_PLANAR = 0,
  INTRA_DC,
  INTRA_ANGULAR_26 = 26,
};

#define CABAC_BITS 16
#define CABAC_MASK ((1 << CABAC_BITS) - 1)
#define H264_NORM_SHIFT_OFFSET 0
#define H264_LPS_RANGE_OFFSET  512
#define H264_MLPS_STATE_OFFSET 1024

static const uint8_t ent_cabac_tables[512 + 4 * 2 * 64 + 4 * 64 + 63] = {
  9,8,7,7,6,6,6,6,5,5,5,5,5,5,5,5,
  4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
  3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
  3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  (uint8_t)-128,(uint8_t)-128,(uint8_t)-128,(uint8_t)-128,(uint8_t)-128,(uint8_t)-128,123,123,
  116,116,111,111,105,105,100,100,95,95,90,90,85,85,81,81,
  77,77,73,73,69,69,66,66,62,62,59,59,56,56,53,53,
  51,51,48,48,46,46,43,43,41,41,39,39,37,37,35,35,
  33,33,32,32,30,30,29,29,27,27,26,26,24,24,23,23,
  22,22,21,21,20,20,19,19,18,18,17,17,16,16,15,15,
  14,14,14,14,13,13,12,12,12,12,11,11,11,11,10,10,
  10,10,9,9,9,9,8,8,8,8,7,7,7,7,7,7,6,6,6,6,6,6,2,2,
  (uint8_t)-80,(uint8_t)-80,(uint8_t)-89,(uint8_t)-89,(uint8_t)-98,(uint8_t)-98,(uint8_t)-106,(uint8_t)-106,
  (uint8_t)-114,(uint8_t)-114,(uint8_t)-121,(uint8_t)-121,(uint8_t)-128,(uint8_t)-128,122,122,
  116,116,110,110,104,104,99,99,94,94,89,89,85,85,80,80,
  76,76,72,72,69,69,65,65,62,62,59,59,56,56,53,53,
  50,50,48,48,45,45,43,43,41,41,39,39,37,37,35,35,
  33,33,31,31,30,30,28,28,27,27,26,26,24,24,23,23,
  22,22,21,21,20,20,19,19,18,18,17,17,16,16,15,15,
  14,14,14,14,13,13,12,12,12,12,11,11,11,11,10,10,
  9,9,9,9,9,9,8,8,8,8,7,7,7,7,2,2,
  (uint8_t)-48,(uint8_t)-48,(uint8_t)-59,(uint8_t)-59,(uint8_t)-69,(uint8_t)-69,(uint8_t)-78,(uint8_t)-78,
  (uint8_t)-87,(uint8_t)-87,(uint8_t)-96,(uint8_t)-96,(uint8_t)-104,(uint8_t)-104,(uint8_t)-112,(uint8_t)-112,
  (uint8_t)-119,(uint8_t)-119,(uint8_t)-126,(uint8_t)-126,123,123,117,117,111,111,105,105,100,100,95,95,
  90,90,86,86,81,81,77,77,73,73,69,69,66,66,63,63,
  59,59,56,56,54,54,51,51,48,48,46,46,43,43,41,41,
  39,39,37,37,35,35,33,33,32,32,30,30,29,29,27,27,
  26,26,25,25,23,23,22,22,21,21,20,20,19,19,18,18,
  17,17,16,16,15,15,15,15,14,14,13,13,12,12,12,12,
  11,11,11,11,10,10,10,10,9,9,9,9,8,8,2,2,
  (uint8_t)-16,(uint8_t)-16,(uint8_t)-29,(uint8_t)-29,(uint8_t)-40,(uint8_t)-40,(uint8_t)-51,(uint8_t)-51,
  (uint8_t)-61,(uint8_t)-61,(uint8_t)-71,(uint8_t)-71,(uint8_t)-81,(uint8_t)-81,(uint8_t)-90,(uint8_t)-90,
  (uint8_t)-98,(uint8_t)-98,(uint8_t)-106,(uint8_t)-106,(uint8_t)-114,(uint8_t)-114,(uint8_t)-121,(uint8_t)-121,
  (uint8_t)-128,(uint8_t)-128,122,122,116,116,110,110,104,104,99,99,94,94,89,89,
  85,85,80,80,76,76,72,72,69,69,65,65,62,62,59,59,
  56,56,53,53,50,50,48,48,45,45,43,43,41,41,39,39,
  37,37,35,35,33,33,31,31,30,30,28,28,27,27,25,25,
  24,24,23,23,22,22,21,21,20,20,19,19,18,18,17,17,
  16,16,15,15,14,14,14,14,13,13,12,12,12,12,11,11,
  11,11,10,10,9,9,2,2,
  127,126,77,76,77,76,75,74,75,74,75,74,73,72,73,72,
  73,72,71,70,71,70,71,70,69,68,69,68,67,66,67,66,
  67,66,65,64,65,64,63,62,61,60,61,60,61,60,59,58,
  59,58,57,56,55,54,55,54,53,52,53,52,51,50,49,48,
  49,48,47,46,45,44,45,44,43,42,43,42,39,38,39,38,
  37,36,37,36,33,32,33,32,31,30,31,30,27,26,27,26,
  25,24,23,22,23,22,19,18,19,18,17,16,15,14,13,12,
  11,10,9,8,9,8,5,4,5,4,3,2,1,0,0,1,
  2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,
  18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,
  34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,
  50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,
  66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,
  82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,
  98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,
  114,115,116,117,118,119,120,121,122,123,124,125,124,125,126,127,
  0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
  2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
  3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,
  5,5,5,5,6,6,6,6,7,7,7,7,8,8,8
};

#if defined(__SPU__)
/* Packed CABAC transition table: bits 17..24 = RangeLPS, bits 8..14 = lps_next(2p), bits 0..6 = mps_next(2p).
 * Indexed by [range_bin = (range >> 6) & 3][p = s >> 1]; XOR next state with valMPS = s & 1. */
static const uint32_t __attribute__((aligned(16))) ent_cabac_p[4][64] = {
  {
    0x1000102u, 0x1000004u, 0x1000206u, 0x0F60408u, 0x0E8040Au, 0x0DE080Cu, 0x0D2080Eu, 0x0C80A10u,
    0x0BE0C12u, 0x0B40E14u, 0x0AA1016u, 0x0A21218u, 0x09A121Au, 0x092161Cu, 0x08A161Eu, 0x0841820u,
    0x07C1A22u, 0x0761A24u, 0x0701E26u, 0x06A1E28u, 0x066202Au, 0x060202Cu, 0x05C242Eu, 0x0562430u,
    0x0522632u, 0x04E2634u, 0x04A2A36u, 0x0462A38u, 0x0422C3Au, 0x0402C3Cu, 0x03C2E3Eu, 0x03A3040u,
    0x0363042u, 0x0343244u, 0x0303446u, 0x02E3448u, 0x02C364Au, 0x02A364Cu, 0x028384Eu, 0x0263A50u,
    0x0243A52u, 0x0223C54u, 0x0203C56u, 0x01E3C58u, 0x01C3E5Au, 0x01C405Cu, 0x01A405Eu, 0x0184260u,
    0x0184262u, 0x0164264u, 0x0164466u, 0x0144468u, 0x014466Au, 0x012466Cu, 0x012466Eu, 0x0104870u,
    0x0104872u, 0x00E4874u, 0x00E4A76u, 0x00E4A78u, 0x00C4A7Au, 0x00C4C7Cu, 0x00C4C7Cu, 0x0047E7Eu,
  },
  {
    0x1600102u, 0x14E0004u, 0x13C0206u, 0x12C0408u, 0x11C040Au, 0x10E080Cu, 0x100080Eu, 0x0F40A10u,
    0x0E80C12u, 0x0DC0E14u, 0x0D01016u, 0x0C61218u, 0x0BC121Au, 0x0B2161Cu, 0x0AA161Eu, 0x0A01820u,
    0x0981A22u, 0x0901A24u, 0x08A1E26u, 0x0821E28u, 0x07C202Au, 0x076202Cu, 0x070242Eu, 0x06A2430u,
    0x0642632u, 0x0602634u, 0x05A2A36u, 0x0562A38u, 0x0522C3Au, 0x04E2C3Cu, 0x04A2E3Eu, 0x0463040u,
    0x0423042u, 0x03E3244u, 0x03C3446u, 0x0383448u, 0x036364Au, 0x034364Cu, 0x030384Eu, 0x02E3A50u,
    0x02C3A52u, 0x02A3C54u, 0x0283C56u, 0x0263C58u, 0x0243E5Au, 0x022405Cu, 0x020405Eu, 0x01E4260u,
    0x01C4262u, 0x01C4264u, 0x01A4466u, 0x0184468u, 0x018466Au, 0x016466Cu, 0x016466Eu, 0x0144870u,
    0x0124872u, 0x0124874u, 0x0124A76u, 0x0104A78u, 0x0104A7Au, 0x00E4C7Cu, 0x00E4C7Cu, 0x0047E7Eu,
  },
  {
    0x1A00102u, 0x18A0004u, 0x1760206u, 0x1640408u, 0x152040Au, 0x140080Cu, 0x130080Eu, 0x1200A10u,
    0x1120C12u, 0x1040E14u, 0x0F61016u, 0x0EA1218u, 0x0DE121Au, 0x0D2161Cu, 0x0C8161Eu, 0x0BE1820u,
    0x0B41A22u, 0x0AC1A24u, 0x0A21E26u, 0x09A1E28u, 0x092202Au, 0x08A202Cu, 0x084242Eu, 0x07E2430u,
    0x0762632u, 0x0702634u, 0x06C2A36u, 0x0662A38u, 0x0602C3Au, 0x05C2C3Cu, 0x0562E3Eu, 0x0523040u,
    0x04E3042u, 0x04A3244u, 0x0463446u, 0x0423448u, 0x040364Au, 0x03C364Cu, 0x03A384Eu, 0x0363A50u,
    0x0343A52u, 0x0323C54u, 0x02E3C56u, 0x02C3C58u, 0x02A3E5Au, 0x028405Cu, 0x026405Eu, 0x0244260u,
    0x0224262u, 0x0204264u, 0x01E4466u, 0x01E4468u, 0x01C466Au, 0x01A466Cu, 0x018466Eu, 0x0184870u,
    0x0164872u, 0x0164874u, 0x0144A76u, 0x0144A78u, 0x0124A7Au, 0x0124C7Cu, 0x0104C7Cu, 0x0047E7Eu,
  },
  {
    0x1E00102u, 0x1C60004u, 0x1B00206u, 0x19A0408u, 0x186040Au, 0x172080Cu, 0x15E080Eu, 0x14C0A10u,
    0x13C0C12u, 0x12C0E14u, 0x11C1016u, 0x10E1218u, 0x100121Au, 0x0F4161Cu, 0x0E8161Eu, 0x0DC1820u,
    0x0D01A22u, 0x0C61A24u, 0x0BC1E26u, 0x0B21E28u, 0x0AA202Au, 0x0A0202Cu, 0x098242Eu, 0x0902430u,
    0x08A2632u, 0x0822634u, 0x07C2A36u, 0x0762A38u, 0x0702C3Au, 0x06A2C3Cu, 0x0642E3Eu, 0x0603040u,
    0x05A3042u, 0x0563244u, 0x0523446u, 0x04E3448u, 0x04A364Au, 0x046364Cu, 0x042384Eu, 0x03E3A50u,
    0x03C3A52u, 0x0383C54u, 0x0363C56u, 0x0323C58u, 0x0303E5Au, 0x02E405Cu, 0x02C405Eu, 0x02A4260u,
    0x0284262u, 0x0264264u, 0x0244466u, 0x0224468u, 0x020466Au, 0x01E466Cu, 0x01C466Eu, 0x01C4870u,
    0x01A4872u, 0x0184874u, 0x0184A76u, 0x0164A78u, 0x0164A7Au, 0x0144C7Cu, 0x0124C7Cu, 0x0047E7Eu,
  },
};
#endif

#define CABAC_ELEMS(ELEM)                     \
  ELEM(SAO_MERGE_FLAG, 1)                     \
  ELEM(SAO_TYPE_IDX, 1)                       \
  ELEM(SAO_EO_CLASS, 0)                       \
  ELEM(SAO_BAND_POSITION, 0)                  \
  ELEM(SAO_OFFSET_ABS, 0)                     \
  ELEM(SAO_OFFSET_SIGN, 0)                    \
  ELEM(END_OF_SLICE_FLAG, 0)                  \
  ELEM(SPLIT_CODING_UNIT_FLAG, 3)             \
  ELEM(CU_TRANSQUANT_BYPASS_FLAG, 1)          \
  ELEM(SKIP_FLAG, 3)                          \
  ELEM(CU_QP_DELTA, 3)                        \
  ELEM(PRED_MODE_FLAG, 1)                     \
  ELEM(PART_MODE, 4)                          \
  ELEM(PCM_FLAG, 0)                           \
  ELEM(PREV_INTRA_LUMA_PRED_FLAG, 1)          \
  ELEM(MPM_IDX, 0)                            \
  ELEM(REM_INTRA_LUMA_PRED_MODE, 0)           \
  ELEM(INTRA_CHROMA_PRED_MODE, 2)             \
  ELEM(MERGE_FLAG, 1)                         \
  ELEM(MERGE_IDX, 1)                          \
  ELEM(INTER_PRED_IDC, 5)                     \
  ELEM(REF_IDX_L0, 2)                         \
  ELEM(REF_IDX_L1, 2)                         \
  ELEM(ABS_MVD_GREATER0_FLAG, 2)              \
  ELEM(ABS_MVD_GREATER1_FLAG, 2)              \
  ELEM(ABS_MVD_MINUS2, 0)                     \
  ELEM(MVD_SIGN_FLAG, 0)                      \
  ELEM(MVP_LX_FLAG, 1)                        \
  ELEM(NO_RESIDUAL_DATA_FLAG, 1)              \
  ELEM(SPLIT_TRANSFORM_FLAG, 3)               \
  ELEM(CBF_LUMA, 2)                           \
  ELEM(CBF_CB_CR, 5)                          \
  ELEM(TRANSFORM_SKIP_FLAG, 2)                \
  ELEM(EXPLICIT_RDPCM_FLAG, 2)                \
  ELEM(EXPLICIT_RDPCM_DIR_FLAG, 2)            \
  ELEM(LAST_SIGNIFICANT_COEFF_X_PREFIX, 18)   \
  ELEM(LAST_SIGNIFICANT_COEFF_Y_PREFIX, 18)   \
  ELEM(LAST_SIGNIFICANT_COEFF_X_SUFFIX, 0)    \
  ELEM(LAST_SIGNIFICANT_COEFF_Y_SUFFIX, 0)    \
  ELEM(SIGNIFICANT_COEFF_GROUP_FLAG, 4)       \
  ELEM(SIGNIFICANT_COEFF_FLAG, 44)            \
  ELEM(COEFF_ABS_LEVEL_GREATER1_FLAG, 24)     \
  ELEM(COEFF_ABS_LEVEL_GREATER2_FLAG, 6)      \
  ELEM(COEFF_ABS_LEVEL_REMAINING, 0)          \
  ELEM(COEFF_SIGN_FLAG, 0)                    \
  ELEM(LOG2_RES_SCALE_ABS, 8)                 \
  ELEM(RES_SCALE_SIGN_FLAG, 2)                \
  ELEM(CU_CHROMA_QP_OFFSET_FLAG, 1)           \
  ELEM(CU_CHROMA_QP_OFFSET_IDX, 1)

enum {
#define OFFSET(NAME, NUM_BINS) NAME ## _OFFSET, NAME ## _END = NAME ## _OFFSET + NUM_BINS - 1,
CABAC_ELEMS(OFFSET)
#undef OFFSET
};

#define CNU 154
static const uint8_t ent_init_values[3][HEVC_CONTEXTS] = {
  {
    153, 200, 139,141,157, 154, CNU,CNU,CNU, 154,154,154, CNU, 184,CNU,CNU,CNU,
    184, 63,139, CNU, CNU, CNU,CNU,CNU,CNU,CNU, CNU,CNU, CNU,CNU, CNU,CNU, CNU,CNU,
    CNU, CNU, 153,138,138, 111,141, 94,138,182,154,154, 139,139, 139,139, 139,139,
    110,110,124,125,140,153,125,127,140,109,111,143,127,111,79,108,123,63,
    110,110,124,125,140,153,125,127,140,109,111,143,127,111,79,108,123,63,
    91,171,134,141,
    111,111,125,110,110,94,124,108,124,107,125,141,179,153,125,107,125,141,179,153,
    125,107,125,141,179,153,125,140,139,182,182,152,136,152,136,153,136,139,111,136,
    139,111,141,111,
    140,92,137,138,140,152,138,139,153,74,149,92,139,107,122,152,140,179,166,182,140,227,122,197,
    138,153,136,167,152,152,
    154,154,154,154,154,154,154,154, 154,154, 154, 154,
  },
  {
    153, 185, 107,139,126, 154, 197,185,201, 154,154,154, 149, 154,139,154,154,
    154, 152,139, 110, 122, 95,79,63,31,31, 153,153, 153,153, 140,198, 140,198,
    168, 79, 124,138,94, 153,111, 149,107,167,154,154, 139,139, 139,139, 139,139,
    125,110,94,110,95,79,125,111,110,78,110,111,111,95,94,108,123,108,
    125,110,94,110,95,79,125,111,110,78,110,111,111,95,94,108,123,108,
    121,140,61,154,
    155,154,139,153,139,123,123,63,153,166,183,140,136,153,154,166,183,140,136,153,
    154,166,183,140,136,153,154,170,153,123,123,107,121,107,121,167,151,183,140,151,
    183,140,140,140,
    154,196,196,167,154,152,167,182,182,134,149,136,153,121,136,137,169,194,166,167,154,167,137,182,
    107,167,91,122,107,167,
    154,154,154,154,154,154,154,154, 154,154, 154, 154,
  },
  {
    153, 160, 107,139,126, 154, 197,185,201, 154,154,154, 134, 154,139,154,154,
    183, 152,139, 154, 137, 95,79,63,31,31, 153,153, 153,153, 169,198, 169,198,
    168, 79, 224,167,122, 153,111, 149,92,167,154,154, 139,139, 139,139, 139,139,
    125,110,124,110,95,94,125,111,111,79,125,126,111,111,79,108,123,93,
    125,110,124,110,95,94,125,111,111,79,125,126,111,111,79,108,123,93,
    121,140,61,154,
    170,154,139,153,139,123,123,63,124,166,183,140,136,153,154,166,183,140,136,153,
    154,166,183,140,136,153,154,170,153,138,138,122,121,122,121,167,151,183,140,151,
    183,140,140,140,
    154,196,167,167,154,152,167,182,182,134,149,136,153,121,136,122,169,208,166,167,154,152,167,182,
    107,167,91,107,107,167,
    154,154,154,154,154,154,154,154, 154,154, 154, 154,
  }
};

static const uint8_t ent_scan_1x1[1] = { 0 };
static const uint8_t ent_horiz_scan2x2_x[4] = { 0, 1, 0, 1 };
static const uint8_t ent_horiz_scan2x2_y[4] = { 0, 0, 1, 1 };
static const uint8_t ent_horiz_scan4x4_x[16] = { 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3 };
static const uint8_t ent_horiz_scan4x4_y[16] = { 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3 };
static const uint8_t ent_horiz_scan8x8_inv[8][8] = {
  {  0,  1,  2,  3, 16, 17, 18, 19 },
  {  4,  5,  6,  7, 20, 21, 22, 23 },
  {  8,  9, 10, 11, 24, 25, 26, 27 },
  { 12, 13, 14, 15, 28, 29, 30, 31 },
  { 32, 33, 34, 35, 48, 49, 50, 51 },
  { 36, 37, 38, 39, 52, 53, 54, 55 },
  { 40, 41, 42, 43, 56, 57, 58, 59 },
  { 44, 45, 46, 47, 60, 61, 62, 63 },
};
static const uint8_t ent_diag_scan2x2_x[4] = { 0, 0, 1, 1 };
static const uint8_t ent_diag_scan2x2_y[4] = { 0, 1, 0, 1 };
static const uint8_t ent_diag_scan2x2_inv[2][2] = { { 0, 2 }, { 1, 3 } };
static const uint8_t ent_diag_scan4x4_x[16] = { 0,0,1,0, 1,2,0,1, 2,3,1,2, 3,2,3,3 };
static const uint8_t ent_diag_scan4x4_y[16] = { 0,1,0,2, 1,0,3,2, 1,0,3,2, 1,3,2,3 };
static const uint8_t ent_diag_scan4x4_inv[4][4] = {
  { 0, 2,  5,  9 }, { 1, 4,  8, 12 }, { 3, 7, 11, 14 }, { 6, 10, 13, 15 },
};
static const uint8_t ent_diag_scan8x8_x[64] = {
  0,0,1,0, 1,2,0,1, 2,3,0,1, 2,3,4,0, 1,2,3,4, 5,0,1,2, 3,4,5,6,
  0,1,2,3, 4,5,6,7, 1,2,3,4, 5,6,7,2, 3,4,5,6, 7,3,4,5, 6,7,4,5,
  6,7,5,6, 7,6,7,7
};
static const uint8_t ent_diag_scan8x8_y[64] = {
  0,1,0,2, 1,0,3,2, 1,0,4,3, 2,1,0,5, 4,3,2,1, 0,6,5,4, 3,2,1,0,
  7,6,5,4, 3,2,1,0, 7,6,5,4, 3,2,1,7, 6,5,4,3, 2,7,6,5, 4,3,7,6,
  5,4,7,6, 5,7,6,7
};
static const uint8_t ent_diag_scan8x8_inv[8][8] = {
  {  0,  2,  5,  9, 14, 20, 27, 35 },
  {  1,  4,  8, 13, 19, 26, 34, 42 },
  {  3,  7, 12, 18, 25, 33, 41, 48 },
  {  6, 11, 17, 24, 32, 40, 47, 53 },
  { 10, 16, 23, 31, 39, 46, 52, 57 },
  { 15, 22, 30, 38, 45, 51, 56, 60 },
  { 21, 29, 37, 44, 50, 55, 59, 62 },
  { 28, 36, 43, 49, 54, 58, 61, 63 },
};

/* ---------- Local Store Workspace & Neighbor Caches ---------- */

#define ENT_MAX_PU_W   512u
#define ENT_MAX_CB_W   256u
#define ENT_MAX_CTB_W   64u
#define ENT_REC_CHUNK  4096u
#define ENT_BS_WIN     8192u
#define ENT_BS_GUARD   1024u

#ifdef ENT_HOST_TLS
#define ENT_PRIV static __thread
#else
#define ENT_PRIV static
#endif

ENT_PRIV union {
  struct {
    uint8_t bs[ENT_BS_WIN + 128];
    uint8_t rec[2][ENT_REC_CHUNK];
    uint8_t dma_scr[4096];
    hevc_ent_mvf_t top_mvf[ENT_MAX_PU_W];
    hevc_ent_mvf_t col_mvf[ENT_MAX_PU_W + 4];
    hevc_ent_mvf_t ctb_mvf[16][16];
    uint8_t row_vbs[16][ENT_MAX_PU_W];
    uint8_t row_hbs[16][ENT_MAX_PU_W];
    int8_t  row_qp[8][ENT_MAX_CB_W];
    uint8_t row_pcm[16][ENT_MAX_PU_W];
    hevc_ent_mvf_t row_col16[4][128];
    hevc_spu_sao_ctb_t top_sao[ENT_MAX_CTB_W];
    hevc_spu_sao_ctb_t row_sao[ENT_MAX_CTB_W];
  } ent;
  uint8_t raw[71488]; /* 10880 (sao_src) + 10880 (sao_dst) + 41472 (ls_pix) + 8256 (ls_dma) */
} ent_ws __attribute__((aligned(128)));

#define ls_bs        (ent_ws.ent.bs)
#define ls_rec       (ent_ws.ent.rec)
#define ls_dma_scr   (ent_ws.ent.dma_scr)
#define ls_top_mvf   (ent_ws.ent.top_mvf)
#define ls_col_mvf   (ent_ws.ent.col_mvf)
#define ls_ctb_mvf   (ent_ws.ent.ctb_mvf)
#define ls_row_vbs   (ent_ws.ent.row_vbs)
#define ls_row_hbs   (ent_ws.ent.row_hbs)
#define ls_row_qp    (ent_ws.ent.row_qp)
#define ls_row_pcm   (ent_ws.ent.row_pcm)
#define ls_row_col16 (ent_ws.ent.row_col16)
#define ls_top_sao   (ent_ws.ent.top_sao)
#define ls_row_sao   (ent_ws.ent.row_sao)

ENT_PRIV hevc_ent_mvf_t ls_left_mvf[16]           __attribute__((aligned(16)));
ENT_PRIV hevc_ent_mvf_t ls_tl_mvf                 __attribute__((aligned(16)));

ENT_PRIV uint8_t ls_top_ipm[ENT_MAX_PU_W];
ENT_PRIV uint8_t ls_left_ipm[16];
ENT_PRIV uint8_t ls_ctb_ipm[16][16];

ENT_PRIV uint8_t ls_top_cbf[ENT_MAX_PU_W];
ENT_PRIV uint8_t ls_left_cbf[16];
ENT_PRIV uint8_t ls_ctb_cbf[16][16];

ENT_PRIV uint8_t ls_top_pcm[ENT_MAX_PU_W];
ENT_PRIV uint8_t ls_left_pcm[16];
ENT_PRIV uint8_t ls_ctb_pcm[16][16];

ENT_PRIV int8_t  ls_top_qp[ENT_MAX_CB_W];
ENT_PRIV int8_t  ls_left_qp[8];
ENT_PRIV int8_t  ls_ctb_qp[8][8];

ENT_PRIV uint8_t ls_top_skip[ENT_MAX_CB_W];
ENT_PRIV uint8_t ls_left_skip[8];
ENT_PRIV uint8_t ls_ctb_skip[8][8];

ENT_PRIV uint8_t ls_top_ctd[ENT_MAX_CB_W];
ENT_PRIV uint8_t ls_left_ctd[8];
ENT_PRIV uint8_t ls_ctb_ctd[8][8];
ENT_PRIV hevc_spu_deblock_ctb_t ls_row_db[ENT_MAX_CTB_W]   __attribute__((aligned(16)));
ENT_PRIV hevc_spu_ctu_entry_t   ls_row_ctu[ENT_MAX_CTB_W]  __attribute__((aligned(16)));

ENT_PRIV hevc_ent_wpp_sync_t ls_wpp_sync       __attribute__((aligned(128)));
ENT_PRIV hevc_ent_wpp_sync_t ls_wpp_sync_out   __attribute__((aligned(128)));
ENT_PRIV hevc_ent_wpp_ctb_t  ls_wpp_top_in[2]  __attribute__((aligned(16)));
ENT_PRIV hevc_ent_wpp_ctb_t  ls_wpp_top_out    __attribute__((aligned(16)));
ENT_PRIV uint32_t            ls_wpp_done_buf[4] __attribute__((aligned(16)));
ENT_PRIV uint32_t            ls_ent_atomic[32]  __attribute__((aligned(128)));
ENT_PRIV hevc_ent_entry_t    ls_entries[520]   __attribute__((aligned(16)));
ENT_PRIV union {
  hevc_ent_sl_t sl;
  uint8_t       pad[sizeof(hevc_ent_sl_t) + 64u];
} ls_sl_u __attribute__((aligned(16)));
#define ls_sl (ls_sl_u.sl)

ENT_PRIV int16_t  ls_coeffs[1024]  __attribute__((aligned(16)));
ENT_PRIV uint32_t ls_sp_buf[1024]  __attribute__((aligned(16)));
ENT_PRIV int16_t  ls_zscan_tab[18 * 18];

static inline uint32_t ent_prof_ticks(void)
{
#ifdef __SPU__
  return (uint32_t)spu_readch(SPU_RdDec);
#else
  return 0u;
#endif
}

static uint32_t ent_tk_resid, ent_tk_bs, ent_tk_dma, ent_tk_wpp;

typedef struct ent_cabac {
  int32_t range;
  int32_t low;
  const uint8_t *bytestream_start;
  const uint8_t *bytestream;
  const uint8_t *bytestream_end;
  const uint8_t *refill_lim;
  uint64_t stream_ea;
  uint32_t stream_size;
  uint32_t win_off;
} ent_cabac_t;

typedef struct ent_state {
  const hevc_ent_job_t *j;
  ent_cabac_t cc;
  uint8_t cabac_state[HEVC_CONTEXTS];
  uint8_t stat_coeff[HEVC_STAT_COEFFS];
  uint8_t wpp_saved_state[HEVC_CONTEXTS];
  uint8_t wpp_saved_stat[HEVC_STAT_COEFFS];

  /* Geometry / derived */
  int log2_ctb, ctb_size;
  int log2_min_cb, log2_min_pu, log2_min_tb;
  int ctb_pu, ctb_cb, tb_mask;
  int width, height, ctb_w, ctb_h;
  int min_cb_w, min_pu_w, min_tb_w, bs_w, bs_row_bytes;
  int qp_bd_offset;
  int bit_depth;
  int ctb_x, ctb_y, x_ctb, y_ctb, ctb_addr_rs, ctb_addr_ts;

  /* Neighbor flags for current CTB */
  int ctb_left_flag, ctb_up_flag, ctb_up_right_flag, ctb_up_left_flag;
  int end_of_tiles_x, end_of_tiles_y;

  /* Current CU/PU/TU context */
  int cu_x, cu_y, cu_pred_mode, cu_part_mode, cu_intra_split, cu_max_tr_depth, cu_tq_bypass, ct_depth;
  int qp_y, qp_y_pred, first_qp_group;
  int na_bl, na_left, na_up, na_ul, na_ur, na_ur_sap;

  int mpm_idx, rem_intra_luma_pred_mode;
  uint8_t intra_pred_mode[4];
  uint8_t intra_pred_mode_c;
  uint8_t chroma_mode_c;
  uint8_t merge_flag;
  int16_t mvd_x, mvd_y;

  int tu_qp_delta, tu_intra_mode, tu_intra_mode_c, tu_chroma_mode_c;
  uint8_t tu_is_qp_delta_coded, tu_is_cqp_coded;
  int8_t  tu_qp_offset_cb, tu_qp_offset_cr;

  /* Double-buffered RecRing DMA state */
  uint64_t row_rec_ea;
  uint32_t rec_flushed_off;
  uint32_t rec_row_bytes;
  uint32_t ctb_rec_start;
  uint32_t rec_pos;
  uint32_t rec_bank;
  uint32_t rec_dma_pending[2];
  uint8_t  rec_overflow;
} ent_state_t;

ENT_PRIV ent_state_t gs __attribute__((aligned(128)));

/* ---------- Z-Scan Table ---------- */

static void init_zscan_table(int log2_diff, int tb_mask)
{
  const int pitch = tb_mask + 2;
  for (int i = 0; i < pitch * pitch; i++)
    ls_zscan_tab[i] = -1;
  for (int y = 0; y <= tb_mask; y++) {
    for (int x = 0; x <= tb_mask; x++) {
      int val = 0;
      for (int b = 0; b < log2_diff; b++) {
        int m = 1 << b;
        val += ((m & x) ? m * m : 0) + ((m & y) ? 2 * m * m : 0);
      }
      ls_zscan_tab[(y + 1) * pitch + (x + 1)] = (int16_t)val;
    }
  }
}

static inline int16_t min_tb_addr_zs_ctb(int x_tb, int y_tb)
{
  return ls_zscan_tab[(y_tb + 1) * (gs.tb_mask + 2) + (x_tb + 1)];
}

static inline int z_scan_block_avail(int xCurr, int yCurr, int xN, int yN)
{
  int xCurr_ctb = xCurr >> gs.log2_ctb;
  int yCurr_ctb = yCurr >> gs.log2_ctb;
  int xN_ctb    = xN    >> gs.log2_ctb;
  int yN_ctb    = yN    >> gs.log2_ctb;
  if (yN_ctb < yCurr_ctb || xN_ctb < xCurr_ctb)
    return 1;
  if (xN_ctb > xCurr_ctb || yN_ctb > yCurr_ctb)
    return 0;
  int Curr = min_tb_addr_zs_ctb((xCurr >> gs.log2_min_tb) & gs.tb_mask,
                                (yCurr >> gs.log2_min_tb) & gs.tb_mask);
  int N    = min_tb_addr_zs_ctb((xN >> gs.log2_min_tb) & gs.tb_mask,
                                (yN >> gs.log2_min_tb) & gs.tb_mask);
  return N <= Curr;
}

/* ---------- Bitstream DMA Sliding Window & CABAC ---------- */

static void bs_load_window(ent_cabac_t *c, uint32_t offset)
{
  if (offset > c->stream_size) offset = c->stream_size;
  uint32_t avail = c->stream_size - offset;
  uint32_t chunk = avail > ENT_BS_WIN ? ENT_BS_WIN : avail;
  if (chunk > 0) {
    const uint8_t *p = spu_dma_get_unaligned(ls_bs, c->stream_ea + offset, chunk, 1);
    if (p != ls_bs)
      memmove(ls_bs, p, chunk);
  }
  if (chunk < 64)
    memset(ls_bs + chunk, 0, 64 - chunk);
  c->win_off          = offset;
  c->bytestream_start = ls_bs;
  c->bytestream       = ls_bs;
  c->bytestream_end   = ls_bs + chunk;
  c->refill_lim       = (avail > ENT_BS_WIN) ? (ls_bs + ENT_BS_WIN - ENT_BS_GUARD) : (ls_bs + ENT_BS_WIN + 64);
}

static inline void bs_maybe_slide(ent_cabac_t *c)
{
  if (__builtin_expect(c->bytestream >= c->refill_lim, 0)) {
    uint32_t new_off = c->win_off + (uint32_t)(c->bytestream - c->bytestream_start);
    bs_load_window(c, new_off);
  }
}

static int32_t ent_low, ent_range;

static int ent_init_cabac_decoder(ent_cabac_t *c, uint64_t ea, uint32_t size)
{
  c->stream_ea   = ea;
  c->stream_size = size;
  bs_load_window(c, 0);
  if (c->bytestream_end - c->bytestream < 2)
    return -1;
  c->low  = (*c->bytestream++) << 18;
  c->low += (*c->bytestream++) << 10;
  if (((uintptr_t)c->bytestream & 1u) == 0u)
    c->low += (1 << 9);
  else
    c->low += ((*c->bytestream++) << 2) + 2;
  c->range = 0x1FE;
  ent_low   = c->low;
  ent_range = c->range;
  if ((c->range << (CABAC_BITS + 1)) < c->low)
    return -1;
  return 0;
}

static int32_t __attribute__((noinline)) ent_cabac_refill_low(ent_cabac_t *c, int32_t low)
{
  bs_maybe_slide(c);
  low += (c->bytestream[0] << 9) + (c->bytestream[1] << 1);
  low -= CABAC_MASK;
  if (c->bytestream < c->bytestream_end)
    c->bytestream += 2;
  return low;
}

static int32_t __attribute__((noinline)) ent_cabac_refill2_low(ent_cabac_t *c, int32_t low)
{
  bs_maybe_slide(c);
  unsigned x = (unsigned)(low ^ (low - 1));
  int i = 7 - ent_cabac_tables[H264_NORM_SHIFT_OFFSET + (x >> (CABAC_BITS - 1))];
  int add = -CABAC_MASK + (c->bytestream[0] << 9) + (c->bytestream[1] << 1);
  low += add << i;
  if (c->bytestream < c->bytestream_end)
    c->bytestream += 2;
  return low;
}

static inline __attribute__((always_inline)) int32_t
ent_cabac_refill2_fast(ent_cabac_t *c, int32_t low)
{
  if (__builtin_expect(c->bytestream >= c->refill_lim, 0))
    return ent_cabac_refill2_low(c, low);
  unsigned x = (unsigned)(low ^ (low - 1));
  int i = 15 - __builtin_clz(x);
  if (__builtin_expect(i > 7, 0)) i = 7;
  int add = -CABAC_MASK + (c->bytestream[0] << 9) + (c->bytestream[1] << 1);
  low += add << i;
  c->bytestream += 2;
  return low;
}

static inline __attribute__((always_inline)) int
get_cabac_reg_fast(int32_t * __restrict__ p_low, int32_t * __restrict__ p_range,
                   uint8_t * __restrict__ state)
{
#if defined(__SPU__)
  uint32_t s    = *state;
  uint32_t r_hi = (uint32_t)(*p_range) << 17;
  uint32_t low  = (uint32_t)(*p_low);
  uint32_t e    = ent_cabac_p[(r_hi >> 23) & 3u][s >> 1];
  uint32_t lps_sh = e & 0x01FE0000u;
  uint32_t vm   = s & 1u;
  uint32_t r_mps = r_hi - lps_sh;
  uint32_t lps_mask = -(uint32_t)(low > r_mps);
  low  -= r_mps & lps_mask;
  r_hi  = lps_mask ? lps_sh : r_mps;
  uint32_t s_mps = e & 0x7Fu;
  uint32_t s_lps = (e >> 8) & 0x7Fu;
  *state = (uint8_t)((lps_mask ? s_lps : s_mps) ^ vm);
  int bit = (int)((vm ^ lps_mask) & 1u);
  int shift = __builtin_clz(r_hi) - 6;
  r_hi <<= shift;
  low  <<= shift;
  if (__builtin_expect(!(low & CABAC_MASK), 0))
    low = (uint32_t)ent_cabac_refill2_fast(&gs.cc, (int32_t)low);
  *p_range = (int32_t)(r_hi >> 17);
  *p_low   = (int32_t)low;
  return bit;
#else
  int s = *state;
  int32_t range = *p_range;
  int32_t low   = *p_low;
  const uint8_t *const tbl = ent_cabac_tables;
  int RangeLPS = tbl[H264_LPS_RANGE_OFFSET + 2 * (range & 0xC0) + s];

  range -= RangeLPS;
  int r_sh = range << (CABAC_BITS + 1);
  int lps_mask = -(int)((uint32_t)low > (uint32_t)r_sh);
  low     -= r_sh & lps_mask;
  range    = lps_mask ? RangeLPS : range;
  s       ^= lps_mask;
  *state   = tbl[H264_MLPS_STATE_OFFSET + 128 + s];
  int bit  = s & 1;

#if defined(__GNUC__)
  int shift = (range > 0) ? (__builtin_clz((unsigned)range) - 23) : 9;
#else
  int shift = tbl[H264_NORM_SHIFT_OFFSET + range];
#endif
  range  <<= shift;
  low    <<= shift;
  if (__builtin_expect(!(low & CABAC_MASK), 0))
    low = ent_cabac_refill2_fast(&gs.cc, low);
  *p_range = range;
  *p_low   = low;
  return bit;
#endif
}

static inline __attribute__((always_inline)) int
get_cabac_reg(int32_t * __restrict__ p_low, int32_t * __restrict__ p_range,
              uint8_t * __restrict__ state)
{
  int s = *state;
  int32_t range = *p_range;
  int32_t low   = *p_low;
  const uint8_t *const tbl = ent_cabac_tables;
  int RangeLPS = tbl[H264_LPS_RANGE_OFFSET + 2 * (range & 0xC0) + s];
  int bit, lps_mask, shift;

  range -= RangeLPS;
  int r_sh = range << (CABAC_BITS + 1);
  lps_mask = -(int)((uint32_t)low > (uint32_t)r_sh);
  low     -= r_sh & lps_mask;
  range   = lps_mask ? RangeLPS : range;
  s       ^= lps_mask;
  *state   = tbl[H264_MLPS_STATE_OFFSET + 128 + s];
  bit      = s & 1;

#if defined(__SPU__)
  shift    = __builtin_clz((unsigned)range) - 23;
#elif defined(__GNUC__)
  shift    = (range > 0) ? (__builtin_clz((unsigned)range) - 23) : 9;
#else
  shift    = tbl[H264_NORM_SHIFT_OFFSET + range];
#endif
  range  <<= shift;
  low    <<= shift;
  if (__builtin_expect(!(low & CABAC_MASK), 0))
    low = ent_cabac_refill2_low(&gs.cc, low);
  *p_range = range;
  *p_low   = low;
  return bit;
}

static inline __attribute__((always_inline)) int
get_cabac_bypass_reg(int32_t * __restrict__ p_low, int32_t rc_range)
{
  int32_t low = *p_low;
  int32_t range, mask;
  low += low;
  if (__builtin_expect(!(low & CABAC_MASK), 0))
    low = ent_cabac_refill_low(&gs.cc, low);
  range  = rc_range << (CABAC_BITS + 1);
  low   -= range;
  mask   = low >> 31;
  low   += range & mask;
  *p_low = low;
  return mask + 1;
}

/* floor((2^24 - 1) / R) for CABAC range R = 256 .. 511 (index R - 256): bypass bins decoded up to 8
   at a time as one quotient (same idea as TEE HEVC's hevc_cabac_rcp; bypass decoding is binary long
   division of the offset by the range, which bypass bins do not change). */
static const uint16_t ent_byp_rcp[256] __attribute__((aligned(16))) = {
  65535, 65280, 65027, 64776, 64527, 64280, 64035, 63791, 63550, 63310, 63072, 62836,
  62601, 62368, 62137, 61908, 61680, 61455, 61230, 61008, 60787, 60567, 60349, 60133,
  59918, 59705, 59493, 59283, 59074, 58867, 58661, 58457, 58254, 58052, 57852, 57653,
  57456, 57260, 57065, 56871, 56679, 56488, 56299, 56111, 55924, 55738, 55553, 55370,
  55188, 55007, 54827, 54648, 54471, 54295, 54120, 53946, 53773, 53601, 53430, 53261,
  53092, 52924, 52758, 52593, 52428, 52265, 52103, 51941, 51781, 51622, 51463, 51306,
  51150, 50994, 50840, 50686, 50533, 50382, 50231, 50081, 49932, 49784, 49636, 49490,
  49344, 49200, 49056, 48913, 48770, 48629, 48489, 48349, 48210, 48072, 47934, 47798,
  47662, 47527, 47393, 47259, 47127, 46995, 46863, 46733, 46603, 46474, 46345, 46218,
  46091, 45964, 45839, 45714, 45590, 45466, 45343, 45221, 45100, 44979, 44858, 44739,
  44620, 44501, 44384, 44267, 44150, 44034, 43919, 43804, 43690, 43577, 43464, 43351,
  43240, 43129, 43018, 42908, 42799, 42690, 42581, 42473, 42366, 42259, 42153, 42048,
  41943, 41838, 41734, 41630, 41527, 41425, 41323, 41221, 41120, 41020, 40920, 40820,
  40721, 40622, 40524, 40427, 40329, 40233, 40136, 40041, 39945, 39850, 39756, 39662,
  39568, 39475, 39383, 39290, 39199, 39107, 39016, 38926, 38836, 38746, 38657, 38568,
  38479, 38391, 38304, 38216, 38130, 38043, 37957, 37871, 37786, 37701, 37617, 37532,
  37449, 37365, 37282, 37200, 37117, 37035, 36954, 36873, 36792, 36711, 36631, 36551,
  36472, 36393, 36314, 36235, 36157, 36080, 36002, 35925, 35848, 35772, 35696, 35620,
  35544, 35469, 35394, 35320, 35246, 35172, 35098, 35025, 34952, 34879, 34807, 34735,
  34663, 34592, 34521, 34450, 34379, 34309, 34239, 34169, 34100, 34030, 33961, 33893,
  33825, 33756, 33689, 33621, 33554, 33487, 33420, 33354, 33288, 33222, 33156, 33091,
  33026, 32961, 32896, 32832
};

/* next n (1 .. 8) bypass bins as one quotient q = floor((low >> (17 - n)) / range). The caller guarantees
   that a bit of low lies in positions 0 .. 15 - n, so no refill happens inside these n bins. */
static inline __attribute__((always_inline)) uint32_t
ent_byp_peek_n(uint32_t low, uint32_t range, int n)
{
  uint32_t v = low >> (17 - n);
  uint32_t q = ((v >> 1) * (uint32_t)ent_byp_rcp[(range - 256u) & 255u]) >> 23;
  q += (uint32_t)(v - q * range >= range);
  return q;
}

static inline __attribute__((always_inline)) int32_t
ent_byp_skip_n(uint32_t low, uint32_t range, uint32_t q, int n)
{
  uint32_t v   = low >> (17 - n);
  uint32_t rem = low & ((1u << (17 - n)) - 1u);
  return (int32_t)(((v - q * range) << 17) | (rem << n));
}

static inline __attribute__((always_inline)) uint32_t
get_cabac_bypass_bits_reg(int32_t * __restrict__ p_low, int32_t rc_range, int n)
{
  uint32_t bits = 0;
  int32_t low = *p_low;
  const int32_t range = rc_range << (CABAC_BITS + 1);
  if (n == 0) return 0;
  if (__builtin_expect(n > 0 && n <= 8 && ((uint32_t)low & ((1u << (16 - n)) - 1u)) != 0u, 1)) {
    uint32_t ulow = (uint32_t)low, ur = (uint32_t)rc_range;
    uint32_t q = ent_byp_peek_n(ulow, ur, n);
    *p_low = ent_byp_skip_n(ulow, ur, q, n);
    return q;
  }
  for (int i = 0; i < n; i++) {
    low += low;
    if (__builtin_expect(!(low & CABAC_MASK), 0))
      low = ent_cabac_refill_low(&gs.cc, low);
    low -= range;
    int32_t mask = low >> 31;
    low += range & mask;
    bits = (bits << 1) | (uint32_t)(mask + 1);
  }
  *p_low = low;
  return bits;
}

static inline __attribute__((always_inline)) int get_cabac(ent_cabac_t * __restrict__ c,
                                                         uint8_t * __restrict__ state)
{
  (void)c;
  return get_cabac_reg(&ent_low, &ent_range, state);
}

static inline __attribute__((always_inline)) int get_cabac_bypass(ent_cabac_t * __restrict__ c)
{
  (void)c;
  return get_cabac_bypass_reg(&ent_low, ent_range);
}

static inline __attribute__((always_inline)) uint32_t get_cabac_bypass_bits(ent_cabac_t * __restrict__ c, int n)
{
  (void)c;
  return get_cabac_bypass_bits_reg(&ent_low, ent_range, n);
}

static inline __attribute__((always_inline)) int
get_cabac_bypass_sign_reg(int32_t * __restrict__ p_low, int32_t rc_range, int val)
{
  int32_t low = *p_low;
  int32_t range, mask;
  low += low;
  if (__builtin_expect(!(low & CABAC_MASK), 0))
    low = ent_cabac_refill_low(&gs.cc, low);
  range   = rc_range << (CABAC_BITS + 1);
  low    -= range;
  mask    = low >> 31;
  low    += range & mask;
  *p_low = low;
  return (val ^ mask) - mask;
}

static inline __attribute__((always_inline)) int get_cabac_bypass_sign(ent_cabac_t * __restrict__ c, int val)
{
  (void)c;
  return get_cabac_bypass_sign_reg(&ent_low, ent_range, val);
}

static int get_cabac_terminate(ent_cabac_t *c)
{
  int32_t range = ent_range - 2;
  int32_t low   = ent_low;
  if (low < (range << (CABAC_BITS + 1))) {
    int shift = (uint32_t)(range - 0x100) >> 31;
    range <<= shift;
    low   <<= shift;
    if (!(low & CABAC_MASK))
      low = ent_cabac_refill_low(c, low);
    ent_range = range;
    ent_low   = low;
    return 0;
  }
  ent_range = range;
  c->low    = low;
  c->range  = range;
  return (int)(c->win_off + (uint32_t)(c->bytestream - c->bytestream_start));
}

static const uint8_t *ent_skip_bytes(ent_cabac_t *c, int n)
{
  const uint8_t *ptr = c->bytestream;
  int32_t low = ent_low;
  if (low & 0x1)   ptr--;
  if (low & 0x1FF) ptr--;
  uint32_t cur_off = c->win_off + (uint32_t)(ptr - c->bytestream_start);
  if (cur_off + (uint32_t)n > c->stream_size)
    return NULL;
  /* Ensure raw n bytes are contiguous in ls_dma_scr */
  const uint8_t *raw = (n > 0) ? spu_dma_get_unaligned(ls_dma_scr, c->stream_ea + cur_off, (uint32_t)n, 1) : ls_dma_scr;
  if (raw != ls_dma_scr && n > 0)
    memmove(ls_dma_scr, raw, (size_t)n);
  bs_load_window(c, cur_off + (uint32_t)n);
  if (c->bytestream_end - c->bytestream < 2)
    return NULL;
  c->low  = (*c->bytestream++) << 18;
  c->low += (*c->bytestream++) << 10;
  if (((uintptr_t)c->bytestream & 1u) == 0u)
    c->low += (1 << 9);
  else
    c->low += ((*c->bytestream++) << 2) + 2;
  c->range = 0x1FE;
  ent_low   = c->low;
  ent_range = c->range;
  if ((c->range << (CABAC_BITS + 1)) < c->low)
    return NULL;
  return ls_dma_scr;
}

#define GET_CABAC(ctx) get_cabac(&gs.cc, &gs.cabac_state[ctx])
#define RC_LOAD()         int32_t rc_low = ent_low, rc_range = ent_range
#define RC_FLUSH()        do { ent_low = rc_low; ent_range = rc_range; } while (0)
#define RC_SYNC()         do { rc_low = ent_low; rc_range = ent_range; } while (0)
#define RC_CABAC(ctx)     get_cabac_reg(&rc_low, &rc_range, &gs.cabac_state[ctx])
#define RC_CABAC_R(l,r,c) get_cabac_reg((l), (r), &gs.cabac_state[c])
#define RC_BYPASS_R(l,r)  get_cabac_bypass_reg((l), *(r))
#define RC_BYPASS_BITS_R(l,r,n) get_cabac_bypass_bits_reg((l), *(r), (n))

static inline void fill_u8_span(uint8_t *dst, uint8_t val, int len)
{
  if (len == 1) { dst[0] = val; return; }
  if (len == 2) { dst[0] = val; dst[1] = val; return; }
  if (len == 4) { dst[0] = val; dst[1] = val; dst[2] = val; dst[3] = val; return; }
  for (int i = 0; i < len; i++) dst[i] = val;
}

static void cabac_init_state(void)
{
  const hevc_ent_job_t *j = gs.j;
  int init_type = 2 - (int)j->slice_type;
  if (j->cabac_init_flag && j->slice_type != HEVC_ENT_SLICE_I)
    init_type ^= 3;
  int qp = (int)ent_clip3(j->slice_qp, 0, 51);
  for (int i = 0; i < HEVC_CONTEXTS; i++) {
    int iv  = ent_init_values[init_type][i];
    int m   = (iv >> 4) * 5 - 45;
    int n   = ((iv & 15) << 3) - 16;
    int pre = 2 * (((m * qp) >> 4) + n) - 127;
    pre ^= pre >> 31;
    if (pre > 124) pre = 124 + (pre & 1);
    gs.cabac_state[i] = (uint8_t)pre;
  }
  for (int i = 0; i < HEVC_STAT_COEFFS; i++)
    gs.stat_coeff[i] = 0;
}

/* ---------- Double-Buffered RecRing Output DMA ---------- */

static void ent_rec_flush_chunk(void)
{
  if (gs.rec_pos == 0)
    return;
  uint32_t other = gs.rec_bank ^ 1u;
  if (gs.rec_dma_pending[other]) {
    spu_dma_wait(2u + other);
    gs.rec_dma_pending[other] = 0;
  }
  uint32_t bytes = (gs.rec_pos + 15u) & ~15u;
  if (bytes > ENT_REC_CHUNK) bytes = ENT_REC_CHUNK;
  spu_dma_put_async(ls_rec[gs.rec_bank],
                    gs.row_rec_ea + gs.rec_flushed_off,
                    bytes, 2u + gs.rec_bank);
  gs.rec_dma_pending[gs.rec_bank] = 1;
  gs.rec_flushed_off += gs.rec_pos;
  gs.rec_pos = 0;
  gs.rec_bank = other;
  if (gs.rec_dma_pending[gs.rec_bank]) {
    spu_dma_wait(2u + gs.rec_bank);
    gs.rec_dma_pending[gs.rec_bank] = 0;
  }
}

static void ent_rec_flush_all(void)
{
  ent_rec_flush_chunk();
  for (uint32_t b = 0; b < 2; b++) {
    if (gs.rec_dma_pending[b]) {
      spu_dma_wait(2u + b);
      gs.rec_dma_pending[b] = 0;
    }
  }
}

static inline void ent_rec_append(const void *data, uint32_t bytes)
{
  const uint8_t *src = (const uint8_t *)data;
  if (__builtin_expect(gs.j->rec_row_stride != 0u && gs.rec_row_bytes + bytes > gs.j->rec_row_stride, 0)) {
    gs.rec_overflow = 1;
    return;
  }
  while (bytes > 0u) {
    uint32_t space = ENT_REC_CHUNK - gs.rec_pos;
    uint32_t take  = (bytes < space) ? bytes : space;
    memcpy(ls_rec[gs.rec_bank] + gs.rec_pos, src, take);
    gs.rec_pos       += take;
    gs.rec_row_bytes += take;
    src              += take;
    bytes            -= take;
    if (gs.rec_pos == ENT_REC_CHUNK)
      ent_rec_flush_chunk();
  }
}

/* ---------- Neighbor Cache Helpers (PU/TB/CB Coordinates) ---------- */

static inline const hevc_ent_mvf_t *mvf_at(int x_pu, int y_pu)
{
  int lx = x_pu - (gs.x_ctb >> gs.log2_min_pu);
  int ly = y_pu - (gs.y_ctb >> gs.log2_min_pu);
  if (ly < 0) {
    return (lx < 0) ? &ls_tl_mvf : &ls_top_mvf[x_pu];
  }
  if (lx < 0)
    return &ls_left_mvf[ly];
  return &ls_ctb_mvf[ly][lx];
}

static inline uint8_t ipm_at(int x_pu, int y_pu)
{
  int lx = x_pu - (gs.x_ctb >> gs.log2_min_pu);
  int ly = y_pu - (gs.y_ctb >> gs.log2_min_pu);
  if (ly < 0) return ls_top_ipm[x_pu];
  if (lx < 0) return ls_left_ipm[ly];
  return ls_ctb_ipm[ly][lx];
}

static inline uint8_t cbf_at(int x_tb, int y_tb)
{
  int lx = x_tb - (gs.x_ctb >> gs.log2_min_tb);
  int ly = y_tb - (gs.y_ctb >> gs.log2_min_tb);
  if (ly < 0) return ls_top_cbf[x_tb];
  if (lx < 0) return ls_left_cbf[ly];
  return ls_ctb_cbf[ly][lx];
}

static inline int8_t qp_at_cb(int x_cb, int y_cb)
{
  int lx = x_cb - (gs.x_ctb >> gs.log2_min_cb);
  int ly = y_cb - (gs.y_ctb >> gs.log2_min_cb);
  if (ly < 0) return ls_top_qp[x_cb];
  if (lx < 0) return ls_left_qp[ly];
  return ls_ctb_qp[ly][lx];
}

static inline uint8_t skip_at_cb(int x_cb, int y_cb)
{
  int lx = x_cb - (gs.x_ctb >> gs.log2_min_cb);
  int ly = y_cb - (gs.y_ctb >> gs.log2_min_cb);
  if (ly < 0) return ls_top_skip[x_cb];
  if (lx < 0) return ls_left_skip[ly];
  return ls_ctb_skip[ly][lx];
}

static inline uint8_t ctd_at_cb(int x_cb, int y_cb)
{
  int lx = x_cb - (gs.x_ctb >> gs.log2_min_cb);
  int ly = y_cb - (gs.y_ctb >> gs.log2_min_cb);
  if (ly < 0) return ls_top_ctd[x_cb];
  if (lx < 0) return ls_left_ctd[ly];
  return ls_ctb_ctd[ly][lx];
}

static inline void set_neighbour_available(int x0, int y0, int nPbW, int nPbH)
{
  int x0b = (int)ent_zero_extend((uint32_t)x0, (uint32_t)gs.log2_ctb);
  int y0b = (int)ent_zero_extend((uint32_t)y0, (uint32_t)gs.log2_ctb);
  gs.na_up     = (gs.ctb_up_flag || y0b);
  gs.na_left   = (gs.ctb_left_flag || x0b);
  gs.na_ul     = (x0b || y0b) ? (gs.na_left && gs.na_up) : gs.ctb_up_left_flag;
  gs.na_ur_sap = (x0b + nPbW == gs.ctb_size) ? (gs.ctb_up_right_flag && !y0b) : gs.na_up;
  gs.na_ur     = gs.na_ur_sap && (x0 + nPbW) < gs.end_of_tiles_x;
  gs.na_bl     = ((y0 + nPbH) >= gs.end_of_tiles_y) ? 0 : gs.na_left;
}

static void set_qPy(int xBase, int yBase)
{
  const hevc_ent_job_t *j = gs.j;
  int ctb_mask = gs.ctb_size - 1;
  int qg_mask  = (1 << (gs.log2_ctb - j->diff_cu_qp_delta_depth)) - 1;
  int xQg      = xBase - (xBase & qg_mask);
  int yQg      = yBase - (yBase & qg_mask);
  int x_cb     = xQg >> gs.log2_min_cb;
  int y_cb     = yQg >> gs.log2_min_cb;
  int availA   = (xBase & ctb_mask) && (xQg & ctb_mask);
  int availB   = (yBase & ctb_mask) && (yQg & ctb_mask);
  int pred, qp_a, qp_b;

  if (gs.first_qp_group || (!xQg && !yQg)) {
    gs.first_qp_group = !gs.tu_is_qp_delta_coded;
    pred = j->slice_qp;
  } else {
    pred = gs.qp_y_pred;
  }
  qp_a = availA ? qp_at_cb(x_cb - 1, y_cb) : pred;
  qp_b = availB ? qp_at_cb(x_cb, y_cb - 1) : pred;
  int qp_y = (qp_a + qp_b + 1) >> 1;

  if (gs.tu_qp_delta != 0) {
    int off = gs.qp_bd_offset;
    int m   = 52 + off;
    int v   = qp_y + gs.tu_qp_delta + 52 + 2 * off;
    v       = v % m;
    if (v < 0) v += m;
    gs.qp_y = v - off;
  } else {
    gs.qp_y = qp_y;
  }
}

/* ---------- Motion Vector Derivation (Merge + AMVP + TMVP) ---------- */

static inline int is_diff_mer(int xN, int yN, int xP, int yP)
{
  uint8_t pl = gs.j->log2_parallel_merge_level;
  return (xN >> pl) == (xP >> pl) && (yN >> pl) == (yP >> pl);
}

static inline int compare_mv_ref_idx(const hevc_ent_mvf_t *A, const hevc_ent_mvf_t *B)
{
  int a_pf = A->pred_flag, b_pf = B->pred_flag;
  if (a_pf != b_pf) return 0;
  if (a_pf == HEVC_ENT_PF_BI) {
    return A->ref_idx0 == B->ref_idx0 && A->mv[0].x == B->mv[0].x && A->mv[0].y == B->mv[0].y &&
           A->ref_idx1 == B->ref_idx1 && A->mv[1].x == B->mv[1].x && A->mv[1].y == B->mv[1].y;
  } else if (a_pf == HEVC_ENT_PF_L0) {
    return A->ref_idx0 == B->ref_idx0 && A->mv[0].x == B->mv[0].x && A->mv[0].y == B->mv[0].y;
  } else if (a_pf == HEVC_ENT_PF_L1) {
    return A->ref_idx1 == B->ref_idx1 && A->mv[1].x == B->mv[1].x && A->mv[1].y == B->mv[1].y;
  }
  return 0;
}

static inline void mv_scale(hevc_ent_mv_t *dst, const hevc_ent_mv_t *src, int td, int tb)
{
  td = ent_clip_i8(td);
  tb = ent_clip_i8(tb);
  int tx = (0x4000 + ENT_ABS(td / 2)) / td;
  int sf = ent_clip_intp2((tb * tx + 32) >> 6, 12);
  dst->x = ent_clip_i16((sf * src->x + 127 + (sf * src->x < 0)) >> 8);
  dst->y = ent_clip_i16((sf * src->y + 127 + (sf * src->y < 0)) >> 8);
}

static int check_mvset(hevc_ent_mv_t *mvLXCol, const hevc_ent_mv_t *mvCol,
                       int X, int refIdxLx, int listCol, int refidxCol)
{
  const hevc_ent_job_t *j = gs.j;
  int cur_lt = j->rpl[X].is_lt[refIdxLx];
  int col_lt = j->col_rpl[listCol].is_lt[refidxCol];
  if (cur_lt != col_lt) {
    mvLXCol->x = 0; mvLXCol->y = 0;
    return 0;
  }
  int col_poc_diff = j->col_poc - j->col_rpl[listCol].list[refidxCol];
  int cur_poc_diff = j->poc     - j->rpl[X].list[refIdxLx];
  if (cur_lt || col_poc_diff == cur_poc_diff || !col_poc_diff) {
    *mvLXCol = *mvCol;
  } else {
    mv_scale(mvLXCol, mvCol, col_poc_diff, cur_poc_diff);
  }
  return 1;
}

static int derive_temporal_col_mv(const hevc_ent_mvf_t *tc, int refIdxLx, hevc_ent_mv_t *mvLXCol, int X)
{
  const hevc_ent_job_t *j = gs.j;
  if (tc->pred_flag == HEVC_ENT_PF_INTRA)
    return 0;
  if (!(tc->pred_flag & HEVC_ENT_PF_L0))
    return check_mvset(mvLXCol, &tc->mv[1], X, refIdxLx, 1, tc->ref_idx1);
  if (tc->pred_flag == HEVC_ENT_PF_L0)
    return check_mvset(mvLXCol, &tc->mv[0], X, refIdxLx, 0, tc->ref_idx0);

  int check_diff = 0;
  for (int l = 0; l < 2 && !check_diff; l++) {
    for (int i = 0; i < j->rpl[l].nb_refs; i++) {
      if (j->rpl[l].list[i] > j->poc) { check_diff++; break; }
    }
  }
  if (!check_diff) {
    return (X == 0) ? check_mvset(mvLXCol, &tc->mv[0], X, refIdxLx, 0, tc->ref_idx0)
                    : check_mvset(mvLXCol, &tc->mv[1], X, refIdxLx, 1, tc->ref_idx1);
  } else {
    return (j->collocated_list == 1) ? check_mvset(mvLXCol, &tc->mv[0], X, refIdxLx, 0, tc->ref_idx0)
                                     : check_mvset(mvLXCol, &tc->mv[1], X, refIdxLx, 1, tc->ref_idx1);
  }
  return 0;
}

static hevc_ent_mvf_t fetch_col_mv16(int x16, int y16)
{
  int ctb16 = 1 << (gs.log2_ctb - 4);
  int w16   = gs.ctb_w * ctb16;
  int row16 = y16 - gs.ctb_y * ctb16;
  if (row16 >= 0 && row16 < ctb16)
    return ls_col_mvf[row16 * w16 + x16];
  hevc_ent_mvf_t tmp;
  uint64_t ea = gs.j->mv_col16_in_ea + (uint64_t)(y16 * w16 + x16) * sizeof(hevc_ent_mvf_t);
  const void *p = spu_dma_get_unaligned(ls_dma_scr, ea, sizeof(tmp), 1);
  memcpy(&tmp, p, sizeof(tmp));
  return tmp;
}

static int temporal_luma_mv(int x0, int y0, int nPbW, int nPbH, int refIdxLx, hevc_ent_mv_t *mvLXCol, int X)
{
  const hevc_ent_job_t *j = gs.j;
  if (!j->has_colocated_ref) {
    mvLXCol->x = 0; mvLXCol->y = 0;
    return 0;
  }
  int avail = 0;
  int x = x0 + nPbW, y = y0 + nPbH;
  if ((y0 >> gs.log2_ctb) == (y >> gs.log2_ctb) && y < gs.height && x < gs.width) {
    hevc_ent_mvf_t tc = fetch_col_mv16(x >> 4, y >> 4);
    avail = derive_temporal_col_mv(&tc, refIdxLx, mvLXCol, X);
  }
  if (!avail) {
    x = x0 + (nPbW >> 1);
    y = y0 + (nPbH >> 1);
    hevc_ent_mvf_t tc = fetch_col_mv16(x >> 4, y >> 4);
    avail = derive_temporal_col_mv(&tc, refIdxLx, mvLXCol, X);
  }
  return avail;
}

static void luma_mv_merge_mode(int x0, int y0, int nPbW, int nPbH,
                               int log2_cb_size, int part_idx, int merge_idx,
                               hevc_ent_mvf_t *out_mv)
{
  static const uint8_t l0_l1_cand_idx[12][2] = {
    {0,1},{1,0},{0,2},{2,0},{1,2},{2,1},{0,3},{3,0},{1,3},{3,1},{2,3},{3,2}
  };
  const hevc_ent_job_t *j = gs.j;
  int singleMCL = 0, nCS = 1 << log2_cb_size;
  int nPbW2 = nPbW, nPbH2 = nPbH;
  if (j->log2_parallel_merge_level > 2 && nCS == 8) {
    singleMCL = 1; x0 = gs.cu_x; y0 = gs.cu_y; nPbW = nCS; nPbH = nCS; part_idx = 0;
  }
  set_neighbour_available(x0, y0, nPbW, nPbH);

  hevc_ent_mvf_t cand[MRG_MAX_NUM_CANDS];
  int nb_cand = 0;
  int pm = gs.cu_part_mode;

  int xA1 = x0 - 1, yA1 = y0 + nPbH - 1;
  int xB1 = x0 + nPbW - 1, yB1 = y0 - 1;
  int xB0 = x0 + nPbW, yB0 = y0 - 1;
  int xA0 = x0 - 1, yA0 = y0 + nPbH;
  int xB2 = x0 - 1, yB2 = y0 - 1;

  const hevc_ent_mvf_t *mA1 = NULL;
  int avA1 = 0;
  if (gs.na_left &&
      !((!singleMCL && part_idx == 1 && (pm == PART_Nx2N || pm == PART_nLx2N || pm == PART_nRx2N)) ||
        is_diff_mer(xA1, yA1, x0, y0))) {
    mA1 = mvf_at(xA1 >> gs.log2_min_pu, yA1 >> gs.log2_min_pu);
    avA1 = (mA1->pred_flag != HEVC_ENT_PF_INTRA);
    if (avA1) {
      cand[nb_cand] = *mA1;
      if (merge_idx == 0) { goto done; }
      nb_cand++;
    }
  }

  const hevc_ent_mvf_t *mB1 = NULL;
  int avB1 = 0;
  if (gs.na_up &&
      !((!singleMCL && part_idx == 1 && (pm == PART_2NxN || pm == PART_2NxnU || pm == PART_2NxnD)) ||
        is_diff_mer(xB1, yB1, x0, y0))) {
    mB1 = mvf_at(xB1 >> gs.log2_min_pu, yB1 >> gs.log2_min_pu);
    avB1 = (mB1->pred_flag != HEVC_ENT_PF_INTRA);
    if (avB1 && !(avA1 && compare_mv_ref_idx(mB1, mA1))) {
      cand[nb_cand] = *mB1;
      if (merge_idx == nb_cand) { goto done; }
      nb_cand++;
    }
  }

  if (gs.na_ur_sap && xB0 < gs.width && z_scan_block_avail(x0, y0, xB0, yB0) &&
      !is_diff_mer(xB0, yB0, x0, y0)) {
    const hevc_ent_mvf_t *mB0 = mvf_at(xB0 >> gs.log2_min_pu, yB0 >> gs.log2_min_pu);
    if (mB0->pred_flag != HEVC_ENT_PF_INTRA && !(avB1 && compare_mv_ref_idx(mB0, mB1))) {
      cand[nb_cand] = *mB0;
      if (merge_idx == nb_cand) { goto done; }
      nb_cand++;
    }
  }

  if (gs.na_bl && yA0 < gs.height && z_scan_block_avail(x0, y0, xA0, yA0) &&
      !is_diff_mer(xA0, yA0, x0, y0)) {
    const hevc_ent_mvf_t *mA0 = mvf_at(xA0 >> gs.log2_min_pu, yA0 >> gs.log2_min_pu);
    if (mA0->pred_flag != HEVC_ENT_PF_INTRA && !(avA1 && compare_mv_ref_idx(mA0, mA1))) {
      cand[nb_cand] = *mA0;
      if (merge_idx == nb_cand) { goto done; }
      nb_cand++;
    }
  }

  if (gs.na_ul && !is_diff_mer(xB2, yB2, x0, y0)) {
    const hevc_ent_mvf_t *mB2 = mvf_at(xB2 >> gs.log2_min_pu, yB2 >> gs.log2_min_pu);
    if (mB2->pred_flag != HEVC_ENT_PF_INTRA &&
        !(avA1 && compare_mv_ref_idx(mB2, mA1)) &&
        !(avB1 && compare_mv_ref_idx(mB2, mB1)) && nb_cand != 4) {
      cand[nb_cand] = *mB2;
      if (merge_idx == nb_cand) { goto done; }
      nb_cand++;
    }
  }

  if (j->slice_temporal_mvp_enabled_flag && nb_cand < j->max_num_merge_cand) {
    hevc_ent_mv_t mv0 = {0,0}, mv1 = {0,0};
    int a0 = temporal_luma_mv(x0, y0, nPbW, nPbH, 0, &mv0, 0);
    int a1 = (j->slice_type == HEVC_ENT_SLICE_B) ? temporal_luma_mv(x0, y0, nPbW, nPbH, 0, &mv1, 1) : 0;
    if (a0 || a1) {
      cand[nb_cand].pred_flag = (int8_t)(a0 + (a1 << 1));
      cand[nb_cand].ref_idx0 = 0; cand[nb_cand].ref_idx1 = 0; cand[nb_cand].pad = 0;
      cand[nb_cand].mv[0] = mv0; cand[nb_cand].mv[1] = mv1;
      if (merge_idx == nb_cand) { goto done; }
      nb_cand++;
    }
  }

  int nb_orig = nb_cand;
  if (j->slice_type == HEVC_ENT_SLICE_B && nb_orig > 1 && nb_orig < j->max_num_merge_cand) {
    for (int ci = 0; nb_cand < j->max_num_merge_cand && ci < nb_orig * (nb_orig - 1); ci++) {
      const hevc_ent_mvf_t *l0c = &cand[l0_l1_cand_idx[ci][0]];
      const hevc_ent_mvf_t *l1c = &cand[l0_l1_cand_idx[ci][1]];
      if ((l0c->pred_flag & HEVC_ENT_PF_L0) && (l1c->pred_flag & HEVC_ENT_PF_L1) &&
          (j->rpl[0].list[l0c->ref_idx0] != j->rpl[1].list[l1c->ref_idx1] ||
           l0c->mv[0].x != l1c->mv[1].x || l0c->mv[0].y != l1c->mv[1].y)) {
        cand[nb_cand].ref_idx0  = l0c->ref_idx0;
        cand[nb_cand].ref_idx1  = l1c->ref_idx1;
        cand[nb_cand].pred_flag = HEVC_ENT_PF_BI;
        cand[nb_cand].pad       = 0;
        cand[nb_cand].mv[0]     = l0c->mv[0];
        cand[nb_cand].mv[1]     = l1c->mv[1];
        if (merge_idx == nb_cand) { goto done; }
        nb_cand++;
      }
    }
  }

  int nb_refs = (j->slice_type == HEVC_ENT_SLICE_P)
                ? j->rpl[0].nb_refs
                : ENT_MIN(j->rpl[0].nb_refs, j->rpl[1].nb_refs);
  int zero_idx = 0;
  while (nb_cand < j->max_num_merge_cand) {
    cand[nb_cand].pred_flag = (int8_t)(HEVC_ENT_PF_L0 + ((j->slice_type == HEVC_ENT_SLICE_B) << 1));
    cand[nb_cand].mv[0].x = cand[nb_cand].mv[0].y = 0;
    cand[nb_cand].mv[1].x = cand[nb_cand].mv[1].y = 0;
    int8_t ri = (int8_t)(zero_idx < nb_refs ? zero_idx : 0);
    cand[nb_cand].ref_idx0 = ri;
    cand[nb_cand].ref_idx1 = ri;
    cand[nb_cand].pad      = 0;
    if (merge_idx == nb_cand) { goto done; }
    nb_cand++;
    zero_idx++;
  }
done:
  *out_mv = cand[merge_idx];
  if (out_mv->pred_flag == HEVC_ENT_PF_BI && (nPbW2 + nPbH2) == 12)
    out_mv->pred_flag = HEVC_ENT_PF_L0;
}

static inline int mv_mp_mx_p(const hevc_ent_mvf_t *m, int pred_list, hevc_ent_mv_t *mv, int ref_curr, int ref_idx)
{
  if (m->pred_flag & (1 << pred_list)) {
    int ri = pred_list ? m->ref_idx1 : m->ref_idx0;
    if (gs.j->rpl[pred_list].list[ri] == gs.j->rpl[ref_curr].list[ref_idx]) {
      *mv = m->mv[pred_list];
      return 1;
    }
  }
  return 0;
}

static inline int mv_mp_mx_lt_p(const hevc_ent_mvf_t *m, int pred_list, hevc_ent_mv_t *mv, int ref_curr, int ref_idx)
{
  if (m->pred_flag & (1 << pred_list)) {
    int ri = pred_list ? m->ref_idx1 : m->ref_idx0;
    int cur_lt = gs.j->rpl[ref_curr].is_lt[ref_idx];
    int col_lt = gs.j->rpl[pred_list].is_lt[ri];
    if (col_lt == cur_lt) {
      *mv = m->mv[pred_list];
      if (!cur_lt) {
        int ref_pic_e = gs.j->rpl[pred_list].list[ri];
        int ref_pic_c = gs.j->rpl[ref_curr].list[ref_idx];
        if (ref_pic_e != ref_pic_c) {
          int pd = gs.j->poc - ref_pic_e;
          if (!pd) pd = 1;
          mv_scale(mv, mv, pd, gs.j->poc - ref_pic_c);
        }
      }
      return 1;
    }
  }
  return 0;
}

static void luma_mv_mvp_mode_lx(int x0, int y0, int nPbW, int nPbH,
                                hevc_ent_mvf_t *mv, int mvp_lx_flag, int LX)
{
  const hevc_ent_job_t *j = gs.j;
  int ref_curr = LX;
  int ref_idx  = LX ? mv->ref_idx1 : mv->ref_idx0;
  int p0 = LX, p1 = !LX;
  hevc_ent_mv_t mxA = {0,0}, mxB = {0,0};
  int avA = 1, avB = 1, scaledA = 0;

  int xA0 = x0 - 1, yA0 = y0 + nPbH;
  const hevc_ent_mvf_t *mA0 = NULL;
  if (gs.na_bl && yA0 < gs.height && z_scan_block_avail(x0, y0, xA0, yA0)) {
    const hevc_ent_mvf_t *t = mvf_at(xA0 >> gs.log2_min_pu, yA0 >> gs.log2_min_pu);
    if (t->pred_flag != HEVC_ENT_PF_INTRA) mA0 = t;
  }
  int xA1 = x0 - 1, yA1 = y0 + nPbH - 1;
  const hevc_ent_mvf_t *mA1 = NULL;
  if (gs.na_left) {
    const hevc_ent_mvf_t *t = mvf_at(xA1 >> gs.log2_min_pu, yA1 >> gs.log2_min_pu);
    if (t->pred_flag != HEVC_ENT_PF_INTRA) mA1 = t;
  }

  if (mA0 || mA1) scaledA = 1;
  if (mA0) {
    if (mv_mp_mx_p(mA0, p0, &mxA, ref_curr, ref_idx)) goto b_cand;
    if (mv_mp_mx_p(mA0, p1, &mxA, ref_curr, ref_idx)) goto b_cand;
  }
  if (mA1) {
    if (mv_mp_mx_p(mA1, p0, &mxA, ref_curr, ref_idx)) goto b_cand;
    if (mv_mp_mx_p(mA1, p1, &mxA, ref_curr, ref_idx)) goto b_cand;
  }
  if (mA0) {
    if (mv_mp_mx_lt_p(mA0, p0, &mxA, ref_curr, ref_idx)) goto b_cand;
    if (mv_mp_mx_lt_p(mA0, p1, &mxA, ref_curr, ref_idx)) goto b_cand;
  }
  if (mA1) {
    if (mv_mp_mx_lt_p(mA1, p0, &mxA, ref_curr, ref_idx)) goto b_cand;
    if (mv_mp_mx_lt_p(mA1, p1, &mxA, ref_curr, ref_idx)) goto b_cand;
  }
  avA = 0;

b_cand:;
  int xB0 = x0 + nPbW, yB0 = y0 - 1;
  const hevc_ent_mvf_t *mB0 = NULL;
  if (gs.na_ur_sap && xB0 < gs.width && z_scan_block_avail(x0, y0, xB0, yB0)) {
    const hevc_ent_mvf_t *t = mvf_at(xB0 >> gs.log2_min_pu, yB0 >> gs.log2_min_pu);
    if (t->pred_flag != HEVC_ENT_PF_INTRA) mB0 = t;
  }
  int xB1 = x0 + nPbW - 1, yB1 = y0 - 1;
  const hevc_ent_mvf_t *mB1 = NULL;
  if (gs.na_up) {
    const hevc_ent_mvf_t *t = mvf_at(xB1 >> gs.log2_min_pu, yB1 >> gs.log2_min_pu);
    if (t->pred_flag != HEVC_ENT_PF_INTRA) mB1 = t;
  }
  int xB2 = x0 - 1, yB2 = y0 - 1;
  const hevc_ent_mvf_t *mB2 = NULL;
  if (gs.na_ul) {
    const hevc_ent_mvf_t *t = mvf_at(xB2 >> gs.log2_min_pu, yB2 >> gs.log2_min_pu);
    if (t->pred_flag != HEVC_ENT_PF_INTRA) mB2 = t;
  }

  if (mB0) {
    if (mv_mp_mx_p(mB0, p0, &mxB, ref_curr, ref_idx)) goto scalef;
    if (mv_mp_mx_p(mB0, p1, &mxB, ref_curr, ref_idx)) goto scalef;
  }
  if (mB1) {
    if (mv_mp_mx_p(mB1, p0, &mxB, ref_curr, ref_idx)) goto scalef;
    if (mv_mp_mx_p(mB1, p1, &mxB, ref_curr, ref_idx)) goto scalef;
  }
  if (mB2) {
    if (mv_mp_mx_p(mB2, p0, &mxB, ref_curr, ref_idx)) goto scalef;
    if (mv_mp_mx_p(mB2, p1, &mxB, ref_curr, ref_idx)) goto scalef;
  }
  avB = 0;

scalef:
  if (!scaledA) {
    if (avB) { avA = 1; mxA = mxB; }
    avB = 0;
    if (mB0) {
      avB = mv_mp_mx_lt_p(mB0, p0, &mxB, ref_curr, ref_idx);
      if (!avB) avB = mv_mp_mx_lt_p(mB0, p1, &mxB, ref_curr, ref_idx);
    }
    if (mB1 && !avB) {
      avB = mv_mp_mx_lt_p(mB1, p0, &mxB, ref_curr, ref_idx);
      if (!avB) avB = mv_mp_mx_lt_p(mB1, p1, &mxB, ref_curr, ref_idx);
    }
    if (mB2 && !avB) {
      avB = mv_mp_mx_lt_p(mB2, p0, &mxB, ref_curr, ref_idx);
      if (!avB) avB = mv_mp_mx_lt_p(mB2, p1, &mxB, ref_curr, ref_idx);
    }
  }

  hevc_ent_mv_t mvpcand[2] = { {0,0}, {0,0} };
  int num = 0;
  if (avA) mvpcand[num++] = mxA;
  if (avB && (!avA || mxA.x != mxB.x || mxA.y != mxB.y))
    mvpcand[num++] = mxB;
  if (num < 2 && j->slice_temporal_mvp_enabled_flag && mvp_lx_flag == num) {
    hevc_ent_mv_t mcol;
    if (temporal_luma_mv(x0, y0, nPbW, nPbH, ref_idx, &mcol, LX))
      mvpcand[num++] = mcol;
  }
  mv->mv[LX] = mvpcand[mvp_lx_flag];
}

/* ---------- Deblocking Boundary Strengths ---------- */

static int boundary_strength(const hevc_ent_mvf_t *curr, const hevc_ent_mvf_t *neigh)
{
  if (curr->pred_flag == HEVC_ENT_PF_BI && neigh->pred_flag == HEVC_ENT_PF_BI) {
    const int32_t *r0 = gs.j->rpl[0].list, *r1 = gs.j->rpl[1].list;
    if (r0[curr->ref_idx0] == r1[curr->ref_idx1]) {
      if (r0[neigh->ref_idx0] == r0[curr->ref_idx0] && r1[neigh->ref_idx1] == r1[curr->ref_idx1]) {
        return (ENT_ABS(neigh->mv[0].x - curr->mv[0].x) >= 4 || ENT_ABS(neigh->mv[0].y - curr->mv[0].y) >= 4 ||
                ENT_ABS(neigh->mv[1].x - curr->mv[1].x) >= 4 || ENT_ABS(neigh->mv[1].y - curr->mv[1].y) >= 4) &&
               (ENT_ABS(neigh->mv[1].x - curr->mv[0].x) >= 4 || ENT_ABS(neigh->mv[1].y - curr->mv[0].y) >= 4 ||
                ENT_ABS(neigh->mv[0].x - curr->mv[1].x) >= 4 || ENT_ABS(neigh->mv[0].y - curr->mv[1].y) >= 4);
      }
      return 1;
    } else if (r0[neigh->ref_idx0] == r0[curr->ref_idx0] && r1[neigh->ref_idx1] == r1[curr->ref_idx1]) {
      return ENT_ABS(neigh->mv[0].x - curr->mv[0].x) >= 4 || ENT_ABS(neigh->mv[0].y - curr->mv[0].y) >= 4 ||
             ENT_ABS(neigh->mv[1].x - curr->mv[1].x) >= 4 || ENT_ABS(neigh->mv[1].y - curr->mv[1].y) >= 4;
    } else if (r1[neigh->ref_idx1] == r0[curr->ref_idx0] && r0[neigh->ref_idx0] == r1[curr->ref_idx1]) {
      return ENT_ABS(neigh->mv[1].x - curr->mv[0].x) >= 4 || ENT_ABS(neigh->mv[1].y - curr->mv[0].y) >= 4 ||
             ENT_ABS(neigh->mv[0].x - curr->mv[1].x) >= 4 || ENT_ABS(neigh->mv[0].y - curr->mv[1].y) >= 4;
    }
    return 1;
  } else if (curr->pred_flag != HEVC_ENT_PF_BI && neigh->pred_flag != HEVC_ENT_PF_BI) {
    hevc_ent_mv_t A, B;
    int ref_A, ref_B;
    if (curr->pred_flag & 1) { A = curr->mv[0]; ref_A = gs.j->rpl[0].list[curr->ref_idx0]; }
    else                     { A = curr->mv[1]; ref_A = gs.j->rpl[1].list[curr->ref_idx1]; }
    if (neigh->pred_flag & 1){ B = neigh->mv[0]; ref_B = gs.j->rpl[0].list[neigh->ref_idx0]; }
    else                     { B = neigh->mv[1]; ref_B = gs.j->rpl[1].list[neigh->ref_idx1]; }
    if (ref_A == ref_B)
      return ENT_ABS(A.x - B.x) >= 4 || ENT_ABS(A.y - B.y) >= 4;
    return 1;
  }
  return 1;
}

static void __attribute__((optimize("O2")))
deblocking_boundary_strengths(int x0, int y0, int log2_tr_sz)
{
  const uint32_t tp0 = ent_prof_ticks();
  int tr_sz = 1 << log2_tr_sz;
  int l2pu = gs.log2_min_pu, l2tu = gs.log2_min_tb;
  int xctb_pu = gs.x_ctb >> l2pu, yctb_pu = gs.y_ctb >> l2pu;
  int xctb_tu = gs.x_ctb >> l2tu, yctb_tu = gs.y_ctb >> l2tu;
  int lx0_pu = (x0 >> l2pu) - xctb_pu, ly0_pu = (y0 >> l2pu) - yctb_pu;
  int is_intra = (ls_ctb_mvf[ly0_pu][lx0_pu].pred_flag == HEVC_ENT_PF_INTRA);

  if (y0 > 0 && !(y0 & 7)) {
    int y_bs = (y0 - gs.y_ctb) >> 2;
    if (is_intra) {
      fill_u8_span(&ls_row_hbs[y_bs][x0 >> 2], 2, tr_sz >> 2);
    } else {
      int yq_pu = y0 >> l2pu, yp_pu = (y0 - 1) >> l2pu;
      int yq_tu = y0 >> l2tu, yp_tu = (y0 - 1) >> l2tu;
      const hevc_ent_mvf_t *curr_row = ls_ctb_mvf[yq_pu - yctb_pu];
      const hevc_ent_mvf_t *top_row  = (yp_pu < yctb_pu) ? ls_top_mvf : ls_ctb_mvf[yp_pu - yctb_pu];
      int top_x_off = (yp_pu < yctb_pu) ? 0 : xctb_pu;
      const uint8_t *curr_cbf = ls_ctb_cbf[yq_tu - yctb_tu];
      const uint8_t *top_cbf  = (yp_tu < yctb_tu) ? ls_top_cbf : ls_ctb_cbf[yp_tu - yctb_tu];
      int top_xt_off = (yp_tu < yctb_tu) ? 0 : xctb_tu;
      uint8_t *dst_hbs = ls_row_hbs[y_bs];
      for (int i = 0; i < tr_sz; i += 4) {
        int px = x0 + i;
        int x_pu = px >> l2pu, x_tu = px >> l2tu;
        const hevc_ent_mvf_t *curr = &curr_row[x_pu - xctb_pu];
        const hevc_ent_mvf_t *top  = &top_row[x_pu - top_x_off];
        int bs;
        if (top->pred_flag == HEVC_ENT_PF_INTRA) bs = 2;
        else if (curr_cbf[x_tu - xctb_tu] || top_cbf[x_tu - top_xt_off]) bs = 1;
        else bs = boundary_strength(curr, top);
        dst_hbs[px >> 2] = (uint8_t)bs;
      }
    }
  }
  if (x0 > 0 && !(x0 & 7)) {
    int x_bs = x0 >> 2;
    int y_bs0 = (y0 - gs.y_ctb) >> 2;
    if (is_intra) {
      int n = tr_sz >> 2;
      for (int k = 0; k < n; k++)
        ls_row_vbs[y_bs0 + k][x_bs] = 2;
    } else {
      int xq_pu = x0 >> l2pu, xp_pu = (x0 - 1) >> l2pu;
      int xq_tu = x0 >> l2tu, xp_tu = (x0 - 1) >> l2tu;
      int lx_c = xq_pu - xctb_pu, lx_l = xp_pu - xctb_pu;
      int lxt_c = xq_tu - xctb_tu, lxt_l = xp_tu - xctb_tu;
      int left_outside_pu = (lx_l < 0), left_outside_tu = (lxt_l < 0);
      for (int i = 0; i < tr_sz; i += 4) {
        int py = y0 + i;
        int ly_pu = (py >> l2pu) - yctb_pu;
        int ly_tu = (py >> l2tu) - yctb_tu;
        const hevc_ent_mvf_t *curr = &ls_ctb_mvf[ly_pu][lx_c];
        const hevc_ent_mvf_t *left = left_outside_pu ? &ls_left_mvf[ly_pu] : &ls_ctb_mvf[ly_pu][lx_l];
        int bs;
        if (left->pred_flag == HEVC_ENT_PF_INTRA) bs = 2;
        else if (ls_ctb_cbf[ly_tu][lxt_c] || (left_outside_tu ? ls_left_cbf[ly_tu] : ls_ctb_cbf[ly_tu][lxt_l])) bs = 1;
        else bs = boundary_strength(curr, left);
        ls_row_vbs[y_bs0 + (i >> 2)][x_bs] = (uint8_t)bs;
      }
    }
  }
  if (log2_tr_sz > l2pu && !is_intra && gs.cu_part_mode != PART_2Nx2N) {
    for (int j = 8; j < tr_sz; j += 8) {
      int lyp = ((y0 + j - 1) >> l2pu) - yctb_pu;
      int lyq = ((y0 + j) >> l2pu) - yctb_pu;
      int y_bs = ((y0 + j) - gs.y_ctb) >> 2;
      for (int i = 0; i < tr_sz; i += 4) {
        int lx = ((x0 + i) >> l2pu) - xctb_pu;
        ls_row_hbs[y_bs][(x0 + i) >> 2] = (uint8_t)boundary_strength(&ls_ctb_mvf[lyq][lx], &ls_ctb_mvf[lyp][lx]);
      }
    }
    for (int j = 0; j < tr_sz; j += 4) {
      int ly = ((y0 + j) >> l2pu) - yctb_pu;
      int y_bs = ((y0 + j) - gs.y_ctb) >> 2;
      for (int i = 8; i < tr_sz; i += 8) {
        int lxp = ((x0 + i - 1) >> l2pu) - xctb_pu;
        int lxq = ((x0 + i) >> l2pu) - xctb_pu;
        ls_row_vbs[y_bs][(x0 + i) >> 2] = (uint8_t)boundary_strength(&ls_ctb_mvf[ly][lxq], &ls_ctb_mvf[ly][lxp]);
      }
    }
  }
  ent_tk_bs += tp0 - ent_prof_ticks();
}

/* ---------- HEVC CABAC Syntax Elements ---------- */

static inline __attribute__((always_inline)) int ent_sao_merge_flag_decode_r(int32_t *p_low, int32_t *p_range)
{
  return RC_CABAC_R(p_low, p_range, SAO_MERGE_FLAG_OFFSET);
}
static inline __attribute__((always_inline)) int ent_sao_type_idx_decode_r(int32_t *p_low, int32_t *p_range)
{
  if (!RC_CABAC_R(p_low, p_range, SAO_TYPE_IDX_OFFSET)) return 0;
  return RC_BYPASS_R(p_low, p_range) ? HEVC_SAO_EDGE : HEVC_SAO_BAND;
}
static inline __attribute__((always_inline)) int ent_sao_band_pos_decode_r(int32_t *p_low, int32_t *p_range)
{
  return (int)RC_BYPASS_BITS_R(p_low, p_range, 5);
}
static inline __attribute__((always_inline)) int ent_sao_offset_abs_decode_r(int32_t *p_low, int32_t *p_range, int bd)
{
  int i = 0, len = (1 << (ENT_MIN(bd, 10) - 5)) - 1;
  while (i < len && RC_BYPASS_R(p_low, p_range)) i++;
  return i;
}
static inline __attribute__((always_inline)) int ent_sao_eo_class_decode_r(int32_t *p_low, int32_t *p_range)
{
  return (int)RC_BYPASS_BITS_R(p_low, p_range, 2);
}

static inline __attribute__((always_inline)) int ent_skip_flag_decode_r(int32_t *p_low, int32_t *p_range,
                                                                        int x0b, int y0b, int x_cb, int y_cb)
{
  int inc = 0;
  if (gs.ctb_left_flag || x0b) inc  = !!skip_at_cb(x_cb - 1, y_cb);
  if (gs.ctb_up_flag   || y0b) inc += !!skip_at_cb(x_cb, y_cb - 1);
  return RC_CABAC_R(p_low, p_range, SKIP_FLAG_OFFSET + inc);
}

static inline __attribute__((always_inline)) int ent_cu_qp_delta_abs_r(int32_t *p_low, int32_t *p_range)
{
  int pfx = 0, sfx = 0, inc = 0;
  while (pfx < 5 && RC_CABAC_R(p_low, p_range, CU_QP_DELTA_OFFSET + inc)) { pfx++; inc = 1; }
  if (pfx >= 5) {
    int k = 0;
    while (k < 7 && RC_BYPASS_R(p_low, p_range)) { sfx += 1 << k; k++; }
    if (k == 7) return -1;
    if (k > 0) sfx += (int)RC_BYPASS_BITS_R(p_low, p_range, k);
  }
  return pfx + sfx;
}

static inline __attribute__((always_inline)) int ent_cu_chroma_qp_offset_idx_r(int32_t *p_low, int32_t *p_range, int len_m1)
{
  int cmax = ENT_MAX(5, len_m1), i = 0;
  while (i < cmax && RC_CABAC_R(p_low, p_range, CU_CHROMA_QP_OFFSET_IDX_OFFSET)) i++;
  return i;
}

static inline int ent_split_cu_flag_decode(int cb_depth, int x0, int y0)
{
  int inc = 0, dl = 0, dt = 0;
  int x0b = (int)ent_zero_extend((uint32_t)x0, (uint32_t)gs.log2_ctb);
  int y0b = (int)ent_zero_extend((uint32_t)y0, (uint32_t)gs.log2_ctb);
  int x_cb = x0 >> gs.log2_min_cb;
  int y_cb = y0 >> gs.log2_min_cb;
  if (gs.ctb_left_flag || x0b) dl = ctd_at_cb(x_cb - 1, y_cb);
  if (gs.ctb_up_flag   || y0b) dt = ctd_at_cb(x_cb, y_cb - 1);
  inc += (dl > cb_depth);
  inc += (dt > cb_depth);
  return GET_CABAC(SPLIT_CODING_UNIT_FLAG_OFFSET + inc);
}

static inline __attribute__((always_inline)) int ent_part_mode_decode_r(int32_t *p_low, int32_t *p_range, int log2_cb_size)
{
  if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET))
    return PART_2Nx2N;
  if (log2_cb_size == gs.log2_min_cb) {
    if (gs.cu_pred_mode == MODE_INTRA) return PART_NxN;
    if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 1)) return PART_2NxN;
    if (log2_cb_size == 3) return PART_Nx2N;
    if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 2)) return PART_Nx2N;
    return PART_NxN;
  }
  if (!gs.j->amp_enabled) {
    return RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 1) ? PART_2NxN : PART_Nx2N;
  }
  if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 1)) {
    if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 3)) return PART_2NxN;
    return RC_BYPASS_R(p_low, p_range) ? PART_2NxnD : PART_2NxnU;
  }
  if (RC_CABAC_R(p_low, p_range, PART_MODE_OFFSET + 3)) return PART_Nx2N;
  return RC_BYPASS_R(p_low, p_range) ? PART_nRx2N : PART_nLx2N;
}

static inline __attribute__((always_inline)) int ent_mpm_idx_decode_r(int32_t *p_low, int32_t *p_range)
{
  int i = 0;
  while (i < 2 && RC_BYPASS_R(p_low, p_range)) i++;
  return i;
}

static inline __attribute__((always_inline)) int ent_rem_intra_luma_pred_mode_decode_r(int32_t *p_low, int32_t *p_range)
{
  return (int)RC_BYPASS_BITS_R(p_low, p_range, 5);
}

static inline __attribute__((always_inline)) int ent_intra_chroma_pred_mode_decode_r(int32_t *p_low, int32_t *p_range)
{
  if (!RC_CABAC_R(p_low, p_range, INTRA_CHROMA_PRED_MODE_OFFSET)) return 4;
  return (int)RC_BYPASS_BITS_R(p_low, p_range, 2);
}

static inline __attribute__((always_inline)) int ent_merge_idx_decode_r(int32_t *p_low, int32_t *p_range)
{
  int i = RC_CABAC_R(p_low, p_range, MERGE_IDX_OFFSET);
  if (i != 0) {
    while (i < (int)gs.j->max_num_merge_cand - 1 && RC_BYPASS_R(p_low, p_range))
      i++;
  }
  return i;
}

static inline __attribute__((always_inline)) int ent_inter_pred_idc_decode_r(int32_t *p_low, int32_t *p_range, int nPbW, int nPbH)
{
  if (nPbW + nPbH == 12) return RC_CABAC_R(p_low, p_range, INTER_PRED_IDC_OFFSET + 4);
  if (RC_CABAC_R(p_low, p_range, INTER_PRED_IDC_OFFSET + gs.ct_depth)) return PRED_BI;
  return RC_CABAC_R(p_low, p_range, INTER_PRED_IDC_OFFSET + 4);
}

static inline __attribute__((always_inline)) int ent_ref_idx_lx_decode_r(int32_t *p_low, int32_t *p_range, int nb_refs)
{
  int i = 0, max = nb_refs - 1, max_ctx = ENT_MIN(max, 2);
  while (i < max_ctx && RC_CABAC_R(p_low, p_range, REF_IDX_L0_OFFSET + i)) i++;
  if (i == 2) {
    while (i < max && RC_BYPASS_R(p_low, p_range)) i++;
  }
  return i;
}

static int ent_mvd_decode_reg(int32_t * __restrict__ p_low, int32_t rc_range)
{
  int ret = 2, k = 1;
  while (k < 31 && get_cabac_bypass_reg(p_low, rc_range)) { ret += 1 << k; k++; }
  if (k == 31) return 0;
  if (k > 0) ret += (int)get_cabac_bypass_bits_reg(p_low, rc_range, k);
  return get_cabac_bypass_sign_reg(p_low, rc_range, -ret);
}

static void __attribute__((noinline))
ent_mvd_coding_r(int32_t * __restrict__ p_low, int32_t * __restrict__ p_range)
{
  int32_t ml = *p_low, mr = *p_range;
  int x = get_cabac_reg(&ml, &mr, &gs.cabac_state[ABS_MVD_GREATER0_FLAG_OFFSET]);
  int y = get_cabac_reg(&ml, &mr, &gs.cabac_state[ABS_MVD_GREATER0_FLAG_OFFSET]);
  if (x) x += get_cabac_reg(&ml, &mr, &gs.cabac_state[ABS_MVD_GREATER1_FLAG_OFFSET + 1]);
  if (y) y += get_cabac_reg(&ml, &mr, &gs.cabac_state[ABS_MVD_GREATER1_FLAG_OFFSET + 1]);
  gs.mvd_x = (x == 2) ? (int16_t)ent_mvd_decode_reg(&ml, mr) : (x == 1 ? (int16_t)get_cabac_bypass_sign_reg(&ml, mr, -1) : 0);
  gs.mvd_y = (y == 2) ? (int16_t)ent_mvd_decode_reg(&ml, mr) : (y == 1 ? (int16_t)get_cabac_bypass_sign_reg(&ml, mr, -1) : 0);
  *p_low   = ml;
  *p_range = mr;
}

/* ---------- Emit Intra Prediction Op & Residual Coding ---------- */

static void ent_emit_intra_pred(int x0, int y0, int log2_size, int c_idx)
{
  int hshift = c_idx ? 1 : 0;
  int vshift = c_idx ? 1 : 0;
  int size   = 1 << log2_size;
  int size_h = size << hshift;
  int size_v = size << vshift;
  int tbs_h  = size_h >> gs.log2_min_tb;
  int tbs_v  = size_v >> gs.log2_min_tb;
  int x_tb   = (x0 >> gs.log2_min_tb) & gs.tb_mask;
  int y_tb   = (y0 >> gs.log2_min_tb) & gs.tb_mask;
  int spin   = c_idx && !tbs_v && ((2 * y0) & (1 << gs.log2_min_tb));
  int16_t cur_addr = min_tb_addr_zs_ctb(x_tb, y_tb);
  int cand_bl = gs.na_bl && cur_addr > min_tb_addr_zs_ctb(x_tb - 1, (y_tb + tbs_v + spin) & gs.tb_mask);
  int cand_ur = gs.na_ur && !spin && cur_addr > min_tb_addr_zs_ctb((x_tb + tbs_h) & gs.tb_mask, y_tb - 1);
  int bl_sz   = (ENT_MIN(y0 + 2 * size_v, gs.height) - (y0 + size_v)) >> vshift;
  int tr_sz   = (ENT_MIN(x0 + 2 * size_h, gs.width)  - (x0 + size_h)) >> hshift;

  hevc_rec_intra_t in;
  in.op        = HEVC_REC_OP_INTRA;
  in.c_idx     = (uint8_t)c_idx;
  in.x0        = (uint8_t)((x0 - gs.x_ctb) >> hshift);
  in.y0        = (uint8_t)((y0 - gs.y_ctb) >> vshift);
  in.log2_sz   = (uint8_t)log2_size;
  in.mode      = (uint8_t)(c_idx ? gs.tu_intra_mode_c : gs.tu_intra_mode);
  in.cand_mask = (uint8_t)((gs.na_left ? 1 : 0) |
                           (gs.na_up   ? 2 : 0) |
                           (gs.na_ul   ? 4 : 0) |
                           (cand_bl    ? 8 : 0) |
                           (cand_ur    ? 16 : 0));
  in.pad       = 0;
  in.bl_size   = (uint16_t)(bl_sz > 0 ? bl_sz : 0);
  in.tr_size   = (uint16_t)(tr_sz > 0 ? tr_sz : 0);
  ent_rec_append(&in, sizeof(in));
}

static inline __attribute__((always_inline)) int32_t
ent_read_coeff_rem_reg(int32_t * __restrict__ p_low, int32_t rc_range, int base_lvl,
                       int *rice, int *rice_init, int sb_type, int persistent_rice)
{
  int pfx = 0, sfx = 0, rem = 0;
  int r = *rice;
  uint32_t ulow = (uint32_t)*p_low, ur = (uint32_t)rc_range;
  if (__builtin_expect(r <= 4 && (ulow & 0xFFu) != 0u, 1)) {
    /* look at the next 8 bypass bins once: prefix ones, terminator and the r suffix bins */
    uint32_t q8  = ent_byp_peek_n(ulow, ur, 8);
    uint32_t inv = (~q8) & 0xFFu;
    int ones = inv ? __builtin_clz(inv << 24) : 8;
    int used_n = ones + 1 + r;
    if (ones < 4 && used_n <= 8) {
      uint32_t used = q8 >> (8 - used_n);
      pfx = ones;
      sfx = (int)(used & ((1u << r) - 1u));
      *p_low = ent_byp_skip_n(ulow, ur, used, used_n);
      rem = (pfx << r) + sfx;
      goto rem_done;
    }
  }
  while (pfx < 31 && get_cabac_bypass_reg(p_low, rc_range)) pfx++;
  if (pfx < 3) {
    if (r > 0) sfx = (int)get_cabac_bypass_bits_reg(p_low, rc_range, r);
    rem = (pfx << r) + sfx;
  } else if (pfx < 31 && (pfx - 3 + r) <= 22) {
    int bits = pfx - 3 + r;
    if (bits > 0) sfx = (int)get_cabac_bypass_bits_reg(p_low, rc_range, bits);
    rem = (((1 << (pfx - 3)) + 2) << r) + sfx;
  }
rem_done:;
  int32_t lvl = base_lvl + rem;
  if (lvl > (3 << r))
    *rice = persistent_rice ? (r + 1) : ENT_MIN(r + 1, 4);
  if (persistent_rice && !*rice_init) {
    int rinit = gs.stat_coeff[sb_type] / 4;
    if (rem >= (3 << rinit)) gs.stat_coeff[sb_type]++;
    else if (2 * rem < (1 << rinit) && gs.stat_coeff[sb_type] > 0) gs.stat_coeff[sb_type]--;
    *rice_init = 1;
  }
  return lvl;
}

static void __attribute__((optimize("O3")))
ent_residual_coding(int x0, int y0, int log2_tr_sz, enum ScanType scan_idx, int c_idx)
{
  const uint32_t tp0 = ent_prof_ticks();
  int32_t rc_low   = ent_low;
  int32_t rc_range = ent_range;
  static const uint8_t level_scale[6] = { 40, 45, 51, 57, 64, 72 };
  static const int qp_c[14] = { 29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37 };
  static const uint8_t rem6[76] = {
    0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5,
    0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5,
    0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3
  };
  static const uint8_t div6[76] = {
    0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2,2, 3,3,3,3,3,3,
    4,4,4,4,4,4, 5,5,5,5,5,5, 6,6,6,6,6,6, 7,7,7,7,7,7,
    8,8,8,8,8,8, 9,9,9,9,9,9, 10,10,10,10,10,10, 11,11,11,11,11,11, 12,12,12,12
  };
  const hevc_ent_job_t *j = gs.j;
  int tr_sz = 1 << log2_tr_sz;
  int tskip = 0;
  int erdpcm = 0, erdpcm_dir = 0;
  int qp = 0, shift = 0, add = 0, scale = 0, dc_scale = 16;
  const uint8_t *scale_mat = NULL;
  int pred_intra = (c_idx == 0) ? gs.tu_intra_mode : gs.tu_intra_mode_c;

  if (!gs.cu_tq_bypass) {
    if (j->transform_skip_enabled_flag && log2_tr_sz <= (int)j->log2_max_transform_skip_block_size)
      tskip = RC_CABAC(TRANSFORM_SKIP_FLAG_OFFSET + (c_idx ? 1 : 0));
    if (c_idx == 0) {
      qp = gs.qp_y + gs.qp_bd_offset;
    } else {
      int off = (c_idx == 1) ? (j->pps_cb_qp_offset + j->slice_cb_qp_offset + gs.tu_qp_offset_cb)
                             : (j->pps_cr_qp_offset + j->slice_cr_qp_offset + gs.tu_qp_offset_cr);
      int qp_i = (int)ent_clip3(gs.qp_y + off, -gs.qp_bd_offset, 57);
      if (j->chroma_format_idc == 1)
        qp = (qp_i < 30) ? qp_i : ((qp_i > 43) ? (qp_i - 6) : qp_c[qp_i - 30]);
      else
        qp = (qp_i > 51) ? 51 : qp_i;
      qp += gs.qp_bd_offset;
    }
    shift = gs.bit_depth + log2_tr_sz - 5;
    add   = 1 << (shift - 1);
    scale = level_scale[rem6[qp]] << div6[qp];
    if (j->scaling_list_enabled && !(tskip && log2_tr_sz > 2)) {
      int mid = (gs.cu_pred_mode != MODE_INTRA) ? 1 : 0;
      mid = 3 * mid + c_idx;
      scale_mat = ls_sl.sl[log2_tr_sz - 2][mid];
      if (log2_tr_sz >= 4) dc_scale = ls_sl.sl_dc[log2_tr_sz - 4][mid];
    }
  }

  if (gs.cu_pred_mode == MODE_INTER && j->explicit_rdpcm_enabled && (tskip || gs.cu_tq_bypass)) {
    erdpcm = RC_CABAC(EXPLICIT_RDPCM_FLAG_OFFSET + (c_idx ? 1 : 0));
    if (erdpcm)
      erdpcm_dir = RC_CABAC(EXPLICIT_RDPCM_DIR_FLAG_OFFSET + (c_idx ? 1 : 0));
  }

  int last_x = 0, last_y = 0;
  {
    int i = 0, max_p = (log2_tr_sz << 1) - 1;
    int coff = !c_idx ? (3 * (log2_tr_sz - 2) + ((log2_tr_sz - 1) >> 2)) : 15;
    int csh  = !c_idx ? ((log2_tr_sz + 1) >> 2) : (log2_tr_sz - 2);
    while (i < max_p && RC_CABAC(LAST_SIGNIFICANT_COEFF_X_PREFIX_OFFSET + (i >> csh) + coff)) i++;
    last_x = i;
    i = 0;
    while (i < max_p && RC_CABAC(LAST_SIGNIFICANT_COEFF_Y_PREFIX_OFFSET + (i >> csh) + coff)) i++;
    last_y = i;
  }
  if (last_x > 3) {
    int len = (last_x >> 1) - 1;
    int sfx = (int)get_cabac_bypass_bits_reg(&rc_low, rc_range, len);
    last_x = (1 << len) * (2 + (last_x & 1)) + sfx;
  }
  if (last_y > 3) {
    int len = (last_y >> 1) - 1;
    int sfx = (int)get_cabac_bypass_bits_reg(&rc_low, rc_range, len);
    last_y = (1 << len) * (2 + (last_y & 1)) + sfx;
  }
  if (scan_idx == SCAN_VERT) ENT_SWAP(int, last_x, last_y);

  const uint8_t *sx_cg, *sy_cg, *sx_off, *sy_off;
  int num_coeff;
  int x_cg_last = last_x >> 2, y_cg_last = last_y >> 2;
  if (scan_idx == SCAN_DIAG) {
    sx_off = ent_diag_scan4x4_x; sy_off = ent_diag_scan4x4_y;
    num_coeff = ent_diag_scan4x4_inv[last_y & 3][last_x & 3];
    if (tr_sz == 4) { sx_cg = ent_scan_1x1; sy_cg = ent_scan_1x1; }
    else if (tr_sz == 8) { num_coeff += ent_diag_scan2x2_inv[y_cg_last][x_cg_last] << 4; sx_cg = ent_diag_scan2x2_x; sy_cg = ent_diag_scan2x2_y; }
    else if (tr_sz == 16) { num_coeff += ent_diag_scan4x4_inv[y_cg_last][x_cg_last] << 4; sx_cg = ent_diag_scan4x4_x; sy_cg = ent_diag_scan4x4_y; }
    else { num_coeff += ent_diag_scan8x8_inv[y_cg_last][x_cg_last] << 4; sx_cg = ent_diag_scan8x8_x; sy_cg = ent_diag_scan8x8_y; }
  } else if (scan_idx == SCAN_HORIZ) {
    sx_cg = ent_horiz_scan2x2_x; sy_cg = ent_horiz_scan2x2_y;
    sx_off = ent_horiz_scan4x4_x; sy_off = ent_horiz_scan4x4_y;
    num_coeff = ent_horiz_scan8x8_inv[last_y][last_x];
  } else {
    sx_cg = ent_horiz_scan2x2_y; sy_cg = ent_horiz_scan2x2_x;
    sx_off = ent_horiz_scan4x4_y; sy_off = ent_horiz_scan4x4_x;
    num_coeff = ent_horiz_scan8x8_inv[last_x][last_y];
  }
  num_coeff++;
  int num_last_sub = (num_coeff - 1) >> 4;
  uint8_t cg_row[9] = { 0 };
  int greater1_ctx = 1;
  int n_sp = 0;
  int max_yc = 0;

  const int use_fast_dq = (!gs.cu_tq_bypass && !scale_mat);
  const int32_t scale16 = scale << 4;
  const int fast_s32 = ((uint32_t)scale <= 16383u);
  int32_t dq_lut[5];
  if (use_fast_dq) {
    if (fast_s32) {
      dq_lut[0] = (int32_t)ent_clip_i16(((-2 * scale16) + add) >> shift);
      dq_lut[1] = (int32_t)ent_clip_i16(((-scale16) + add) >> shift);
      dq_lut[3] = (int32_t)ent_clip_i16((scale16 + add) >> shift);
      dq_lut[4] = (int32_t)ent_clip_i16(((2 * scale16) + add) >> shift);
    } else {
      dq_lut[0] = (int32_t)ent_clip_i16((int32_t)(((-2 * (int64_t)scale16) + add) >> shift));
      dq_lut[1] = (int32_t)ent_clip_i16((int32_t)(((-1 * (int64_t)scale16) + add) >> shift));
      dq_lut[3] = (int32_t)ent_clip_i16((int32_t)((((int64_t)scale16) + add) >> shift));
      dq_lut[4] = (int32_t)ent_clip_i16((int32_t)(((2 * (int64_t)scale16) + add) >> shift));
    }
  }

  for (int i = num_last_sub; i >= 0; i--) {
    int x_cg = sx_cg[i], y_cg = sy_cg[i];
    int offset = i << 4;
    int implicit_nz = 0, sig_cg;
    uint8_t sig_idx[17];
    int nb_sig = 0;

    int prev_sig = ((cg_row[x_cg + 1] >> y_cg) & 1) | (((cg_row[x_cg] >> (y_cg + 1)) & 1) << 1);
    if (i < num_last_sub && i > 0) {
      sig_cg = RC_CABAC(SIGNIFICANT_COEFF_GROUP_FLAG_OFFSET + (prev_sig ? 1 : 0) + (c_idx ? 2 : 0));
      implicit_nz = 1;
    } else {
      sig_cg = ((x_cg == x_cg_last && y_cg == y_cg_last) || (x_cg == 0 && y_cg == 0));
    }
    if (sig_cg) cg_row[x_cg] |= (uint8_t)(1u << y_cg);

    int last_scan = num_coeff - offset - 1;
    int n_end;
    if (i == num_last_sub) {
      n_end = last_scan - 1;
      sig_idx[0] = (uint8_t)last_scan;
      nb_sig = 1;
    } else {
      n_end = 15;
    }

    if (sig_cg && n_end >= 0) {
      #define SIG16_2B(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) ( \
        ((uint32_t)(a0)  <<  0) | ((uint32_t)(a1)  <<  2) | ((uint32_t)(a2)  <<  4) | ((uint32_t)(a3)  <<  6) | \
        ((uint32_t)(a4)  <<  8) | ((uint32_t)(a5)  << 10) | ((uint32_t)(a6)  << 12) | ((uint32_t)(a7)  << 14) | \
        ((uint32_t)(a8)  << 16) | ((uint32_t)(a9)  << 18) | ((uint32_t)(a10) << 20) | ((uint32_t)(a11) << 22) | \
        ((uint32_t)(a12) << 24) | ((uint32_t)(a13) << 26) | ((uint32_t)(a14) << 28) | ((uint32_t)(a15) << 30))
      static const uint8_t sig_ctx_4x4[3][16] = {
        { 0,2,1,6, 3,4,7,6, 4,5,7,8, 5,8,8,8 }, /* SCAN_DIAG */
        { 0,1,4,5, 2,3,4,5, 6,6,8,8, 7,7,8,8 }, /* SCAN_HORIZ */
        { 0,2,6,7, 1,3,6,7, 4,4,8,8, 5,5,8,8 }, /* SCAN_VERT */
      };
      static const uint32_t sig_ctx_p2[3][3] = {
        { /* SCAN_DIAG (cmp_row 1, 2, 3) */
          SIG16_2B(1,1,1,1, 1,1,0,0, 0,0,0,0, 0,0,0,0),
          SIG16_2B(2,1,2,0, 1,2,0,0, 1,2,0,0, 1,0,0,0),
          SIG16_2B(2,2,1,2, 1,0,2,1, 0,0,1,0, 0,0,0,0),
        },
        { /* SCAN_HORIZ */
          SIG16_2B(1,1,1,0, 1,1,0,0, 1,0,0,0, 0,0,0,0),
          SIG16_2B(2,2,2,2, 1,1,1,1, 0,0,0,0, 0,0,0,0),
          SIG16_2B(2,1,0,0, 2,1,0,0, 2,1,0,0, 2,1,0,0),
        },
        { /* SCAN_VERT */
          SIG16_2B(1,1,1,0, 1,1,0,0, 1,0,0,0, 0,0,0,0),
          SIG16_2B(2,1,0,0, 2,1,0,0, 2,1,0,0, 2,1,0,0),
          SIG16_2B(2,2,2,2, 1,1,1,1, 0,0,0,0, 0,0,0,0),
        },
      };
      #undef SIG16_2B
      int cmp_row;
      int scf = c_idx ? 27 : 0;
      if (j->transform_skip_context_enabled && (tskip || gs.cu_tq_bypass)) {
        cmp_row = 5;
        scf = c_idx ? 41 : 40;
      } else if (log2_tr_sz == 2) {
        cmp_row = 0;
      } else {
        cmp_row = prev_sig + 1;
        if (c_idx == 0) {
          if (x_cg > 0 || y_cg > 0) scf += 3;
          scf += (log2_tr_sz == 3) ? ((scan_idx == SCAN_DIAG) ? 9 : 15) : 21;
        } else {
          scf += (log2_tr_sz == 3) ? 9 : 12;
        }
      }
      uint8_t *scf_state = &gs.cabac_state[SIGNIFICANT_COEFF_FLAG_OFFSET + scf];
      uint32_t sig_mask = 0;
#if defined(__SPU__)
      if (cmp_row != 0 && n_end > 0) {
        vec_uint4 sv;
        uint32_t sc_cur;
        if (cmp_row >= 4) {
          sv = (vec_uint4){ (uint32_t)scf_state[2], 0u, 0u, 0u };
          sc_cur = 0u;
        } else {
          sv = (vec_uint4){ (uint32_t)scf_state[0], (uint32_t)scf_state[1], (uint32_t)scf_state[2], 0u };
          sc_cur = sig_ctx_p2[scan_idx][cmp_row - 1] << ((15 - n_end) * 2);
        }
        uint32_t r_hi = (uint32_t)rc_range << 17;
        uint32_t low  = (uint32_t)rc_low;
        uint32_t cnt  = (uint32_t)n_end;
        const uint8_t *bs  = gs.cc.bytestream;
        const uint8_t *lim = gs.cc.refill_lim;
        for (;;) {
          uint32_t need_refill = 0;
          __asm__ volatile (
            /* $56=idx4 $57=s $58=off $59=vm $60=nidx4 $61=same $62=s_old
             * $63=q $64=pat $65=p/sh $66=t0 $67=t1 $68=t2 $69=t3 $70=t4
             * $71=t5 $72=mask_lps $73=seven $74=mask_65k */
            "ilhu   $72, 510\n\t"
            "il     $74, 768\n\t"
            "rotmi  $56, %[sc_cur], -28\n\t"
            "andi   $56, $56, 12\n\t"
            "rotqby $57, %[sv], $56\n\t"
            "rotmi  $66, %[r_hi], -15\n\t"
            "and    $66, $66, $74\n\t"
            "a      $67, $57, $57\n\t"
            "andi   $67, $67, 252\n\t"
            "or     $58, $66, $67\n\t"
            ".p2align 3\n"
            ".Lsig_loop_%=:\n\t"
            "andi   $59, $57, 1\n\t"
            "lqx    $63, %[tbl], $58\n\t"
            "shli   %[sig_mask], %[sig_mask], 1\n\t"
            "cwd    $64, 0($56)\n\t"
            "shli   %[sc_cur], %[sc_cur], 2\n\t"
            "hbrp\n\t"
            "ai     %[cnt], %[cnt], -1\n\t"
            "lnop\n\t"
            "rotmi  $60, %[sc_cur], -28\n\t"
            "lnop\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "andi   $60, $60, 12\n\t"
            "rotqby $65, $63, $58\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "ceq    $61, $60, $56\n\t"
            "rotqby $62, %[sv], $60\n\t"
            "ori    $56, $60, 0\n\t"
            "hbrp\n\t"
            "and    $66, $65, $72\n\t"                  /* lps_sh */
            "lnop\n\t"
            "rotmi  $67, $65, -8\n\t"                   /* s_lps */
            "lnop\n\t"
            "sf     $68, $66, %[r_hi]\n\t"              /* r_mps */
            "lnop\n\t"
            "andi   $69, $65, 127\n\t"                  /* s_mps */
            "lnop\n\t"
            "clgt   $70, %[low], $68\n\t"                /* lm */
            "hbrr   .Lsig_br_%=, .Lsig_loop_%= \n\t"
            "andi   $67, $67, 127\n\t"                  /* s_lps */
            "lnop\n\t"
            "selb   %[r_hi], $68, $66, $70\n\t"         /* r_hi */
            "lnop\n\t"
            "and    $71, $68, $70\n\t"                  /* t_sub */
            "lnop\n\t"
            "clz    $65, %[r_hi]\n\t"                   /* sh */
            "lnop\n\t"
            "selb   $69, $69, $67, $70\n\t"             /* s_new */
            "lnop\n\t"
            "ai     $65, $65, -6\n\t"                   /* sh */
            "lnop\n\t"
            "xor    $69, $69, $59\n\t"                  /* s_new */
            "lnop\n\t"
            "shl    %[r_hi], %[r_hi], $65\n\t"
            "lnop\n\t"
            "sf     %[low], $71, %[low]\n\t"
            "shufb  %[sv], $69, %[sv], $64\n\t"
            "rotmi  $66, %[r_hi], -15\n\t"              /* r_bin */
            "lnop\n\t"
            "shl    %[low], %[low], $65\n\t"
            "lnop\n\t"
            "selb   $57, $62, $69, $61\n\t"             /* s */
            "lnop\n\t"
            "and    $66, $66, $74\n\t"                  /* r_bin */
            "lnop\n\t"
            "a      $67, $57, $57\n\t"                  /* s_off */
            "lnop\n\t"
            "xor    $68, $59, $70\n\t"                  /* tb */
            "lnop\n\t"
            "andi   $67, $67, 252\n\t"                  /* s_off */
            "lnop\n\t"
            "andi   $68, $68, 1\n\t"                    /* tb */
            "lnop\n\t"
            "or     $58, $66, $67\n\t"
            "brhz   %[low], .Lsig_refill_%= \n\t"
            "or     %[sig_mask], %[sig_mask], $68\n\t"
            ".Lsig_br_%=:\n\t"
            "brnz   %[cnt], .Lsig_loop_%= \n\t"
            "br     .Lsig_done_%= \n"
            ".Lsig_refill_%=:\n\t"
            "or     %[sig_mask], %[sig_mask], $68\n\t"
            "clgt   $66, %[lim], %[bs]\n\t"
            "brz    $66, .Lsig_slide_%= \n\t"
            "il     $73, 7\n\t"
            "ai     $66, %[low], -1\n\t"
            "xor    $66, $66, %[low]\n\t"
            "clz    $65, $66\n\t"
            "sfi    $65, $65, 15\n\t"
            "cgti   $67, $65, 7\n\t"
            "selb   $65, $65, $73, $67\n\t"
            "lqd    $63, 0(%[bs])\n\t"
            "ai     $67, %[bs], 1\n\t"
            "lqd    $64, 0($67)\n\t"
            "ai     $66, %[bs], 13\n\t"
            "ai     $67, %[bs], 14\n\t"
            "rotqby $69, $63, $66\n\t"
            "rotqby $70, $64, $67\n\t"
            "ila    $66, 65535\n\t"
            "andi   $69, $69, 255\n\t"
            "andi   $70, $70, 255\n\t"
            "shli   $69, $69, 9\n\t"
            "a      $70, $70, $70\n\t"
            "a      $69, $69, $70\n\t"
            "sf     $69, $66, $69\n\t"
            "shl    $69, $69, $65\n\t"
            "a      %[low], %[low], $69\n\t"
            "ai     %[bs], %[bs], 2\n\t"
            "brnz   %[cnt], .Lsig_loop_%= \n\t"
            "br     .Lsig_done_%= \n"
            ".Lsig_slide_%=:\n\t"
            "il     %[need_refill], 1\n\t"
            ".p2align 3\n"
            ".Lsig_done_%=:"
            : [r_hi] "+r" (r_hi), [low] "+r" (low), [sv] "+r" (sv),
              [sc_cur] "+r" (sc_cur), [cnt] "+r" (cnt), [sig_mask] "+r" (sig_mask),
              [bs] "+r" (bs), [need_refill] "+r" (need_refill)
            : [lim] "r" (lim), [tbl] "r" (ent_cabac_p)
            : "memory",
              "$56","$57","$58","$59","$60","$61","$62","$63","$64","$65",
              "$66","$67","$68","$69","$70","$71","$72","$73","$74"
          );
          if (__builtin_expect(!need_refill, 1))
            break;
          gs.cc.bytestream = bs;
          low = (uint32_t)ent_cabac_refill2_low(&gs.cc, (int32_t)low);
          bs = gs.cc.bytestream;
          lim = gs.cc.refill_lim;
          if (cnt == 0)
            break;
        }
        gs.cc.bytestream = bs;
        rc_range = (int32_t)(r_hi >> 17);
        rc_low   = (int32_t)low;
        if (cmp_row >= 4) {
          scf_state[2] = (uint8_t)spu_extract(sv, 0);
        } else {
          scf_state[0] = (uint8_t)spu_extract(sv, 0);
          scf_state[1] = (uint8_t)spu_extract(sv, 1);
          scf_state[2] = (uint8_t)spu_extract(sv, 2);
        }
        sig_mask <<= 1;
      } else if (cmp_row == 0 && n_end > 0) {
        const uint8_t *sc4 = sig_ctx_4x4[scan_idx];
        for (int n = n_end; n > 0; n--) {
          uint32_t b = (uint32_t)get_cabac_reg_fast(&rc_low, &rc_range, &scf_state[sc4[n]]);
          sig_mask = (sig_mask << 1) | b;
        }
        sig_mask <<= 1;
      }
      while (sig_mask) {
        int pos = 31 - __builtin_clz(sig_mask);
        sig_idx[nb_sig++] = (uint8_t)pos;
        sig_mask ^= (1u << pos);
      }
#else
      if (cmp_row >= 4) {
        uint8_t s_loc = scf_state[2];
        for (int n = n_end; n > 0; n--) {
          if (get_cabac_reg_fast(&rc_low, &rc_range, &s_loc))
            sig_idx[nb_sig++] = (uint8_t)n;
        }
        scf_state[2] = s_loc;
      } else if (cmp_row == 0) {
        const uint8_t *sc4 = sig_ctx_4x4[scan_idx];
        for (int n = n_end; n > 0; n--) {
          if (get_cabac_reg_fast(&rc_low, &rc_range, &scf_state[sc4[n]]))
            sig_idx[nb_sig++] = (uint8_t)n;
        }
      } else {
        uint32_t sc_cur = sig_ctx_p2[scan_idx][cmp_row - 1] << ((15 - n_end) * 2);
        for (int n = n_end; n > 0; n--, sc_cur <<= 2) {
          if (get_cabac_reg_fast(&rc_low, &rc_range, &scf_state[sc_cur >> 30]))
            sig_idx[nb_sig++] = (uint8_t)n;
        }
      }
      (void)sig_mask;
#endif
      if (nb_sig > 0) implicit_nz = 0;
      if (implicit_nz == 0) {
        if (j->transform_skip_context_enabled && (tskip || gs.cu_tq_bypass))
          scf = c_idx ? 43 : 42;
        else
          scf = (i == 0) ? (c_idx ? 27 : 0) : (2 + scf);
        if (RC_CABAC(SIGNIFICANT_COEFF_FLAG_OFFSET + scf))
          sig_idx[nb_sig++] = 0;
      } else {
        sig_idx[nb_sig++] = 0;
      }
    }

    if (nb_sig > 0) {
      int ctx_set = (i > 0 && c_idx == 0) ? 2 : 0;
      int rice = 0, rice_init = 0, sb_type = 0;
      if (j->persistent_rice_adaptation_enabled) {
        sb_type = 2 * (c_idx == 0 ? 1 : 0) + ((tskip || gs.cu_tq_bypass) ? 1 : 0);
        rice = gs.stat_coeff[sb_type] / 4;
      }
      if (i != num_last_sub && greater1_ctx == 0) ctx_set++;
      greater1_ctx = 1;
      int gt2 = 0;
      uint32_t gt1_mask = 0;
      int g1_lim = (nb_sig > 8) ? 8 : nb_sig;
      uint8_t *const g1_base = &gs.cabac_state[COEFF_ABS_LEVEL_GREATER1_FLAG_OFFSET + (ctx_set << 2) + (c_idx ? 16 : 0)];
#if defined(__SPU__)
      if (g1_lim > 0) {
        vec_uint4 gv = (vec_uint4){ (uint32_t)g1_base[0], (uint32_t)g1_base[1],
                                    (uint32_t)g1_base[2], (uint32_t)g1_base[3] };
        uint32_t r_hi = (uint32_t)rc_range << 17;
        uint32_t low  = (uint32_t)rc_low;
        uint32_t cnt  = (uint32_t)g1_lim;
        uint32_t idx4 = 4u;
        uint32_t bit_shl = 1u;
        const uint8_t *bs  = gs.cc.bytestream;
        const uint8_t *lim = gs.cc.refill_lim;
        for (;;) {
          uint32_t need_refill = 0;
          __asm__ volatile (
            /* $56=tidx $57=s $58=off $59=vm $63=q $64=pat $65=p/sh
             * $66=t0 $67=t1 $68=t2 $69=t3 $70=t4 $71=t5 $72=mask_lps
             * $73=four $74=seven/mask_65k */
            "ilhu   $72, 510\n\t"
            "il     $73, 4\n\t"
            "il     $74, 768\n\t"
            "rotqby $57, %[gv], %[idx4]\n\t"
            "rotmi  $66, %[r_hi], -15\n\t"
            "and    $66, $66, $74\n\t"
            "a      $67, $57, $57\n\t"
            "andi   $67, $67, 252\n\t"
            "or     $58, $66, $67\n\t"
            ".p2align 3\n"
            ".Lg1_loop_%=:\n\t"
            "andi   $59, $57, 1\n\t"
            "lqx    $63, %[tbl], $58\n\t"
            "ai     %[cnt], %[cnt], -1\n\t"
            "cwd    $64, 0(%[idx4])\n\t"
            "ai     $66, %[idx4], -4\n\t"               /* ti */
            "hbrp\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "clgti  $66, $66, 7\n\t"                    /* ti */
            "lnop\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "andc   $66, $73, $66\n\t"                  /* tinc */
            "rotqby $65, $63, $58\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "a      $56, %[idx4], $66\n\t"              /* tidx */
            "hbrp\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "and    $66, $65, $72\n\t"                  /* lps_sh */
            "lnop\n\t"
            "rotmi  $67, $65, -8\n\t"                   /* s_lps */
            "lnop\n\t"
            "sf     $68, $66, %[r_hi]\n\t"              /* r_mps */
            "lnop\n\t"
            "andi   $69, $65, 127\n\t"                  /* s_mps */
            "lnop\n\t"
            "clgt   $70, %[low], $68\n\t"                /* lm */
            "hbrr   .Lg1_br_%=, .Lg1_loop_%= \n\t"
            "andi   $67, $67, 127\n\t"                  /* s_lps */
            "lnop\n\t"
            "selb   %[r_hi], $68, $66, $70\n\t"         /* r_hi */
            "lnop\n\t"
            "and    $71, $68, $70\n\t"                  /* t_sub */
            "lnop\n\t"
            "clz    $65, %[r_hi]\n\t"                   /* sh */
            "lnop\n\t"
            "selb   $69, $69, $67, $70\n\t"             /* s_new */
            "lnop\n\t"
            "ai     $65, $65, -6\n\t"                   /* sh */
            "lnop\n\t"
            "xor    $69, $69, $59\n\t"                  /* s_new */
            "lnop\n\t"
            "shl    %[r_hi], %[r_hi], $65\n\t"
            "lnop\n\t"
            "sf     %[low], $71, %[low]\n\t"
            "shufb  %[gv], $69, %[gv], $64\n\t"
            "xor    $68, $59, $70\n\t"                  /* tb */
            "lnop\n\t"
            "shl    %[low], %[low], $65\n\t"
            "lnop\n\t"
            "andi   $68, $68, 1\n\t"                    /* tb */
            "lnop\n\t"
            "rotmi  $66, %[r_hi], -15\n\t"              /* r_bin */
            "lnop\n\t"
            "ceqi   $68, $68, 0\n\t"                    /* tbz */
            "lnop\n\t"
            "and    $66, $66, $74\n\t"                  /* r_bin */
            "lnop\n\t"
            "and    %[idx4], $56, $68\n\t"
            "lnop\n\t"
            "andc   $67, %[bit_shl], $68\n\t"           /* t_sh */
            "lnop\n\t"
            "a      %[bit_shl], %[bit_shl], %[bit_shl]\n\t"
            "rotqby $57, %[gv], %[idx4]\n\t"
            "or     %[gt1_mask], %[gt1_mask], $67\n\t"
            "lnop\n\t"
            "nop    127\n\t"
            "lnop\n\t"
            "a      $67, $57, $57\n\t"                  /* s_off */
            "lnop\n\t"
            "andi   $67, $67, 252\n\t"                  /* s_off */
            "lnop\n\t"
            "brhz   %[low], .Lg1_refill_%= \n\t"
            "or     $58, $66, $67\n\t"
            ".Lg1_br_%=:\n\t"
            "brnz   %[cnt], .Lg1_loop_%= \n\t"
            "br     .Lg1_done_%= \n"
            ".Lg1_refill_%=:\n\t"
            "or     $58, $66, $67\n\t"
            "clgt   $66, %[lim], %[bs]\n\t"
            "brz    $66, .Lg1_slide_%= \n\t"
            "ai     $66, %[low], -1\n\t"
            "xor    $66, $66, %[low]\n\t"
            "clz    $65, $66\n\t"
            "il     $66, 7\n\t"
            "sfi    $65, $65, 15\n\t"
            "cgti   $67, $65, 7\n\t"
            "selb   $65, $65, $66, $67\n\t"
            "lqd    $63, 0(%[bs])\n\t"
            "ai     $67, %[bs], 1\n\t"
            "lqd    $64, 0($67)\n\t"
            "ai     $66, %[bs], 13\n\t"
            "ai     $67, %[bs], 14\n\t"
            "rotqby $69, $63, $66\n\t"
            "rotqby $70, $64, $67\n\t"
            "ila    $66, 65535\n\t"
            "andi   $69, $69, 255\n\t"
            "andi   $70, $70, 255\n\t"
            "shli   $69, $69, 9\n\t"
            "a      $70, $70, $70\n\t"
            "a      $69, $69, $70\n\t"
            "sf     $69, $66, $69\n\t"
            "shl    $69, $69, $65\n\t"
            "a      %[low], %[low], $69\n\t"
            "ai     %[bs], %[bs], 2\n\t"
            "brnz   %[cnt], .Lg1_loop_%= \n\t"
            "br     .Lg1_done_%= \n"
            ".Lg1_slide_%=:\n\t"
            "il     %[need_refill], 1\n\t"
            ".p2align 3\n"
            ".Lg1_done_%=:"
            : [r_hi] "+r" (r_hi), [low] "+r" (low), [gv] "+r" (gv),
              [idx4] "+r" (idx4), [cnt] "+r" (cnt), [bit_shl] "+r" (bit_shl),
              [gt1_mask] "+r" (gt1_mask), [bs] "+r" (bs), [need_refill] "+r" (need_refill)
            : [lim] "r" (lim), [tbl] "r" (ent_cabac_p)
            : "memory",
              "$56","$57","$58","$59","$63","$64","$65",
              "$66","$67","$68","$69","$70","$71","$72","$73","$74"
          );
          if (__builtin_expect(!need_refill, 1))
            break;
          gs.cc.bytestream = bs;
          low = (uint32_t)ent_cabac_refill2_low(&gs.cc, (int32_t)low);
          bs = gs.cc.bytestream;
          lim = gs.cc.refill_lim;
          if (cnt == 0)
            break;
        }
        gs.cc.bytestream = bs;
        rc_range = (int32_t)(r_hi >> 17);
        rc_low   = (int32_t)low;
        greater1_ctx = (int)(idx4 >> 2);
        g1_base[0] = (uint8_t)spu_extract(gv, 0);
        g1_base[1] = (uint8_t)spu_extract(gv, 1);
        g1_base[2] = (uint8_t)spu_extract(gv, 2);
        g1_base[3] = (uint8_t)spu_extract(gv, 3);
      }
#else
      for (int m = 0; m < g1_lim; m++) {
        int g1 = get_cabac_reg_fast(&rc_low, &rc_range, &g1_base[greater1_ctx]);
        gt1_mask |= ((uint32_t)g1 << m);
        greater1_ctx = g1 ? 0 : (greater1_ctx + ((uint32_t)(greater1_ctx - 1) < 2u));
      }
#endif
      int fg1_idx = gt1_mask ? __builtin_ctz(gt1_mask) : -1;
      int first_nz_cg = sig_idx[nb_sig - 1], last_nz_cg = sig_idx[0];
      int sign_hidden = !(gs.cu_tq_bypass || erdpcm ||
                         (gs.cu_pred_mode == MODE_INTRA && j->implicit_rdpcm_enabled && tskip &&
                          (pred_intra == 10 || pred_intra == 26))) &&
                        (last_nz_cg - first_nz_cg >= 4);
      const int do_sdh = (j->sign_data_hiding_flag && sign_hidden);
      if (fg1_idx != -1)
        gt2 = RC_CABAC(COEFF_ABS_LEVEL_GREATER2_FLAG_OFFSET + ctx_set + (c_idx ? 4 : 0));

      int nb_sign = do_sdh ? (nb_sig - 1) : nb_sig;
      uint16_t sflag = (nb_sign > 0)
        ? (uint16_t)(get_cabac_bypass_bits_reg(&rc_low, rc_range, nb_sign) << (16 - nb_sign))
        : 0u;

      int sum_abs = 0;
      const uint32_t row_base = ((uint32_t)(y_cg << 2) << log2_tr_sz) | (uint32_t)(x_cg << 2);
      for (int m = 0; m < nb_sig; m++) {
        int n = sig_idx[m];
        int sxn = sx_off[n];
        int syn = sy_off[n];
        int yc = (y_cg << 2) + syn;
        int32_t lvl;
        if (m < 8) {
          int g1 = (int)((gt1_mask >> m) & 1u), is_fg1 = (m == fg1_idx);
          lvl = 1 + g1 + (is_fg1 ? gt2 : 0);
          if (is_fg1 ? gt2 : g1) {
            lvl = ent_read_coeff_rem_reg(&rc_low, rc_range, lvl, &rice, &rice_init, sb_type,
                                         j->persistent_rice_adaptation_enabled);
          }
        } else {
          lvl = ent_read_coeff_rem_reg(&rc_low, rc_range, 1, &rice, &rice_init, sb_type,
                                       j->persistent_rice_adaptation_enabled);
        }
        int neg = (int)(sflag >> 15);
        sflag <<= 1;
        if (do_sdh) {
          sum_abs += (int)lvl;
          if (m == nb_sig - 1 && (sum_abs & 1)) neg ^= 1;
        }
        if (neg) lvl = -lvl;

        if (use_fast_dq) {
          if ((uint32_t)(lvl + 2) <= 4u) {
            lvl = dq_lut[lvl + 2];
          } else if (fast_s32 && (uint32_t)(lvl + 4095) <= 8190u) {
            lvl = ent_clip_i16((lvl * scale16 + add) >> shift);
          } else {
            lvl = ent_clip_i16((int32_t)(((int64_t)lvl * (int64_t)scale16 + add) >> shift));
          }
        } else if (!gs.cu_tq_bypass) {
          int xc = (x_cg << 2) + sxn;
          int sm;
          if (yc || xc || log2_tr_sz < 4) {
            int pos;
            switch (log2_tr_sz) {
              case 3:  pos = (yc << 3) + xc; break;
              case 4:  pos = ((yc >> 1) << 3) + (xc >> 1); break;
              case 5:  pos = ((yc >> 2) << 3) + (xc >> 2); break;
              default: pos = (yc << 2) + xc; break;
            }
            sm = scale_mat[pos];
          } else {
            sm = dc_scale;
          }
          if ((uint32_t)(lvl + 4095) <= 8190u && scale <= 1023) {
            lvl = ent_clip_i16((lvl * scale * sm + add) >> shift);
          } else {
            lvl = ent_clip_i16((int32_t)(((int64_t)lvl * (int64_t)scale * (int64_t)sm + add) >> shift));
          }
        }
        if (yc > max_yc) max_yc = yc;
        ls_sp_buf[n_sp++] = ((row_base + ((uint32_t)syn << log2_tr_sz) + (uint32_t)sxn) << 16) |
                            (uint16_t)(int16_t)lvl;
      }
    }
  }

  ent_low   = rc_low;
  ent_range = rc_range;

  hevc_rec_tu_t tu;
  int sh_c = c_idx ? 1 : 0;
  int max_xy = ENT_MAX(last_x, last_y);
  int rdpcm = 0;
  tu.op         = HEVC_REC_OP_TU;
  tu.c_idx      = (uint8_t)c_idx;
  tu.x0         = (uint8_t)((x0 - gs.x_ctb) >> sh_c);
  tu.y0         = (uint8_t)((y0 - gs.y_ctb) >> sh_c);
  tu.log2_sz    = (uint8_t)log2_tr_sz;
  tu.dc_val     = 0;
  tu.pad        = 0;

  if (gs.cu_tq_bypass) {
    tu.kind = HEVC_TU_KIND_BYPASS;
    if (erdpcm || (j->implicit_rdpcm_enabled && (pred_intra == 10 || pred_intra == 26)))
      rdpcm = (j->implicit_rdpcm_enabled ? (pred_intra == 26) : erdpcm_dir) + 1;
  } else if (tskip) {
    int rot = j->transform_skip_rotation_enabled && log2_tr_sz == 2 && gs.cu_pred_mode == MODE_INTRA;
    tu.kind = rot ? HEVC_TU_KIND_TSKIP_ROT : HEVC_TU_KIND_TSKIP;
    if (erdpcm || (j->implicit_rdpcm_enabled && gs.cu_pred_mode == MODE_INTRA &&
                   (pred_intra == 10 || pred_intra == 26)))
      rdpcm = (erdpcm ? erdpcm_dir : (pred_intra == 26)) + 1;
  } else if (gs.cu_pred_mode == MODE_INTRA && c_idx == 0 && log2_tr_sz == 2) {
    tu.kind = HEVC_TU_KIND_DST4;
  } else if (max_xy == 0) {
    tu.kind = HEVC_TU_KIND_IDCT_DC;
  } else {
    int cl = last_x + last_y + 4;
    if (max_xy < 4) cl = ENT_MIN(4, cl);
    else if (max_xy < 8) cl = ENT_MIN(8, cl);
    else if (max_xy < 12) cl = ENT_MIN(24, cl);
    else cl = ENT_MIN(tr_sz, cl);
    tu.col_limit = (uint8_t)cl;
    tu.kind = HEVC_TU_KIND_IDCT;
  }
  if (tu.kind == HEVC_TU_KIND_IDCT_DC) {
    tu.col_limit = (uint8_t)tr_sz;
    tu.rdpcm_mode = (uint8_t)rdpcm;
    tu.nz_rows = 0;
    tu.dc_val  = n_sp ? (int16_t)(ls_sp_buf[0] & 0xFFFFu) : 0;
    ent_rec_append(&tu, sizeof(tu));
  } else {
    if (tu.kind != HEVC_TU_KIND_IDCT) tu.col_limit = (uint8_t)tr_sz;
    tu.rdpcm_mode = (uint8_t)rdpcm;
    int dense_rows  = max_yc + 1;
    int dense_elems = dense_rows * tr_sz;
    if (n_sp > 0 && (n_sp * 2) > dense_elems) {
      memset(ls_coeffs, 0, (size_t)dense_elems * 2u);
      for (int k = 0; k < n_sp; k++) {
        uint32_t e = ls_sp_buf[k];
        ls_coeffs[e >> 16] = (int16_t)(e & 0xFFFFu);
      }
      tu.nz_rows = (uint8_t)dense_rows;
      tu.dc_val  = 0;
      ent_rec_append(&tu, sizeof(tu));
      ent_rec_append(ls_coeffs, (uint32_t)dense_elems * 2u);
    } else {
      uint8_t bk = tu.kind;
      tu.kind    = HEVC_TU_KIND_SPARSE;
      tu.pad     = bk;
      tu.nz_rows = (uint8_t)tr_sz;
      tu.dc_val  = (int16_t)(uint16_t)n_sp;
      ent_rec_append(&tu, sizeof(tu));
      if (n_sp > 0)
        ent_rec_append(ls_sp_buf, (uint32_t)n_sp * 4u);
    }
  }
  ent_tk_resid += tp0 - ent_prof_ticks();
}

/* ---------- Transform Unit / Tree, Intra, PCM, Coding Unit, Quadtree ---------- */

static int hls_transform_unit(int x0, int y0, int xBase, int yBase,
                              int cb_xBase, int cb_yBase, int log2_cb_size,
                              int log2_tr_sz, int blk_idx, int cbf_luma,
                              int *cbf_cb, int *cbf_cr)
{
  const hevc_ent_job_t *j = gs.j;
  int log2_tr_c = log2_tr_sz - 1;
  if (gs.cu_pred_mode == MODE_INTRA) {
    int ts = 1 << log2_tr_sz;
    set_neighbour_available(x0, y0, ts, ts);
    ent_emit_intra_pred(x0, y0, log2_tr_sz, 0);
  }
  if (cbf_luma || cbf_cb[0] || cbf_cr[0]) {
    int scan_idx = SCAN_DIAG, scan_idx_c = SCAN_DIAG;
    int cbf_chroma = cbf_cb[0] || cbf_cr[0];
    if ((j->cu_qp_delta_enabled_flag && !gs.tu_is_qp_delta_coded) ||
        (j->cu_chroma_qp_offset_enabled_flag && cbf_chroma && !gs.cu_tq_bypass && !gs.tu_is_cqp_coded)) {
      RC_LOAD();
      if (j->cu_qp_delta_enabled_flag && !gs.tu_is_qp_delta_coded) {
        int qd = ent_cu_qp_delta_abs_r(&rc_low, &rc_range);
        if (qd < 0) { RC_FLUSH(); return -1; }
        if (qd != 0 && get_cabac_bypass_reg(&rc_low, rc_range) == 1) qd = -qd;
        gs.tu_qp_delta = qd;
        gs.tu_is_qp_delta_coded = 1;
        if (qd < -(26 + (int)gs.qp_bd_offset / 2) || qd > (25 + (int)gs.qp_bd_offset / 2)) {
          RC_FLUSH();
          return -1;
        }
        set_qPy(cb_xBase, cb_yBase);
      }
      if (j->cu_chroma_qp_offset_enabled_flag && cbf_chroma && !gs.cu_tq_bypass && !gs.tu_is_cqp_coded) {
        if (RC_CABAC(CU_CHROMA_QP_OFFSET_FLAG_OFFSET)) {
          int idx = j->chroma_qp_offset_list_len_minus1 > 0
                    ? ent_cu_chroma_qp_offset_idx_r(&rc_low, &rc_range, j->chroma_qp_offset_list_len_minus1) : 0;
          gs.tu_qp_offset_cb = j->cb_qp_offset_list[idx];
          gs.tu_qp_offset_cr = j->cr_qp_offset_list[idx];
        } else {
          gs.tu_qp_offset_cb = 0;
          gs.tu_qp_offset_cr = 0;
        }
        gs.tu_is_cqp_coded = 1;
      }
      RC_FLUSH();
    }
    if (gs.cu_pred_mode == MODE_INTRA && log2_tr_sz < 4) {
      if (gs.tu_intra_mode >= 6 && gs.tu_intra_mode <= 14) scan_idx = SCAN_VERT;
      else if (gs.tu_intra_mode >= 22 && gs.tu_intra_mode <= 30) scan_idx = SCAN_HORIZ;
      if (gs.tu_intra_mode_c >= 6 && gs.tu_intra_mode_c <= 14) scan_idx_c = SCAN_VERT;
      else if (gs.tu_intra_mode_c >= 22 && gs.tu_intra_mode_c <= 30) scan_idx_c = SCAN_HORIZ;
    }
    if (cbf_luma) ent_residual_coding(x0, y0, log2_tr_sz, (enum ScanType)scan_idx, 0);
    if (j->chroma_format_idc && log2_tr_sz > 2) {
      int tsh = 1 << (log2_tr_c + 1), tsv = 1 << (log2_tr_c + 1);
      if (gs.cu_pred_mode == MODE_INTRA) {
        set_neighbour_available(x0, y0, tsh, tsv);
        ent_emit_intra_pred(x0, y0, log2_tr_c, 1);
      }
      if (cbf_cb[0]) ent_residual_coding(x0, y0, log2_tr_c, (enum ScanType)scan_idx_c, 1);
      if (gs.cu_pred_mode == MODE_INTRA) {
        set_neighbour_available(x0, y0, tsh, tsv);
        ent_emit_intra_pred(x0, y0, log2_tr_c, 2);
      }
      if (cbf_cr[0]) ent_residual_coding(x0, y0, log2_tr_c, (enum ScanType)scan_idx_c, 2);
    } else if (j->chroma_format_idc && blk_idx == 3) {
      int tsh = 1 << (log2_tr_sz + 1), tsv = 1 << (log2_tr_sz + 1);
      if (gs.cu_pred_mode == MODE_INTRA) {
        set_neighbour_available(xBase, yBase, tsh, tsv);
        ent_emit_intra_pred(xBase, yBase, log2_tr_sz, 1);
      }
      if (cbf_cb[0]) ent_residual_coding(xBase, yBase, log2_tr_sz, (enum ScanType)scan_idx_c, 1);
      if (gs.cu_pred_mode == MODE_INTRA) {
        set_neighbour_available(xBase, yBase, tsh, tsv);
        ent_emit_intra_pred(xBase, yBase, log2_tr_sz, 2);
      }
      if (cbf_cr[0]) ent_residual_coding(xBase, yBase, log2_tr_sz, (enum ScanType)scan_idx_c, 2);
    }
  } else if (j->chroma_format_idc && gs.cu_pred_mode == MODE_INTRA) {
    if (log2_tr_sz > 2) {
      int ts_l = 1 << (log2_tr_c + 1);
      set_neighbour_available(x0, y0, ts_l, ts_l);
      ent_emit_intra_pred(x0, y0, log2_tr_c, 1);
      ent_emit_intra_pred(x0, y0, log2_tr_c, 2);
    } else if (blk_idx == 3) {
      int ts_l = 1 << (log2_tr_sz + 1);
      set_neighbour_available(xBase, yBase, ts_l, ts_l);
      ent_emit_intra_pred(xBase, yBase, log2_tr_sz, 1);
      ent_emit_intra_pred(xBase, yBase, log2_tr_sz, 2);
    }
  }
  (void)log2_cb_size;
  return 0;
}

static void set_deblocking_bypass(int x0, int y0, int log2_cb_size)
{
  int cb_sz = 1 << log2_cb_size;
  int x_end = ENT_MIN(x0 + cb_sz, gs.width);
  int y_end = ENT_MIN(y0 + cb_sz, gs.height);
  for (int y = (y0 >> gs.log2_min_pu); y < (y_end >> gs.log2_min_pu); y++) {
    int ly = y - (gs.y_ctb >> gs.log2_min_pu);
    for (int x = (x0 >> gs.log2_min_pu); x < (x_end >> gs.log2_min_pu); x++) {
      int lx = x - (gs.x_ctb >> gs.log2_min_pu);
      ls_ctb_pcm[ly][lx] = 2;
      ls_row_pcm[ly][x]  = 2;
    }
  }
}

static int hls_transform_tree(int x0, int y0, int xBase, int yBase,
                              int cb_xBase, int cb_yBase, int log2_cb_size,
                              int log2_tr_sz, int tr_depth, int blk_idx,
                              const int *base_cb, const int *base_cr)
{
  const hevc_ent_job_t *j = gs.j;
  int cbf_cb[2] = { base_cb[0], base_cb[1] };
  int cbf_cr[2] = { base_cr[0], base_cr[1] };
  if (gs.cu_pred_mode == MODE_INTRA) {
    if (gs.cu_intra_split) {
      if (tr_depth == 1) {
        gs.tu_intra_mode    = gs.intra_pred_mode[blk_idx];
        gs.tu_intra_mode_c  = gs.intra_pred_mode_c;
        gs.tu_chroma_mode_c = gs.chroma_mode_c;
      }
    } else {
      gs.tu_intra_mode    = gs.intra_pred_mode[0];
      gs.tu_intra_mode_c  = gs.intra_pred_mode_c;
      gs.tu_chroma_mode_c = gs.chroma_mode_c;
    }
  }

  RC_LOAD();
  uint8_t split_tr;
  if (log2_tr_sz <= (int)j->log2_max_trafo_size &&
      log2_tr_sz > gs.log2_min_tb &&
      tr_depth < gs.cu_max_tr_depth &&
      !(gs.cu_intra_split && tr_depth == 0)) {
    split_tr = (uint8_t)RC_CABAC(SPLIT_TRANSFORM_FLAG_OFFSET + 5 - log2_tr_sz);
  } else {
    int inter_split = (j->max_tr_depth_inter == 0 && gs.cu_pred_mode == MODE_INTER &&
                       gs.cu_part_mode != PART_2Nx2N && tr_depth == 0);
    split_tr = (uint8_t)(log2_tr_sz > (int)j->log2_max_trafo_size ||
                         (gs.cu_intra_split && tr_depth == 0) || inter_split);
  }

  if (j->chroma_format_idc && log2_tr_sz > 2) {
    if (tr_depth == 0 || cbf_cb[0]) cbf_cb[0] = RC_CABAC(CBF_CB_CR_OFFSET + tr_depth);
    if (tr_depth == 0 || cbf_cr[0]) cbf_cr[0] = RC_CABAC(CBF_CB_CR_OFFSET + tr_depth);
  }

  if (split_tr) {
    RC_FLUSH();
    int tr_half = 1 << (log2_tr_sz - 1);
    int r;
    r = hls_transform_tree(x0, y0, x0, y0, cb_xBase, cb_yBase, log2_cb_size, log2_tr_sz - 1, tr_depth + 1, 0, cbf_cb, cbf_cr);
    if (r < 0) return r;
    r = hls_transform_tree(x0 + tr_half, y0, x0, y0, cb_xBase, cb_yBase, log2_cb_size, log2_tr_sz - 1, tr_depth + 1, 1, cbf_cb, cbf_cr);
    if (r < 0) return r;
    r = hls_transform_tree(x0, y0 + tr_half, x0, y0, cb_xBase, cb_yBase, log2_cb_size, log2_tr_sz - 1, tr_depth + 1, 2, cbf_cb, cbf_cr);
    if (r < 0) return r;
    r = hls_transform_tree(x0 + tr_half, y0 + tr_half, x0, y0, cb_xBase, cb_yBase, log2_cb_size, log2_tr_sz - 1, tr_depth + 1, 3, cbf_cb, cbf_cr);
    return r;
  }

  int cbf_luma = 1;
  if (gs.cu_pred_mode == MODE_INTRA || tr_depth != 0 || cbf_cb[0] || cbf_cr[0])
    cbf_luma = RC_CABAC(CBF_LUMA_OFFSET + !tr_depth);
  RC_FLUSH();

  int tr_sz = 1 << log2_tr_sz;
  int len_tb = tr_sz >> gs.log2_min_tb;
  int x_tb = (x0 - gs.x_ctb) >> gs.log2_min_tb;
  int y_tb = (y0 - gs.y_ctb) >> gs.log2_min_tb;
  for (int yy = 0; yy < len_tb; yy++)
    fill_u8_span(&ls_ctb_cbf[y_tb + yy][x_tb], (uint8_t)cbf_luma, len_tb);

  if (!j->disable_deblocking_filter_flag)
    deblocking_boundary_strengths(x0, y0, log2_tr_sz);

  if (gs.cu_pred_mode == MODE_INTRA || cbf_luma || cbf_cb[0] || cbf_cr[0]) {
    int r = hls_transform_unit(x0, y0, xBase, yBase, cb_xBase, cb_yBase, log2_cb_size,
                               log2_tr_sz, blk_idx, cbf_luma, cbf_cb, cbf_cr);
    if (r < 0) return r;
  }
  if (gs.cu_tq_bypass)
    set_deblocking_bypass(x0, y0, log2_tr_sz);
  return 0;
}

static int hls_pcm_sample(int x0, int y0, int log2_cb_size)
{
  const hevc_ent_job_t *j = gs.j;
  int cb_sz = 1 << log2_cb_size;
  int c_sz  = cb_sz >> 1;
  int n_y   = cb_sz * cb_sz;
  int n_c   = j->chroma_format_idc ? (c_sz * c_sz) : 0;
  int bits  = n_y * j->pcm_bit_depth + 2 * n_c * j->pcm_bit_depth_chroma;
  const uint8_t *pcm = ent_skip_bytes(&gs.cc, (bits + 7) >> 3);
  if (!pcm) return -1;

  if (!j->disable_deblocking_filter_flag)
    deblocking_boundary_strengths(x0, y0, log2_cb_size);

  hevc_rec_pcm_t op = { HEVC_REC_OP_PCM, (uint8_t)(x0 - gs.x_ctb), (uint8_t)(y0 - gs.y_ctb), (uint8_t)log2_cb_size, {0,0,0,0} };
  ent_rec_append(&op, sizeof(op));

  uint32_t bitpos = 0;
  int planes = j->chroma_format_idc ? 3 : 1;
  for (int p = 0; p < planes; p++) {
    int cnt = p ? n_c : n_y;
    int pbd = p ? j->pcm_bit_depth_chroma : j->pcm_bit_depth;
    int shift = gs.bit_depth - pbd;
    uint16_t *d16 = (uint16_t *)(void *)ls_coeffs;
    uint8_t  *d8  = (uint8_t *)(void *)ls_coeffs;
    for (int k = 0; k < cnt; k++) {
      uint32_t val = 0;
      for (int b = 0; b < pbd; b++) {
        val = (val << 1) | ((pcm[bitpos >> 3] >> (7u - (bitpos & 7u))) & 1u);
        bitpos++;
      }
      val <<= shift;
      if (j->pixel_shift) d16[k] = (uint16_t)val;
      else                d8[k]  = (uint8_t)val;
    }
    ent_rec_append(ls_coeffs, (uint32_t)cnt << j->pixel_shift);
  }
  return 0;
}

static void intra_prediction_unit_default_value(int x0, int y0, int log2_cb_size)
{
  int sz = 1 << log2_cb_size;
  int n_pu = sz >> gs.log2_min_pu;
  if (!n_pu) n_pu = 1;
  int x_pu = (x0 - gs.x_ctb) >> gs.log2_min_pu;
  int y_pu = (y0 - gs.y_ctb) >> gs.log2_min_pu;
  for (int yy = 0; yy < n_pu; yy++) {
    fill_u8_span(&ls_ctb_ipm[y_pu + yy][x_pu], INTRA_DC, n_pu);
    if (gs.cu_pred_mode == MODE_INTRA) {
      for (int xx = 0; xx < n_pu; xx++)
        ls_ctb_mvf[y_pu + yy][x_pu + xx].pred_flag = HEVC_ENT_PF_INTRA;
    }
  }
}

static int luma_intra_pred_mode(int x0, int y0, int pu_sz, int prev_flag)
{
  int x_pu = x0 >> gs.log2_min_pu, y_pu = y0 >> gs.log2_min_pu;
  int n_pu = pu_sz >> gs.log2_min_pu;
  if (!n_pu) n_pu = 1;
  int x0b = (int)ent_zero_extend((uint32_t)x0, (uint32_t)gs.log2_ctb);
  int y0b = (int)ent_zero_extend((uint32_t)y0, (uint32_t)gs.log2_ctb);

  int cand_up   = (gs.ctb_up_flag || y0b) ? ipm_at(x_pu, y_pu - 1) : INTRA_DC;
  int cand_left = (gs.ctb_left_flag || x0b) ? ipm_at(x_pu - 1, y_pu) : INTRA_DC;
  if ((y0 - 1) < gs.y_ctb) cand_up = INTRA_DC;

  uint8_t cand[3];
  if (cand_left == cand_up) {
    if (cand_left < 2) {
      cand[0] = INTRA_PLANAR; cand[1] = INTRA_DC; cand[2] = INTRA_ANGULAR_26;
    } else {
      cand[0] = (uint8_t)cand_left;
      cand[1] = (uint8_t)(2 + ((cand_left - 3 + 32) & 31));
      cand[2] = (uint8_t)(2 + ((cand_left - 1) & 31));
    }
  } else {
    cand[0] = (uint8_t)cand_left; cand[1] = (uint8_t)cand_up;
    cand[2] = (cand[0] != INTRA_PLANAR && cand[1] != INTRA_PLANAR) ? INTRA_PLANAR
            : ((cand[0] != INTRA_DC && cand[1] != INTRA_DC) ? INTRA_DC : INTRA_ANGULAR_26);
  }

  int mode;
  if (prev_flag) {
    mode = cand[gs.mpm_idx];
  } else {
    if (cand[0] > cand[1]) ENT_SWAP(uint8_t, cand[0], cand[1]);
    if (cand[0] > cand[2]) ENT_SWAP(uint8_t, cand[0], cand[2]);
    if (cand[1] > cand[2]) ENT_SWAP(uint8_t, cand[1], cand[2]);
    mode = gs.rem_intra_luma_pred_mode;
    for (int i = 0; i < 3; i++) if (mode >= cand[i]) mode++;
  }

  int lx = x_pu - (gs.x_ctb >> gs.log2_min_pu);
  int ly = y_pu - (gs.y_ctb >> gs.log2_min_pu);
  for (int yy = 0; yy < n_pu; yy++) {
    fill_u8_span(&ls_ctb_ipm[ly + yy][lx], (uint8_t)mode, n_pu);
    for (int xx = 0; xx < n_pu; xx++)
      ls_ctb_mvf[ly + yy][lx + xx].pred_flag = HEVC_ENT_PF_INTRA;
  }
  return mode;
}

static void hls_prediction_unit(int x0, int y0, int nPbW, int nPbH, int log2_cb_size, int partIdx)
{
  const hevc_ent_job_t *j = gs.j;
  hevc_ent_mvf_t cur_mv;
  memset(&cur_mv, 0, sizeof(cur_mv));
  int x_cb = x0 >> gs.log2_min_cb, y_cb = y0 >> gs.log2_min_cb;
  int skip = skip_at_cb(x_cb, y_cb);
  int merge_idx = 0;

  RC_LOAD();
  if (!skip) gs.merge_flag = (uint8_t)RC_CABAC(MERGE_FLAG_OFFSET);
  if (skip || gs.merge_flag) {
    merge_idx = (j->max_num_merge_cand > 1) ? ent_merge_idx_decode_r(&rc_low, &rc_range) : 0;
    RC_FLUSH();
    luma_mv_merge_mode(x0, y0, nPbW, nPbH, log2_cb_size, partIdx, merge_idx, &cur_mv);
  } else {
    set_neighbour_available(x0, y0, nPbW, nPbH);
    int pred_idc = (j->slice_type == HEVC_ENT_SLICE_B) ? ent_inter_pred_idc_decode_r(&rc_low, &rc_range, nPbW, nPbH) : PRED_L0;
    if (pred_idc != PRED_L1) {
      if (j->rpl[0].nb_refs) cur_mv.ref_idx0 = (int8_t)ent_ref_idx_lx_decode_r(&rc_low, &rc_range, j->rpl[0].nb_refs);
      cur_mv.pred_flag = HEVC_ENT_PF_L0;
      ent_mvd_coding_r(&rc_low, &rc_range);
      int mvp_flag = RC_CABAC(MVP_LX_FLAG_OFFSET);
      luma_mv_mvp_mode_lx(x0, y0, nPbW, nPbH, &cur_mv, mvp_flag, 0);
      cur_mv.mv[0].x += gs.mvd_x;
      cur_mv.mv[0].y += gs.mvd_y;
    }
    if (pred_idc != PRED_L0) {
      if (j->rpl[1].nb_refs) cur_mv.ref_idx1 = (int8_t)ent_ref_idx_lx_decode_r(&rc_low, &rc_range, j->rpl[1].nb_refs);
      if (j->mvd_l1_zero_flag && pred_idc == PRED_BI) {
        gs.mvd_x = 0; gs.mvd_y = 0;
      } else {
        ent_mvd_coding_r(&rc_low, &rc_range);
      }
      cur_mv.pred_flag += HEVC_ENT_PF_L1;
      int mvp_flag = RC_CABAC(MVP_LX_FLAG_OFFSET);
      luma_mv_mvp_mode_lx(x0, y0, nPbW, nPbH, &cur_mv, mvp_flag, 1);
      cur_mv.mv[1].x += gs.mvd_x;
      cur_mv.mv[1].y += gs.mvd_y;
    }
    RC_FLUSH();
  }

  int lx = (x0 - gs.x_ctb) >> gs.log2_min_pu;
  int ly = (y0 - gs.y_ctb) >> gs.log2_min_pu;
  int nw = nPbW >> gs.log2_min_pu, nh = nPbH >> gs.log2_min_pu;
  for (int yy = 0; yy < nh; yy++)
    for (int xx = 0; xx < nw; xx++)
      ls_ctb_mvf[ly + yy][lx + xx] = cur_mv;

  int wflag = (j->slice_type == HEVC_ENT_SLICE_P && j->weighted_pred_flag) ||
              (j->slice_type == HEVC_ENT_SLICE_B && j->weighted_bipred_flag);
  hevc_rec_inter_t ri;
  ri.op        = HEVC_REC_OP_INTER;
  ri.flags     = (uint8_t)((cur_mv.pred_flag & 3) | (wflag ? 4 : 0));
  ri.ref0      = (cur_mv.pred_flag & HEVC_ENT_PF_L0) ? j->rpl[0].slot[cur_mv.ref_idx0] : 0;
  ri.ref1      = (cur_mv.pred_flag & HEVC_ENT_PF_L1) ? j->rpl[1].slot[cur_mv.ref_idx1] : 0;
  ri.x0        = (uint8_t)(x0 - gs.x_ctb);
  ri.y0        = (uint8_t)(y0 - gs.y_ctb);
  ri.w         = (uint8_t)nPbW;
  ri.h         = (uint8_t)nPbH;
  ri.mv0x      = cur_mv.mv[0].x;
  ri.mv0y      = cur_mv.mv[0].y;
  ri.mv1x      = cur_mv.mv[1].x;
  ri.mv1y      = cur_mv.mv[1].y;
  ri.slice_idx = 0;
  ri.ref_idx0  = (uint8_t)cur_mv.ref_idx0;
  ri.ref_idx1  = (uint8_t)cur_mv.ref_idx1;
  ent_rec_append(&ri, sizeof(ri));
}

static int hls_coding_unit(int x0, int y0, int log2_cb_size)
{
  const hevc_ent_job_t *j = gs.j;
  int cb_sz = 1 << log2_cb_size;
  int len   = cb_sz >> gs.log2_min_cb;
  int x_cb  = x0 >> gs.log2_min_cb, y_cb = y0 >> gs.log2_min_cb;
  int lx_cb = (x0 - gs.x_ctb) >> gs.log2_min_cb;
  int ly_cb = (y0 - gs.y_ctb) >> gs.log2_min_cb;
  int qp_block_mask = (1 << (gs.log2_ctb - j->diff_cu_qp_delta_depth)) - 1;

  gs.cu_x           = x0;
  gs.cu_y           = y0;
  gs.cu_pred_mode   = MODE_INTRA;
  gs.cu_part_mode   = PART_2Nx2N;
  gs.cu_intra_split = 0;
  for (int x = 0; x < 4; x++) gs.intra_pred_mode[x] = 1;

  RC_LOAD();
  if (j->transquant_bypass_enable_flag) {
    gs.cu_tq_bypass = RC_CABAC(CU_TRANSQUANT_BYPASS_FLAG_OFFSET);
    if (gs.cu_tq_bypass) set_deblocking_bypass(x0, y0, log2_cb_size);
  } else {
    gs.cu_tq_bypass = 0;
  }

  uint8_t skip_flag = 0;
  if (j->slice_type != HEVC_ENT_SLICE_I) {
    int x0b = (int)ent_zero_extend((uint32_t)x0, (uint32_t)gs.log2_ctb);
    int y0b = (int)ent_zero_extend((uint32_t)y0, (uint32_t)gs.log2_ctb);
    skip_flag = (uint8_t)ent_skip_flag_decode_r(&rc_low, &rc_range, x0b, y0b, x_cb, y_cb);
    gs.cu_pred_mode = skip_flag ? MODE_SKIP : MODE_INTER;
  }
  for (int yy = 0; yy < len; yy++)
    fill_u8_span(&ls_ctb_skip[ly_cb + yy][lx_cb], skip_flag, len);

  if (skip_flag) {
    RC_FLUSH();
    hls_prediction_unit(x0, y0, cb_sz, cb_sz, log2_cb_size, 0);
    intra_prediction_unit_default_value(x0, y0, log2_cb_size);
    if (!j->disable_deblocking_filter_flag)
      deblocking_boundary_strengths(x0, y0, log2_cb_size);
  } else {
    int pcm_flag = 0;
    if (j->slice_type != HEVC_ENT_SLICE_I)
      gs.cu_pred_mode = RC_CABAC(PRED_MODE_FLAG_OFFSET);
    if (gs.cu_pred_mode != MODE_INTRA || log2_cb_size == gs.log2_min_cb) {
      gs.cu_part_mode   = ent_part_mode_decode_r(&rc_low, &rc_range, log2_cb_size);
      gs.cu_intra_split = (gs.cu_part_mode == PART_NxN && gs.cu_pred_mode == MODE_INTRA);
    }
    if (gs.cu_pred_mode == MODE_INTRA) {
      if (gs.cu_part_mode == PART_2Nx2N && j->pcm_enabled &&
          log2_cb_size >= j->log2_min_pcm_cb_size && log2_cb_size <= j->log2_max_pcm_cb_size) {
        RC_FLUSH();
        pcm_flag = get_cabac_terminate(&gs.cc);
        RC_SYNC();
      }
      if (pcm_flag) {
        intra_prediction_unit_default_value(x0, y0, log2_cb_size);
        if (hls_pcm_sample(x0, y0, log2_cb_size) < 0) return -1;
        if (j->pcm_loop_filter_disabled) set_deblocking_bypass(x0, y0, log2_cb_size);
        RC_SYNC();
      } else {
        static const uint8_t ic_tbl[4] = { 0, 26, 10, 1 };
        uint8_t prev[4];
        int spl = (gs.cu_part_mode == PART_NxN), pb_sz = cb_sz >> spl, side = spl + 1;
        for (int i = 0; i < side; i++)
          for (int k = 0; k < side; k++)
            prev[2 * i + k] = (uint8_t)RC_CABAC(PREV_INTRA_LUMA_PRED_FLAG_OFFSET);
        for (int i = 0; i < side; i++) {
          for (int k = 0; k < side; k++) {
            if (prev[2 * i + k]) gs.mpm_idx = ent_mpm_idx_decode_r(&rc_low, &rc_range);
            else                 gs.rem_intra_luma_pred_mode = ent_rem_intra_luma_pred_mode_decode_r(&rc_low, &rc_range);
            gs.intra_pred_mode[2 * i + k] = (uint8_t)luma_intra_pred_mode(
                x0 + pb_sz * k, y0 + pb_sz * i, pb_sz, prev[2 * i + k]);
          }
        }
        if (j->chroma_format_idc) {
          int cm = ent_intra_chroma_pred_mode_decode_r(&rc_low, &rc_range);
          gs.chroma_mode_c = (uint8_t)cm;
          gs.intra_pred_mode_c = (cm != 4)
            ? (uint8_t)((gs.intra_pred_mode[0] == ic_tbl[cm]) ? 34 : ic_tbl[cm])
            : gs.intra_pred_mode[0];
        }
      }
    } else {
      intra_prediction_unit_default_value(x0, y0, log2_cb_size);
      RC_FLUSH();
      switch (gs.cu_part_mode) {
        case PART_2Nx2N: hls_prediction_unit(x0, y0, cb_sz, cb_sz, log2_cb_size, 0); break;
        case PART_2NxN:  hls_prediction_unit(x0, y0, cb_sz, cb_sz/2, log2_cb_size, 0);
                         hls_prediction_unit(x0, y0 + cb_sz/2, cb_sz, cb_sz/2, log2_cb_size, 1); break;
        case PART_Nx2N:  hls_prediction_unit(x0, y0, cb_sz/2, cb_sz, log2_cb_size, 0);
                         hls_prediction_unit(x0 + cb_sz/2, y0, cb_sz/2, cb_sz, log2_cb_size, 1); break;
        case PART_2NxnU: hls_prediction_unit(x0, y0, cb_sz, cb_sz/4, log2_cb_size, 0);
                         hls_prediction_unit(x0, y0 + cb_sz/4, cb_sz, cb_sz*3/4, log2_cb_size, 1); break;
        case PART_2NxnD: hls_prediction_unit(x0, y0, cb_sz, cb_sz*3/4, log2_cb_size, 0);
                         hls_prediction_unit(x0, y0 + cb_sz*3/4, cb_sz, cb_sz/4, log2_cb_size, 1); break;
        case PART_nLx2N: hls_prediction_unit(x0, y0, cb_sz/4, cb_sz, log2_cb_size, 0);
                         hls_prediction_unit(x0 + cb_sz/4, y0, cb_sz*3/4, cb_sz, log2_cb_size, 1); break;
        case PART_nRx2N: hls_prediction_unit(x0, y0, cb_sz*3/4, cb_sz, log2_cb_size, 0);
                         hls_prediction_unit(x0 + cb_sz*3/4, y0, cb_sz/4, cb_sz, log2_cb_size, 1); break;
        case PART_NxN:   hls_prediction_unit(x0, y0, cb_sz/2, cb_sz/2, log2_cb_size, 0);
                         hls_prediction_unit(x0 + cb_sz/2, y0, cb_sz/2, cb_sz/2, log2_cb_size, 1);
                         hls_prediction_unit(x0, y0 + cb_sz/2, cb_sz/2, cb_sz/2, log2_cb_size, 2);
                         hls_prediction_unit(x0 + cb_sz/2, y0 + cb_sz/2, cb_sz/2, cb_sz/2, log2_cb_size, 3); break;
      }
      RC_SYNC();
    }
    if (!pcm_flag) {
      int rqt_root = 1;
      if (gs.cu_pred_mode != MODE_INTRA && !(gs.cu_part_mode == PART_2Nx2N && gs.merge_flag))
        rqt_root = RC_CABAC(NO_RESIDUAL_DATA_FLAG_OFFSET);
      RC_FLUSH();
      if (rqt_root) {
        static const int zcbf[2] = { 0, 0 };
        gs.cu_max_tr_depth = (gs.cu_pred_mode == MODE_INTRA)
                             ? (int)(j->max_tr_depth_intra + gs.cu_intra_split)
                             : (int)j->max_tr_depth_inter;
        if (hls_transform_tree(x0, y0, x0, y0, x0, y0, log2_cb_size, log2_cb_size, 0, 0, zcbf, zcbf) < 0)
          return -1;
      } else if (!j->disable_deblocking_filter_flag) {
        deblocking_boundary_strengths(x0, y0, log2_cb_size);
      }
    }
  }

  if (j->cu_qp_delta_enabled_flag && gs.tu_is_qp_delta_coded == 0)
    set_qPy(x0, y0);

  for (int yy = 0; yy < len; yy++) {
    fill_u8_span((uint8_t *)&ls_ctb_qp[ly_cb + yy][lx_cb], (uint8_t)gs.qp_y, len);
    fill_u8_span((uint8_t *)&ls_row_qp[ly_cb + yy][x_cb],  (uint8_t)gs.qp_y, len);
    fill_u8_span(&ls_ctb_ctd[ly_cb + yy][lx_cb], (uint8_t)gs.ct_depth, len);
  }
  if (((x0 + cb_sz) & qp_block_mask) == 0 && ((y0 + cb_sz) & qp_block_mask) == 0)
    gs.qp_y_pred = gs.qp_y;
  return 0;
}

static int hls_coding_quadtree(int x0, int y0, int log2_cb_size, int cb_depth)
{
  const hevc_ent_job_t *j = gs.j;
  int cb_sz = 1 << log2_cb_size;
  gs.ct_depth = cb_depth;
  int split;
  if (x0 + cb_sz <= gs.width && y0 + cb_sz <= gs.height && log2_cb_size > gs.log2_min_cb)
    split = ent_split_cu_flag_decode(cb_depth, x0, y0);
  else
    split = (log2_cb_size > gs.log2_min_cb);

  if (j->cu_qp_delta_enabled_flag && log2_cb_size >= gs.log2_ctb - j->diff_cu_qp_delta_depth) {
    gs.tu_is_qp_delta_coded = 0;
    gs.tu_qp_delta = 0;
  }
  if (j->cu_chroma_qp_offset_enabled_flag && log2_cb_size >= gs.log2_ctb - (int)j->diff_cu_chroma_qp_offset_depth)
    gs.tu_is_cqp_coded = 0;

  if (split) {
    int qp_mask = (1 << (gs.log2_ctb - j->diff_cu_qp_delta_depth)) - 1;
    int half = cb_sz >> 1, x1 = x0 + half, y1 = y0 + half;
    int more = hls_coding_quadtree(x0, y0, log2_cb_size - 1, cb_depth + 1);
    if (more < 0) return more;
    if (more && x1 < gs.width) {
      more = hls_coding_quadtree(x1, y0, log2_cb_size - 1, cb_depth + 1);
      if (more < 0) return more;
    }
    if (more && y1 < gs.height) {
      more = hls_coding_quadtree(x0, y1, log2_cb_size - 1, cb_depth + 1);
      if (more < 0) return more;
    }
    if (more && x1 < gs.width && y1 < gs.height) {
      more = hls_coding_quadtree(x1, y1, log2_cb_size - 1, cb_depth + 1);
      if (more < 0) return more;
    }
    if (((x0 + cb_sz) & qp_mask) == 0 && ((y0 + cb_sz) & qp_mask) == 0)
      gs.qp_y_pred = gs.qp_y;
    return more ? ((x1 + half) < gs.width || (y1 + half) < gs.height) : 0;
  }

  if (hls_coding_unit(x0, y0, log2_cb_size) < 0)
    return -1;
  if ((x0 + cb_sz >= gs.width || !((x0 + cb_sz) & (gs.ctb_size - 1))) &&
      (y0 + cb_sz >= gs.height || !((y0 + cb_sz) & (gs.ctb_size - 1)))) {
    return !get_cabac_terminate(&gs.cc);
  }
  return 1;
}

static void hls_sao_param(int rx, int ry)
{
  const hevc_ent_job_t *j = gs.j;
  hevc_spu_sao_ctb_t *sao = &ls_row_sao[rx];
  memset(sao, 0, sizeof(*sao));
  sao->filter_slice_edges = j->slice_loop_filter_across_slices_enabled_flag;
  sao->slice_addr = 0;
  sao->tile_id    = 0;

  RC_LOAD();
  int merge_l = 0, merge_u = 0;
  if (j->slice_sao_flag[0] || j->slice_sao_flag[1]) {
    if (rx > 0 && gs.ctb_left_flag) merge_l = ent_sao_merge_flag_decode_r(&rc_low, &rc_range);
    if (ry > 0 && !merge_l && gs.ctb_up_flag) merge_u = ent_sao_merge_flag_decode_r(&rc_low, &rc_range);
  }
  for (int c = 0; c < (j->chroma_format_idc ? 3 : 1); c++) {
    const hevc_spu_sao_ctb_t *src = merge_l ? &ls_row_sao[rx - 1]
                                  : (merge_u ? &ls_top_sao[rx] : NULL);
    int scale = (c == 0) ? j->log2_sao_offset_scale_luma : j->log2_sao_offset_scale_chroma;
    if (!j->slice_sao_flag[c]) {
      sao->type_idx[c] = HEVC_SAO_NOT_APPLIED;
      continue;
    }
    if (c == 2) {
      sao->type_idx[2] = sao->type_idx[1];
      sao->eo_class[2] = sao->eo_class[1];
    } else {
      sao->type_idx[c] = src ? src->type_idx[c] : (uint8_t)ent_sao_type_idx_decode_r(&rc_low, &rc_range);
    }
    if (sao->type_idx[c] == HEVC_SAO_NOT_APPLIED) continue;

    if (src) {
      for (int i = 0; i < 5; i++) sao->offset_val[c][i] = src->offset_val[c][i];
      sao->band_position[c] = src->band_position[c];
      if (c != 2) sao->eo_class[c] = src->eo_class[c];
      continue;
    }

    int16_t abs_v[4];
    int8_t  sgn_v[4] = {0,0,0,0};
    for (int i = 0; i < 4; i++) abs_v[i] = (int16_t)ent_sao_offset_abs_decode_r(&rc_low, &rc_range, gs.bit_depth);
    if (sao->type_idx[c] == HEVC_SAO_BAND) {
      for (int i = 0; i < 4; i++)
        sgn_v[i] = abs_v[i] ? (int8_t)RC_BYPASS_R(&rc_low, &rc_range) : 0;
      sao->band_position[c] = (uint8_t)ent_sao_band_pos_decode_r(&rc_low, &rc_range);
    } else if (c != 2) {
      sao->eo_class[c] = (uint8_t)ent_sao_eo_class_decode_r(&rc_low, &rc_range);
    }
    sao->offset_val[c][0] = 0;
    for (int i = 0; i < 4; i++) {
      int16_t ov = abs_v[i];
      if (sao->type_idx[c] == HEVC_SAO_EDGE) {
        if (i > 1) ov = (int16_t)-ov;
      } else if (sgn_v[i]) {
        ov = (int16_t)-ov;
      }
      sao->offset_val[c][i + 1] = (int16_t)(ov * (1 << scale));
    }
  }
  RC_FLUSH();
}

/* ---------- CTB Row & WPP Main Driver ---------- */

static int hevc_spu_ent_run_inner(const hevc_ent_job_t *j)
{
  if (((uint32_t)j->rec_ea & 15u) != 0u || (j->rec_row_stride & 15u) != 0u)
    return -10;
  memset(&gs, 0, sizeof(gs));
  gs.j           = j;
  gs.log2_ctb    = (int)j->log2_ctb_size;
  gs.ctb_size    = 1 << gs.log2_ctb;
  gs.log2_min_cb = (int)j->log2_min_cb_size;
  gs.log2_min_pu = (int)j->log2_min_pu_size;
  gs.log2_min_tb = (int)j->log2_min_tb_size;
  gs.ctb_pu      = 1 << (gs.log2_ctb - gs.log2_min_pu);
  gs.ctb_cb      = 1 << (gs.log2_ctb - gs.log2_min_cb);
  gs.tb_mask     = (1 << (gs.log2_ctb - gs.log2_min_tb)) - 1;
  gs.width       = (int)j->width;
  gs.height      = (int)j->height;
  gs.ctb_w       = (int)j->ctb_width;
  gs.ctb_h       = (int)j->ctb_height;
  gs.min_cb_w    = (int)j->min_cb_width;
  gs.min_pu_w    = (int)j->min_pu_width;
  gs.min_tb_w    = (int)j->min_tb_width;
  gs.bs_w        = (int)j->bs_width;
  gs.qp_bd_offset= (int)j->qp_bd_offset;
  gs.bit_depth   = (int)j->bit_depth;

  init_zscan_table(gs.log2_ctb - gs.log2_min_tb, gs.tb_mask);

  if (j->scaling_list_enabled) {
    const void *p = spu_dma_get_unaligned((uint8_t *)(void *)&ls_sl, j->sl_ea, sizeof(ls_sl), 1);
    if (p != &ls_sl) memmove(&ls_sl, p, sizeof(ls_sl));
  }

  const int is_wpp = (j->entropy_coding_sync_enabled_flag && j->num_entry_points > 0);
  if (is_wpp && j->entry_meta_ea) {
    uint32_t ne = j->num_entry_points + 1u;
    if (ne > 512u) ne = 512u;
    uint32_t eb = ne * (uint32_t)sizeof(hevc_ent_entry_t);
    const void *p = spu_dma_get_unaligned((uint8_t *)(void *)ls_entries, j->entry_meta_ea, eb, 1);
    if (p != ls_entries) memmove(ls_entries, p, eb);
  }

  const int multi_ent = (is_wpp && j->ent_count > 1u);
  const int use_dyn   = (multi_ent && j->wpp_ctr_ea != 0ULL);
  int y_start = is_wpp ? (int)j->ent_idx : 0;
  int y_step  = is_wpp ? (int)j->ent_count : 1;

  if (!is_wpp) {
    if (ent_init_cabac_decoder(&gs.cc, j->nal_ea, j->nal_size) < 0)
      return -11;
    cabac_init_state();
  }

  for (int ry = use_dyn ? (int)spu_dma_fetch_add32(j->wpp_ctr_ea, 1u, ls_ent_atomic) : y_start;
       ry < gs.ctb_h;
       ry = use_dyn ? (int)spu_dma_fetch_add32(j->wpp_ctr_ea, 1u, ls_ent_atomic) : (ry + y_step)) {
    gs.ctb_y = ry;
    gs.y_ctb = ry << gs.log2_ctb;

    /* Reset row output arenas */
    int vbs_rows = 1 << (gs.log2_ctb - 2);
    for (int r = 0; r < vbs_rows; r++) {
      memset(ls_row_vbs[r], 0, (size_t)gs.bs_w);
      memset(ls_row_hbs[r], 0, (size_t)gs.bs_w);
    }
    memset(ls_row_qp, 0, sizeof(ls_row_qp));
    if (j->pcm_enabled || j->transquant_bypass_enable_flag)
      memset(ls_row_pcm, 0, sizeof(ls_row_pcm));
    memset(ls_left_mvf,  0, sizeof(ls_left_mvf));
    memset(ls_left_ipm,  0, sizeof(ls_left_ipm));
    memset(ls_left_cbf,  0, sizeof(ls_left_cbf));
    memset(ls_left_pcm,  0, sizeof(ls_left_pcm));
    memset(ls_left_qp,   0, sizeof(ls_left_qp));
    memset(ls_left_skip, 0, sizeof(ls_left_skip));
    memset(ls_left_ctd,  0, sizeof(ls_left_ctd));
    memset(&ls_tl_mvf,   0, sizeof(ls_tl_mvf));

    if (j->has_colocated_ref && j->slice_temporal_mvp_enabled_flag && j->mv_col16_in_ea) {
      int ctb16 = 1 << (gs.log2_ctb - 4);
      int w16   = gs.ctb_w * ctb16;
      uint32_t r16_b = (uint32_t)(ctb16 * w16) * (uint32_t)sizeof(hevc_ent_mvf_t);
      const void *p = spu_dma_get_unaligned(
          (uint8_t *)(void *)ls_col_mvf, j->mv_col16_in_ea + (uint64_t)(ry * ctb16 * w16) * sizeof(hevc_ent_mvf_t), r16_b, 1);
      if (p != ls_col_mvf) memmove(ls_col_mvf, p, r16_b);
    }

    if (is_wpp) {
      uint32_t ei = (uint32_t)ry;
      if (ei > j->num_entry_points) ei = j->num_entry_points;
      if (ent_init_cabac_decoder(&gs.cc, j->nal_ea + ls_entries[ei].off, ls_entries[ei].size) < 0)
        return -12;
      if (ry == 0) {
        cabac_init_state();
      } else if (!multi_ent) {
        if (gs.ctb_w == 1) {
          cabac_init_state();
        } else {
          memcpy(gs.cabac_state, gs.wpp_saved_state, HEVC_CONTEXTS);
          if (j->persistent_rice_adaptation_enabled)
            memcpy(gs.stat_coeff, gs.wpp_saved_stat, HEVC_STAT_COEFFS);
        }
      }
      gs.first_qp_group = 1;
      gs.qp_y = gs.qp_y_pred = j->slice_qp;
    } else if (ry == 0) {
      gs.first_qp_group = 1;
      gs.qp_y = gs.qp_y_pred = j->slice_qp;
    }

    gs.row_rec_ea      = j->rec_ea + (uint64_t)ry * (uint64_t)j->rec_row_stride;
    gs.rec_flushed_off = 0;
    gs.rec_row_bytes   = 0;
    gs.rec_pos         = 0;
    gs.rec_bank        = 0;
    gs.rec_dma_pending[0] = 0;
    gs.rec_dma_pending[1] = 0;
    gs.rec_overflow    = 0;

    int more_data = 1;
    for (int rx = 0; rx < gs.ctb_w && more_data > 0; rx++) {
      gs.ctb_x = rx;
      gs.x_ctb = rx << gs.log2_ctb;
      gs.ctb_addr_rs = ry * gs.ctb_w + rx;
      gs.ctb_addr_ts = gs.ctb_addr_rs; /* single-slice, !tiles */

      if (multi_ent && ry > 0) {
        const uint32_t tw0 = ent_prof_ticks();
        uint32_t need = (uint32_t)((rx + 2 <= gs.ctb_w) ? (rx + 2) : gs.ctb_w);
        uint64_t prev_sync_ea = j->wpp_sync_ea + (uint64_t)(ry - 1) * sizeof(hevc_ent_wpp_sync_t);
        uint32_t spin_cnt = 0;
        for (;;) {
          spu_dma_get_sync(&ls_wpp_sync, prev_sync_ea, 16u, 1);
          if (ls_wpp_sync.ctb_done == HEVC_ENT_WPP_ABORT)
            return -15;
          if (ls_wpp_sync.ctb_done >= need)
            break;
          if (++spin_cnt >= 50000000u)
            return -16;
          for (volatile int spin = 0; spin < 32; spin++) {}
        }
        ent_tk_wpp += tw0 - ent_prof_ticks();
        /* Pull CABAC saved WPP state at row start */
        if (rx == 0) {
          if (gs.ctb_w == 1) {
            cabac_init_state();
          } else {
            spu_dma_get_sync(&ls_wpp_sync, prev_sync_ea, sizeof(ls_wpp_sync), 1);
            memcpy(gs.cabac_state, ls_wpp_sync.cabac_state, HEVC_CONTEXTS);
            if (j->persistent_rice_adaptation_enabled)
              memcpy(gs.stat_coeff, ls_wpp_sync.stat_coeff, HEVC_STAT_COEFFS);
          }
        }
        /* Pull needed CTB + 1 right neighbor top strip from wpp_top[ry-1].ctb[rx..rx+1] */
        int cnt = (rx + 1 < gs.ctb_w) ? 2 : 1;
        uint64_t top_ea = j->wpp_top_ea + (uint64_t)(ry - 1) * sizeof(hevc_ent_wpp_top_t) +
                          (uint64_t)rx * sizeof(hevc_ent_wpp_ctb_t);
        spu_dma_get_sync(ls_wpp_top_in, top_ea, (uint32_t)cnt * (uint32_t)sizeof(hevc_ent_wpp_ctb_t), 1);
        int xpu0 = rx * gs.ctb_pu;
        int xcb0 = rx * gs.ctb_cb;
        for (int k = 0; k < cnt; k++) {
          int pu_d = xpu0 + k * gs.ctb_pu;
          int cb_d = xcb0 + k * gs.ctb_cb;
          memcpy(&ls_top_mvf[pu_d], ls_wpp_top_in[k].mvf, (size_t)gs.ctb_pu * sizeof(hevc_ent_mvf_t));
          memcpy(&ls_top_ipm[pu_d], ls_wpp_top_in[k].ipm, (size_t)gs.ctb_pu);
          memcpy(&ls_top_cbf[pu_d], ls_wpp_top_in[k].cbf, (size_t)gs.ctb_pu);
          memcpy(&ls_top_pcm[pu_d], ls_wpp_top_in[k].pcm, (size_t)gs.ctb_pu);
          memcpy(&ls_top_qp[cb_d],  ls_wpp_top_in[k].qp,  (size_t)gs.ctb_cb);
          memcpy(&ls_top_skip[cb_d],ls_wpp_top_in[k].skip,(size_t)gs.ctb_cb);
          memcpy(&ls_top_ctd[cb_d], ls_wpp_top_in[k].ctd, (size_t)gs.ctb_cb);
        }
        ls_top_sao[rx] = ls_wpp_top_in[0].sao;
      }

      /* Compute neighbor availability for CTB (rx, ry) */
      gs.ctb_left_flag     = (rx > 0);
      gs.ctb_up_flag       = (ry > 0);
      gs.ctb_up_right_flag = (ry > 0 && rx + 1 < gs.ctb_w);
      gs.ctb_up_left_flag  = (rx > 0 && ry > 0);
      gs.end_of_tiles_x    = gs.width;
      gs.end_of_tiles_y    = ENT_MIN(gs.y_ctb + gs.ctb_size, gs.height);

      memset(ls_ctb_mvf, 0, sizeof(ls_ctb_mvf));
      memset(ls_ctb_cbf, 0, sizeof(ls_ctb_cbf));
      memset(ls_ctb_pcm, 0, sizeof(ls_ctb_pcm));

      hls_sao_param(rx, ry);
      ls_row_db[rx].beta_offset = j->beta_offset;
      ls_row_db[rx].tc_offset   = j->tc_offset;

      gs.ctb_rec_start = gs.rec_row_bytes;
      more_data = hls_coding_quadtree(gs.x_ctb, gs.y_ctb, gs.log2_ctb, 0);
      if (more_data < 0 || gs.rec_overflow) {
        ent_rec_flush_all();
        return gs.rec_overflow ? -13 : -14;
      }

      ls_row_ctu[rx].off   = (uint32_t)(ry * j->rec_row_stride) + gs.ctb_rec_start;
      ls_row_ctu[rx].bytes = gs.rec_row_bytes - gs.ctb_rec_start;

      if (is_wpp && !multi_ent && (rx + 1 == 2 || (gs.ctb_w == 2 && rx + 1 == 2))) {
        memcpy(gs.wpp_saved_state, gs.cabac_state, HEVC_CONTEXTS);
        memcpy(gs.wpp_saved_stat,  gs.stat_coeff,  HEVC_STAT_COEFFS);
      }

      if (is_wpp && rx + 1 == gs.ctb_w)
        get_cabac_terminate(&gs.cc);

      /* Save 16x16 colocated MVF samples if reference frame */
      if (j->is_ref_frame) {
        int ctb16 = 1 << (gs.log2_ctb - 4);
        int col_step = 16 >> gs.log2_min_pu;
        for (int ly16 = 0; ly16 < ctb16; ly16++)
          for (int lx16 = 0; lx16 < ctb16; lx16++)
            ls_row_col16[ly16][rx * ctb16 + lx16] = ls_ctb_mvf[ly16 * col_step][lx16 * col_step];
      }

      /* Advance Left & Top CTB-edge neighbor caches */
      int pu_last = gs.ctb_pu - 1;
      int cb_last = gs.ctb_cb - 1;
      int xpu0 = rx * gs.ctb_pu;
      int xcb0 = rx * gs.ctb_cb;
      hevc_ent_mvf_t next_tl = ls_top_mvf[xpu0 + pu_last];
      for (int k = 0; k < gs.ctb_pu; k++) {
        ls_left_mvf[k] = ls_ctb_mvf[k][pu_last];
        ls_left_ipm[k] = ls_ctb_ipm[k][pu_last];
        ls_left_cbf[k] = ls_ctb_cbf[k][pu_last];
        ls_left_pcm[k] = ls_ctb_pcm[k][pu_last];
      }
      for (int k = 0; k < gs.ctb_cb; k++) {
        ls_left_qp[k]   = ls_ctb_qp[k][cb_last];
        ls_left_skip[k] = ls_ctb_skip[k][cb_last];
        ls_left_ctd[k]  = ls_ctb_ctd[k][cb_last];
      }
      memcpy(&ls_top_mvf[xpu0], &ls_ctb_mvf[pu_last][0], (size_t)gs.ctb_pu * sizeof(hevc_ent_mvf_t));
      memcpy(&ls_top_ipm[xpu0], &ls_ctb_ipm[pu_last][0], (size_t)gs.ctb_pu);
      memcpy(&ls_top_cbf[xpu0], &ls_ctb_cbf[pu_last][0], (size_t)gs.ctb_pu);
      memcpy(&ls_top_pcm[xpu0], &ls_ctb_pcm[pu_last][0], (size_t)gs.ctb_pu);
      memcpy(&ls_top_qp[xcb0],   &ls_ctb_qp[cb_last][0],   (size_t)gs.ctb_cb);
      memcpy(&ls_top_skip[xcb0], &ls_ctb_skip[cb_last][0], (size_t)gs.ctb_cb);
      memcpy(&ls_top_ctd[xcb0],  &ls_ctb_ctd[cb_last][0],  (size_t)gs.ctb_cb);
      ls_tl_mvf = next_tl;

      if (multi_ent) {
        /* Wait for previous CTB's async WPP strip writeback before overwriting ls_wpp_top_out */
        spu_dma_wait(4);
        int xpu0 = rx * gs.ctb_pu;
        int xcb0 = rx * gs.ctb_cb;
        memcpy(ls_wpp_top_out.mvf, &ls_top_mvf[xpu0], (size_t)gs.ctb_pu * sizeof(hevc_ent_mvf_t));
        ls_wpp_top_out.sao = ls_row_sao[rx];
        memcpy(ls_wpp_top_out.ipm, &ls_top_ipm[xpu0], (size_t)gs.ctb_pu);
        memcpy(ls_wpp_top_out.cbf, &ls_top_cbf[xpu0], (size_t)gs.ctb_pu);
        memcpy(ls_wpp_top_out.pcm, &ls_top_pcm[xpu0], (size_t)gs.ctb_pu);
        memcpy(ls_wpp_top_out.qp,  &ls_top_qp[xcb0],  (size_t)gs.ctb_cb);
        memcpy(ls_wpp_top_out.skip,&ls_top_skip[xcb0],(size_t)gs.ctb_cb);
        memcpy(ls_wpp_top_out.ctd, &ls_top_ctd[xcb0], (size_t)gs.ctb_cb);

        uint64_t my_ctb_ea = j->wpp_top_ea + (uint64_t)ry * sizeof(hevc_ent_wpp_top_t) +
                             (uint64_t)rx * sizeof(hevc_ent_wpp_ctb_t);
        uint64_t my_sync_ea = j->wpp_sync_ea + (uint64_t)ry * sizeof(hevc_ent_wpp_sync_t);
        spu_dma_put_async(&ls_wpp_top_out, my_ctb_ea, sizeof(ls_wpp_top_out), 4);
        if (rx == 1 || (gs.ctb_w == 1 && rx == 0)) {
          ls_wpp_sync_out.ctb_done = (uint32_t)rx;
          memcpy(ls_wpp_sync_out.cabac_state, gs.cabac_state, HEVC_CONTEXTS);
          memcpy(ls_wpp_sync_out.stat_coeff,  gs.stat_coeff,  HEVC_STAT_COEFFS);
          spu_dma_putb_async(&ls_wpp_sync_out, my_sync_ea, sizeof(ls_wpp_sync_out), 4);
        }
        ls_wpp_done_buf[0] = (uint32_t)(rx + 1);
        spu_dma_putb_async(ls_wpp_done_buf, my_sync_ea, 16u, 4);
      }
    }
    if (multi_ent)
      spu_dma_wait(4);
    if (!is_wpp && !more_data && ry < gs.ctb_h - 1) {
      ent_rec_flush_all();
      return -17;
    }
    if (is_wpp && multi_ent && !more_data && gs.ctb_x + 1 < gs.ctb_w) {
      ent_rec_flush_all();
      return -18;
    }
    if (!multi_ent)
      memcpy(ls_top_sao, ls_row_sao, (size_t)gs.ctb_w * sizeof(hevc_spu_sao_ctb_t));

    /* Flush CTB Row outputs to Main RAM (async fast path when 16B aligned) */
    ent_rec_flush_all();
    {
      uint32_t ctu_b = (uint32_t)gs.ctb_w * (uint32_t)sizeof(hevc_spu_ctu_entry_t);
      uint64_t ctu_ea = j->ctu_tab_ea + (uint64_t)(ry * gs.ctb_w) * sizeof(hevc_spu_ctu_entry_t);
      if (((ctu_ea | ctu_b) & 15ULL) == 0ULL) spu_dma_put_async(ls_row_ctu, ctu_ea, ctu_b, 4);
      else spu_dma_put_unaligned(ls_dma_scr, ctu_ea, (const uint8_t *)(const void *)ls_row_ctu, ctu_b, 1);

      uint32_t sao_b = (uint32_t)gs.ctb_w * (uint32_t)sizeof(hevc_spu_sao_ctb_t);
      uint64_t sao_ea = j->sao_ea + (uint64_t)(ry * gs.ctb_w) * sizeof(hevc_spu_sao_ctb_t);
      if (((sao_ea | sao_b) & 15ULL) == 0ULL) spu_dma_put_async(ls_row_sao, sao_ea, sao_b, 4);
      else spu_dma_put_unaligned(ls_dma_scr, sao_ea, (const uint8_t *)(const void *)ls_row_sao, sao_b, 1);

      uint32_t db_b = (uint32_t)gs.ctb_w * (uint32_t)sizeof(hevc_spu_deblock_ctb_t);
      uint64_t db_ea = j->deblock_ea + (uint64_t)(ry * gs.ctb_w) * sizeof(hevc_spu_deblock_ctb_t);
      if (((db_ea | db_b) & 15ULL) == 0ULL) spu_dma_put_async(ls_row_db, db_ea, db_b, 4);
      else spu_dma_put_unaligned(ls_dma_scr, db_ea, (const uint8_t *)(const void *)ls_row_db, db_b, 1);
    }
    int y_bs_start = (ry * gs.ctb_size) >> 2;
    int y_bs_max   = (gs.height + 3) >> 2;
    int bs_cnt     = vbs_rows;
    if (y_bs_start + bs_cnt > y_bs_max) bs_cnt = y_bs_max - y_bs_start;
    if (((j->vertical_bs_ea | j->horizontal_bs_ea | (uint64_t)gs.bs_w) & 15ULL) == 0ULL) {
      int qn = 0;
      for (int r = 0; r < bs_cnt; r++) {
        uint64_t row_off = (uint64_t)(y_bs_start + r) * (uint64_t)gs.bs_w;
        spu_dma_put_async(ls_row_vbs[r], j->vertical_bs_ea + row_off,   (uint32_t)gs.bs_w, 4);
        spu_dma_put_async(ls_row_hbs[r], j->horizontal_bs_ea + row_off, (uint32_t)gs.bs_w, 4);
        qn += 2;
        if (qn >= 12) { spu_dma_wait(4); qn = 0; }
      }
      if (qn > 0) spu_dma_wait(4);
    } else {
      for (int r = 0; r < bs_cnt; r++) {
        uint64_t row_off = (uint64_t)(y_bs_start + r) * (uint64_t)gs.bs_w;
        spu_dma_put_unaligned(ls_dma_scr, j->vertical_bs_ea + row_off,   ls_row_vbs[r], (uint32_t)gs.bs_w, 1);
        spu_dma_put_unaligned(ls_dma_scr, j->horizontal_bs_ea + row_off, ls_row_hbs[r], (uint32_t)gs.bs_w, 1);
      }
    }
    if (j->pcm_enabled || j->transquant_bypass_enable_flag) {
      int y_pu_start = ry * gs.ctb_pu;
      int y_pu_max   = (gs.height + (1 << gs.log2_min_pu) - 1) >> gs.log2_min_pu;
      int pu_cnt     = gs.ctb_pu;
      if (y_pu_start + pu_cnt > y_pu_max) pu_cnt = y_pu_max - y_pu_start;
      if (((j->is_pcm_ea | (uint64_t)gs.min_pu_w) & 15ULL) == 0ULL) {
        int qn = 0;
        for (int r = 0; r < pu_cnt; r++) {
          spu_dma_put_async(ls_row_pcm[r], j->is_pcm_ea + (uint64_t)(y_pu_start + r) * (uint64_t)gs.min_pu_w,
                            (uint32_t)gs.min_pu_w, 4);
          if (++qn >= 12) { spu_dma_wait(4); qn = 0; }
        }
      } else {
        for (int r = 0; r < pu_cnt; r++) {
          spu_dma_put_unaligned(ls_dma_scr, j->is_pcm_ea + (uint64_t)(y_pu_start + r) * (uint64_t)gs.min_pu_w,
                                ls_row_pcm[r], (uint32_t)gs.min_pu_w, 1);
        }
      }
    }
    int y_cb_start = ry * gs.ctb_cb;
    int y_cb_max   = (gs.height + (1 << gs.log2_min_cb) - 1) >> gs.log2_min_cb;
    int cb_cnt     = gs.ctb_cb;
    if (y_cb_start + cb_cnt > y_cb_max) cb_cnt = y_cb_max - y_cb_start;
    if (((j->qp_y_tab_ea | (uint64_t)gs.min_cb_w) & 15ULL) == 0ULL) {
      for (int r = 0; r < cb_cnt; r++) {
        spu_dma_put_async(ls_row_qp[r], j->qp_y_tab_ea + (uint64_t)(y_cb_start + r) * (uint64_t)gs.min_cb_w,
                          (uint32_t)gs.min_cb_w, 4);
      }
    } else {
      for (int r = 0; r < cb_cnt; r++) {
        spu_dma_put_unaligned(ls_dma_scr, j->qp_y_tab_ea + (uint64_t)(y_cb_start + r) * (uint64_t)gs.min_cb_w,
                              (const uint8_t *)(const void *)ls_row_qp[r], (uint32_t)gs.min_cb_w, 1);
      }
    }
    const uint32_t td0 = ent_prof_ticks();
    if (j->is_ref_frame && j->mv_col16_out_ea) {
      int ctb16 = 1 << (gs.log2_ctb - 4);
      int w16   = gs.ctb_w * ctb16;
      uint32_t col_b = (uint32_t)w16 * (uint32_t)sizeof(hevc_ent_mvf_t);
      for (int ly16 = 0; ly16 < ctb16; ly16++) {
        uint64_t dst_ea = j->mv_col16_out_ea + (uint64_t)((ry * ctb16 + ly16) * w16) * sizeof(hevc_ent_mvf_t);
        if (((dst_ea | col_b) & 15ULL) == 0ULL) {
          spu_dma_put_async(ls_row_col16[ly16], dst_ea, col_b, 4);
        } else {
          spu_dma_put_unaligned(ls_dma_scr, dst_ea,
                                (const uint8_t *)(const void *)ls_row_col16[ly16], col_b, 1);
        }
      }
    }
    spu_dma_wait(4);
    ent_tk_dma += td0 - ent_prof_ticks();
  }
  return 0;
}

int hevc_spu_ent_run(const hevc_ent_job_t *j)
{
  ent_tk_resid = 0u;
  ent_tk_bs    = 0u;
  ent_tk_dma   = 0u;
  ent_tk_wpp   = 0u;
  const uint32_t t0 = ent_prof_ticks();
  int r = hevc_spu_ent_run_inner(j);
  const uint32_t t1 = ent_prof_ticks();
  if (r >= 0 && j->ent_idx == 0u && j->wpp_sync_ea != 0ULL && j->ctb_height > 0u) {
    uint32_t ep[8] __attribute__((aligned(16)));
    ep[0] = t0 - t1;
    ep[1] = ent_tk_resid;
    ep[2] = ent_tk_bs;
    ep[3] = ent_tk_dma;
    ep[4] = ent_tk_wpp;
    ep[5] = 0u;
    ep[6] = 0u;
    ep[7] = 0u;
    spu_dma_put_sync(ep,
                     j->wpp_sync_ea + (uint64_t)j->ctb_height * sizeof(hevc_ent_wpp_sync_t) + 128ULL,
                     32u, 1);
  }
  if (r < 0 && r != -15 && j->entropy_coding_sync_enabled_flag && j->num_entry_points > 0u &&
      j->ent_count > 1u && j->wpp_sync_ea != 0ULL) {
    spu_dma_wait(4);
    ls_wpp_sync_out.ctb_done = HEVC_ENT_WPP_ABORT;
    for (uint32_t ar = 0; ar < j->ctb_height; ar++) {
      spu_dma_put_sync(&ls_wpp_sync_out,
                       j->wpp_sync_ea + (uint64_t)ar * sizeof(hevc_ent_wpp_sync_t),
                       16u, 1);
    }
  }
  return r;
}

#ifndef HEVC_ENT_HOST_TEST
void hevc_ent_get_pack_arenas(uint8_t **pix, uint8_t **src, uint8_t **dst)
{
  *pix = ent_ws.raw;          /* 16,384 B (2 x 8192 B) */
  *src = ent_ws.raw + 16384;  /*  8,192 B (2 x 4096 B) */
  *dst = ent_ws.raw + 24576;  /*  4,352 B (2 x 2176 B) */
}

void hevc_ent_get_sao_arenas(uint8_t **src, uint8_t **dst, uint8_t **pix, uint8_t **dma)
{
  *src = ent_ws.raw;                       /* 10,880 B */
  *dst = ent_ws.raw + 10880;               /* 10,880 B */
  *pix = ent_ws.raw + 21760;               /* 41,472 B */
  *dma = ent_ws.raw + 21760 + 41472;       /*  8,256 B */
}
#endif
