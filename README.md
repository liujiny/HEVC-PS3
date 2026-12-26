# Movian HEVC (PS3 Experimental HEVC Software Decoder With Hardware assist)

[![Platform](https://img.shields.io/badge/Platform-PlayStation%203-blue.svg)](https://en.wikipedia.org/wiki/PlayStation_3)
[![Architecture](https://img.shields.io/badge/Architecture-Cell%20B.E.%20(SPU)%20%2B%20RSX-lightgrey.svg)](https://en.wikipedia.org/wiki/Cell_(processor))
[![Codec](https://img.shields.io/badge/Codec-H.265%20%2F%20HEVC%20(8--bit%20%26%2010--bit)-blueviolet.svg)](https://ffmpeg.org/)
[![Title ID](https://img.shields.io/badge/Title%20ID-HTSS00005-purple.svg)](https://rpcs3.net/)
[![License](https://img.shields.io/badge/License-GPLv3-red.svg)](LICENSE)

**Movian HEVC** (`PS3-Movian-HEVC`) is an **experimental project** focused on building a software decoder with hardware-accelerated **H.265 / HEVC (Main & Main 10)** video decoder for the **Sony PlayStation 3**, offloading compute-heavy HEVC decoding stages to the Cell Broadband Engine's **SPUs (Synergistic Processing Units)** and delivering zero-copy planar surfaces directly to the **RSX GPU**.

---

## Project Scope & Disclaimer

> [!IMPORTANT]
> - **Experimental HEVC Decoder First:** This repository exists primarily as a proof-of-concept and engineering experiment to harness PS3 hardware (Cell SPEs + RSX) for modern H.265/HEVC decoding.
> - **Not Media Player Maintenance Project:** General media player features, UI/plugin additions, unrelated bug fixes, and long-term maintenance of the surrounding media player are **not** primary goals of this repository.
> - **Open Reuse with Attribution:** Anyone is welcome to take, adapt, and modify this SPU/RSX HEVC decoder implementation for use in other video players or PS3 homebrew projects—**provided clear credit is given** to where this decoder originated (`fendimaharsi0-sketch` / `PS3-Movian-HEVC`).

---

## HEVC Hardware Offload Architecture

The decoder splits H.265/HEVC decoding between the Cell PPE (FFmpeg demux/slice header parsing) and dedicated SPU ELF microprograms running across available SPEs:

- **SPU Entropy Decoding (`spu_hevc_ent.elf`):** Offloads CABAC / residual syntax parsing (`hevc_spu_ent.c`) with Wavefront Parallel Processing (WPP) and atomic row work-stealing across SPEs.
- **SPU Reconstruction & Loop Filters (`spu_hevc.elf`):**
  - **Recon (`hevc_spu_recon.c`):** Intra prediction, Motion Compensation (with DMA prefetch), and integer IDCT/DST transforms.
  - **In-Loop Deblocking (`hevc_spu_deblock.c`):** Vertical & horizontal luma/chroma deblocking with zero-BS chunk early-skip.
  - **SAO (`hevc_spu_sao.c`):** Sample Adaptive Offset (Band & Edge Offset) across 8-bit and 10-bit planes.
  - **RSX Zero-Copy Packing (`hevc_spu_pack.c`):** 10-bit-to-8-bit Bayer ordered dithering and planar YUV420 output written directly into `gcmMapMainMemory`-mapped XDR buffers sampled by the RSX GPU (`CELL` engine).
- **Key Decoder Sources:**
  - PPU Bridge & Async Pipeline: [`src/arch/ps3/ps3_hevc.c`](src/arch/ps3/ps3_hevc.c), [`src/arch/ps3/ps3_hevc_spu.c`](src/arch/ps3/ps3_hevc_spu.c)
  - SPU Kernels: [`src/arch/ps3/spu_hevc/`](src/arch/ps3/spu_hevc/)
  - FFmpeg HEVC Hook Points: [`ext/ffmpeg/libavcodec/hevc/`](ext/ffmpeg/libavcodec/hevc/)

---

## Building

### Prerequisites
- **OS:** Linux (`x86_64`) or macOS (`ARM64` / `x86_64`)
- **Host Tools:** `make`, `gcc`, `curl`, `tar`, `git`, `pkg-config`, `python3`, and standard build utilities

### 1. Prepare the PS3 SDK (`PSL1GHT v2`)
Download and extract the prebuilt PSL1GHT v2 toolchain (`Cruslan/ps3dev`) locally into `./ps3dev`:

```bash
make prepare
```

*(Alternatively, set `PS3DEV` to an existing PSL1GHT v2 installation that includes `ppu-gcc` and `spu-gcc`.)*

### 2. Compile & Package
Build FFmpeg, both SPU HEVC microprograms (`spu_hevc.elf` & `spu_hevc_ent.elf`), the main PPU executable, and the installable PS3 `.pkg`:

```bash
make -j$(nproc) pkg
```

### Build Outputs
| Artifact | Description |
| :--- | :--- |
| `build/movian-hevc-<TIMESTAMP>.pkg` | Installable PS3 package (`HTSS00005`) |
| `build/pkg/USRDIR/EBOOT.BIN` | Signed NPDRM executable |
| `build/spu_hevc.elf` | Cell SPU HEVC reconstruction, deblocking, SAO & RSX pack kernel |
| `build/spu_hevc_ent.elf` | Cell SPU HEVC CABAC entropy & WPP kernel |

---

## Application Identity

| Field | Value |
| :--- | :--- |
| **Title (`TITLE` / `APPNAMEUSER`)** | `Movian HEVC` |
| **Title ID (`APPID` / `TITLE_ID`)** | `HTSS00005` |
| **Content ID** | `UP0001-HTSS00005_00-0000000000000000` |
| **PS3 Install Directory** | `/dev_hdd0/game/HTSS00005/` |
| **Package Prefix** | `movian-hevc` |

---

## Credits & Acknowledgements

- **Original Creator & Architect:** [Andreas Öman](https://github.com/andoma) ([Lonelycoder AB](https://movian.tv/)) — Creator of Showtime / Movian and primary architect of the media player, GLW GUI engine, and core playback pipeline.
- **PlayStation 3 Modernization & PSL1GHT v2 Port:** [Cruslan](https://github.com/Cruslan) — Port to modern PSL1GHT v2, monolithic single-stage build system, FFmpeg 9.0 migration, RSX command buffer stabilization, multi-format media engine expansion, memory safety hardening, and Cell PPE/SPE pipeline tuning.
- **PSL1GHT & PS3 Toolchain Community:** The developers and contributors of the open-source [PSL1GHT SDK](https://github.com/ps3dev/ps3dev) and [ps3toolchain](https://github.com/ps3dev/ps3toolchain) projects.
- **FFmpeg Contributors:** For the industry-standard multimedia demuxing, decoding, and filtering libraries.
- **Experimental HEVC SPU & RSX Decoder:** [fendimaharsi0-sketch](https://github.com/fendimaharsi0-sketch) ([HEVC-PS3](https://github.com/fendimaharsi0-sketch/HEVC-PS3)) — Please include clear attribution if you port or modify the SPU/RSX HEVC decoder for another player or project.

> [!NOTE]
> This project was developed with the assistance of an AI coding assistant.

---

## License

This project is licensed under the **GNU General Public License Version 3 (GPLv3)**. See [LICENSE](LICENSE) for details.
