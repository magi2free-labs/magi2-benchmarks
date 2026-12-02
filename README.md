# MAGI-2 Empirical Benchmarks & 96GB Blackwell ComfyUI Workflows

Independent, reproducible engineering data for **MAGI-2** video generation — covering both:
1. **Local ComfyUI (`MAGI-2-preview` 114B NVFP4)** — 162 minutes of 1 Hz `nvidia-smi` telemetry on a single 96 GB RTX PRO 6000 Blackwell + 2 zero-OOM ComfyUI API workflow JSONs;
2. **Same-Frame Head-to-Head (`MAGI-2 480B` vs. `Google Veo 3.1`)** — 6 SHA-256 locked 1080p input frames, unedited single-pass renders, scene-cut counts, audio loudness/spectrum analysis, and honest failure cases.

> **Disclosure**: Maintained by [Magi2Free](https://magi2free.com/) (an independent browser studio for hosted MAGI-2 480B workflows, not affiliated with Sand.ai or Google). All telemetry, failures, and workflow JSONs below are shared free with zero paywalls.

---

## 1. Local ComfyUI NVFP4 Telemetry (Why RTX 4090 / 5090 / 80GB OOM)

**Short answer:** Even with the community NVFP4 build ([`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4)) and [`Colnb83/comfyui-magi2-native`](https://github.com/Colnb83/comfyui-magi2-native), the loader upcasts expert layers to BF16 on GPU and cannot partially offload the `71.83 GB` model to system RAM. Peak VRAM hit **`88.99 GiB`** during sampling.

![162-minute 1Hz VRAM telemetry curve on RTX PRO 6000 Blackwell](charts/vram-curve-162min.png)

![10-second MAGI-2 wall-clock render times: hosted 480B vs local 96GB NVFP4](charts/render-times-10s.png)

### Measured Runs (96 GB RTX PRO 6000 Blackwell · PyTorch 2.14.1+cu130 · ComfyUI v0.46 · Seed 42 · 10s T2V)

| Run (10s clip) | Resolution & FPS | Wall-Clock Time | Peak VRAM | Audio RMS & Quality |
| :--- | :--- | :---: | :---: | :--- |
| 540p · 20 steps (cold start) | 896×512 @ 12.5 fps | `11.9 min` | `86.91 GiB` | Clean (`-29.50 dBFS`) |
| 540p · 50 steps | 896×512 @ 12.5 fps | `15.8 min` | `88.80 GiB` | Clean (`-29.79 dBFS`) |
| 540p · 100 steps | 896×512 @ 12.5 fps | `31.5 min` | `88.99 GiB` | Clean (`-30.24 dBFS`) |
| 720p Refiner · 50+5 | 1280×720 @ 25 fps | `24.9 min` | `87.98 GiB` | Clean (`-29.91 dBFS`) |
| 1080p Refiner · 3+5 | 1920×1088 @ 25 fps | `18.6 min` | `86.61 GiB` | **Hissy / clipped** (`0.018%` clip at 0 dBFS, `5,948 Hz` centroid) |
| **1080p Refiner · 50+5** | **1920×1088 @ 25 fps** | **`33.3 min`** | **`88.08 GiB`** | **Clean (`-30.36 dBFS`, `0%` clip, `0.0 ms` A/V drift)** |

### Downloadable ComfyUI API Workflow JSONs (Zero OOM)
- **Production 1080p 50+5 Refiner (20 nodes)**: [`workflows/magi2-nvfp4-1080p-refiner-api.json`](workflows/magi2-nvfp4-1080p-refiner-api.json)
- **Fast Draft 540p 50-Step (14 nodes)**: [`workflows/magi2-nvfp4-540p-50steps-api.json`](workflows/magi2-nvfp4-540p-50steps-api.json)

### Key Gotchas We Hit & Fixed
1. **Never pass `--highvram` or `--disable-mmap`**: Keep default `NORMAL_VRAM` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` so ComfyUI unloads the `71.83 GB` Preview model before loading the `13.48 GB` Refiner (~88 GiB drops to ~48 GiB).
2. **3-step audio clipping trap**: Dropping base steps to 3 (`1080p 3+5`) leaves audio under-denoised (`5,948 Hz` spectral centroid vs. `3,216 Hz` at `50+5`). Use `>=20` steps for drafts and `50` for finals.
3. **26-file directory structure & full walkthrough**: See the complete install & troubleshooting guide at [Magi 2 in ComfyUI: VRAM, Install & Workflow JSON](https://magi2free.com/magi-2-comfyui).

---

## 2. Same-Frame Benchmark: MAGI-2 480B vs. Google Veo 3.1 vs. MiniMax H3

Six identical 1080p start frames (SHA-256 locked, tested Nov 30 – Dec 2, 2026), unedited single-pass renders across **3 models** (18 clips total). Interactive 3-column synced player with clickable timestamp chips is live at [Magi 2 vs Veo 3.1 & MiniMax H3 Live Test](https://magi2free.com/magi-2-vs-veo).

| Case | Start Frame SHA-256 | MAGI-2 480B (10s 1080p 25fps) | Google Veo 3.1 (7.85s 1080p 24fps) | MiniMax H3 Local int8 (10.12s 768p 24fps) |
| :--- | :---: | :--- | :--- | :--- |
| **T1 Dialogue** | `4d2c4b94` | Clean lip-sync + Shot 2 (`6.12s`), **but** extra `1.28s` jump-cut & piano tail | Clean speech & pure room tone, single 8s take (0 cuts) | Clean `4.08s` Shot 2 cut (0 jump-cut), 0 music, darker 32 kHz voice |
| **T2 Perfume** | `00690716` | Unscrews cap, pours from empty cap + Shot 2 piano | Pours through closed cap & double cap; pure Foley | Pours from empty cap, drops Shot 2 (0 cuts), full orchestral score |
| **T3 40° Arc** | `fe9b4c01` | Smooth 3D parallax, `0` cuts, **`27.0 dB`** end match | Right wall folds at `2.2s`, invents barista (`19.8 dB`) | Smooth 0-cut 3D arc (lowest jitter), slight end offset (`20.9 dB`) |
| **T4 Water** | `2e123ce5` | `"CLOSING"` 7/7, **but** glue-like water on dry linen, extra monitor, `-8.2 LUFS` beat | Real capillary water soak, clean monitor, pure Foley | Glossy puddle → partial soak, clean `"CLOSING"` & hands; guitar fades at `7.5s` |
| **T5 2D Anime** | `5dd1723a` | Extra `2.48s` hilt cut, drifts to feudal clay roofs at `5.0s`, `-12.2 LUFS` score | Holds neon Tokyo skyline, minor double hilt, skips cut | Holds neon Tokyo & single hilt, `7.04s` cut, **but** taiko/brass battle drums (`-10.8 LUFS`) + blur dive end |
| **T6 3D Robot** | `6a7ae508` | Solid brass + clean `5.04s` Shot 2 tracking cut, 0 music (mastered hot `+1.5 dBFS`) | Adds cartoon mouth, skips Shot 2; clean audio | Clean brass, `"Whoa, it still ticks!"` 4/4, 0 music, tighter `4.17s` Shot 2 close-up |

### Honest Takeaways
- **Where MAGI-2 480B wins**: 4–30s single-pass multi-shot scenes, Start+End 3D camera arcs (`0` cuts, `27.0 dB` end lock), 3D/CGI look, and up to 20 multimodal references (`10` images, `5` videos, `5` audio).
- **Where Veo 3.1 wins**: Strict `"no music"` Foley obedience (**4/4 explicit tests** vs. MiniMax H3 **2/4** vs. MAGI-2 **1/4**), realistic liquid-on-fabric physics, 2D anime location lock, and up to 4K API output.
- **Where local MiniMax H3 int8 lands**: Runs on the same 96GB Blackwell in `9.41–11.12 min` (`~27.5 s/step`, 62.32 GiB weights vs. MAGI-2 NVFP4's `33.3 min` 1080p Refiner) with clean multi-shot cuts on T1/T3/T5/T6, at lower 768p resolution and narrower 32 kHz audio.
- **Prompting mitigations**: Explicit closing audio lock lines and Start-Frame framing alignment rules are documented in the [Magi 2 Prompt Guide](https://magi2free.com/prompt-guide).

---

## Links & Methodology
- Interactive synced video player (all 6 pairs): https://magi2free.com/magi-2-vs-veo
- Full ComfyUI install & 26-file path guide: https://magi2free.com/magi-2-comfyui
- Copyable 6-field prompt formula & negative-prompt locks: https://magi2free.com/prompt-guide
- Testing methodology & studio disclosure: https://magi2free.com/about
