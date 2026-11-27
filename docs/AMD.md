# AMD Radeon build

This fork of [toyxyz/toyxyz_RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap)
runs on AMD Radeon GPUs instead of NVIDIA GPUs. Every AI model runtime uses
AMD's PyTorch build for Windows (ROCm) in place of PyTorch for CUDA. Use the
upstream repository on an NVIDIA PC.

## Requirements

- 64-bit Windows 11 and OpenGL 4.3 for the viewport.
- An AMD Radeon RX 7900 XTX, 7900 XT or 7900 GRE, or a Radeon PRO W7900/W7800
  (GPU target `gfx1100`). The pinned ROCm kernels cover this target only; see
  [other Radeon GPUs](#other-radeon-gpus).
- A current AMD Adrenalin driver. No separate ROCm or HIP SDK installation is
  needed: the ROCm runtime ships inside the pinned Python packages.
- Install into a short folder path such as `C:\RGBMoCap` or `D:\repos\RGBMoCap`.
  ROCm's kernel libraries nest about 180 characters deep below the install
  folder, and Windows rejects paths over 260 characters unless long paths are
  enabled.

## What changed from the NVIDIA version

| Area | NVIDIA upstream | This fork |
| --- | --- | --- |
| PyTorch | 2.7.1+cu128 (Python 3.10, 3.11), 2.8.0+cu128 and 2.10.0+cu128 (Python 3.12) | 2.14.0+rocm10.1.0 for every runtime, with torchvision 0.29.0a0+rocm10.1.0 |
| GPU libraries | CUDA DLLs inside the torch wheel | `rocm-sdk-core`, `rocm-sdk-libraries` and `rocm-sdk-device-gfx1100` wheels from `https://stable.repo.amd.com/rocm/whl-next/`, pinned by SHA-256 |
| `rocm` meta package | none | AMD publishes it only as source; `tools/make_rocm_meta_source.py` repacks its pure-Python `rocm_sdk` module (without running its setup script) into `installer/runtime_sources/rocm-10.1.0-py3-none-any/`, which the installer turns into a bundled wheel |
| Free VRAM | `torch.cuda.mem_get_info()`, which counts every process on the GPU | ROCm's value counts only the calling process, so `mocap/amd_gpu.py` `mem_get_info()` reads the adapter-wide figure from the Windows GPU counters; see [Free VRAM](#free-vram) |
| GPU choice | CUDA device 0 | `mocap/amd_gpu.py` hides GPUs without kernels (often the Ryzen's integrated Radeon, which ROCm lists first) by setting `HIP_VISIBLE_DEVICES` at launch and in every setup script |
| GEM-X | SOMA skinning and skeleton fit on NVIDIA Warp | `mocap/soma_rocm.py` switches SOMA to its built-in PyTorch path; Warp stays installed but unused |
| Installer staging | `.setup/staging/<64-character id>` | `.setup/st/<12 characters>`, to stay under Windows' path limit |

The CUDA-named PyTorch API (`torch.cuda.*`, device `"cuda"`) maps to the Radeon
GPU under ROCm, so model code is unchanged. Error messages that named NVIDIA
now name AMD, and **Help > Check System** reports `hip_runtime`.

## Verified on the developer's PC

RX 7900 XTX (24 GB), Ryzen CPU with integrated Radeon, Windows 11, 2026-11-20.

| Check | Result |
| --- | --- |
| `install.cmd`: all six base runtimes, PEAR support, camera alignment | Installed and hash-verified; PEAR's GPU self-test passes |
| GPU ops in the base runtime | matmul (FP32, FP16, BF16), conv2d, scaled-dot-product attention, torchvision NMS and RoIAlign pass on the 7900 XTX |
| `Setup_GEMX.cmd` and GEM-X reconstruction | A 5 s, 150-frame clip in 140 s, peak 3.6 GiB VRAM, with contact correction; the result loads in the app |
| `Setup_SAM31.cmd` | Installed; native BF16 attention check passes |
| Find person, Default tracker (YOLO + OSNet) | 34 s for a 5 s clip |
| Find person, SAM 3.1 | 92 s for the same clip |
| `Setup_MAMMA.cmd` (SAM 2 `_C` and pytorch_sdf compiled with HIP) | Installed; SDF distances within 2.7e-7 of an exact CPU search on box, sphere and torus meshes; SAM 2 connected components equal SciPy |
| MAMMA masks stage | Two 60-frame views in 58 s, peak 2.1 GiB VRAM |
| `Setup_PromptHMR.cmd` with moving-camera support (LieTorch and DroidCalib compiled with HIP) | Installed; LieTorch GPU equals its CPU code within 2.1e-14; DroidCalib correlation within 1.6e-6 of a PyTorch reference |
| PromptHMR tracking, camera calibration, moving camera, 2D keypoints | 120 frames: 34.7 s, 1.4 s, 15.4 s, 7.7 s; peak 3.9 GiB VRAM |
| PromptHMR full pipeline, Fixed Camera, 2026-11-27 (synthetic SMPL-X/SMPL stand-ins, see below) | 5 s, 150 frames, 2 people: tracking 47.9–72.3 s, camera + keypoints + image/video motion 64.8–75.5 s, world + post-optimization 14.5–16.4 s, correction/export preparation 17.4–44.2 s; peak 6.79 GiB allocated, 6.92 GiB reserved. Three runs were bit-identical. The project opens in the app; FBX and BVH export. **Uncontended** run (GPU otherwise idle, same day): tracking 60.6 s, camera + keypoints + motion 69.9 s, world + post-optimization 17.9 s, correction/export preparation 18.3 s, same peaks; result bit-identical to the three contended runs |
| PromptHMR image and video models against the CPU, 2026-11-27 | FP32 GPU within 5e-6 (rotations), 4e-6 m (translation); the shipped AMP path within 9e-4 (about 0.06°) |
| PromptHMR Moving Camera, 2026-11-27 | 150-frame panned crop of the same footage: 12 DroidCalib keyframes, the stage with camera + motion 115.5 s, peak 6.80 GiB; camera track loads in the app; FBX and BVH export. The original clip's slight pan stops in upstream DroidCalib (one keyframe); the native kernel and a PyTorch reference agree, so this is not an AMD fault |

PromptHMR's 2026-11-27 runs used synthetic stand-ins for the registered SMPL-X
and SMPL Neutral bodies, in a separate data folder. They show that every GPU
stage runs and computes correctly, not motion quality. Details and the one
ROCm change: [PromptHMR](models/PROMPTHMR.md#full-pipeline-2026-11-27).

Not verified yet, because they need registered body files the developer has not
installed: ExMR, FlowHMR and GVHMR reconstruction, MAMMA beyond the stages
above, PromptHMR with the real SMPL-X/SMPL bodies, and the PEAR live preview
(its detector and network were measured outside the worker; see
[PEAR live preview](#pear-live-preview-2026-11-27)).
See the [model guides](models/README.md).

### ExMR, FlowHMR and GVHMR stages, 2026-11-27

Same PC and 5 s clip (153 frames at 30 fps), run through the app's worker
commands with the GUI's environment, while other GPU jobs shared the card.
Times are each stage's own elapsed time; VRAM is that worker's peak allocation.

| Check | Result |
| --- | --- |
| `RGBMoCap.cmd` start and **Help > Check System** (`diagnose` worker) | Starts without errors and hides the integrated Radeon; reports the RX 7900 XTX, 24.0 GiB, `hip_runtime` 7.16.26385, GPU matmul check passes |
| GVHMR: track, ViTPose-H and HMR2 features, PVA-Net (Analyze 2D) | 15.2 s, 57.8 s, 44.0 s; peak 0.45, 2.86, 4.99 GiB. **Uncontended** (GPU otherwise idle, same day): 15.1–16.1 s, 27.5 s, 19.4–20.7 s; same peaks (PVA-Net 6.07 GiB reserved) |
| GVHMR features and motion network against the CPU | ViTPose heatmaps within 3.2e-6 (same peak in every heatmap), HMR2 features within 8.0e-6, GVHMR network output relative error 7.3e-7 |
| FootMR WholeBody keypoints | Computed on the GPU; body joints within 3.8 px (median) of ViTPose-H. The FootMR stage then stops for want of a GVHMR result. **Uncontended:** whole worker 21.6–28.3 s (21 runs), worker 3.9 GiB dedicated VRAM |
| ExMR: track, Sapiens2 1B keypoints | 35.1 s, 61.5 s; Sapiens2 peak 5.68 GiB. Its FP16 keypoints are within 0.04 px (95th percentile) of an FP32 run, and within 6 px (median) of ViTPose-H. **Uncontended:** 15.1–15.2 s, 34.8–44.7 s; Sapiens2 worker 6.43 GiB dedicated VRAM (Windows counter, including the HIP context) |
| FlowHMR: track, fixed camera | Complete |
| GEM-X regression with contact correction | 693 s while other agents' GPU jobs ran (140 s alone on 2026-11-20; **uncontended** 2026-11-27: 166 s stage, 188 s including worker start), peak 3.55 GiB; joints within 1.8 mm (median) of the 2026-11-20 result. The result loads in the app; the FBX and BVH exports import into Blender with 153 frames |

Not run, because the registered body files are not installed: GVHMR motion, the
GVHMR refine stage, HandFlow and contact correction (SMPL-X Neutral); ExMR and
FlowHMR features (SAM 3D Body, MANO Right); FlowHMR motion (SMPL-H Neutral); and
SMPL BVH/FBX export of these models.

### PEAR live preview, 2026-11-27

Official `pear_model.pt` and YOLOv8s from Model Manager. The PEAR SMPL-X
2020/FLAME geometry is not installed, so the worker (`pear_live`) stops at
"Loading PEAR models…", and the app asks for the missing models before starting
it. These checks ran
`mocap.pear.core.Pear` (fast profile) directly, frame by frame, on the 5 s
`walk5s.mp4` clip (122 frames at 1280 × 720). Other agents' GPU jobs were running
during every timing.

| Check | Result |
| --- | --- |
| GPU choice in the worker process | `HIP_VISIBLE_DEVICES=1`: the RX 7900 XTX; the integrated Radeon (gfx1036) is hidden |
| Detection, FP16 encoder in a HIP graph, FP32 decoder | 122/122 frames with a person; all outputs finite; rotations orthonormal within 3.6e-7 |
| Against an FP32 CPU run | FP32 GPU within 0.04° on every joint rotation. The FP16 encoder differs by up to 1.5°, as FP16 does on the CPU (1.3°); the HIP graph's output equals eager FP16 exactly |
| Speed, lightest contention seen | 25.0 ms median per frame (40 fps), 27.9 ms p95, with the filter off. 27.3 ms (37 fps) with the One Euro filter on. Under heavy contention: 35–320 ms |
| Speed, **uncontended** (same script, GPU otherwise idle) | 26.2 ms median (38 fps), 27.9 ms p95, 29.8 ms maximum with the filter off; 26.2 ms median, 27.9 ms p95 with the One Euro filter on. First five frames 26–44 ms. The "lightest contention" row above was effectively uncontended |
| VRAM | Peak 1.64 GiB allocated, 1.79 GiB reserved (the same uncontended) |
| Load and warm-up | 7–30 s load, 8–14 s network warm-up, 2–15 s detector warm-up, depending on contention. Uncontended: 6.0–7.7 s load, 6.9–7.0 s network warm-up, 1.5 s detector warm-up |

Not run, because they need the geometry: fixed-length bone calibration, Reset
Bones, bone output and World Position on real bones, and the GUI Start/Stop
cycle. Camera Align also needs the gated VGGT-Omega file.

Two ROCm problems were found and fixed:

- `torch.cuda.mem_get_info()` counts only the calling process's memory under ROCm
  on Windows. It reported 23.8 GiB free while the card had 16.6 GiB in use, so the
  Resource Safety VRAM cap ignored other workers. `mocap/amd_gpu.py`
  `device_free_memory()` now reads adapter-wide usage from the Windows GPU
  counters, and `compute_policy.gpu_memory_fraction()` uses the smaller value.
  This affects every worker that uses that cap. The batch and path decisions
  now use the same value; see [Free VRAM](#free-vram).
- ROCm loads each GPU kernel the first time it is used. A blank warm-up image
  produces no candidate boxes, so the detector's NMS kernels loaded on live
  frames: frame 0 took 369–516 ms and a later frame 130–400 ms. PEAR's warm-up
  now runs both common image shapes and the NMS step with synthetic boxes. The
  first frame now takes 42–45 ms.

### MAMMA stages, 2026-11-27

Same PC. Two synchronized 60-frame (2 s) views cut from `walk5s.mp4`
(760 × 720 crops), run through the app's worker commands
(`mocap.paths.worker_command`) with the GUI's environment and Resource Safety on.
The registered MAMMA checkpoint, `verts_512.pkl`, the locked-head SMPL-X bodies
and the gated VGGT-Omega file are not installed. Every stage after the masks
therefore used stand-ins in a separate data folder (`RGB_MOCAP_DATA`):

- a randomly initialised landmark network with MAMMA's real architecture;
- a synthetic 10,475-vertex SMPL-X-format body and 512-landmark matrix;
- synthetic two-person landmarks projected into a synthetic two-camera calibration.

These checks show that the GPU code runs and computes correctly. They say
nothing about pose quality on real footage. Other agents' GPU and CPU jobs ran
during most timings.

| Check | Result |
| --- | --- |
| `installer/verify_mamma.py` on the installed runtime | Passes: SDF within 2.7e-7 of an exact CPU search, gradient error 0, SAM 2 components correct, 43,478 installed files hash-verified (308 s) |
| GPU choice in workers started by the GUI | A `QProcess` child of the launcher's environment sees `HIP_VISIBLE_DEVICES=1`: only the RX 7900 XTX |
| Masks (SAM 2.1, YOLO12x, OpenCLIP) | 99 s with the least contention seen; peak 1.97 GiB allocated, 2.31 GiB reserved, 3.6 GiB worker RAM. Two separate runs gave 120 pixel-identical masks. One of four runs failed during SAM 2 propagation with `hipErrorLaunchFailure` while other agents' jobs were running; it did not recur. **Uncontended:** 72.2–76.8 s whole worker (stage 69.9 s median, 9 runs), same peaks; every run gave the same 120 masks as before (see [Stability](#stability-alone-and-under-contention-2026-11-27)) |
| SAM 2 `_C` connected components, stress test | 1,500 random, speckle, checkerboard, stripe, full and empty masks, up to 8 × 1080 × 1920: equal to OpenCV in every case |
| Landmark network against the CPU | FP32 outputs within 2.8e-6 relative on real masked crops |
| Landmarks stage | 29 s for 60 crops per view; peak 0.66 GiB. **Uncontended:** 20.2–22.8 s stage, 22.8–25.8 s whole worker |
| Cameras, manual calibration | 2.9 s (CPU only). Uncontended: 0.8–0.9 s stage |
| Automatic cameras with VGGT-Omega replaced by the known calibration | GeoCalib background gravity in the base runtime: up vector within 1° of true vertical, every holdout check passes, peak 0.43 GiB. GeoCalib on the GPU is within 0.04° of the CPU |
| 3D fit, two overlapping people, all four runs including the SDF intersection loss | 171 s; 908 s while another agent's CPU job used about 8 cores. Peak 0.81 GiB allocated, 0.90 GiB reserved. The two runs gave bit-identical results. Recovers the synthetic motion: mean vertex error 12 mm, landmark error 7.7 mm, reprojection 0.7 px with 0.5 px input noise; every value finite. **Uncontended:** 153.9 s stage (156.7 s whole worker), same peaks; both bodies' parameter files bit-identical to the earlier run |
| Publish (native actors, contact correction, export bones) | 19.6 s. Uncontended: 12.2–13.7 s |
| Result in the app (`app.py --project … --smoke-playback-seconds 3`) | Both people load in one world with their camera thumbnails and foot locks. Playback at 26.6 fps with no video/3D frame difference and no render errors |

Fixed: SMPL-X waited on the GPU 54 times per forward pass. smplx 0.1.28 picks
each joint's parent with a GPU tensor, and every such pick is a hidden GPU-to-CPU
sync. A sync costs 0.1–0.3 ms here (median, GPU idle) and up to 16 ms while other
processes use the GPU, against about 20 µs under CUDA. The 3D fit runs SMPL-X
thousands of times; with the sync cost of a busy card, 25 iterations of its
second run took 8 minutes. `mocap/mamma_pipeline.py` now reads the kinematic
tree once per forward pass. Vertices and joints are bit-identical. A 60-frame
forward pass takes 7.8 ms instead of 12.4 ms with the GPU idle, and the same 25
iterations take 22 s.

Still slow under contention: pytorch_sdf allocates and frees GPU memory several
times for every frame of each query. A 4-frame query takes 30 ms with the GPU
idle and up to 290 ms while other jobs run. The fit's last run, which makes
these queries for overlapping people, is the part most affected by other GPU or
CPU load.

Not run: landmarks, cameras and fitting with the registered MAMMA files on real
footage; VGGT-Omega itself; Low Memory mode; and FBX or Blender export imported
into Blender.

## Free VRAM

On CUDA, `torch.cuda.mem_get_info()` reports free memory for the whole GPU.
Under ROCm on Windows it counts only the calling process: a worker sees about
23.8 GiB free on a 24 GiB card whatever other programs hold. The app's batch
sizes, Low Memory routing and Resource Safety VRAM cap expect the CUDA value.

`mocap/amd_gpu.py` `mem_get_info()` returns ROCm's total and the smaller of
ROCm's free value and the card's total minus its dedicated memory in use, read
from the Windows counter `\GPU Adapter Memory(*)\Dedicated Usage`. The adapter
is the DXGI adapter with the same name as the PyTorch device or, failing that,
the only AMD adapter whose memory is within 2% of the device's. If the counter
cannot be read, or two identical GPUs make the match ambiguous, ROCm's value is
used unchanged and the worker prints the reason once on stderr ("Free VRAM
counts this process only ..."). The first query in a worker process takes about 0.3–0.5 s,
while Windows loads its counter names; later queries take about 1 ms, so the
per-batch FlowHMR SAM check stays cheap. The GUI process never imports PyTorch
and never runs the query.

These decisions use it: the Resource Safety allocator cap
(`compute_policy.gpu_memory_fraction()`, through `device_free_memory()`), every
`select_stage()` Low Memory choice in `worker.py` and `batch_worker.py`, the
GVHMR, PVA-Net and FootMR image batches, GVHMR dense or query-split attention,
the HandFlow and GEM-X batch limits, the FlowHMR SAM batch and
`memory_mode.available_vram()` (the ExMR, FlowHMR, MAMMA camera and SAM 3.1
Low Memory choices). Resource Safety Off still sets the allocator cap to 1.0;
the batch and path decisions use the device-wide value in both settings.

### Measured, 2026-11-27

Same PC, `HIP_VISIBLE_DEVICES=1`, Resource Safety on unless stated, with other
agents' GPU jobs running. A second process held a known amount of VRAM while a
measuring process compared ROCm's value with the new one; Windows' per-process
counters (`\GPU Process Memory(*)`) separated the holder from other programs.
Measured in every interpreter that imports this code: `runtime\python.exe`
(Python 3.10.22, the base of the GVHMR, HTD, HandFlow, FlowHMR and PEAR
runtimes), `runtime_exmr\python.exe` (Python 3.12.10, ExMR and the base of the
GEM-X environment) and the MAMMA and PromptHMR Pythons (3.11.17). In each, a
6 GiB hold lowered the device-wide value by the holder's own counter
(6.26 GiB, including its HIP context) plus the other agents' change, within
0.1 GiB.

| Check | ROCm `mem_get_info()` free | Device-wide free | Effect |
| --- | ---: | ---: | --- |
| No holder (desktop about 2.2 GiB, other agents' workers about 1.6 GiB) | 23.84 GiB | 20.22 GiB | Every batch and Low Memory choice unchanged; Resource Safety cap 0.965 → 0.815 |
| Holder with 6.00 GiB (3.10, 3.12, 3.11) | 23.84 GiB | 13.43, 13.07, 13.09 GiB | Cap 0.53, 0.52, 0.52; no threshold crossed |
| Holder with 15.6 GiB, about 3 s (3.12) | 23.84 GiB | 4.51 GiB | PVA-Net, features, FootMR and HandFlow stages → Low Memory; GEM-X image batch 4 → 1; 12,000-frame GVHMR attention dense → query split; cap 0.16 |
| An earlier 8 GiB hold while other jobs also grew (3.10) | 23.84 GiB | 3.03 GiB | Also GVHMR and FootMR image batch 16 → 1 and GVHMR sequence core 1024 → 256 |
| After the holder exits | 23.84 GiB | back to the no-holder value | — |
| Resource Safety Off | — | still device-wide | Allocator cap 1.0 |

ROCm's figure stayed at 23.84 GiB in every row. With no other compute jobs, the
device-wide value is lower by what the Windows desktop holds (2.2 GiB on this PC:
window compositor, browser and other windows), as a CUDA GPU also reports. That
is far above every fixed batch and Low Memory threshold (at most 5.5 GiB plus the
0.7 GiB margin), so those routing decisions on an otherwise idle GPU are unchanged.
The one exception is GVHMR on very long clips: its dense-attention estimate grows
with the square of the frame count, so the 2.2 GiB moves the switch to query-split
attention and Low Memory from about 17,100 frames down to about 16,200 (about
9 minutes at 30 fps), as on a CUDA GPU with the same desktop load. That figure is
computed from the estimate, not from a run.
The Resource Safety cap is lower by the same amount. The adapter counter is
used rather than the sum of per-process counters, which counted shared desktop
memory twice (5.8 against 3.8 GiB).

Real jobs through the changed code, same 5 s clip:

| Job | Result |
| --- | --- |
| GVHMR track | Complete in 19.1 s; recorded free VRAM 21.78 GiB (ROCm reported 23.84 GiB) |
| GVHMR ViTPose-H and HMR2 features | Image batch 16, as before; complete in 36.8 s, peak 2.86 GiB. Keypoints and features equal the run before this change exactly |
| PVA-Net | Spatial batch 120 with 10.9 GiB free after loading (other jobs running); complete in 33.5 s, peak 4.99 GiB; output equal to the earlier run exactly |
| FootMR WholeBody keypoints | First attempt ended in `hipErrorLaunchFailure` inside ViTPose with the same image batch (16) as before this change; the retry computed keypoints equal to the earlier run exactly, then stopped for want of a GVHMR result as before |
| GEM-X regression with contact correction, 150 frames | Image batch 4, as before; 170 s, peak 3.55 GiB; corrected result written |
| GEM-X regression with contact correction, all 153 frames | Image batch 4; 407 s while other jobs ran, peak 3.55 GiB; joint transforms equal the earlier 153-frame result exactly |

## Native builds (MAMMA, PromptHMR)

MAMMA and PromptHMR compile CUDA sources at setup. On this build they are
hipified by PyTorch and compiled with AMD's clang. `installer/rocm_build.py`
installs the pinned ROCm compiler wheels (`installer/rocm-devel-lock.json`) once
into `.setup/rocm-devel/` (about 4.5 GiB) and needs Visual Studio 2022 or newer
with **Desktop development with C++** and a Windows SDK. No CUDA Toolkit is used.
`installer/rocm/hip_cuda_compat.h` adapts 32-bit warp masks to HIP. Fixes made
for AMD GPUs: a bounded tree-build loop and memory fences in pytorch_sdf (it
hung, then returned stale distances), one template keyword in LieTorch, and a
pure-PyTorch `torch_scatter` (DroidCalib uses only `scatter_sum` and
`scatter_mean`). xFormers is dropped; its callers use PyTorch attention.
Details: [MAMMA agent setup](MAMMA_AGENT_SETUP.md), [PromptHMR](models/PROMPTHMR.md).

## Speed setting

The launcher sets `MIOPEN_FIND_MODE=FAST` unless it is already set. MIOpen's
default search picked slow convolution algorithms: PromptHMR's tracking took
381 s instead of 34.7 s, and SAM 2's network ran 27 times slower, with the same
output (within 3e-6).

### Installed size on that PC

| Part | Size |
| --- | ---: |
| Base runtimes (`runtime*` folders from `install.cmd`, Blender, FFmpeg) | 11.8 GiB |
| GEM-X runtime (its own ROCm copy; CUDA DLL sharing does not apply) | 5.0 GiB |
| SAM 3.1 overlay | 28 MiB |
| Public base and GEM-X model files | 33 GiB |

The ROCm wheels download in about 2.8 GB for the base install, against about
7.6 GB for the CUDA wheels. The model-size tables in the user guide still apply;
the GEM-X "with CUDA sharing" row does not.

## Other Radeon GPUs

AMD publishes kernel packages per GPU target. To build for another target,
download the matching `amd-torch-device-<target>`,
`amd-torchvision-device-<target>` and `rocm-sdk-device-<target>` wheels,
change `GFX` in `tools/rocm_lock.py` and `SUPPORTED_ARCHES` in
`mocap/amd_gpu.py`, and run:

```cmd
runtime\python.exe -I tools\rocm_lock.py installer\runtime-lock.json <folder with the wheels>
runtime\python.exe -I tools\rocm_lock.py installer\gemx-runtime-lock.json <folder with the wheels>
```

Then run `install.cmd`. Only `gfx1100` has been tested.
