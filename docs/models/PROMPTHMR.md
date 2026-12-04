# PromptHMR

[Model index](README.md) · [User guide](../USER_GUIDE.md) ·
[Official project](https://yufu-wang.github.io/phmr-page/) ·
[Official code](https://github.com/yufu-wang/PromptHMR)

PromptHMR reconstructs multiple people together from a **single video**. In our
subjective tests, it could reproduce relative positions and interactions more
accurately than independently reconstructed actors, but its **overall motion
quality was lower than ExMR**. It **does not support finger tracking**; the app
uses a fixed neutral finger pose. These observations are not a universal accuracy
ranking. Depth errors, sliding, identity changes and body intersections remain
possible. Interaction Prompt does not create a contact lock.

## Single-video interaction example

The input frame shows a kicking foot contacting the other person's torso.
The supplied reconstructions illustrate how the models place the two people
relative to each other.

**Input video frame**

![Input frame showing a kick to the other person's torso](../images/interaction-contact-input.png)

| PromptHMR | ExMR |
| --- | --- |
| ![PromptHMR reconstruction of foot-to-torso contact](../images/prompthmr-interaction-contact.png) | ![ExMR reconstruction with different foot-to-torso placement](../images/exmr-interaction-contact.png) |

In this example, PromptHMR more closely reproduces the foot-to-torso contact
visible in the input, while ExMR leaves a different relative placement at the
contact point. This is a qualitative example, not a measured contact-accuracy
benchmark. The viewport angles differ, and the images do not establish an exact
3D contact distance or guarantee similar results on other footage.

## Install the separate runtime

Keep PromptHMR separate from the base installation. Its package versions and
local SAM2 GPU (HIP) build need their own environment, compiler tools and license
review. A PromptHMR setup failure must not prevent the base models from working.
`install.cmd` prepares ExMR/FlowHMR/GVHMR; it does not install PromptHMR or MAMMA.

1. Complete `install.cmd` for the base app.
2. This AMD fork needs a Radeon RX 7900-series GPU (gfx1100) with a current
   AMD Adrenalin driver. Install [Visual Studio 2022 or newer](https://visualstudio.microsoft.com/downloads/)
   (Build Tools or Community) with **Desktop development with C++** and a
   Windows SDK. No CUDA Toolkit: setup downloads AMD's pinned ROCm compiler
   (`rocm-sdk-devel` 10.1.0) once into `.setup/rocm-devel/` (about 4.5 GiB,
   shared with MAMMA and the moving-camera build).
3. Close RGB MoCap and run `Setup_PromptHMR.cmd`. Review the provider license
   prompt. In Command Prompt, run `Setup_PromptHMR.cmd` from the app folder
   (PowerShell: `.\Setup_PromptHMR.cmd`). Setup downloads pinned sources/packages,
   builds SAM2 with HIP for the installed
   GPU and verifies real GPU operations before registering the environment.
4. For moving footage, choose **Y** at the additional moving-camera setup prompt. This builds DroidCalib/LieTorch with HIP for the installed GPU and verifies their GPU operations against references. The existing PromptHMR Python/Torch environment is reused; fixed-camera support remains available if the optional camera build fails. Review the linked DroidCalib AGPL and dependency terms before choosing Y.
5. Reopen the app, select **PromptHMR**, and prepare the required files in **Model Manager**. The two rows named **Moving Camera** are optional for Fixed Camera.
   Google Drive may require a manual browser download; use **Manual Download... >
   Import** if automatic downloading fails. **Runtime Setup...** shows instructions
   and copies the command; it does not install anything inside the running app.
   A runtime already marked Ready does not need reinstalling before each use.

The AMD setup report measured **5.36 GiB** on the RX 7900 XTX test PC, excluding
weights and the shared ROCm toolchain (about 4.5 GiB in `.setup/rocm-devel/`,
installed once). Package downloads total about **1.87 GiB**. Allow approximately
**18 GiB free during setup**, plus about 6 GiB the first time the toolchain is
installed, excluding models and Visual Studio. Retained
download archives and project intermediates need additional space.

PromptHMR-specific models/support files total approximately **6.09 GiB**,
excluding the registered body files below. Standard SMPL-X Neutral is shared
with ExMR/GVHMR. SMPL Neutral is also required by PromptHMR; it is optional
for the three base workflows. Both live in `models/body_models/`. Import those licensed files
if absent; they are not bundled. MAMMA's locked-head body cannot substitute.
Adding PromptHMR to a complete base installation measured **6.13 GiB** of model
files including SMPL Neutral, plus **5.36 GiB** of runtime, for about
**11.5 GiB additional** (excluding the shared toolchain). See the [all-model inventory](../USER_GUIDE.md#installed-size).
PromptHMR's ViTPose COCO-25, SAM2 tiny and detector checkpoints differ from
similarly named files in other workflows. Imports verify the supported hashes.

Select **PromptHMR > Model Manager** for the 14 base model/body files and two
optional Moving Camera rows. Locations below are relative to `models/`; obtain
the exact files listed by the manager.

| Component | Files or folder |
| --- | --- |
| Image model and configuration | `prompthmr/pretrain/phmr/checkpoint.ckpt`, `config.yaml` |
| Video model and configuration | `prompthmr/pretrain/phmr_vid/prhmr_release_002.ckpt`, `prhmr_release_002.yaml` |
| Tracking detector / masks | `prompthmr/pretrain/keypoint_rcnn_5ad38f.pkl`, `sam2_hiera_tiny.pt` |
| Keypoints / camera calibration | `prompthmr/pretrain/vitpose-h-coco_25.pth`, `camcalib_sa_biased_l2.ckpt` |
| Body correspondence / means / regressors | Four files under `prompthmr/body_models/`, listed individually in Model Manager |
| Registered standard bodies | `body_models/smplx/SMPLX_NEUTRAL.npz`, `body_models/smpl/SMPL_NEUTRAL.pkl` |

### CamCalib checkpoint download

Automatic download tries PromptHMR's original Google Drive file first. If it
fails, RGB MoCap downloads the official SPEC ZIP, extracts the CamCalib
checkpoint and verifies its SHA-256 before registering it.

For manual setup, try the [original PromptHMR checkpoint](https://drive.google.com/file/d/1t4tO0OM5s8XDvAzPW-5HaOkQuV3dHBdO/view).
If access is blocked, get [the official SPEC ZIP](https://drive.google.com/file/d/1o4-ilb3GF7CqH0LWI6RE7fRWQ6qEyDzE/view)
and extract `data/camcalib/checkpoints/camcalib_sa_biased_l2.ckpt`.
In **PromptHMR > Model Manager**, use **Import** on the
`camcalib_sa_biased_l2.ckpt` row and select the extracted checkpoint.
Review the [SPEC license](https://spec.is.tue.mpg.de/license.html) for this file.
The SPEC variants of Fixed Camera and Moving Camera use this checkpoint.

### Shared supporting-model download cache

The upstream tracking backend also uses torchvision DeepLab segmentation
weights (about 161 MiB) and Torch Hub source files. These supplementary downloads
are stored once under `cache/prompthmr/torch/hub/` and reused across videos and
reconstruction attempts. Hugging Face downloads use `cache/prompthmr/hf/`.
Readiness counts 14 base files in Fixed Camera and 16 files in Moving Camera;
these supplementary caches are not part of either count.
The first use of an empty cache may require internet access.

The connector first checks known old project `torch-cache/hub/checkpoints`
locations and imports the supported DeepLab weights only after full SHA-256
verification. It hardlinks when possible, otherwise copies once. Existing
projects and their caches are preserved; downloaded Python Hub source trees
are not imported from old projects. The Console/CMD prints the shared cache path
and successful weight reuse. An invalid shared DeepLab file produces a checksum
error instead of being loaded silently.

After confirming a successful updated run and closing the app, old
`<project>/prompthmr/inference/<generation>/torch-cache/` folders may be removed
to reclaim duplicate downloads. Keep the other inference/result files. Deleting
the new shared cache is also allowed, but its downloads will be needed again.
This cache reuse needs no runtime reinstall. Moving-camera inference has a
separate optional native setup and two managed weights, described below.

On one volume, the connector hardlinks verified weights into the private engine
without storing another copy. If hardlinks are unavailable, it reports the copy
and uses extra disk space. Installed Python packages remain separate.

This profile uses Python **3.11.17**, Torch **2.14.0+rocm10.1.0**, torchvision
**0.29.0a0+rocm10.1.0** (AMD ROCm 10.1 for Windows), NumPy **1.26.4** and timm
**0.9.0**. xFormers is not installed (it has no ROCm build for Windows): the
image encoder's and decoder's memory-efficient attention run on PyTorch SDPA
with the same equations and tensor layout. Torch overlaps with other
profiles, but Python ABI/package requirements differ. Installed packages remain
isolated for update safety; identical verified MAMMA download archives can be
reused. The current locks share 155 identical package archives, about 1.80 GiB
of downloads. This does not mean installed packages can safely be merged.
MAMMA and SDF are not required. Do not combine these environments.

`install.cmd`/`update.cmd` leave PromptHMR optional. A changed PromptHMR runtime
lock prompts for `Setup_PromptHMR.cmd`; other runtimes/projects are preserved.

### Update or repair

Close RGB MoCap before `update.cmd`. After updating, rerun `Setup_PromptHMR.cmd`
only when its runtime is missing, needs repair or the app reports changed
dependencies. It verifies and retains a matching environment, or prepares a new
generation before switching to it. Keep models, projects and `.setup` state.

If setup fails, read the last CMD error and the corresponding
`.setup/logs/prompthmr-*.log`. Check free space and the documented Visual Studio tools;
then retry the same setup. If weights are Missing, use Model Manager instead
of rebuilding the runtime. If native GPU verification fails after moving to
another GPU architecture, run setup on that PC; do not copy compiled modules
from an arbitrary machine or edit registration files to mark them Ready.

## Moving-camera setup and behavior

Close the app and rerun `Setup_PromptHMR.cmd`, choosing **Y** for moving-camera
support. The base runtime is verified and retained. A separate, versioned native
support folder is built over its pinned Python 3.11 / Torch 2.14 ROCm;
other model runtimes are not changed. No Linux, WSL or Docker is required.
The verified installed AMD camera extension measured **2.5 MiB** on the test PC,
excluding build archives and weights.
It uses the same Visual Studio 2022+ / Windows SDK and the shared ROCm compiler.
`torch_scatter` has no ROCm build for Windows; DroidCalib calls only its
`scatter_sum` and `scatter_mean`, which torch_scatter itself implements in
Python on `Tensor.scatter_add_`. The adapter writes that subset as a small
pure-PyTorch `torch_scatter` module into the support folder instead of
downloading a compiled wheel.
Allow an additional **6 GiB free for building**, excluding models and compiler
tools. Downloaded build archives are retained separately from installed modules.

Prepare **DroidCalib** (16,049,525 bytes) and **Metric3D ViT-Large**
(1,647,972,663 bytes) in Model Manager. Together they add **1.55 GiB**
(1.66 GB) of weights, separate from the 14 base model/body files. Imports and
downloads use the declared SHA-256 hashes. Both moving choices reuse the
registered body models. **Moving Camera** uses SPEC for gravity by default.
Metric3D reads its verified file from Model Manager.

Select Moving Camera and **Reconstruct 3D**. The official masked DroidCalib
path estimates background camera poses and refines a constant focal length;
Metric3D provides an estimated metric scale. Native world fitting and
post-optimization use this trajectory, preserving the joint multi-person scene.
Use **Fixed Camera** for a static shot. Short clips with very little background
motion can leave DroidCalib with too few usable keyframes.
The usual optional app correction is applied afterward. The saved track also
drives Camera Preview, source-video bone overlays, viewport camera gizmos and
portable Blender camera animation. Display controls do not rerun inference.

Moving-camera results have separate inference identities, including camera
modules and model stamps. Changing the mode requires reconstruction; the previous
result stays available until replacement succeeds. Missing/modified support or
failed tracking produces an error rather than silently substituting a fixed
camera. These are estimated poses/scale, not measured camera calibration. Foot
height, drift, missed masks and occlusion can still affect the motion.

Windows adaptations retain the SLAM equations and full frame sequence, use
64-bit tensor indices, avoid CPU/GPU kernel-name collisions, add the C++
`template` keyword clang requires in one LieTorch kernel, and use native
Torch SDPA for Metric3D attention. Depth batches are one image in both resource
modes; the keyframe buffer covers the selected clip plus trajectory-fill slots.
RAM/VRAM limits follow [Resource Safety](../PERFORMANCE.md#resource-safety); actual OOM handling remains active; long trims can need much more
memory. Additional PromptHMR block offloading is not implemented.

Camera setup logs: `.setup/logs/prompthmr-camera-*.log`.
Registration: `.setup/prompthmr-camera-runtime.json`. Never edit it to bypass a
failed build. Rerun setup on a new GPU architecture. Providers' source/licenses
are downloaded locally; compiled camera modules and weights are not in Git.

## GeoCalib gravity options

**Fixed Camera + GeoCalib** and **Moving Camera + GeoCalib** level the scene
using multiple background samples. People are masked and up to 17 estimates
are combined after accounting for the camera's per-frame rotation. This keeps
one vertical direction for the scene. An unreliable result stops reconstruction
with a message and preserves the previous take.

In Model Manager's **PromptHMR** tab, prepare **Scene Gravity / GeoCalib**.
The same checkpoint and camera-alignment support are shared with MAMMA.
The two GeoCalib choices use this file in place of SPEC CamCalib.
**Moving Camera + GeoCalib** still needs DroidCalib and Metric3D for the
camera trajectory. The original Fixed and Moving choices use SPEC.

## Optional FastCam world correction

**FastCam World Correction (Experimental)** is off by default. It applies
WorldHMR-FastCam's camera drift estimation and world optimization to the
existing PromptHMR reconstruction. It shares the detected tracks, 2D keypoints,
SMPL-X poses and shapes, foot-contact confidence, and estimated camera. It reuses
PromptHMR's SMPL-X model and requires no additional model weights or runtime.

1. With Git on PATH, close RGB MoCap and run `Setup_FastCam.cmd`. You can also
   choose FastCam when running `Setup_PromptHMR.cmd`. Review and accept the
   [WorldHMR-FastCam license](https://github.com/chien90190/worldhmr-fastcam/blob/9a51161def35034bd31e27e9e78105bdab0e3ff2/LICENSE)
   when prompted. Setup fetches the pinned Git revision and verifies and installs
   only the optimizer files and license in `runtime_fastcam/`. It reuses an
   existing verified installation. After you opt in, `install.cmd` and
   `update.cmd` recheck the optimizer and repair missing or damaged files from
   the same pinned source. A new license requires another confirmation in
   `Setup_FastCam.cmd`. Setup failures for this optional component appear in
   `.setup/git-components.json` while the base app remains ready.
2. Open RGB MoCap, enable **FastCam World Correction (Experimental)** under
   **PromptHMR Settings**, and select **Reconstruct 3D**. The app finds the
   installed source automatically. Existing manual source selections still work
   when a managed source has not been installed.

Changing the checkbox can reuse tracking, pose and
camera from a verified intermediate cache for the same source, trim and
settings. A project created before pose-cache receipts may need one new
reconstruction. Turn it off and reconstruct to use the native PromptHMR result.

FastCam adjusts the camera and world trajectory for each actor while preserving
the inferred joint rotations. Camera scale correction depends on movement and
usable foot-contact observations. Fixed Camera can still run world optimization
without a drift-scale change. Compare stance and foot sliding on your clip.
**Motion Correction** is a separate step applied after the chosen world result.

On an RTX 5090, the FastCam world stage took 51.4 seconds in a moving-camera test
with seven actors and 300 frames, using 2.89 GiB of peak PyTorch CUDA allocations.
It fitted camera drift from 239 samples. A 400-frame fixed-camera test with
three actors took 48.1 seconds and used 1.68 GiB, with no drift scale fitted.
Both reused existing pose and camera intermediates and published all actors with
the inferred joint rotations intact. Times include the world worker's video and
result I/O and exclude tracking, pose estimation and project publication.

### Seven-person FastCam sample

This 33-second preview of BTS's mirrored "IDOL" dance practice shows the input
video beside the seven-person PromptHMR reconstruction with FastCam World
Correction enabled. [Source video](https://www.youtube.com/watch?v=tqBHlgqV7sE)

[![Seven dancers and their PromptHMR reconstruction with FastCam enabled](../samples/prompthmr-fastcam.jpg)](../samples/prompthmr-fastcam.mp4)

[Watch the sample (MP4, 33 seconds)](../samples/prompthmr-fastcam.mp4)

## Controls and supported workflow

- **One video**. **Camera > Fixed Camera** is the default and preserves the previous workflow. **Moving Camera / DroidCalib + Metric3D** tracks camera rotation and translation from the background. It requires the optional camera build and two additional models. Continuous focal-length changes/zoom, shot cuts, blur and poor background texture can break tracking or scale. A camera that barely moves gives DroidCalib too few keyframes and stops with `not enough values to unpack`; use Fixed Camera for such footage.
- **People** defaults to **2**. **0** detects automatically, up to eight. This is
  a maximum count, not an identity selector. The intended people should be
  visible near the start; background people and occlusion can confuse tracking.
- **Interaction Prompt** defaults on, asking the image model to consider people
  together. Off follows the official default video path. On was not uniformly
  better in our comparison. Changes apply on reconstruction.
- Click **Reconstruct 3D**. PromptHMR performs SAM2 tracking itself; **Find person**
  is hidden. Image/video inference and gravity/world placement feed native
  post-optimization by default, or FastCam world correction when enabled.
  Progress/activity and cancellation use the normal worker UI.
- SMPL-X body motion is generated. The official video settings used here
  **do not generate animated fingers**. Missing zero-matrix hand placeholders
  are replaced with the registered body's fixed relaxed hand pose. Hand contact
  correction is not finger inference.
- Check People rows to show/hide actors and select a row to edit contacts.
  **Enable Correction** switches original/corrected motion. **Apply Correction**
  does not rerun PromptHMR and refreshes linked characters. Correction may
  intentionally change poses. Export through **File > Export...** (FBX, BVH or Blender), or retarget
  to an imported character.

The working video defaults to 30 fps. [Original FPS](../USER_GUIDE.md#motion-fps)
accepts constant source rates up to 60 fps. The moving-camera solver receives
all working frames, and the saved camera track uses the working rate.
The adapter accepts **4–1,800 working frames** and **up to eight people**.
Available RAM/VRAM may require less.
These are app limits, not claimed upstream limits. Long unobserved absences are
not displayed as stationary poses or replaced with another actor.

Both Automatic and Low Memory keep the validated **one-image batch**, model
precision, full temporal context and selected world optimizer. Additional
PromptHMR block offloading is not implemented. RAM/Windows headroom stopping
and CUDA allocator budgets follow [Resource Safety](../PERFORMANCE.md#resource-safety),
default on. Actual allocation-error handling remains active in either setting. Low Memory is not a promise of a smaller PromptHMR footprint; trim or
close other GPU applications when needed.

Windows adapters retain strict checkpoint loading, avoid discarded initialization
downloads, and replace xFormers attention with PyTorch SDPA. Verification on one
RX 7900 XTX PC (and, before the AMD port, one RTX 5090 PC) is not full
Linux-output equivalence or other-GPU validation. Setup tests SAM2 connected
components against SciPy, torchvision GPU NMS and native attention against a
reference on the user's GPU. Moving-camera setup compares LieTorch's GPU
kernels with its CPU implementation and DroidCalib's correlation lookup with a
PyTorch reference.

## Recorded validation

### AMD ROCm port (RX 7900 XTX, Windows 11)

Setup_PromptHMR.cmd with camera support built SAM2, LieTorch and DroidCalib
with HIP and all verifiers passed: SAM2 components equal to SciPy's labelling,
torchvision GPU NMS, SDPA within 1e-4 of explicit attention, LieTorch GPU
results and gradients within 2.1e-14 of its CPU implementation (SE3, Sim3,
SO3, float64) and the DroidCalib correlation lookup within 1.6e-6 of a PyTorch
reference. Without the registered bodies, the public-model stages were run
directly in the installed runtime on a 120-frame (4 s) 1280×720
single-person clip with a synthetic pan: tracking 34.7 s, SPEC calibration
1.4 s, DroidCalib + Metric3D moving camera 15.4 s, ViTPose 7.7 s; peak PyTorch
VRAM 3.89 GiB allocated / 6.96 GiB reserved. The recovered camera path
(+1.43, +0.55, 0) matched the pan's 320:120-pixel right/down direction.

#### Full pipeline, 2026-11-27

The registered SMPL-X Neutral and SMPL Neutral bodies are still not installed
on the test PC. Every stage links them and the pipeline loads SMPL-X, so the
full pipeline ran with **synthetic stand-ins** in a separate data folder
(`RGB_MOCAP_DATA`). The stand-ins have the official array shapes, a rough
stick-figure skeleton, and vertices placed so that PromptHMR's real
`smplx2smpl_joints.npy`, `smplx2smpl.pkl` and keypoint vertex ids give plausible
joints. All 14 PromptHMR files and both Moving Camera files were the verified
Model Manager files. These runs show that every GPU stage runs and computes
correctly. They say nothing about motion quality with the real bodies.

The stages ran through the GUI's own path: the `run_prompthmr` request,
`mocap.paths.worker_command` for each stage, the GUI's worker environment and
the Resource Safety guard. The test clip was `walk5s.mp4`: 5 s, 150 working
frames at 1280×720. Two people were found, the dancer and a figure painted on a
wall mural. Other agents' GPU and CPU jobs shared the PC during most runs.
Times are each stage's own elapsed time, and VRAM is that worker's PyTorch peak.

| Run | Prepare | Tracking | Camera, keypoints, image + video motion | World + post-optimization | Correction, preview and export preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed Camera | 2.7 s | 72.3 s; 3.89 / 6.90 GiB | 75.5 s; 6.79 / 6.92 GiB, 7.3 GiB worker RAM | 16.4 s; 0.55 / 0.56 GiB | 44.2 s |
| Moving Camera, panned crop (720×720) | 1.9 s | 61.4 s; 2.26 / 3.97 GiB | 115.5 s with DroidCalib + Metric3D; 6.80 / 6.93 GiB, 7.5 GiB worker RAM | 17.5 s | 21.8 s |

VRAM figures are allocated / reserved.

- Three Fixed Camera runs gave bit-identical poses, translations, shapes and
  camera. The table shows the first; the other two took 47.9–48.8 s, 64.8–65.5 s,
  14.4–14.5 s and 17.4–17.8 s for the same four stages.
- The image and video models were checked against an FP32 CPU run on 6 frames.
  FP32 on the GPU matched it within 5e-6 (rotation-matrix elements), 4e-6 m
  (translation), 2.4e-5 (shape) and 7e-5 (contact logits).
- The shipped AMP path differs from the CPU run by at most 9e-4 (about 0.06°)
  and 0.65 mm. That is ordinary FP16 rounding.
- Every output was finite, and the rotations were orthonormal within 5e-7.
- The dancer's world path was 2.0 m over 5 s, with knee flexion of 7–122°.
- The project opened in the GUI's `MainWindow` with both people in one world,
  the `corrected_initial` result active and bone overlays on the video. FBX and
  BVH export through File > Export's code path completed, giving 150 frames
  with finite values.
- The GUI's `QProcess` workers see only the RX 7900 XTX
  (`HIP_VISIBLE_DEVICES=1`).

Moving Camera on `walk5s.mp4` itself stops with
`not enough values to unpack (expected 2, got 0)`, although the camera pans
slightly. This is not an AMD fault:

- DroidCalib's motion filter measured a mean flow of 0.95 (maximum 1.63, in
  1/8-resolution pixels) against its 2.4 keyframe threshold. The native HIP
  correlation kernel with AMP and a pure-PyTorch FP32 reference gave the same
  values, so only one keyframe was kept and the upstream backend fails.
- To exercise the path, a 720×720 window panning 470 px across the same footage
  was used instead. It gave 12 keyframes, a refined focal length of 722.5
  (from 720), and a camera that moved to the right as the content moved left.
  The 150-frame camera track loaded in the app, and FBX and BVH exported.
- Use Fixed Camera for footage with little camera motion.

ROCm-specific change: smplx 0.1.28 indexes a list with a GPU tensor for each of
SMPL-X's 54 joints. Each index is a hidden GPU-to-CPU sync, costing up to 16 ms
under ROCm while other jobs use the GPU. One such read once returned an
out-of-range parent (`IndexError` in `batch_rigid_transform`) and did not recur
in four more runs or 300 stress iterations. `mocap/prompthmr_pipeline.py` now
reads the kinematic tree once per forward pass, as MAMMA does. World and
post-optimization outputs are bit-identical.

Tracking first took 381 s for the same 120 frames: MIOpen's default find mode
picked very slow solvers for the DeepLab segmentation convolutions. The worker
now sets `MIOPEN_FIND_MODE=FAST` unless set (27× faster on that network, output
equal to 3e-6 relative).

### Earlier NVIDIA records

A moving-camera test used 80 frames at 30 fps (2.67 seconds), one person and
the existing RTX 5090 test PC. The installed Windows path completed preparation,
fresh tracking, DroidCalib/Metric3D, motion inference, native world optimization
and app correction/export preparation in **130.3 seconds** including process
startup. Stage wall times were 1.4 / 33.2 / 57.2 / 31.0 / 7.4 seconds.
Peak PyTorch allocated VRAM was **6.73 GiB**, reserved **6.93 GiB**; sampled
worker-tree RAM peaked at **7.42 GiB**. Other GPU allocations can add to that.
This short sample is not a long-video capacity or camera-accuracy benchmark.
The saved 80-frame camera track loaded in the app and exported as Blender
camera animation with synchronized relative video. A two-person fixed-camera
regression and reuse of an older fixed-camera inference receipt also passed.

A 422-frame, 14.1-second, two-person fixed-camera clip completed in **3 min 56 sec**
on the documented RTX 5090 test PC, with Interaction Prompt and app correction
enabled. Preparation took 4.8 s; tracking 73.5 s; camera/keypoints/motion 103.0 s;
world/post-optimization 33.0 s; correction/preview/bone preparation 21.9 s.
Peak worker working set was **8.74 GiB**. Peak PyTorch allocated VRAM was
**4.61 GiB**, with **7.83 GiB reserved**; total GPU use can be higher. These are
one-run observations, not minimum requirements or a direct speed ranking against
other models. Public FBX writing was checked separately.

Original/corrected motion for both actors was exported and imported into Blender
as 52-bone rigs with bone-only animation and separate rest transforms. Save As,
reopening and Mixamo character retargeting passed. Native playback had no sampled
video/timeline frame mismatch during a short 12-second check; frame-swap intervals
were 31 ms median, 47 ms at the 95th percentile and 47 ms maximum. Three repeated
opens kept handle/thread counts stable. This short check does not establish
universal playback performance or leak freedom. Fresh two-second inference/export
smoke tests also passed for ExMR, FlowHMR and GVHMR. See [validation](../VALIDATION.md).

### Refreshing older finger poses

Earlier results could contain a fixed, severely curled hand: the upstream video
path filled missing finger rotations with zero matrices, which became 120-degree
rotations during axis-angle conversion. The app now treats these as missing
hands and uses a fixed registered-neutral pose. Native inference files remain
unchanged; this is not newly inferred finger animation.

For an existing result showing the legacy notice, keep the original video,
models and settings, then **Reconstruct 3D**. A verified native inference cache
is reused and the app republishes motion, correction and export previews; a
missing or changed cache can require inference. **Prepare Preview** alone does
not replace already published hand parameters. No runtime reinstall is needed.

Two short two-person clips (32 and 85 frames) were checked. Body/root/shape and
corrected-body tensors remained exact, body/wrist joint positions were unchanged,
and four Blender FBX imports retained fixed local finger rotations.

## Files and agent/developer guide

| Item | Location |
| --- | --- |
| Weights | `models/prompthmr/`, shared `models/body_models/` |
| Runtime | `runtime_prompthmr/<generation>/` |
| Runtime registration | `.setup/prompthmr-runtime.json` |
| Optional camera extension / registration | `runtime_prompthmr/camera-<generation>/`, `.setup/prompthmr-camera-runtime.json` |
| Shared supporting downloads | `cache/prompthmr/torch/hub/`, `cache/prompthmr/hf/` |
| Setup logs / retained archives | `.setup/logs/prompthmr-*.log`, `.setup/prompthmr-downloads/` |
| Native inference | `<project>/prompthmr/inference/<generation>/results.pkl` |
| Published actors/takes | `<project>/prompthmr/results/<generation>/` |
| Lock / Windows adaptations / GPU verification | `installer/prompthmr-runtime-lock.json`, `installer/prompthmr_adapters.py`, `installer/verify_prompthmr.py` |
| Setup implementation | `tools/setup_prompthmr.py` |
| Camera build / verification | `tools/setup_prompthmr_camera.py`, `installer/prompthmr-camera-lock.json`, `installer/prompthmr_camera_adapters.py`, `installer/verify_prompthmr_camera.py` |
| Shared AMD ROCm build toolchain | `installer/rocm_build.py`, `installer/rocm-devel-lock.json`, `installer/rocm/`, `.setup/rocm-devel/` |
| App connector | `mocap/prompthmr_pipeline.py`, `prompthmr_cache.py`, `prompthmr_publish.py`, `prompthmr_scene.py`, `prompthmr_ui.py`, `prompthmr_runtime.py` |

Native inference, derived correction and export generations remain separate.
Cancelled/incomplete new work does not replace the saved active project. Verified
complete inference can be reused; changed models/inputs/adapters invalidate it.
Tracking/mask intermediates can be much larger than final motion. Do not delete
files from saved projects to repair them, or edit a ready runtime in place.

For agent-assisted setup, ask: “Read AGENTS.md and docs/models/PROMPTHMR.md.
Check Windows Visual Studio/AMD GPU prerequisites, run Setup_PromptHMR.cmd after my required
license review, verify its GPU checks and help import the exact model files.
Preserve the other runtimes, models and projects.” Do not put credentials in chat.

## License

[PromptHMR's license](https://github.com/yufu-wang/PromptHMR/blob/main/LICENSE)
restricts use to non-commercial scientific research. RGB MoCap's MIT license
does not relicense it, supporting checkpoints or registered body data. Restricted
source is downloaded into the user's private runtime; weights/body models are not
bundled. SAM2, Detectron2, ViTPose and other components retain their own terms.

## Citation

[PromptHMR paper](https://arxiv.org/abs/2504.06397) · [Research citations and BibTeX](../CITATIONS.md#prompthmr)
