  # Drone Object Detection — Full Team Documentation

  A modular, production-ready Computer Vision pipeline for **real-time small/distant drone detection**, **tracking**, **false-positive suppression**, and **multi-camera azimuth/elevation estimation**. Designed to develop and train on **desktop/GPU** (Windows/Linux) and deploy efficiently on **Raspberry Pi 4/5**.

  > **Scope Boundary:** This repository covers **Computer Vision perception only** — training, hard negative mining, detection, tracking, temporal confirmation, multi-camera capture, angle math, and structured JSON event output (`stdout`, optional `UDP`, optional `Serial`). It intentionally contains **no RF, jamming, or actuation control logic**.

  ---

  ## Table of Contents

  1. [Project Goals & Phases](#1-project-goals--phases)
  2. [System Architecture & Data Flow](#2-system-architecture--data-flow)
  3. [Repository Structure](#3-repository-structure)
  4. [Environment Setup](#4-environment-setup)
  5. [Dataset Overview & Class Mapping](#5-dataset-overview--class-mapping)
  6. [How Every Module Was Built (Technical Walkthrough)](#6-how-every-module-was-built-technical-walkthrough)
  7. [Step-by-Step Team Runbook (Exact Commands)](#7-step-by-step-team-runbook-exact-commands)
  8. [Configuration Reference](#8-configuration-reference)
  9. [Structured JSON Event Schema](#9-structured-json-event-schema)
  10. [Testing & Verification Summary](#10-testing--verification-summary)
  11. [Issues Encountered & How We Fixed Them](#11-issues-encountered--how-we-fixed-them)
  12. [Troubleshooting FAQ](#12-troubleshooting-faq)
  13. [Raspberry Pi 4/5 Deployment Checklist](#13-raspberry-pi-45-deployment-checklist)

  ---

  ## 1. Project Goals & Phases

  - **Phase 1 — Detection Accuracy & Low False Positives (Priority):**
    - Detect small/distant drones reliably while suppressing birds, clouds, swaying trees, and single-frame noise.
    - Provide a two-stage **Motion-Gated ROI** pipeline toggleable against **full-frame** inference for accuracy vs. FPS benchmarking.
    - Provide scripts for small-object YOLO11 training, hard negative mining, and Raspberry Pi NCNN export.
  - **Phase 2 — 3-Camera Coverage & Angle Estimation (Deployment Target):**
    - Simultaneously capture **3 wide-angle cameras** (`100°` HFOV each) mounted at **`-100°`**, **`0°`**, and **`+100°`** azimuth — covering **`300°` total** (`-150°` to `+150°`) with a `60°` rear blind spot.
    - Output target global **Azimuth** and **Elevation** angles alongside confirmed track IDs as structured JSON events over `stdout`, `UDP`, or `Serial`.

  ---

  ## 2. System Architecture & Data Flow

  ```mermaid
  flowchart LR
      CAM["CameraStream (x1 or x3)<br/>Threaded latest-frame, buffer=1<br/>MJPG (USB) / CAP_DSHOW (Win)"] --> MODE{"processing.mode"}
      MODE -- "motion_gated" --> ROI["MotionROIGenerator<br/>Downscaled MOG2 / absdiff<br/>+ Sky Mask -> 320x320 Crops"]
      MODE -- "full_frame" --> DET["DroneDetector (YOLO11)<br/>.pt / .onnx / .ncnn"]
      ROI --> DET
      DET --> TRK["DroneTracker<br/>Pure-NumPy ByteTrack<br/>+ K-of-N Temporal Filter"]
      TRK --> GEO["AngleEstimator<br/>Single-point undistortPoints<br/>or Pinhole HFOV/VFOV Math"]
      GEO --> EVT["EventEmitter<br/>stdout JSON / UDP / Serial"]
      GEO --> HUD["DebugHUD (--display)<br/>FPS, ROIs, Raw vs Confirmed,<br/>Az/El, 300° Polar Radar"]
  ```

  **Key architectural principle (multi-camera mode):** All 3 cameras share **one** `DroneDetector` model instance to save RAM on Raspberry Pi, while each camera maintains its own **isolated** `CameraStream`, `MotionROIGenerator`, `DroneTracker`, and `AngleEstimator` so background subtraction, track IDs, and angles never bleed across cameras.

  ---

  ## 3. Repository Structure

  ```text
  drone detection/
  ├── configs/
  │   ├── config.yaml                  # Production 3-camera drone config (motion_gated, target_classes: [1])
  │   ├── pi4.yaml                     # Raspberry Pi 4 hybrid 1 CSI + 2 USB config (NCNN, headless)
  │   └── webcam_dev.yaml              # Windows/desktop webcam preset (full_frame, 65° HFOV, target_classes: [1])
  ├── models/                          # Gitignored local model artifacts (copy/export here)
  │   ├── drone_yolo11n_v1.pt          # Trained 50-epoch YOLO11n checkpoint
  │   └── drone_yolo11n_v1_ncnn_model/ # Exported 320x320 NCNN model for Raspberry Pi ARM CPU
  ├── src/
  │   ├── __init__.py                  # Package version
  │   ├── config.py                    # Typed dataclasses, YAML loader, aliases & CLI override parser
  │   ├── events.py                    # DetectionEvent dataclass + stdout/UDP/Serial emitters
  │   ├── camera/
  │   │   ├── __init__.py
  │   │   └── stream.py                # FrameSource (picamera2 + USB MJPG) & threaded CameraStream
  │   ├── detection/
  │   │   ├── __init__.py
  │   │   ├── detector.py              # YOLO11 wrapper (.pt, .onnx, .ncnn) + class safety validator
  │   │   ├── motion_roi.py            # Two-stage MOG2/absdiff + sky mask -> 320x320 crops
  │   │   └── tracker.py               # Pure-NumPy ByteTrack + K-of-N TemporalConfirmFilter
  │   ├── geometry/
  │   │   ├── __init__.py
  │   │   └── angles.py                # Global Azimuth/Elevation (single-point undistortPoints)
  │   └── pipeline/
  │       ├── __init__.py              # Exports HUD helpers (no eager runner import)
  │       ├── hud.py                   # Optional --display overlay & 300° polar azimuth radar
  │       └── runner.py                # CLI entrypoint: `single` and `multi` modes
  ├── scripts/
  │   ├── train.py                     # Small-object YOLO11 training + metrics_summary.json
  │   ├── hard_negative_mine.py        # Bird/sky class-1 FP mining -> data/hard_negatives/ empty .txt labels
  │   └── export_ncnn.py               # .pt -> NCNN export + --verify-dir parity check + CPU benchmark
  ├── tests/
  │   ├── test_angles.py               # 3-cam -150°..+150°, pitch, single-point undistort tests
  │   ├── test_camera_sources.py       # Mocked Picamera2 vs USB MJPG 1280x720@15fps FrameSource tests
  │   ├── test_config_events.py        # YAML presets, class-1 filtering, warning check, JSON tests
  │   ├── test_confirmation.py         # ByteTrack + K-of-N filter, bird rejection, pruning tests
  │   └── test_motion_roi.py           # Crop clamping, MOG2/absdiff, sky band/polygon mask tests
  ├── pytest.ini                       # Sets testpaths=tests and pythonpath=.
  ├── requirements.txt                 # Core + optional + dev dependencies
  └── README.md                        # This documentation
  ```

  ---

  ## 4. Environment Setup

  ### Prerequisites
  - **Python 3.10+** (verified locally on **Python 3.13.7**, Windows 11, **NVIDIA GeForce RTX 3060 Laptop GPU**).
  - Recommended: create an isolated virtual environment so packages like `easyocr` cannot overwrite OpenCV with a headless wheel.

  ### Quick Start (Clone & Install)

  ```bash
  git clone https://github.com/ZiadnabiI/drone-detection.git
  cd drone-detection
  ```

  ### Installation (Desktop / GPU)

  ```powershell
  # Optional but strongly recommended:
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1

  pip install -r requirements.txt
  ```

  For GPU training on NVIDIA CUDA, ensure a CUDA-enabled PyTorch build is installed (verify with):

  ```powershell
  python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
  ```

  ### Installation (Raspberry Pi 4 / 5 — Bookworm 64-bit)

  ```bash
  sudo apt update && sudo apt install -y python3-picamera2
  python3 -m venv --system-site-packages .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  pip install ncnn
  ```

  > **Pi CSI Note:** `--system-site-packages` allows the venv to import system `python3-picamera2` / `libcamera`. On Windows/desktop dev machines, `picamera2` is lazy-imported inside `Picamera2FrameSource.open()`, so it never causes import errors.

  > **OpenCV Warning (`--display`):** Never have both `opencv-python` and `opencv-python-headless` installed in the same Python environment — they share the exact same `cv2/` directory, and the headless package disables `cv2.imshow` / `cv2.destroyAllWindows`. On Raspberry Pi Lite (no monitor), run with `--no-display`.

  ---

  ## 5. Dataset Overview & Class Mapping

  The workspace contains the Roboflow dataset [`drone-detection-new.v5-new-train.yolov8/`](drone-detection-new.v5-new-train.yolov8/):

  | Split | Image Count | Format |
  | :--- | ---: | :--- |
  | `train` | `10,799` | YOLOv8 images + `.txt` labels |
  | `valid` | `603` | YOLOv8 images + `.txt` labels |
  | `test` | `596` | YOLOv8 images + `.txt` labels |
  | **Total** | **`11,998`** | Pre-resized to `640×640` (no augmentations applied) |

  From `drone-detection-new.v5-new-train.yolov8/data.yaml`:

  ```yaml
  nc: 3
  names: ['AirPlane', 'Drone', 'Helicopter']
  ```

  ### Crucial Class Notes for the Team
  1. **Case-insensitive matching:** The dataset capitalizes `Drone` (class ID `1`). Both `DroneDetector` and `DroneTracker` lowercase class names before filtering, so `target_classes: ["drone"]` matches `'Drone'`, `'drone'`, and `'DRONE'`.
  2. **Pretrained `yolo11n.pt` does NOT contain `drone`:** COCO's 80 classes include `4: airplane`, `14: bird`, `33: kite`, and `67: cell phone`, but **no drone class**.
    - Use pretrained `yolo11n.pt` with `--target-class 67` (physical phone) or `--target-class 0` (person) **only** to smoke-test webcam capture, ByteTrack, K-of-N confirmation, HUD, and azimuth angles.
    - To detect actual drones (real or on a phone screen), **train weights first** with `scripts/train.py`.
  3. **Companion dataset folders:** `coco json drone detection/` and `tensorflow obj detection drone/` also include `V_BIRD_*` images alongside `V_AIRPLANE_*` and `V_HELICOPTER_*`. These can be useful later as negative/distractor samples for hard negative mining.

  ---

  ## 6. How Every Module Was Built (Technical Walkthrough)

  All modules use **Python 3.10+ type hints**, **dataclasses**, and standard **`logging`** routed to **`stderr`** (no scattered `print()` calls), so `stdout` emits pure, pipeable JSON Lines.

  ### 6.1 Configuration & CLI Overrides (`src/config.py`)
  - Defines strict, validated dataclasses: `ProcessingConfig`, `ModelConfig`, `SkyMaskConfig`, `MotionROIConfig`, `TrackerConfig`, `CalibrationConfig`, `CameraConfig`, `EmitterConfig`, `DisplayConfig`, and `AppConfig`.
  - `load_config(path)` validates ranges at startup (e.g., `1 <= confirm_k <= window_n`, odd kernel sizes, `0 < hfov_deg < 179`, `3×3` calibration matrix).
  - `resolve_target_class_override(spec)` accepts comma-separated numeric IDs (`"67"`, `"0,67"`) or names (`"drone"`, `"cell phone"`). When `--target-class` is passed on the CLI, `runner.py` clears any conflicting entry from `ignored_classes`.
  - `parse_source(val)` converts numeric strings like `"0"` into `int(0)` (so OpenCV treats it as a camera index) while keeping paths/URLs as strings.

  ### 6.2 Two-Stage Motion-Gated ROI (`src/detection/motion_roi.py`)
  Designed to **save Raspberry Pi CPU** while **preserving tiny drone pixels** that full-frame downscaling would erase:
  1. **Downscale & denoise:** Resizes frame by `downscale_factor` (default `0.25`, turning `1280×720` into `320×180`), converts to grayscale, and applies Gaussian blur.
  2. **Background/motion mask:** Supports two selectable methods:
    - `mog2`: OpenCV `createBackgroundSubtractorMOG2` (adaptive, better for subtle clouds/drift).
    - `absdiff`: Fast previous-frame differencing + threshold (lowest CPU cost on Raspberry Pi).
  3. **Sky ROI mask (cached):** Restricts motion detection to `y_min_frac..y_max_frac` (default `0.0..0.78`) and optional normalized polygon vertices so cars, pedestrians, and ground trees never trigger YOLO. Cached by `(width, height)`.
  4. **Morphology & contours:** `MORPH_OPEN` removes pixel shimmer; `dilate` merges rotor/body fragments; contours outside `[min_contour_area, max_contour_area]` are discarded.
  5. **Merge & border-clamped `320×320` crop:** Projects boxes back to full resolution, iteratively merges overlapping/nearby boxes (`merge_padding_px`, `merge_iou_threshold`), sorts largest-first, and calls `build_clamped_crop()` to center a **`crop_size × crop_size` (default `320×320`)** window shifted inward from borders — guaranteeing exact `320×320` crops even near corners (or clamped to full frame if the frame is smaller than `320px`). Duplicate collapsed crops are suppressed and capped at `max_rois_per_frame` (default `6`).

  ### 6.3 Multi-Backend YOLO11 Wrapper (`src/detection/detector.py`)
  - **Lazy loading:** Imports `ultralytics.YOLO` only inside `load()` so CLI `--help` is instant and warning-free.
  - **Auto backend detection (`detect_backend`):** Supports `.pt`, `.onnx`, and `.ncnn` (including Ultralytics `*_ncnn_model` directories containing `*.param`).
  - **Device policy (`_resolve_device`):** `"auto"` chooses `cuda:0` only for `.pt` when CUDA is available; defaults `.onnx` and `.ncnn` to `cpu` so Pi/CPU runs never crash.
  - **Crop inference & remapping (`detect_crops`):** Extracts ROI slices from the original full-res frame, runs batched inference (automatically falling back to single-crop calls for NCNN or when batching raises an error), adds `(roi.x1, roi.y1)` offsets back to full-frame coordinates, clips to frame bounds, filters classes, and runs class-aware **cross-crop NMS** (`nms_xyxy`).

  ### 6.4 Pure-NumPy ByteTrack + Temporal Confirmation (`src/detection/tracker.py`)
  - **Why decoupled from Ultralytics' built-in `BYTETracker`?** Avoids PyTorch dependencies and internal Ultralytics API drift, ensuring **identical** tracking behavior across `.pt`, `.onnx`, and `.ncnn` on Raspberry Pi.
  - **Constant-velocity Kalman filter (`_BoxKalmanFilter`):** 8-state `[cx, cy, w, h, vx, vy, vw, vh]` predicts box positions across brief occlusions/missed frames.
  - **Two-stage ByteTrack matching (`ByteTrackCore`):**
    1. High-score detections (`conf >= track_high_thresh`) matched to active tracks via Hungarian assignment (`scipy.optimize.linear_sum_assignment`, greedy fallback if SciPy is absent) at `match_iou_thresh`.
    2. Remaining unmatched tracks matched to low-score detections (`track_low_thresh <= conf < track_high_thresh`) at `low_match_iou_thresh` to keep tracks alive through temporary dips.
    3. Unmatched high-score detections (`>= new_track_thresh`) spawn new track IDs; tracks with `misses > max_age_frames` are pruned.
  - **Temporal Confirmation Filter (`TemporalConfirmFilter`):**
    - Rolling `deque(maxlen=window_n)` per `track_id`.
    - Records `True` **only** when the track matched a detection this frame **and** `confidence >= confirm_conf_threshold` (so low-score ByteTrack matches keep the track alive **without** falsely incrementing confirmation hits!).
    - Confirms iff `sum(window) >= confirm_k` (default `5` of last `10`).
    - `sticky_confirmation: false` (default) strictly enforces the sliding window (unconfirms if hits drop below `K`); `true` latches confirmed until track expiry.
    - Prunes history for expired track IDs to prevent memory leaks during 24/7 operation.
  - **Defense-in-depth bird filter:** `ignored_classes` (default `["bird"]`) are stripped in both `DroneDetector` and `DroneTracker` so birds never spawn or confirm a drone track.

  ### 6.5 Multi-Threaded Latest-Frame Capture (`src/camera/stream.py`)
  - Dedicated background thread reads continuously so OpenCV's internal queue never builds up multi-second lag.
  - Sets `CAP_PROP_BUFFERSIZE = 1` immediately upon opening.
  - **Platform backend auto-selection (`resolve_cv_backend`):**
    - Windows + integer camera index (`--source 0`) → `cv2.CAP_DSHOW` (fast startup).
    - Linux / Raspberry Pi + integer camera index → `cv2.CAP_V4L2`.
    - Falls back to `cv2.CAP_ANY` if the preferred backend fails to open.
  - Forces `MJPG` fourcc (`cv2.VideoWriter_fourcc(*"MJPG")`) for USB cameras so Raspberry Pi USB 2.0/3.0 buses aren't saturated by uncompressed YUYV streams.
  - **Live vs. offline video handling:**
    - Live cameras / RTSP / paced videos: **overwrite-latest slot** (always drops stale frames to minimize latency).
    - Unpaced offline video files (`pace_video_to_fps: false`): **1-frame backpressure handoff** so deterministic offline tests never skip frames.
  - Live streams reconnect automatically after `reconnect_delay_s` on dropped reads; offline videos support `--loop` and exit cleanly at EOF.

  ### 6.6 Global Azimuth & Elevation Geometry (`src/geometry/angles.py`)
  - **Sign conventions:**
    - **Azimuth:** `0°` = straight ahead (`cam_center`), **negative = left**, **positive = right**, wrapped to `(-180.0, 180.0]`.
    - **Elevation:** `0°` = horizon, **positive = above horizon** (smaller pixel `v`), **negative = below**.
  - **3-camera layout math (`hfov_deg = 100.0`):**
    - `cam_left` (`-100°`): `[-150°, -50°]`
    - `cam_center` (`0°`): `[-50°, +50°]`
    - `cam_right` (`+100°`): `[+50°, +150°]`
    - Total coverage: **`300°`** with seamless `-50°` / `+50°` boundaries and a `60°` rear blind spot.
  - **Single-point undistortion guarantee:** When camera intrinsics (`camera_matrix` + `dist_coeffs`, inline or `.yaml`/`.yml`/`.npz` file) are supplied, `AngleEstimator` calls `cv2.undistortPoints` on the **single `(1, 1, 2)` bounding-box center point only** — **never** full-frame `cv2.undistort` or `cv2.remap`. (Enforced by monkeypatch test in `tests/test_angles.py`.)
  - **Pinhole fallback:** When no calibration matrix is supplied, uses exact `cx = W/2`, `cy = H/2`, `fx = (W/2) / tan(hfov/2)` (square pixels by default, or explicit `vfov_deg`).
  - **3D pitch rotation:** When `pitch_deg != 0`, rotates the unit ray around `+X` before computing global azimuth/elevation so tilted wide-angle cameras remain geometrically accurate.

  ### 6.7 Structured JSON Events (`src/events.py`)
  - `StdoutEmitter` (compact single-line JSON), `UdpEmitter` (UTF-8 datagrams), `SerialEmitter` (lazy-imports `pyserial`), and `CompositeEmitter` (fan-out to all enabled outputs).
  - Only emits **confirmed** tracks by default (`emitters.emit_unconfirmed: false`).

  ### 6.8 Debug HUD & Pipeline Runner (`src/pipeline/hud.py`, `src/pipeline/runner.py`)
  - Optional `--display` HUD draws:
    - Top banner: `camera_id`, `mode`, live `FPS`, active `ROIs`, `RAW` vs `CONF` counts.
    - **Sky limit line / polygon** (cyan-amber) when sky mask is enabled.
    - **Motion ROIs** (yellow-cyan boxes labeled `ROI 0`, ...).
    - **Tentative/RAW tracks** (orange thin box) vs. **CONFIRMED tracks** (green thick box + center dot), labeled with `#id class conf [hits/K] az=±x.x el=±y.y`.
    - In `multi` mode, tiles all 3 panels side-by-side and appends a **top-down `300°` polar azimuth radar** showing camera FOV wedges, the `60°` rear blind spot, and blips for confirmed targets.
  - Optional `--save-video out.mp4` records the annotated HUD view even when `--display` is off.
  - Graceful shutdown on `q`, `ESC`, `SIGINT`, or EOF; catches `cv2.error` cleanly if `--display` is accidentally requested on a headless OpenCV build.

  ---

  ## 7. Step-by-Step Team Runbook (Exact Commands)

  ### Step 1 — Smoke-Test Webcam & Pipeline (Before Training)
  Uses pretrained `yolo11n.pt` + Windows `CAP_DSHOW` + `65°` HFOV + `full_frame` + sky mask off. Hold up your **phone body/bezel** for class `67` (`cell phone`) or test yourself with class `0` (`person`):

  ```powershell
  # Physical cell phone (COCO class 67)
  python -m src.pipeline.runner single --config configs/webcam_dev.yaml --source 0 --target-class 67 --display

  # Person (COCO class 0 — easiest quick verification)
  python -m src.pipeline.runner single --config configs/webcam_dev.yaml --source 0 --target-class 0 --display
  ```

  ### Step 2 — Train Custom YOLO11 Drone Weights
  Tuned for small aerial objects: `imgsz=960`, `flipud=0.0` (upright skies), `mosaic=1.0`, `close_mosaic=15`, HSV/scale/translate/rotation/mixup/copy-paste augmentations. On Windows, `--workers` automatically defaults to `0` to avoid CUDA `WinError 1455` (see [Section 11](#11-issues-encountered--how-we-fixed-them)).

  ```powershell
  # Recommended on RTX 3060 Laptop GPU (6 GB VRAM)
  python scripts/train.py `
    --data drone-detection-new.v5-new-train.yolov8/data.yaml `
    --model yolo11n.pt `
    --imgsz 960 `
    --epochs 50 `
    --batch 4 `
    --device 0 `
    --workers 0

  # Quick 10-epoch sanity check (~faster at 640px)
  python scripts/train.py `
    --data drone-detection-new.v5-new-train.yolov8/data.yaml `
    --model yolo11n.pt `
    --imgsz 640 `
    --epochs 10 `
    --batch 8 `
    --device 0 `
    --workers 0
  ```

  Outputs in `runs/train/drone_yolo11/`:
  - `weights/best.pt` and `weights/last.pt`
  - `metrics_summary.json` (overall `precision`, `recall`, `mAP50`, `mAP50_95`, `precision_at_mAP50`, plus per-class metrics for `AirPlane`, `Drone`, `Helicopter`).

  ### Step 3 — Test Trained Drone Model (Webcam or Video)

  Current trained handover checkpoint (`drone_yolo115`, 50 epochs @ `960px`, copied locally to `models/drone_yolo11n_v1.pt`; **gitignored**):

  | Class | Precision | Recall | mAP50 |
  | :--- | ---: | ---: | ---: |
  | `AirPlane` (`0` — ignored) | `0.974` | `0.985` | `0.994` |
  | **`Drone` (`1` — active target)** | **`0.899`** | **`0.873`** | **`0.935`** |
  | `Helicopter` (`2` — ignored) | `0.957` | `1.000` | `0.994` |
  | **All classes (`mAP50-95: 0.699`)** | **`0.943`** | **`0.953`** | **`0.974`** |

  > **Class Safety Check:** `DroneDetector` validates `model.names` on startup and logs a warning if any configured `target_classes` ID does not contain `"drone"` (unless `--target-class` is passed explicitly on the CLI for proxy testing). All 3 configs set `target_classes: [1]`, strictly filtering out `AirPlane (0)` and `Helicopter (2)`.

  ```powershell
  # 1. Live webcam smoke-test (uses target_classes: [1] = Drone)
  python -m src.pipeline.runner single --config configs/webcam_dev.yaml --weights models/drone_yolo11n_v1.pt --source 0 --display

  # Optional debug view: visualize all 3 classes (AirPlane, Drone, Helicopter)
  python -m src.pipeline.runner single --config configs/webcam_dev.yaml --weights models/drone_yolo11n_v1.pt --source 0 --target-class 0,1,2 --display

  # 2. Offline drone video — Motion-Gated ROI mode (320x320 crops)
  python -m src.pipeline.runner single --config configs/config.yaml --weights models/drone_yolo11n_v1.pt --source path/to/drone_video.mp4 --mode motion_gated --display

  # 3. Offline drone video — Full-Frame 960px benchmark
  python -m src.pipeline.runner single --config configs/config.yaml --weights models/drone_yolo11n_v1.pt --source path/to/drone_video.mp4 --mode full_frame --imgsz 960 --display

  # 4. Offline bird video (verify birds do not confirm as class-1 Drone)
  python -m src.pipeline.runner single --config configs/config.yaml --weights models/drone_yolo11n_v1.pt --source path/to/bird_video.mp4 --mode motion_gated --display
  ```

  ### Step 4 — Hard Negative Mining (Bird / Sky / Tree False Positives)
  Because the current dataset has **no `Bird` class**, `scripts/hard_negative_mine.py` defaults to `--target-class 1` (`Drone`), `--conf 0.30`, and `--output-dir data/hard_negatives`. Any false-positive detection on drone-free bird/sky/tree footage is saved under `data/hard_negatives/images/` paired with an **empty `.txt` YOLO label file** under `data/hard_negatives/labels/` plus `manifest.json`, logging total frames scanned vs. false positives captured:

  ```powershell
  python scripts/hard_negative_mine.py `
    --weights models/drone_yolo11n_v1.pt `
    --sources path/to/bird_video.mp4 `
    --output-dir data/hard_negatives `
    --mode full_frame `
    --imgsz 960 `
    --conf 0.30 `
    --target-class 1 `
    --min-frame-gap 15
  ```

  Merge `data/hard_negatives/images/` and `labels/` into your dataset's `train/` folder and fine-tune from `models/drone_yolo11n_v1.pt`:

  ```powershell
  python scripts/train.py `
    --data drone-detection-new.v5-new-train.yolov8/data.yaml `
    --model models/drone_yolo11n_v1.pt `
    --imgsz 960 --epochs 20 --batch 4 --device 0 --workers 0 `
    --name drone_yolo11_finetuned
  ```

  ### Step 5 — Export `.pt` Weights to NCNN & Parity Check (Raspberry Pi)

  ```powershell
  pip install ncnn pnnx
  python scripts/export_ncnn.py `
    --weights models/drone_yolo11n_v1.pt `
    --output models/drone_yolo11n_v1_ncnn_model `
    --imgsz 320 `
    --verify-dir "drone-detection-new.v5-new-train.yolov8/valid/images" `
    --verify-count 10
  ```

  **Verified export & parity results (`models/drone_yolo11n_v1_ncnn_model`, `10.0 MB`, `1.612 GFLOPs`):**
  - 10/10 validation `V_DRONE_*` images matched identically (`PT class-1 total = 10`, `NCNN class-1 total = 10` at `imgsz=320`, `conf=0.25`, CPU).
  - Average CPU latency: `.pt = 167.7 ms` vs. `NCNN = 42.4 ms` (`3.95x` speedup; steady-state after warmup: `~42–59 ms` `.pt` vs. `~25–36 ms` `NCNN`).
  - Match `--imgsz` to the runtime mode (`320` for `motion_gated` crops; `640` if running `full_frame` on Pi). Note: `--int8` requires `--data` for calibration.

  ### Step 6 — Run 3-Camera Mode (`multi`: `-100°`, `0°`, `+100°`)

  ```bash
  # Raspberry Pi 4 hybrid deployment (1 CSI picamera2 + 2 USB MJPG, headless NCNN)
  python -m src.pipeline.runner multi \
    --config configs/pi4.yaml \
    --udp-host 127.0.0.1 --udp-port 5005

  # Desktop / generic 3-camera config
  python -m src.pipeline.runner multi \
    --config configs/config.yaml \
    --weights models/drone_yolo11n_v1_ncnn_model \
    --mode motion_gated \
    --udp-host 127.0.0.1 --udp-port 5005 \
    --no-display

  # Offline testing with 3 synchronized test videos + HUD + polar radar
  python -m src.pipeline.runner multi \
    --config configs/config.yaml \
    --weights models/drone_yolo11n_v1.pt \
    --sources left.mp4 center.mp4 right.mp4 \
    --display

  # Optional Serial output (e.g., /dev/ttyUSB0 on Pi or COM3 on Windows)
  python -m src.pipeline.runner multi \
    --config configs/pi4.yaml \
    --serial-port /dev/ttyUSB0 --serial-baud 115200
  ```

  ---

  ## 8. Configuration Reference

  Key fields across [`configs/config.yaml`](configs/config.yaml), [`configs/pi4.yaml`](configs/pi4.yaml), and [`configs/webcam_dev.yaml`](configs/webcam_dev.yaml):

  | Section / Key | `config.yaml` (Prod) | `pi4.yaml` (Pi 4 Hybrid) | `webcam_dev.yaml` (Dev) | Purpose |
  | :--- | :--- | :--- | :--- | :--- |
  | `processing.mode` | `"motion_gated"` | `"motion_gated"` | `"full_frame"` | Toggle ROI cropping vs. full-frame inference |
  | `processing.max_rois_per_frame` / `max_rois_per_cycle` | `6` | `2` | `6` | Cap on motion ROI crops sent to YOLO |
  | `model.backend` | `"auto"` | `"ncnn"` | `"auto"` | Explicit or auto-detected backend |
  | `model.weights` | `"models/drone_yolo11n_v1.pt"` | `"models/drone_yolo11n_v1_ncnn_model"` | `"models/drone_yolo11n_v1.pt"` | `.pt`, `.onnx`, or `*_ncnn_model` path |
  | `model.imgsz` | `320` | `320` | `960` | Inference size |
  | `model.threads` | `null` | `4` | `null` | CPU inference thread cap |
  | `model.conf_threshold` | `0.15` | `0.18` | `0.20` | Raw floor (ByteTrack stage-2 matching) |
  | `model.target_classes` | `[1]` | `[1]` | `[1]` | Strictly track class `1` (`Drone`) only |
  | `motion_roi.method` | `"mog2"` | `"absdiff"` | `"mog2"` | `"mog2"` (adaptive) or `"absdiff"` (fastest on Pi) |
  | `motion_roi.crop_size` | `320` | `320` | `320` | High-res square crop extracted per motion region |
  | `motion_roi.sky_mask.enabled` | `true` (`0.0..0.78`) | `true` (`0.0..0.78`) | `false` (`0.0..1.0`) | Suppresses ground clutter below horizon |
  | `tracker.confirm_k` / `window_n` (aliases: `confirm_hits` / `confirm_window`) | `5` / `10` | `4` / `6` | `3` / `6` | Must hit `>= K` of last `N` frames to confirm |
  | `tracker.confirm_conf_threshold` | `0.35` | `0.30` | `0.25` | Min confidence for a hit to count toward `K` |
  | `cameras[0..2].source_type` | `"auto"` (×3) | `"usb"`, `"picamera2"`, `"usb"` | `[]` | Pi 4 hybrid: 1 CSI + 2 USB (`MJPG` `1280×720@15fps`) |
  | `cameras[0..2].center_azimuth_deg` | `-100°`, `0°`, `+100°` | `-100°`, `0°`, `+100°` | `[]` | 3-camera `300°` array (`hfov_deg: 100.0`) |
  | `display` / `display.enabled` | `false` | `false` | `true` | Optional HUD overlay window |
  | `emitters.stdout` | `true` | `true` | `true` | Emit JSON Lines to `stdout` (`stderr` holds logs) |

  ---

  ## 9. Structured JSON Event Schema

  Every confirmed track emits one compact JSON object per line to `stdout` (and optionally `UDP` / `Serial`):

  ```json
  {"timestamp_iso":"2026-12-19T12:00:00.123+00:00","timestamp_s":12.345,"camera_id":"cam_left","track_id":1,"class_id":1,"class_name":"Drone","confidence":0.84,"bbox_xyxy":[612.4,288.2,668.1,322.7],"center_uv":[640.25,305.45],"azimuth_deg":-102.14,"elevation_deg":11.82,"hits_in_window":6,"window_size":10,"confirmed":true,"mode":"motion_gated"}
  ```

  | Field | Type | Description |
  | :--- | :--- | :--- |
  | `timestamp_iso` | `string` | UTC ISO-8601 timestamp (millisecond precision) |
  | `timestamp_s` | `float` | Monotonic frame capture timestamp (seconds) |
  | `camera_id` | `string` | Source camera identifier (`cam_left`, `cam_center`, `cam_right`, etc.) |
  | `track_id` | `int` | Persistent per-camera ByteTrack ID |
  | `class_id` / `class_name` | `int` / `string` | Model class ID and label |
  | `confidence` | `float` | Current detection confidence (`0.0..1.0`, rounded to 4 decimals) |
  | `bbox_xyxy` | `[float×4]` | Full-frame bounding box `[x1, y1, x2, y2]` |
  | `center_uv` | `[float×2]` | Bounding-box center `(u, v)` used for angle projection |
  | `azimuth_deg` | `float` | Global azimuth in `(-180.0, 180.0]` (`-` left, `+` right) |
  | `elevation_deg` | `float` | Global elevation in degrees (`+` above horizon) |
  | `hits_in_window` / `window_size` | `int` / `int` | Rolling confirmation count (`K` / `N`) |
  | `confirmed` | `bool` | `true` when temporal confirmation threshold is satisfied |
  | `mode` | `string` | `"motion_gated"` or `"full_frame"` |

  ---

  ## 10. Testing & Verification Summary

  Run the unit test suite from the repository root (`python -m pytest -v` works even if `pytest.exe` is not on Windows `PATH`):

  ```powershell
  python -m pytest -v
  ```

  ### Latest Verified Results (`24 passed`)

  | Test File | Coverage |
  | :--- | :--- |
  | [`tests/test_confirmation.py`](tests/test_confirmation.py) | Single-frame noise rejection, exact K-of-N sliding window drop, low-conf track persistence without confirming, case-insensitive `bird` rejection, sticky mode & history pruning, multi-track isolation & expiry |
  | [`tests/test_motion_roi.py`](tests/test_motion_roi.py) | `build_clamped_crop` on center/all 4 borders/tiny frames, `absdiff` detection, sky band suppression, sky polygon masking, `MOG2` detection & `max_rois` cap |
  | [`tests/test_angles.py`](tests/test_angles.py) | 3-camera `-150°` to `+150°` coverage & seamless `-50°`/`+50°` edges, `60°` blind spot check, elevation sign & pitch rotation, **monkeypatch proof that `cv2.undistort`/`cv2.remap` are never called** and `cv2.undistortPoints` receives `(1, 1, 2)` only, `65°` webcam preset & wrap-around normalization |
  | [`tests/test_config_events.py`](tests/test_config_events.py) | `config.yaml`, `pi4.yaml`, & `webcam_dev.yaml` loading, `target_classes: [1]` filtering (`AirPlane (0)` / `Helicopter (2)` rejected, `Drone (1)` confirms at `4/6`), startup non-drone warning & CLI override suppression, backend detection, crop remapping/NMS, JSON event serialization |
  | [`tests/test_camera_sources.py`](tests/test_camera_sources.py) | `create_frame_source()` routing, mocked `Picamera2` (`format="RGB888"` BGR output, `15.0 FPS`), mocked `usb` `cv2.VideoCapture` (`MJPG`, `1280×720@15fps`, `buffer=1`), and injected `CameraStream` source |

  Additional checks verified:
  - `--help` exits `0` with no warnings on `python -m src.pipeline.runner` (`single` & `multi`), `scripts/train.py`, `scripts/hard_negative_mine.py`, and `scripts/export_ncnn.py`.
  - HUD & 3-camera polar radar smoke test produced `(360, 640, 3)` single panel and `(360, 2280, 3)` composite view.
  - OpenCV GUI verified (`cv2 5.1.0`, `GUI: WIN32UI`, `Win32 UI: YES`).

  ---

  ## 11. Issues Encountered & How We Fixed Them

  Documented so teammates avoid hitting the same problems:

  1. **`runpy` RuntimeWarning on `python -m src.pipeline.runner`:**
    - *Cause:* `src/pipeline/__init__.py` eagerly imported `runner.py`.
    - *Fix:* Removed the eager `runner` import from `src/pipeline/__init__.py`.
  2. **IEEE-754 rounding quirk in `test_detection_event_json_serialization`:**
    - *Cause:* Python's `round(-112.345, 2)` evaluates to `-112.34` due to binary float representation.
    - *Fix:* Updated test fixture to an unambiguous value (`-112.346` → `-112.35`).
  3. **`cv2.error: The function is not implemented` on `cv2.imshow` / `cv2.destroyAllWindows`:**
    - *Cause:* Both `opencv-python` (`4.13.0.90`) and `opencv-python-headless` (`4.13.0.92`, pulled in by `easyocr`) were installed in the same user `site-packages`; the headless wheel overwrote `cv2/`.
    - *Fix:* Uninstalled `opencv-python-headless`, reinstalled full GUI `opencv-python` (`5.1.0.95`), re-ran all 19 tests (passed), and added `try/except cv2.error` guards in `src/pipeline/runner.py`.
  4. **Drone photo on phone not detected with `yolo11n.pt`:**
    - *Cause:* COCO pretrained `yolo11n.pt` has no `drone` class.
    - *Fix:* Confirmed `drone-detection-new.v5-new-train.yolov8/data.yaml` contains `Drone` (class `1`) and documented training custom weights with `scripts/train.py`.
  5. **`OSError: [WinError 1455] The paging file is too small ... cufft64_11.dll` during Windows training:**
    - *Cause:* Windows PyTorch `DataLoader` uses `multiprocessing.spawn`, duplicating full CUDA DLL commit charge across every worker — and Ultralytics' `DetectionTrainer.get_dataloader` **doubles** `workers` for validation (`4 × 2 = 8` spawned CUDA processes!). Furthermore, post-training `eval_model.val()` defaulted back to `8` workers.
    - *Fix:* Updated `scripts/train.py` to default `--workers` to `0` on Windows (`4` on Linux) **and** pass `workers=args.workers` into final `eval_model.val(...)`.
  6. **Ultralytics `pnnx` AutoUpdate failing during NCNN export on Windows:**
    - *Cause:* Ultralytics called `uv pip install` against read-only system `C:\Python313\python.exe`.
    - *Fix:* Pre-install both packages into user site-packages via `python -m pip install ncnn pnnx` before running `scripts/export_ncnn.py`.

  ---

  ## 12. Troubleshooting FAQ

  - **`pytest` is not recognized in PowerShell:** Run `python -m pytest -v`.
  - **Training fails with `CUDA out of memory` on 6 GB GPU:** Lower `--batch 2` or use `--imgsz 640 --batch 8`.
  - **Training fails with `WinError 1455` on Windows:** Always pass `--workers 0` (or increase the Windows paging file under *System Properties → Advanced → Performance → Virtual Memory*).
  - **Webcam `--display` crashes on `imshow`:** Verify only GUI `opencv-python` is installed (`python -m pip show opencv-python opencv-python-headless`). On headless Pi, pass `--no-display`.
  - **Slow/laggy USB cameras on Raspberry Pi:** Confirm `fourcc: "MJPG"` is active and spread 3 USB cameras across separate USB controllers/powered hub if needed.
  - **No JSON events appearing on `stdout`:** Tracks only emit once confirmed (`>= confirm_k` detections above `confirm_conf_threshold` within the last `window_n` frames). Use `--display` to watch `[hits/K]` progress, or temporarily set `emitters.emit_unconfirmed: true` for diagnostics.
  - **Target angle is slightly off on wide-angle lens:** Supply real OpenCV camera calibration (`calibration.file` pointing to `.yaml`/`.npz` with `camera_matrix` and `dist_coeffs`) instead of pinhole fallback.

  ---

  ## 13. Raspberry Pi 4/5 Deployment Checklist

  - [ ] Train final model (`scripts/train.py`), run hard negative mining (`scripts/hard_negative_mine.py`) on site sky/bird/tree footage, and fine-tune.
  - [ ] Export `best.pt` to NCNN (`scripts/export_ncnn.py --imgsz 320 --half --benchmark`) and copy `*_ncnn_model/` to the Pi.
  - [ ] Calibrate all 3 wide-angle cameras (chessboard/ChArUco) and save `camera_matrix` + `dist_coeffs` into `.yaml` or `.npz`, linking each under `cameras[i].calibration.file` in `configs/config.yaml`.
  - [ ] Verify physical mounting azimuths (`-100°`, `0°`, `+100°`) and tilt (`pitch_deg`), and tune `motion_roi.sky_mask.y_max_frac` (or `polygon`) per camera to mask local horizon clutter.
  - [ ] Benchmark `motion_roi.method: "mog2"` vs `"absdiff"` on the actual Pi CPU temperature/throttling profile.
  - [ ] Run in production with `--no-display` and forward events via `--udp-host` / `--udp-port` or `--serial-port`.
