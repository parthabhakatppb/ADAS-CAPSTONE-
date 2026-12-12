<p align="center">
  <img src="docs/assets/hero_banner.svg" alt="Hybrid CNN-Transformer ADAS Hero Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Frontend-React%2018%20%2B%20TypeScript%20%2B%20Vite-38BDF8?style=for-the-badge&logo=react&logoColor=white" alt="React" />
  <img src="https://img.shields.io/badge/Backend-Spring%20Boot%203.3%20WebSocket-10B981?style=for-the-badge&logo=springboot&logoColor=white" alt="Spring Boot" />
  <img src="https://img.shields.io/badge/Database-MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white" alt="MongoDB" />
  <img src="https://img.shields.io/badge/Vision%20AI-PyTorch%20Hybrid%20CNN--Transformer%20%2B%20YOLOv8-F59E0B?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
</p>

# Real-Time Hybrid CNN–Vision Transformer ADAS

A full-stack **Advanced Driver Assistance System (ADAS)** for **monocular road perception, multi-object tracking, and collision risk telemetry**. It pairs a **CSPDarknet + Windowed Multi-Head Self-Attention** detector (with pretrained YOLOv8 fallback) and **ByteTrack** tracker with a **Spring Boot 3.3 WebSocket/MongoDB backend** and a **60 FPS HTML5 Canvas + React HUD**.

---

## Live Working Dashboard

> **Video Upload & Live Camera Inference (`BACKEND LIVE`)** — Real-time bounding boxes, drivable corridor, lane markings, Bird's-Eye-View (BEV) Spatial Radar, Ego & Threat Telemetry, and live TTC collision alerts.

<p align="center">
  <img src="docs/assets/live_adas_dashboard.jpg" alt="Live ADAS Web Dashboard Running Dashcam Inference" width="100%" />
</p>

---

## 3D End-to-End Architecture

<p align="center">
  <img src="docs/assets/architecture_dashboard.svg" alt="3D End-to-End Perception and Telemetry Pipeline" width="100%" />
</p>

### Three Operating Modes
| Mode | How It Works |
|------|--------------|
| **Simulator** | Deterministic 5-scenario road engine (*Highway, Pedestrian Crossing, Lead-Car Brake, School Zone, Rain/Night*) running at 30+ FPS directly in the browser. |
| **Live Camera** | Captures webcam/dashcam video via `getUserMedia`, streams JPEG frames over `ws://localhost:5173/ws/infer` to Spring Boot → PyTorch, and renders live detections & BEV radar. |
| **Video Upload** | Drag-and-drop `.mp4`, `.webm`, or `.mov` dashcam clips with Play/Pause, Seek, Skip (±5s), and `0.25x–2x` speed controls synced to live backend inference. |

---

## Model Ablation & Safety Telemetry Dashboard

<p align="center">
  <img src="docs/assets/telemetry_dashboard.svg" alt="Model Ablation and Safety Telemetry Dashboard" width="100%" />
</p>

| Component | Implementation |
|-----------|----------------|
| **Hybrid Vision Backbone** | `models/hybrid_model.py` — `CSPDarknetBackbone` + `TransformerNeck` (`Windowed MHSA`) + `DetectionHead` |
| **Multi-Object Tracker** | `ByteTrackTracker` (`adas_live_demo.py`) — Two-stage high/low confidence IoU association with persistent Track IDs |
| **Traffic Sign Classifier** | `models/sign_classifier.py` — 43-class GTSRB Stage-2 MobileNetV3-Small crop classifier |
| **Monocular Telemetry** | Pinhole distance estimation $Z = (f \cdot H_{\text{real}}) / h_{\text{px}}$, closing speed, and Time-To-Collision (`TTC`) |
| **Backend & Persistence** | `backend/` — Spring Boot 3.3 WebSocket (`/ws/infer`), `ModelInferenceService`, REST `/health` & `/api/telemetry`, MongoDB `TelemetrySession` & `AlertLog` |

---

## Setup (from a fresh clone)

### What you need

| Tool | Version | Needed for |
|------|---------|------------|
| Python | 3.10 or newer (tested on 3.12) | detector, training, tests |
| Node.js | 18 or newer (with npm) | React frontend |
| Java JDK | **17** | Spring Boot backend |
| Maven | 3.9 or newer | backend build (or use `backend/mvnw`) |
| MongoDB | any recent version | optional: saves telemetry sessions |

### 1. Get the code

```bash
git clone https://github.com/parthabhakatppb/ADAS-CAPSTONE-.git
cd ADAS-CAPSTONE-
```

### 2. Install the Python dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Install the frontend dependencies

```bash
npm run install:frontend
```

### 4. Start the backend (port 8000)

```bash
cd backend
./mvnw spring-boot:run        # macOS / Linux
mvnw.cmd spring-boot:run      # Windows
```

Or, if Maven is on your `PATH`, run `npm run backend` from the repository root.
The backend starts the Python worker and serves the WebSocket at `/ws/infer`.
Health check: <http://localhost:8000/health>. MongoDB is optional; if it is down,
sessions are not saved but inference still runs.

### 5. Start the frontend (port 5173)

```bash
npm run frontend
```

Open **http://localhost:5173** in your browser.

### 6. Try it with no weights and no dataset

1. Open <http://localhost:5173>.
2. Set the mode to **Simulator** in the top bar.
3. Pick a scenario (Highway, Pedestrian Crossing, Lead-Car Brake, School Zone, Rain/Night).

Simulator mode runs fully in the browser. It needs no backend, no GPU, no camera,
no checkpoint and no dataset.

### Model weights are not in the repository

**Live Camera** and **Video Upload** modes need the trained checkpoint
`runs/phase1_hybrid_s/best.pt`. That file is large, so it is not committed
(`*.pt` is ignored by `.gitignore`).

- If the file is missing, the inference worker starts with untrained weights and
  finds nothing. It then falls back to the pretrained **YOLOv8** model
  (`yolov8n.pt`, downloaded by Ultralytics on first use).
- If YOLOv8 also finds nothing, the backend sends simulated frames.

Put the checkpoint here:

```text
runs/phase1_hybrid_s/best.pt
```

<!-- TODO(author): paste the checkpoint download link on the next line. -->
**Checkpoint download link:** _TODO — add link here (not yet published)._

### Run the tests

```bash
python -m pytest tests/ -v
```

This smoke test builds the smallest model variant, runs a forward pass on a random
tensor, and checks that the three data loaders import. It needs no weights and no
dataset.

---

## Results

Measured on the merged Phase-1 detection set (IDD + KITTI, plus DAWN for the
weather split). Every cell is **TBD** — no run numbers are stored in this
repository yet.

### Detection quality and speed

| Variant | Attn layers | Params (M) | mAP@0.5 | mAP@0.5:0.95 | FPS (CPU) | FPS (GPU) |
|---------|-------------|-----------|---------|--------------|-----------|-----------|
| Pure CNN baseline (YOLOv8) | 0 | TBD | TBD | TBD | TBD | TBD |
| CNN baseline (same backbone/head) | 0 | TBD | TBD | TBD | TBD | TBD |
| Hybrid-N | 1 | TBD | TBD | TBD | TBD | TBD |
| Hybrid-S | 2 | TBD | TBD | TBD | TBD | TBD |
| Hybrid-M | 4 | TBD | TBD | TBD | TBD | TBD |
| RT-DETR baseline | – | TBD | TBD | TBD | TBD | TBD |

### Ablation rows

| Ablation | Setting | mAP@0.5 | Delta vs baseline |
|----------|---------|---------|-------------------|
| Transformer neck depth | 0 / 1 / 2 / 4 layers | TBD | TBD |
| Attention at P4 | on / off | TBD | TBD |
| Drivable-area head | on / off | TBD | TBD |
| Weather head | on / off | TBD | TBD |
| Class-prior bias init | on / off | TBD | TBD |
| Weather robustness (DAWN, eval only) | clear / rain / fog / snow | TBD | TBD |

### What to measure, and how

| Cell | Command |
|------|---------|
| mAP@0.5, mAP@0.5:0.95 | `python scripts/val_phase1.py --weights runs/phase1_hybrid_s/best.pt` (writes per-class table) |
| Params (M), FPS, latency | `python scripts/run_ablation_study.py` (uses `--fp16` on GPU) |
| CPU vs GPU FPS | Run the same script twice, once with CUDA hidden |
| Training curve | `runs/phase1_hybrid_s/metrics.csv` from `scripts/train_phase1.py` |

Run each command on the same machine, batch size 1, 640×640 input, and copy the
printed values into the tables above. Do not mix CPU and GPU numbers in one column.

---

## Project Documentation & Structure

- **[Web UI & Backend Guide](README_UI.md)** — Detailed frontend components, WebSocket contract, and design tokens.
- **[Data Pipeline Guide](README_DATA_PIPELINE.md)** — Dataset conversion scripts (`KITTI`, `BDD100K`, `GTSDB`, `IDD`, `DAWN`, `Waymo`) and training workflow.

```text
ADAS-CAPSTONE-/
├── docs/assets/                # Animated 3D SVG dashboards & live working screenshot
├── frontend/                   # React 18 + TypeScript + Vite + Tailwind + Canvas HUD
├── backend/                    # Spring Boot 3.3 + WebSocket + MongoDB telemetry API
├── models/                     # CSPDarknet, TransformerNeck, DetectionHead, GTSRB
├── scripts/                    # inference_worker.py, training, export & dataset converters
├── adas_live_demo.py           # ByteTrackTracker & ADASEngine monocular telemetry
└── package.json                # Root scripts (npm run frontend / npm run backend)
```
