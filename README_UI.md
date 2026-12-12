# ADAS Web UI — Setup & Usage

<p align="center">
  <img src="docs/assets/live_adas_dashboard.jpg" alt="Live ADAS Web UI" width="100%" />
</p>

## Overview

A **Real-Time ADAS Perception & Telemetry Web Application** for the
**Hybrid CNN–Vision Transformer** capstone project. The UI runs in three input modes:

| Mode | Description |
|------|-------------|
| **Simulator** | Built-in road simulator that makes deterministic detections in the browser at 30+ FPS — no GPU, no camera and no backend needed |
| **Live Camera** | Webcam / dashcam feed via `getUserMedia`, JPEG frames sent to the Spring Boot backend for real inference |
| **Upload Video** | Drag-and-drop any dashcam video (`.mp4`, `.webm`, `.mov`) with playback controls |

---

## Quick Start

### 1. Frontend (React + Vite, port 5173)

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

### 2. Backend (Spring Boot 3.3, port 8000)

```bash
cd backend
./mvnw spring-boot:run        # macOS / Linux
mvnw.cmd spring-boot:run      # Windows
```

Or from the repository root, with Maven on your `PATH`: `npm run backend`.

The Spring Boot server listens on port **8000**, serves the WebSocket at
`ws://localhost:8000/ws/infer`, and starts the Python inference worker
(`scripts/inference_worker.py`, model weights `runs/phase1_hybrid_s/best.pt`)
as a child process. Health check: `http://localhost:8000/health`.

**Requirements:** Java 17 and Maven 3.9 (or the committed `backend/mvnw` wrapper).
MongoDB is optional — it stores telemetry sessions at
`mongodb://localhost:27017/adas_capstone`. If MongoDB is down the backend keeps
working; it just does not save sessions.

> **Note:** The frontend works fully standalone in Simulator mode. The backend is
> only needed for live Camera and Video mode.
>
> **Checkpoint:** `runs/phase1_hybrid_s/best.pt` is not in the repository. Without
> it the worker starts untrained, so detections are empty and the worker falls
> back to the pretrained YOLOv8 model (`yolov8n.pt`). If that also finds nothing,
> the backend sends simulated frames.

---

## How Browser and Backend Talk

The Vite dev server proxies these paths to `127.0.0.1:8000` (see
`frontend/vite.config.ts`):

| Path | Type | Target |
|------|------|--------|
| `/ws/infer` | WebSocket | `ws://127.0.0.1:8000` (live Camera and Video mode) |
| `/health` | HTTP | `http://127.0.0.1:8000` |
| `/api` | HTTP | `http://127.0.0.1:8000` |

WebSocket protocol (`backend/.../websocket/InferenceWebSocketHandler.java`):

1. Server sends `{"type":"status","model_ready":true|false}` on connect.
2. Client sends a JSON text message to set options:
   `{"type":"config","model_variant":"...","precision":"FP32","conf_threshold":0.25,"weather_override":null}`.
   The server answers `{"type":"config_ack","status":"ok"}`.
3. Client sends each camera or video frame as a binary JPEG message.
4. Server sends one `FrameInferencePayload` JSON per frame. Frames that arrive
   while a previous frame is still in flight are dropped, to avoid lag.

The backend forwards each frame to the Python worker over stdin/stdout JSON lines
(`backend/.../service/ModelInferenceService.java`).

---

## Tech Stack

- **Frontend:** React 18 + TypeScript + Vite + Tailwind CSS + Lucide React + Recharts
- **Rendering:** HTML5 Canvas overlay via `requestAnimationFrame` (outside React state)
- **Backend:** Java 17 / Spring Boot 3.3.5 + Spring WebSocket + Spring Data MongoDB
- **Inference:** PyTorch `HybridADASModel` in `scripts/inference_worker.py`

---

## Project Structure

```text
frontend/
├── index.html
├── package.json
├── tailwind.config.js
├── vite.config.ts                  # dev server + proxy to :8000
├── tsconfig.json
└── src/
    ├── main.tsx                    # Entry point
    ├── App.tsx                     # Root layout
    ├── index.css                   # Tailwind entry
    ├── types/adas.ts               # TypeScript contract (FrameInferencePayload)
    ├── engine/
    │   ├── simulator.ts            # Deterministic ADAS simulator (5 scenarios)
    │   └── canvasRenderer.ts       # High-FPS canvas drawing functions
    ├── hooks/
    │   └── useAdasStream.ts        # Unified stream manager (sim / WS / video)
    └── components/
        ├── TopBar.tsx              # Controls: mode, model, precision, weather
        ├── HudSelect.tsx           # Custom dropdown used by TopBar
        ├── ViewportHUD.tsx         # Canvas viewport + overlays
        ├── BEVRadar.tsx            # Bird's-eye-view spatial radar
        ├── TelemetrySidebar.tsx    # Telemetry cards (ego, threat, latency, objects)
        └── BottomDock.tsx          # Tabs: video controls, terminal log, ablation

backend/
├── pom.xml                         # Spring Boot 3.3.5, Java 17
├── mvnw, mvnw.cmd                  # Maven wrapper
├── .mvn/wrapper/                   # Wrapper config
└── src/main/
    ├── java/com/adas/capstone/
    │   ├── AdasCapstoneApplication.java
    │   ├── config/                 # CorsConfig, WebSocketConfig
    │   ├── controller/             # HealthController, TelemetryController
    │   ├── model/                  # FrameInferencePayload, TrackedObject, LaneLine, ...
    │   ├── repository/             # MongoDB repositories
    │   ├── service/                # ModelInferenceService, SimulatorService, TelemetryService
    │   └── websocket/              # InferenceWebSocketHandler (/ws/infer)
    └── resources/application.properties
```

---

## Simulator Scenarios

| Scenario | What it tests |
|----------|--------------|
| Normal Highway | Multi-object tracking, lane keeping |
| Pedestrian Crossing | Critical TTC alert, brake warning banner |
| Lead-Car Brake | Closing speed, TTC countdown, emergency alert |
| School Zone + Red Light | Traffic sign (GTSRB), traffic light state, low speed |
| Rain / Night Stress | Weather detection, reduced confidence, particles |

---

## Data Contract

The backend sends one `FrameInferencePayload` per frame. The full TypeScript
definition is in [`frontend/src/types/adas.ts`](frontend/src/types/adas.ts);
the Java class is `backend/.../model/FrameInferencePayload.java`.

Key fields:
- `objects[]` — Tracked detections with bbox, distance, TTC, risk level, trajectory
- `lanes[]` — Lane line splines with marking type classification
- `drivable_area_polygon_norm` — Road surface polygon
- `emergency_brake_warning` — Boolean trigger for the brake banner
- `latency_ms` — Per-stage pipeline timing breakdown (`preprocess`, `backbone`, `transformer_neck`, `tracker`, `telemetry`, `total`)
- `fps`, `weather`, `alerts[]`

---

## Design System

| Token | Value | Usage |
|-------|-------|-------|
| Primary BG | `#080B12` | Canvas / page background |
| Card BG | `#101522` | Elevated panels |
| Border | `#1E293B` | Subtle separators |
| Safe | `#10B981` | Normal tracks, good FPS |
| Caution | `#F59E0B` | Approaching objects, moderate TTC |
| Critical | `#EF4444` | Brake warning, low TTC |
| Drivable | `#06B6D4` | Road area, ego path |
