import os
import io
import csv
import json
import time
import asyncio
import base64
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse

from vision import VisionPipeline
from supabase_client import (
    get_reports, insert_report, get_alerts, insert_alert,
    get_contacts, upsert_contact, delete_contact,
    get_settings, save_setting, upload_snapshot,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vibrasense")


def _sanitize(obj):
    """Recursively convert numpy types to native Python types for JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

# ── Globals ──────────────────────────────────────────
pipeline: VisionPipeline = None
source_type = "webcam"  # "webcam", "video", or "ipcam"
video_path = None
ipcam_url = None  # Network stream URL for phone camera
cap: cv2.VideoCapture = None
server_start_time = time.time()
total_frames_processed = 0
danger_start_time = None
DANGER_DURATION_THRESHOLD = 3  # seconds


# ── Threaded IP Camera (Zero-Lag Frame Grabber) ──────
class ThreadedIPCamera:
    """Background thread that always grabs the latest frame,
    eliminating OpenCV's MJPEG buffer buildup."""

    def __init__(self, url: str):
        self.url = url
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest_frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        if not self.cap.isOpened():
            return False
        self.running = True
        self.thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.thread.start()
        logger.info(f"Threaded IP camera started: {self.url}")
        return True

    def _grab_loop(self):
        """Continuously grab frames, always keeping only the latest."""
        while self.running:
            ret = self.cap.grab()  # Fast grab without decoding
            if ret:
                ret, frame = self.cap.retrieve()  # Decode only the latest
                if ret and frame is not None:
                    # Resize to 640x480 for faster ML inference
                    frame = cv2.resize(frame, (640, 480))
                    with self.lock:
                        self.latest_frame = frame
            else:
                # Connection lost — try to reconnect
                time.sleep(1)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.url)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        """Get the latest frame (non-blocking)."""
        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        self.latest_frame = None
        logger.info("Threaded IP camera released")


ipcam_thread: ThreadedIPCamera = None  # Global threaded camera instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Starting VibraSense AI backend...")
    pipeline = VisionPipeline(device="mps")
    # Load settings from Supabase
    try:
        settings = get_settings()
        pipeline.warning_threshold = float(settings.get("warning_threshold", 0.3))
        pipeline.danger_threshold = float(settings.get("danger_threshold", 0.7))
        pipeline.stabilization_enabled = settings.get("stabilization_enabled", "true") == "true"
    except Exception as e:
        logger.warning(f"Could not load settings: {e}")
    logger.info("VibraSense AI backend ready")
    yield
    # ── Shutdown cleanup: release all cameras ──
    global cap, ipcam_thread
    logger.info("Shutting down VibraSense AI backend")
    if cap is not None:
        cap.release()
        cap = None
        logger.info("Released video capture on shutdown")
    if ipcam_thread is not None:
        ipcam_thread.release()
        ipcam_thread = None
        logger.info("Released IP camera on shutdown")


app = FastAPI(title="VibraSense AI", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")


# ── Page Routes ──────────────────────────────────────
@app.get("/")
async def serve_landing():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/dashboard")
async def serve_dashboard():
    return FileResponse(FRONTEND_DIR / "dashboard.html")


# ── Dashboard Stats ──────────────────────────────────
@app.get("/api/dashboard")
async def get_dashboard():
    return {
        "status": "online",
        "source": source_type,
        "uptime": round(time.time() - server_start_time, 1),
        "total_frames": total_frames_processed,
        "fastapi_connected": True,
        "supabase_connected": True,
        "device": pipeline.device if pipeline else "unknown",
        "model": "yolov8n",
    }


# ── Source Switching ─────────────────────────────────
@app.post("/api/source")
async def switch_source(body: dict):
    global source_type, video_path, cap, ipcam_url, ipcam_thread
    src = body.get("type", "webcam")
    source_type = src

    if src == "video":
        video_data = body.get("video_data")
        if video_data:
            # Base64 video data — save to temp
            raw = base64.b64decode(video_data.split(",")[-1] if "," in video_data else video_data)
            tmp_path = "/tmp/vibrasense_video.mp4"
            with open(tmp_path, "wb") as f:
                f.write(raw)
            video_path = tmp_path
        elif body.get("path"):
            video_path = body["path"]

        if cap is not None:
            cap.release()
        cap = cv2.VideoCapture(video_path)
        pipeline.reset()
    elif src == "ipcam":
        url = body.get("url", "")
        # Release webcam/video immediately
        if cap is not None:
            cap.release()
            cap = None
        # Release any existing threaded camera
        if ipcam_thread is not None:
            ipcam_thread.release()
            ipcam_thread = None
        if not url:
            # No URL yet — just stop the webcam and wait
            source_type = "ipcam"
            ipcam_url = None
            return {"status": "ok", "source": "ipcam", "message": "Waiting for URL"}
        ipcam_url = url
        # Create threaded camera for zero-lag streaming
        ipcam_thread = ThreadedIPCamera(ipcam_url)
        if not ipcam_thread.start():
            ipcam_thread = None
            return {"status": "error", "message": "Could not connect to IP camera stream"}
        pipeline.reset()
        logger.info(f"Connected to IP camera (threaded) at: {ipcam_url}")
    else:
        source_type = "webcam"
        video_path = None
        ipcam_url = None
        if cap is not None:
            cap.release()
            cap = None
        pipeline.reset()

    return {"status": "ok", "source": source_type}


# ── Reports ──────────────────────────────────────────
@app.get("/api/reports")
async def api_reports(
    limit: int = Query(50),
    offset: int = Query(0),
    structure_type: str = Query(None),
    threat_level: str = Query(None),
):
    data = get_reports(limit, offset, structure_type, threat_level)
    return {"reports": data}


# ── Seed Demo Data ──────────────────────────────────
@app.post("/api/seed-demo")
async def seed_demo():
    """Insert fake demo data for historical reports and notifications."""
    import random

    structures = ["Bridge-A1", "Bridge-B2", "Tower-C3", "Building-D4", "Overpass-E5", "Pier-F6"]
    threat_levels = ["NORMAL", "NORMAL", "NORMAL", "NORMAL", "WARNING", "WARNING", "DANGER"]

    now = datetime.now(timezone.utc)
    reports_inserted = 0

    # Generate 30 historical reports spanning the last 24 hours
    for i in range(30):
        minutes_ago = random.randint(1, 1440)  # last 24 hours
        ts = now - __import__('datetime').timedelta(minutes=minutes_ago)
        threat = random.choice(threat_levels)
        amp = round(random.uniform(0.01, 0.3), 4) if threat == "NORMAL" else \
              round(random.uniform(0.3, 0.7), 4) if threat == "WARNING" else \
              round(random.uniform(0.7, 1.5), 4)
        freq = round(random.uniform(1.0, 6.0), 2)
        health = round(random.uniform(85, 99), 1) if threat == "NORMAL" else \
                 round(random.uniform(60, 84), 1) if threat == "WARNING" else \
                 round(random.uniform(30, 59), 1)

        report = {
            "timestamp": ts.isoformat(),
            "structure_id": random.choice(structures),
            "frequency": freq,
            "amplitude": amp,
            "health_score": health,
            "threat_level": threat,
            "confidence": round(random.uniform(0.65, 0.98), 3),
            "snapshot_url": "",
        }
        try:
            insert_report(report)
            reports_inserted += 1
        except Exception:
            pass

    # Generate 8 notification alerts
    contacts = [
        {"name": "Dr. Rajesh Kumar", "role": "Chief Engineer", "email": "rajesh@vibrasense.io"},
        {"name": "Priya Sharma", "role": "Site Inspector", "email": "priya@vibrasense.io"},
        {"name": "Amit Patel", "role": "Safety Officer", "email": "amit@vibrasense.io"},
        {"name": "System", "role": "Auto-Monitor", "email": "alerts@vibrasense.io"},
    ]
    statuses = ["FIRED", "FIRED", "WARNING", "WARNING", "TEST", "FIRED", "WARNING", "FIRED"]
    alerts_inserted = 0

    for i, status in enumerate(statuses):
        minutes_ago = random.randint(5, 720)
        ts = now - __import__('datetime').timedelta(minutes=minutes_ago)
        c = contacts[i % len(contacts)]

        alert = {
            "timestamp": ts.isoformat(),
            "contact_name": c["name"],
            "role": c["role"],
            "email": c["email"],
            "status": status,
            "structure_id": random.choice(structures),
            "threat_level": "DANGER" if status == "FIRED" else "WARNING" if status == "WARNING" else "NORMAL",
        }
        try:
            insert_alert(alert)
            alerts_inserted += 1
        except Exception:
            pass

    return {"status": "ok", "reports_inserted": reports_inserted, "alerts_inserted": alerts_inserted}


# ── Alerts ───────────────────────────────────────────
@app.get("/api/alerts")
async def api_alerts():
    return {"alerts": get_alerts()}


# ── Contacts ─────────────────────────────────────────
@app.get("/api/contacts")
async def api_contacts():
    return {"contacts": get_contacts()}


@app.post("/api/contacts")
async def api_upsert_contact(body: dict):
    result = upsert_contact(body)
    return {"contact": result}


@app.delete("/api/contacts/{contact_id}")
async def api_delete_contact(contact_id: str):
    delete_contact(contact_id)
    return {"status": "deleted"}


# ── Notifications ────────────────────────────────────
@app.post("/api/notifications/test")
async def test_notification(body: dict):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "contact_name": body.get("name", "Test"),
        "role": body.get("role", "Site Engineer"),
        "email": body.get("email", ""),
        "status": "TEST",
    }
    insert_alert(record)
    return {"status": "ok", "alert": record}


# ── Settings ─────────────────────────────────────────
@app.get("/api/settings")
async def api_get_settings():
    return {"settings": get_settings()}


@app.post("/api/settings")
async def api_save_settings(body: dict):
    for key, value in body.items():
        save_setting(key, str(value))

    # Apply to pipeline in real time
    if pipeline:
        pipeline.warning_threshold = float(body.get("warning_threshold", pipeline.warning_threshold))
        pipeline.danger_threshold = float(body.get("danger_threshold", pipeline.danger_threshold))
        pipeline.stabilization_enabled = str(body.get("stabilization_enabled", pipeline.stabilization_enabled)).lower() == "true"

    return {"status": "ok"}


# ── Export ───────────────────────────────────────────
@app.get("/api/export")
async def export_csv():
    data = get_reports(limit=10000)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=[
        "id", "timestamp", "structure_id", "frequency", "amplitude",
        "health_score", "threat_level", "confidence", "snapshot_url"
    ])
    writer.writeheader()
    for row in data:
        writer.writerow(row)

    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=vibrasense_export.csv"}
    )


# ── WebSocket Stream ─────────────────────────────────
@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    global total_frames_processed, danger_start_time, cap, ipcam_thread
    last_report_time = 0  # Track when we last saved a report

    await websocket.accept()
    logger.info("WebSocket client connected")

    local_cap = None
    try:
        while True:
            try:
                # Get frame from appropriate source
                frame = None

                if source_type == "webcam":
                    if local_cap is None or not local_cap.isOpened():
                        local_cap = cv2.VideoCapture(0)
                        local_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer
                        local_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        local_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        if not local_cap.isOpened():
                            # Send a black frame placeholder instead of error
                            black = np.zeros((480, 640, 3), dtype=np.uint8)
                            cv2.putText(black, "WEBCAM UNAVAILABLE - SIMULATION ACTIVE", (60, 240),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 160), 2)
                            frame = black
                    if frame is None:
                        ret, frame = local_cap.read()
                        if not ret or frame is None:
                            # Camera glitch — use black frame
                            frame = np.zeros((480, 640, 3), dtype=np.uint8)
                            cv2.putText(frame, "CAMERA READ FAILED - RETRYING", (100, 240),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)
                elif source_type == "video" and cap is not None:
                    ret, frame = cap.read()
                    if not ret:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                        ret, frame = cap.read()
                elif source_type == "ipcam" and ipcam_thread is not None:
                    ret, frame = ipcam_thread.read()
                    if not ret or frame is None:
                        # No frame yet from thread
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(frame, "IP CAMERA CONNECTING...", (120, 240),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)
                else:
                    await asyncio.sleep(0.1)
                    continue

                if frame is None:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)

                # Process through vision pipeline
                data = pipeline.process_frame(frame)
                total_frames_processed += 1

                # Use annotated frame (with overlays) if available
                display_frame = data.pop('annotated_frame', frame)

                # Encode frame as JPEG for frontend display
                _, buf = cv2.imencode(".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
                frame_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

                # Check danger persistence
                if data["threat_level"] == "DANGER":
                    if danger_start_time is None:
                        danger_start_time = time.time()
                    elif time.time() - danger_start_time >= DANGER_DURATION_THRESHOLD:
                        # Fire danger event!
                        await _handle_danger_event(frame, data, websocket)
                        danger_start_time = None
                else:
                    danger_start_time = None

                # Sanitize numpy types for JSON serialization
                payload = _sanitize({
                    "type": "frame",
                    "frame": frame_b64,
                    **data,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "uptime": round(time.time() - server_start_time, 1),
                    "total_frames": total_frames_processed,
                })
                await websocket.send_json(payload)

                # Save a report every 5 seconds for historical data
                now = time.time()
                if now - last_report_time >= 5:
                    last_report_time = now
                    try:
                        report = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "structure_id": data.get("class_name", "Environment"),
                            "frequency": float(data.get("frequency", 0)),
                            "amplitude": float(data.get("amplitude", 0)),
                            "health_score": float(data.get("health_score", 0)),
                            "threat_level": data.get("threat_level", "NORMAL"),
                            "confidence": float(data.get("confidence", 0)),
                            "snapshot_url": "",
                        }
                        insert_report(report)
                    except Exception as rpt_err:
                        logger.warning(f"Report insert error: {rpt_err}")

                await asyncio.sleep(0.033)  # ~30fps

            except WebSocketDisconnect:
                raise  # Re-raise to outer handler
            except Exception as frame_err:
                logger.warning(f"Frame processing error (continuing): {frame_err}")
                await asyncio.sleep(0.1)  # Brief pause before retry

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        # Release ALL cameras when client disconnects
        if local_cap is not None:
            local_cap.release()
            logger.info("Released local webcam on disconnect")
        if ipcam_thread is not None:
            ipcam_thread.release()
            ipcam_thread = None
            logger.info("Released IP camera on disconnect")
        if cap is not None:
            cap.release()
            cap = None
            logger.info("Released video capture on disconnect")


async def _handle_danger_event(frame, data, websocket):
    """Handle sustained danger: save snapshot, create report & alert."""
    logger.warning("DANGER threshold sustained — firing event!")

    # Render overlay on frame
    overlay_frame = pipeline.render_overlay(frame, data)
    _, buf = cv2.imencode(".jpg", overlay_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    snapshot_bytes = buf.tobytes()

    ts = datetime.now(timezone.utc).isoformat()
    filename = f"danger_{ts.replace(':', '-')}.jpg"

    # Upload snapshot
    snapshot_url = upload_snapshot(filename, snapshot_bytes)

    # Insert report
    report = {
        "timestamp": ts,
        "structure_id": data.get("class_name", "Unknown"),
        "frequency": data["frequency"],
        "amplitude": data["amplitude"],
        "health_score": data["health_score"],
        "threat_level": "DANGER",
        "confidence": data["confidence"],
        "snapshot_url": snapshot_url or "",
    }
    insert_report(report)

    # Alert all enabled contacts
    try:
        contacts = get_contacts()
        for c in contacts:
            if c.get("enabled"):
                alert_rec = {
                    "timestamp": ts,
                    "contact_name": c["name"],
                    "role": c.get("role", ""),
                    "email": c.get("email", ""),
                    "status": "FIRED",
                }
                insert_alert(alert_rec)
    except Exception as e:
        logger.error(f"Failed to create alerts: {e}")

    # Send alert event to frontend
    snapshot_b64 = base64.b64encode(snapshot_bytes).decode("utf-8")
    await websocket.send_json({
        "type": "ALERT",
        "report": report,
        "snapshot": snapshot_b64,
        "timestamp": ts,
    })


# ── Main ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading

    PORT = 8000
    URL = f"http://localhost:{PORT}"

    print("\n" + "═" * 50)
    print("  🚀 VibraSense AI Backend Starting...")
    print(f"  🌐 Open in browser: {URL}")
    print("  ⛔ Press Ctrl+C to stop")
    print("═" * 50 + "\n")

    # Auto-open browser after a short delay
    threading.Timer(2.0, lambda: webbrowser.open(URL)).start()

    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=True)
