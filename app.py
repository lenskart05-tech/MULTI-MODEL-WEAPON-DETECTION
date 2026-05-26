from flask import Flask, Response, jsonify, request, send_file
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import os
from datetime import datetime
import time
import smtplib
from email.message import EmailMessage
import uuid
import threading

app = Flask(__name__)
CORS(app)

# ================= EMAIL CONFIG =================
EMAIL_SENDER   = "sparkthegamer05@gmail.com"
EMAIL_PASSWORD = "bstg pwuu vtxj pzoj"
EMAIL_RECEIVER = "sparkthegamer05@gmail.com"
THREAD_ID      = "<weapon_detection_thread@gmail.com>"

def send_email(image_path, obj, conf, source):
    try:
        msg = EmailMessage()
        msg["Subject"] = "🚨 Weapon Detection Alert"
        msg["From"]       = EMAIL_SENDER
        msg["To"]         = EMAIL_RECEIVER
        msg["Message-ID"] = f"<{uuid.uuid4()}@gmail.com>"
        msg["In-Reply-To"]= THREAD_ID
        msg["References"] = THREAD_ID
        msg.set_content(
            f"⚠️  WEAPON DETECTION ALERT\n\n"
            f"Object     : {obj}\n"
            f"Confidence : {conf}%\n"
            f"Source     : {source}\n"
            f"Time       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        with open(image_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="image", subtype="jpeg",
                               filename=os.path.basename(image_path))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
            smtp.send_message(msg)
        print("EMAIL SENT")
    except Exception as e:
        print("EMAIL ERROR:", e)


# ================= MODELS =================
rgb_model     = YOLO("models/rgb_best.pt")
thermal_model = YOLO("models/thermal_best.pt")

UPLOAD_FOLDER       = "static/results"
VIDEO_OUTPUT_FOLDER = "output"
SNAPSHOT_FOLDER     = os.path.join(UPLOAD_FOLDER, "snapshots")
CLIP_FOLDER         = os.path.join(UPLOAD_FOLDER, "clips")

for d in [UPLOAD_FOLDER, VIDEO_OUTPUT_FOLDER, SNAPSHOT_FOLDER, CLIP_FOLDER]:
    os.makedirs(d, exist_ok=True)


# ================= SHARED STATE =================
logs           = []
logs_lock      = threading.Lock()
weapon_alert   = False
camera_running = False
cap            = None
last_alert_time= 0
ALERT_COOLDOWN = 10

video_progress = {
    "running": False, "percent": 0, "snapshots": 0, "clips": 0,
    "output_path": None, "done": False, "error": None,
    "stopped": False,
    "live_weapon": 0, "live_nonweapon": 0, "live_rgb": 0,
}
video_jobs = []   # {"weapon": bool, "timestamp": str, "snapshots": int, "clips": int}


# ================= HELPERS =================
def add_log(obj, conf, source="RGB"):
    global logs
    with logs_lock:
        logs.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] {source} {obj} {conf}%")
        logs = logs[:200]

def obj_name(cls_id):
    return "Gun" if cls_id == 0 else "Knife"


# ================= THERMAL IMAGE DETECTION =================
def is_thermal_image(img_bgr):
    """
    Detect whether an image is a thermal / grayscale image.

    Strategy (multi-cue, majority-vote):
      1. True grayscale – all three BGR channels are identical → definitely thermal.
      2. Near-grayscale – average per-channel std-dev difference is very small
         (channels look nearly identical even if saved as colour).
      3. Low saturation – convert to HSV; if mean saturation < threshold the image
         is almost colourless (black-and-white thermal cameras often produce this).
      4. Low colour variance – if the std-dev of the hue channel is small, there is
         very little colour information present.

    Returns True if at least 2 of the 4 cues fire.
    """
    b, g, r = cv2.split(img_bgr)

    # Cue 1 — exact grayscale (all channels identical)
    cue1 = np.array_equal(b, g) and np.array_equal(g, r)

    # Cue 2 — near-grayscale (channel-pair difference very small)
    diff_bg = float(np.mean(np.abs(b.astype(np.int16) - g.astype(np.int16))))
    diff_gr = float(np.mean(np.abs(g.astype(np.int16) - r.astype(np.int16))))
    cue2 = (diff_bg < 8.0) and (diff_gr < 8.0)

    # Cue 3 — low HSV saturation
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    cue3 = mean_sat < 30.0

    # Cue 4 — low hue variance (little colour spread)
    std_hue = float(np.std(hsv[:, :, 0]))
    cue4 = std_hue < 25.0

    cues_fired = sum([cue1, cue2, cue3, cue4])
    is_thermal = cues_fired >= 2

    print(f"[THERMAL-DETECT] cue1={cue1} cue2={cue2}(diffs {diff_bg:.1f},{diff_gr:.1f}) "
          f"cue3={cue3}(sat {mean_sat:.1f}) cue4={cue4}(hue_std {std_hue:.1f}) "
          f"→ fired={cues_fired}/4 → {'THERMAL' if is_thermal else 'RGB'}")

    return is_thermal


# ================= LIVE CAMERA =================
def generate_frames():
    global camera_running, cap, weapon_alert, last_alert_time
    stable_count = 0
    frame_count  = 0
    last_result  = None
    hold_frames  = 0

    while camera_running:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (640, 480))
        frame_count += 1

        # run inference every other frame for speed
        if frame_count % 2 == 0:
            results = rgb_model(frame, conf=0.65, verbose=False)
            boxes   = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                stable_count += 1
                last_result   = results[0]
                hold_frames   = 6
            else:
                stable_count = max(0, stable_count - 1)

        if last_result is not None and hold_frames > 0:
            annotated    = last_result.plot()
            hold_frames -= 1
        else:
            annotated = frame.copy()

        weapon_alert = stable_count >= 3
        current_time = time.time()

        if weapon_alert and (current_time - last_alert_time) > ALERT_COOLDOWN and last_result is not None:
            boxes     = last_result.boxes
            conf      = round(float(boxes.conf.max()) * 100, 2)
            cls       = int(boxes.cls[0])
            obj       = obj_name(cls)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            img_path  = os.path.join(UPLOAD_FOLDER, f"live_{timestamp}.jpg")
            cv2.imwrite(img_path, annotated)
            add_log(obj, conf, "RGB")
            threading.Thread(target=send_email, args=(img_path, obj, conf, "LIVE RGB"), daemon=True).start()
            last_alert_time = current_time

        _, buffer    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_bytes  = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ================= CAMERA ROUTES =================
@app.route("/start_camera")
def start_camera():
    global camera_running, cap, weapon_alert
    if cap:
        cap.release()
    weapon_alert   = False
    camera_running = True
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return jsonify({"status": "started"})

@app.route("/stop_camera")
def stop_camera():
    global camera_running, cap, weapon_alert
    camera_running = False
    weapon_alert   = False
    if cap:
        cap.release()
        cap = None
    return jsonify({"status": "stopped"})

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ================= IMAGE UPLOAD =================
@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]
    path = os.path.join(UPLOAD_FOLDER, f"raw_{uuid.uuid4().hex[:6]}_{file.filename}")
    file.save(path)

    img = cv2.imread(path)
    if img is None:
        return jsonify({"error": "Cannot read image file"}), 400

    # ── Auto-detect thermal vs RGB image ──────────────────────────────────
    thermal_detected = is_thermal_image(img)

    if thermal_detected:
        # Image looks like a thermal/grayscale capture — use thermal model only
        thermal_res = thermal_model(img, verbose=False)
        thermal_conf = (
            float(thermal_res[0].boxes.conf.max())
            if thermal_res[0].boxes and len(thermal_res[0].boxes) > 0
            else 0.0
        )
        final, source = thermal_res, "THERMAL"
        print(f"[UPLOAD] Auto-routed to THERMAL model (conf={thermal_conf:.2f})")
    else:
        # Colour image — run both models and pick the one with higher confidence
        rgb_res     = rgb_model(img, verbose=False)
        thermal_res = thermal_model(img, verbose=False)

        rgb_conf = (
            float(rgb_res[0].boxes.conf.max())
            if rgb_res[0].boxes and len(rgb_res[0].boxes) > 0
            else 0.0
        )
        thermal_conf = (
            float(thermal_res[0].boxes.conf.max())
            if thermal_res[0].boxes and len(thermal_res[0].boxes) > 0
            else 0.0
        )

        if rgb_conf >= thermal_conf:
            final, source = rgb_res, "RGB"
        else:
            final, source = thermal_res, "THERMAL"
        print(f"[UPLOAD] Colour image — RGB conf={rgb_conf:.2f}, THERMAL conf={thermal_conf:.2f} → {source}")

    result_img  = final[0].plot()
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(UPLOAD_FOLDER, f"upload_{timestamp}.jpg")
    cv2.imwrite(result_path, result_img)

    boxes = final[0].boxes
    if boxes and len(boxes) > 0:
        conf = round(float(boxes.conf.max()) * 100, 2)
        cls  = int(boxes.cls[0])
        obj  = obj_name(cls)
        add_log(obj, conf, source)
        threading.Thread(target=send_email, args=(result_path, obj, conf, source), daemon=True).start()
        return jsonify({
            "image": result_path, "status": "weapon",
            "object": obj, "confidence": conf, "source": source,
            "auto_thermal": thermal_detected,
        })
    else:
        add_log("NON_WEAPON", 0, source)
        return jsonify({
            "image": result_path, "status": "non_weapon",
            "source": source, "auto_thermal": thermal_detected,
        })


# ================= VIDEO PROCESSING =================
MAX_SNAP_ATTACHMENTS = 5

def send_video_summary_email(snapshot_paths, total_snaps, total_clips, source_video):
    try:
        msg = EmailMessage()
        msg["Subject"]    = f"📹 Video Analysis — {total_snaps} Weapon Detection(s)"
        msg["From"]       = EMAIL_SENDER
        msg["To"]         = EMAIL_RECEIVER
        msg["Message-ID"] = f"<{uuid.uuid4()}@gmail.com>"
        msg["In-Reply-To"]= THREAD_ID
        msg["References"] = THREAD_ID
        msg.set_content(
            f"Video Analysis Complete\n\n"
            f"File       : {os.path.basename(source_video)}\n"
            f"Detections : {total_snaps} snapshot(s), {total_clips} clip(s)\n"
            f"Time       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"Top {min(MAX_SNAP_ATTACHMENTS, len(snapshot_paths))} snapshot(s) attached.\n"
            f"Snapshots  : static/results/snapshots/\n"
            f"Clips      : static/results/clips/"
        )
        for snap in snapshot_paths[:MAX_SNAP_ATTACHMENTS]:
            if os.path.exists(snap):
                with open(snap, "rb") as f:
                    msg.add_attachment(f.read(), maintype="image", subtype="jpeg",
                                       filename=os.path.basename(snap))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
            smtp.send_message(msg)
        print(f"VIDEO SUMMARY EMAIL SENT — {min(MAX_SNAP_ATTACHMENTS, len(snapshot_paths))} snaps attached")
    except Exception as e:
        print("VIDEO EMAIL ERROR:", e)


def _process_video_thread(video_path):
    global video_progress, video_jobs

    conf_threshold    = 0.65
    CLIP_DURATION_SEC = 8

    try:
        cap_v = cv2.VideoCapture(video_path)
        if not cap_v.isOpened():
            video_progress["error"]   = "Cannot open video file"
            video_progress["running"] = False
            return

        total_frames = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps          = cap_v.get(cv2.CAP_PROP_FPS) or 25.0

        CLIP_DURATION = int(CLIP_DURATION_SEC * fps)
        MIN_FRAME_GAP = int(1 * fps)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path   = os.path.join(VIDEO_OUTPUT_FOLDER, f"output_{timestamp_str}.mp4")
        fourcc        = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        STABLE_REQ       = 2
        stable_count     = 0
        recording        = False
        clip_writer      = None
        clip_count       = 0
        clip_frame_count = 0
        snapshot_count   = 0
        last_saved_frame = -999
        frame_id         = 0
        snapshot_paths   = []

        while True:
            if video_progress.get("stopped"):
                break

            ret, frame = cap_v.read()
            if not ret:
                break

            frame_id += 1
            results         = rgb_model(frame, conf=conf_threshold, verbose=False)
            annotated_frame = results[0].plot()

            detected     = False
            detected_cls = None
            detected_conf= 0.0
            if results[0].boxes:
                for box in results[0].boxes:
                    cls_name = rgb_model.names[int(box.cls[0])].lower()
                    box_conf = float(box.conf[0])
                    if cls_name in ("gun", "knife") and box_conf >= conf_threshold:
                        detected      = True
                        detected_cls  = "Gun" if cls_name == "gun" else "Knife"
                        detected_conf = box_conf
                        break

            if detected:
                stable_count += 1
            else:
                stable_count = max(0, stable_count - 1)

            if detected and (frame_id - last_saved_frame > MIN_FRAME_GAP):
                ts        = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                snap_path = os.path.join(SNAPSHOT_FOLDER, f"snap_{ts}_{snapshot_count}.jpg")
                cv2.imwrite(snap_path, annotated_frame)
                snapshot_paths.append(snap_path)
                snapshot_count  += 1
                last_saved_frame = frame_id

                conf_val = round(detected_conf * 100, 2)
                add_log(detected_cls or "Gun", conf_val, "VIDEO")

                video_progress["live_weapon"] += 1

                clip_path   = os.path.join(CLIP_FOLDER, f"clip_{ts}_{clip_count}.mp4")
                clip_writer = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))
                recording        = True
                clip_frame_count = 0
                clip_count      += 1

            if recording and clip_writer:
                clip_writer.write(annotated_frame)
                clip_frame_count += 1
                if clip_frame_count >= CLIP_DURATION:
                    recording = False
                    clip_writer.release()
                    clip_writer = None

            out_writer.write(annotated_frame)

            if total_frames > 0:
                video_progress["percent"]   = round((frame_id / total_frames) * 100, 1)
            video_progress["snapshots"] = snapshot_count
            video_progress["clips"]     = clip_count

        cap_v.release()
        out_writer.release()
        if clip_writer:
            clip_writer.release()

        if snapshot_paths:
            threading.Thread(target=send_video_summary_email,
                             args=(snapshot_paths, snapshot_count, clip_count, video_path),
                             daemon=True).start()

        if snapshot_count == 0:
            video_progress["live_nonweapon"] += 1

        video_jobs.append({
            "weapon":    snapshot_count > 0,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "snapshots": snapshot_count,
            "clips":     clip_count,
        })

        video_progress["output_path"] = output_path
        if not video_progress.get("stopped"):
            video_progress["percent"] = 100
        video_progress["done"]    = True
        video_progress["running"] = False

    except Exception as e:
        video_progress["error"]   = str(e)
        video_progress["running"] = False


@app.route("/upload_video", methods=["POST"])
def upload_video():
    global video_progress
    if video_progress["running"]:
        return jsonify({"error": "A video is already being processed"}), 409
    if "video" not in request.files or request.files["video"].filename == "":
        return jsonify({"error": "No video file provided"}), 400

    file      = request.files["video"]
    save_path = os.path.join(VIDEO_OUTPUT_FOLDER, f"input_{uuid.uuid4().hex[:8]}_{file.filename}")
    file.save(save_path)

    video_progress.update({
        "running": True, "percent": 0, "snapshots": 0, "clips": 0,
        "output_path": None, "done": False, "error": None, "stopped": False,
        "live_weapon": 0, "live_nonweapon": 0, "live_rgb": 0,
    })

    threading.Thread(target=_process_video_thread, args=(save_path,), daemon=True).start()
    return jsonify({"status": "started"})


@app.route("/stop_video")
def stop_video():
    if not video_progress["running"]:
        return jsonify({"error": "No video is currently processing"}), 400
    video_progress["stopped"] = True
    return jsonify({"status": "stopping"})


@app.route("/video_progress")
def get_video_progress():
    return jsonify(video_progress)


@app.route("/download_output")
def download_output():
    path = video_progress.get("output_path")
    if not path or not os.path.exists(path):
        return jsonify({"error": "No output video available"}), 404
    return send_file(path, as_attachment=True)


# ================= LOGS =================
@app.route("/logs")
def get_logs():
    with logs_lock:
        current_logs = list(logs)
    return jsonify({"logs": current_logs, "alert": weapon_alert})

@app.route("/clear_logs", methods=["POST"])
def clear_logs():
    global logs
    with logs_lock:
        logs = []
    return jsonify({"status": "cleared", "logs": []})


# ================= METRICS =================
@app.route("/metrics")
def metrics():
    with logs_lock:
        current_logs = list(logs)

    img_rgb       = sum("] RGB "     in l for l in current_logs)
    img_thermal   = sum("] THERMAL " in l for l in current_logs)
    img_weapon    = sum(
        ("] RGB " in l or "] THERMAL " in l) and ("Gun" in l or "Knife" in l)
        for l in current_logs
    )
    img_nonweapon = sum("NON_WEAPON" in l for l in current_logs)

    past_weapon    = sum(1 for j in video_jobs if j["weapon"])
    past_nonweapon = sum(1 for j in video_jobs if not j["weapon"])
    past_videos    = len(video_jobs)

    cur_weapon    = video_progress["live_weapon"]
    cur_nonweapon = video_progress["live_nonweapon"]
    cur_running   = 1 if video_progress["running"] else 0

    return jsonify({
        "weapon":     img_weapon    + past_weapon    + cur_weapon,
        "non_weapon": img_nonweapon + past_nonweapon + cur_nonweapon,
        "rgb":        img_rgb + past_videos + cur_running,
        "thermal":    img_thermal,
        "video":      past_videos + cur_running,
    })


# ================= FORECAST =================
@app.route("/forecast")
def forecast():
    with logs_lock:
        current_logs = list(logs)

    weapon_logs = [l for l in current_logs if "Gun" in l or "Knife" in l]
    total       = len(weapon_logs)

    hour_count   = {}
    gun_count    = 0
    knife_count  = 0
    source_count = {"RGB": 0, "THERMAL": 0, "VIDEO": 0}

    for l in weapon_logs:
        try:
            hour = int(l.split("]")[0].replace("[","").split(":")[0])
            hour_count[hour] = hour_count.get(hour, 0) + 1
        except:
            pass
        if "Gun"   in l: gun_count   += 1
        if "Knife" in l: knife_count += 1
        for src in source_count:
            if f"] {src} " in l:
                source_count[src] += 1

    peak_hour = max(hour_count, key=hour_count.get) if hour_count else 12
    if peak_hour < 12:    peak = f"{peak_hour} AM"
    elif peak_hour == 12: peak = "12 PM"
    else:                 peak = f"{peak_hour - 12} PM"

    risk = "HIGH" if total > 15 else "MEDIUM" if total > 5 else "LOW"

    return jsonify({
        "expected":      max(1, total // 5),
        "risk":          risk,
        "peak":          peak,
        "total":         total,
        "gun_count":     gun_count,
        "knife_count":   knife_count,
        "source_counts": source_count,
    })


if __name__ == "__main__":
    app.run(debug=True, threaded=True)