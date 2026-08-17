import os
import sys
import base64
import time
import cv2
import numpy as np
from flask import Flask, render_template_string, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# Load Custom Model (95.4% stairs, 98.9% ramps accuracy)
custom_model_path = 'runs/detect/train-2/weights/best.pt'
print(f"Loading Custom Model for Mobile Server: {custom_model_path}")
model = YOLO(custom_model_path)
labels = model.names

ALLOWED_AUDIO_ALERTS = {'stairs', 'staircase', 'ramp'}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Glasses Mobile Assistant (Stairs & Ramps)</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; align-items: center; min-height: 100vh; padding: 12px; }
        header { width: 100%; max-width: 600px; text-align: center; margin-bottom: 12px; padding: 12px; background: #1e293b; border-radius: 12px; border: 1px solid #334155; }
        h1 { font-size: 1.25rem; color: #38bdf8; margin-bottom: 4px; }
        p { font-size: 0.85rem; color: #94a3b8; }
        .view-container { position: relative; width: 100%; max-width: 600px; aspect-ratio: 4/3; background: #000; border-radius: 16px; overflow: hidden; border: 2px solid #38bdf8; box-shadow: 0 10px 25px rgba(56, 189, 248, 0.2); }
        video, canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: cover; }
        canvas { z-index: 10; pointer-events: none; }
        .controls { width: 100%; max-width: 600px; margin-top: 12px; display: flex; gap: 8px; justify-content: center; }
        button { flex: 1; padding: 14px; border: none; border-radius: 10px; font-size: 1rem; font-weight: 600; cursor: pointer; transition: all 0.2s; }
        .btn-start { background: #10b981; color: #fff; }
        .btn-stop { background: #ef4444; color: #fff; }
        .btn-switch { background: #3b82f6; color: #fff; }
        .status-box { width: 100%; max-width: 600px; margin-top: 12px; background: #1e293b; padding: 12px; border-radius: 12px; border: 1px solid #334155; }
        .status-title { font-size: 0.8rem; text-transform: uppercase; color: #64748b; letter-spacing: 0.05em; }
        .alerts-log { font-size: 1.1rem; font-weight: bold; color: #facc15; margin-top: 4px; min-height: 28px; }
    </style>
</head>
<body>

<header>
    <h1>👓 Smart Glasses Mobile Assistant</h1>
    <p>Dedicated Stairs & Ramp Audio Warning System</p>
</header>

<div class="view-container">
    <video id="webcam" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
</div>

<div class="controls">
    <button class="btn-start" id="startBtn" onclick="startDetection()">▶ Start Vision</button>
    <button class="btn-stop" id="stopBtn" onclick="stopDetection()" disabled>⏹ Stop</button>
    <button class="btn-switch" onclick="switchCamera()">🔄 Flip Camera</button>
</div>

<div class="status-box">
    <div class="status-title">Live Hazard Alerts (Stairs & Ramps Only)</div>
    <div class="alerts-log" id="alertText">System ready. Tap Start.</div>
</div>

<script>
    let video = document.getElementById('webcam');
    let canvas = document.getElementById('overlay');
    let ctx = canvas.getContext('2d');
    let isRunning = false;
    let currentFacingMode = "environment";
    let lastSpokenTime = {};
    const COOLDOWN_MS = 6000;

    async function setupCamera() {
        if (location.protocol !== 'https:' && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
            alert("🔒 Mobile Camera Notice: Please open this site using HTTPS:\\n\\nhttps://" + location.hostname + ":5000");
            location.href = "https://" + location.hostname + ":5000";
            return;
        }

        if (video.srcObject) {
            video.srcObject.getTracks().forEach(track => track.stop());
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: currentFacingMode, width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false
            });
            video.srcObject = stream;
            await new Promise(resolve => video.onloadedmetadata = resolve);
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        } catch (err) {
            alert("Error accessing camera: " + err.message);
        }
    }

    function switchCamera() {
        currentFacingMode = (currentFacingMode === "environment") ? "user" : "environment";
        setupCamera();
    }

    function speakAlert(text, key) {
        let now = Date.now();
        if (lastSpokenTime[key] && (now - lastSpokenTime[key] < COOLDOWN_MS)) return;
        lastSpokenTime[key] = now;

        document.getElementById('alertText').innerText = text;

        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel();
            let utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.15;
            window.speechSynthesis.speak(utterance);
        }
    }

    async function startDetection() {
        await setupCamera();
        isRunning = true;
        document.getElementById('startBtn').disabled = true;
        document.getElementById('stopBtn').disabled = false;
        speakAlert("Stairs and ramp navigation active", "system");
        processFrames();
    }

    function stopDetection() {
        isRunning = false;
        document.getElementById('startBtn').disabled = false;
        document.getElementById('stopBtn').disabled = true;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        document.getElementById('alertText').innerText = "Stopped.";
    }

    async function processFrames() {
        if (!isRunning) return;

        let tempCanvas = document.createElement('canvas');
        tempCanvas.width = video.videoWidth || 640;
        tempCanvas.height = video.videoHeight || 480;
        let tempCtx = tempCanvas.getContext('2d');
        tempCtx.drawImage(video, 0, 0, tempCanvas.width, tempCanvas.height);
        let dataUrl = tempCanvas.toDataURL('image/jpeg', 0.6);

        try {
            let resp = await fetch('/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: dataUrl })
            });
            let result = await resp.json();

            ctx.clearRect(0, 0, canvas.width, canvas.height);

            if (result.detections) {
                result.detections.forEach(det => {
                    let [class_name, conf, x1, y1, x2, y2, position, proximity, alert_text, should_speak] = det;

                    // Draw Bounding Box
                    ctx.strokeStyle = should_speak ? '#facc15' : '#64748b';
                    ctx.lineWidth = 3;
                    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                    // Draw Text Background
                    ctx.fillStyle = should_speak ? '#facc15' : '#64748b';
                    let label = `${class_name} ${Math.round(conf * 100)}% (${position})`;
                    ctx.font = '16px sans-serif';
                    let textWidth = ctx.measureText(label).width;
                    ctx.fillRect(x1, Math.max(0, y1 - 24), textWidth + 8, 24);

                    // Draw Text
                    ctx.fillStyle = '#000000';
                    ctx.fillText(label, x1 + 4, Math.max(18, y1 - 6));

                    // Speak Audio Alert ONLY if stairs or ramp
                    if (should_speak) {
                        speakAlert(alert_text, `${class_name}_${position}`);
                    }
                });
            }
        } catch (e) {
            console.error("Frame processing error:", e);
        }

        if (isRunning) {
            requestAnimationFrame(processFrames);
        }
    }
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/detect', methods=['POST'])
def detect():
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'detections': []})

        h, w, _ = frame.shape
        frame_center_x = w / 2

        res = model(frame, conf=0.45, verbose=False)
        formatted_dets = []

        for b in res[0].boxes:
            conf = float(b.conf.item())
            class_idx = int(b.cls.item())
            class_name = labels[class_idx]
            xyxy = b.xyxy.cpu().numpy().squeeze().astype(int)
            x1, y1, x2, y2 = xyxy

            obj_center_x = (x1 + x2) / 2
            obj_area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)

            position = "on the left" if obj_center_x < frame_center_x - (w * 0.18) else ("on the right" if obj_center_x > frame_center_x + (w * 0.18) else "ahead")
            proximity = "very close" if obj_area_ratio > 0.22 else ("close" if obj_area_ratio > 0.08 else "")

            name_lower = class_name.lower().strip()
            should_speak = (name_lower in ALLOWED_AUDIO_ALERTS)

            alert_text = f"Caution! {class_name} {position}." if not proximity else f"Caution! {class_name} {proximity} {position}."

            formatted_dets.append([
                class_name, conf, int(x1), int(y1), int(x2), int(y2), 
                position, proximity, alert_text, should_speak
            ])

        return jsonify({'detections': formatted_dets})
    except Exception as e:
        print("Server detect error:", e)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\nStarting Mobile Smart Glasses HTTPS Server on https://0.0.0.0:5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=False, ssl_context='adhoc')
