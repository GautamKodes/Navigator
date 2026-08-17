import os
import sys
import argparse
import time
import threading
import queue
import cv2
import numpy as np
from ultralytics import YOLO
import pyttsx3

# --- Strict Assistance Configuration: ONLY Alert on Stairs and Ramps ---
ALLOWED_AUDIO_ALERTS = {'stairs', 'staircase', 'ramp'}


class SmartAudioController:
    """Audio controller strictly dedicated to Stairs & Ramps navigation alerts."""
    def __init__(self, cooldown_seconds=6.0):
        self.queue = queue.Queue()
        self.last_spoken_time = {}
        self.cooldown_seconds = cooldown_seconds
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def should_announce(self, class_name, position, proximity):
        name_lower = class_name.lower().strip()

        # 1. STRICT FILTER: Only allow stairs and ramps
        if name_lower not in ALLOWED_AUDIO_ALERTS:
            return False

        # 2. Cooldown per object + position + proximity
        key = f"{name_lower}_{position}_{proximity}"
        now = time.time()
        if key in self.last_spoken_time:
            if (now - self.last_spoken_time[key]) < self.cooldown_seconds:
                return False

        self.last_spoken_time[key] = now
        return True

    def speak(self, text):
        if self.queue.qsize() > 2:
            try:
                while not self.queue.empty():
                    self.queue.get_nowait()
            except Exception:
                pass
        self.queue.put(text)

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 185)
        except Exception:
            engine = None

        while self.running:
            try:
                text = self.queue.get(timeout=0.5)
                if engine:
                    try:
                        engine.say(text)
                        engine.runAndWait()
                    except Exception:
                        os.system(f'spd-say "{text}" 2>/dev/null || espeak "{text}" 2>/dev/null &')
                else:
                    os.system(f'spd-say "{text}" 2>/dev/null || espeak "{text}" 2>/dev/null &')
                    print(f"[AUDIO ALERT]: {text}")
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"TTS Engine Error: {e}")

    def stop(self):
        self.running = False


def main():
    parser = argparse.ArgumentParser(description="Smart Glasses Assistant (Stairs & Ramps Only)")
    parser.add_argument('--source', help='Camera index or video file', default='usb0')
    parser.add_argument('--thresh', type=float, default=0.45, help='Confidence threshold')
    parser.add_argument('--custom_model', default='runs/detect/train-2/weights/best.pt')
    args = parser.parse_args()

    print("\n==========================================================")
    print("  Smart Glasses Assistant (STAIRS & RAMPS ONLY AUDIO)    ")
    print("==========================================================")

    # Load Custom Accessibility Model (95.4% stairs, 98.9% ramps accuracy)
    if not os.path.exists(args.custom_model):
        print(f"Error: Model not found at {args.custom_model}")
        sys.exit(1)

    print(f"Loading Custom Trained Model: {args.custom_model}...")
    model = YOLO(args.custom_model)
    labels = model.names

    audio = SmartAudioController(cooldown_seconds=6.0)
    audio.speak("Stairs and ramp navigation assistant online.")

    # Determine input source
    source_str = args.source
    if 'usb' in source_str:
        cam_idx = int(source_str.replace('usb', ''))
        cap = cv2.VideoCapture(cam_idx)
    elif os.path.isfile(source_str):
        cap = cv2.VideoCapture(source_str)
    else:
        try:
            cam_idx = int(source_str)
            cap = cv2.VideoCapture(cam_idx)
        except ValueError:
            print(f"Invalid source: {source_str}")
            sys.exit(1)

    if not cap.isOpened():
        print(f"Error: Could not open video source {args.source}")
        sys.exit(1)

    print("\nRunning Assistant... Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        h, w, _ = frame.shape
        frame_center_x = w / 2

        results = model(frame, conf=args.thresh, verbose=False)
        detections = results[0].boxes

        for i in range(len(detections)):
            conf = float(detections[i].conf.item())
            class_idx = int(detections[i].cls.item())
            class_name = labels[class_idx]
            xyxy = detections[i].xyxy.cpu().numpy().squeeze().astype(int)
            x1, y1, x2, y2 = xyxy

            obj_center_x = (x1 + x2) / 2
            obj_area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)

            # Spatial Position
            if obj_center_x < frame_center_x - (w * 0.18):
                position = "on the left"
            elif obj_center_x > frame_center_x + (w * 0.18):
                position = "on the right"
            else:
                position = "ahead"

            # Proximity
            proximity = "very close" if obj_area_ratio > 0.22 else ("close" if obj_area_ratio > 0.08 else "")

            # Audio alert ONLY if stairs or ramp
            if audio.should_announce(class_name, position, proximity):
                msg = f"Caution! {class_name} {position}." if not proximity else f"Caution! {class_name} {proximity} {position}."
                audio.speak(msg)

            # Visual Drawing
            color = (0, 255, 255) if class_name.lower() in ALLOWED_AUDIO_ALERTS else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{class_name} ({int(conf*100)}%)", (x1, max(20, y1 - 8)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Status overlay
        cv2.rectangle(frame, (0, 0), (w, 35), (30, 30, 30), cv2.FILLED)
        cv2.putText(frame, "Smart Glasses: STAIRS & RAMPS ONLY Audio Active", (10, 24), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        try:
            cv2.imshow("Smart Glasses Vision Assistance", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        except Exception:
            time.sleep(0.03)

    cap.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    audio.stop()

if __name__ == '__main__':
    main()
