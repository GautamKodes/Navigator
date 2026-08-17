import os
import sys
import argparse
import time
import threading
import queue
import cv2
import numpy as np
from ultralytics import YOLOWorld
import pyttsx3

# --- Text To Speech Worker Thread ---
class TTSWorker:
    def __init__(self):
        self.queue = queue.Queue()
        self.last_announced = {}
        self.cooldown_seconds = 3.5  # Don't repeat the same object too frequently
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def speak(self, text, key=None):
        now = time.time()
        if key:
            if key in self.last_announced and (now - self.last_announced[key] < self.cooldown_seconds):
                return
            self.last_announced[key] = now
        self.queue.put(text)

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 175) # Fast readable speed
        except Exception as e:
            print(f"TTS init error: {e}")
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
    parser = argparse.ArgumentParser(description="YOLO Smart Glasses Assistant for Visually Impaired")
    parser.add_argument('--source', help='Camera index ("usb0"), image file, or video file', default='usb0')
    parser.add_argument('--thresh', help='Confidence threshold', type=float, default=0.35)
    parser.add_argument('--model', help='YOLO-World model weights', default='yolov8s-worldv2.pt')
    parser.add_argument('--targets', nargs='+', help='Custom objects to detect', 
                        default=['stairs', 'staircase', 'door', 'chair', 'person', 'table', 'curb', 'vehicle', 'pothole', 'pole'])
    args = parser.parse_args()

    print("\n=======================================================")
    print("      YOLO Smart Glasses Assistant for Navigation      ")
    print("=======================================================")
    print(f"Loading YOLO-World model: {args.model}...")
    
    # Initialize YOLO-World model
    model = YOLOWorld(args.model)
    print(f"Setting detection targets: {args.targets}")
    model.set_classes(args.targets)

    # Initialize TTS Worker
    tts = TTSWorker()
    tts.speak("Smart glasses vision system online.")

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

    # Colors for drawing
    bbox_colors = [(0, 255, 0), (255, 100, 0), (0, 165, 255), (255, 0, 255), 
                   (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 192, 203)]

    print("\nRunning Assistant... Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("End of stream or unable to read frame.")
            break

        h, w, _ = frame.shape
        frame_center_x = w / 2

        # Run inference
        results = model.predict(frame, conf=args.thresh, verbose=False)
        detections = results[0].boxes

        detected_objects = []

        for i in range(len(detections)):
            xyxy = detections[i].xyxy.cpu().numpy().squeeze().astype(int)
            xmin, ymin, xmax, ymax = xyxy
            class_idx = int(detections[i].cls.item())
            class_name = args.targets[class_idx] if class_idx < len(args.targets) else f"object_{class_idx}"
            conf = float(detections[i].conf.item())

            # Spatial calculations
            obj_center_x = (xmin + xmax) / 2
            obj_area_ratio = ((xmax - xmin) * (ymax - ymin)) / (w * h)

            # Determine horizontal position
            if obj_center_x < frame_center_x - (w * 0.15):
                position = "on the left"
            elif obj_center_x > frame_center_x + (w * 0.15):
                position = "on the right"
            else:
                position = "ahead"

            # Determine proximity
            if obj_area_ratio > 0.25:
                proximity = "very close"
            elif obj_area_ratio > 0.10:
                proximity = "close"
            else:
                proximity = ""

            # Prepare alert speech text
            if proximity:
                alert_text = f"{class_name} {proximity} {position}"
            else:
                alert_text = f"{class_name} {position}"

            # Speak alert if it's an important navigation obstacle
            tts.speak(alert_text, key=f"{class_name}_{position}")

            # Drawing on screen
            color = bbox_colors[class_idx % len(bbox_colors)]
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

            label_str = f"{class_name} ({int(conf*100)}%) - {position}"
            cv2.putText(frame, label_str, (xmin, max(20, ymin - 8)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detected_objects.append(alert_text)

        # Status overlay on frame
        cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), cv2.FILLED)
        status_msg = f"Smart Glasses Active | Targets: {', '.join(args.targets[:4])}..."
        cv2.putText(frame, status_msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Smart Glasses Vision Assistance", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    tts.stop()
    print("Smart Glasses Assistant stopped.")

if __name__ == '__main__':
    main()
