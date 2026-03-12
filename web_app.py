import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

import time as time_module  # Safe alias to avoid conflicts

from flask import Flask, render_template
from flask_socketio import SocketIO
import cv2
import pickle
import numpy as np
import pandas as pd
import base64
from datetime import datetime
import threading

from ultralytics import YOLO
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity

from time_utils import *
from timetable_utils import *

app = Flask(__name__)
socketio = SocketIO(app, async_mode='eventlet', cors_allowed_origins="*")

# ===================== CONFIG =====================
EMBEDDINGS_PATH = "embeddings/face_embeddings.pkl"
STUDENT_CSV_PATH = "student_data/students.csv"
THRESHOLD = 0.6

PROCESS_EVERY_N_FRAMES = 8           # Less frequent to reduce lag
FORCE_DETECTION_EVERY = 30           # Force detection every ~1 second for testing

STREAM_WIDTH, STREAM_HEIGHT = 640, 480
STREAM_QUALITY = 70                  # Balance speed and quality

FACE_MODEL = "models/yolov11n-face.pt"  # Change to "yolov11n-face.pt" if not in models folder

print("Loading YOLO11n-face detection model...")
face_detector = YOLO(FACE_MODEL)

print("Loading FaceNet embedder...")
embedder = FaceNet()

with open(EMBEDDINGS_PATH, "rb") as f:
    known_embeddings, known_ids = pickle.load(f)

student_df = pd.read_csv(STUDENT_CSV_PATH)
student_df["student_id"] = student_df["student_id"].astype(str)
student_db = student_df.set_index("student_id").to_dict(orient="index")

print("System initialized!")

running = True
cap = None
active_students = {}

def camera_thread():
    global running, cap, active_students
    
    # Try CAP_DSHOW for better Windows webcam support
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Error: Cannot open webcam with index 0 using CAP_DSHOW")
        print("Trying index 1...")
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Still failed. Check webcam connection or try index 2 in code.")
            return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, STREAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, STREAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Camera opened successfully")
    
    frame_count = 0
    
    while running:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame (ret=False) - possible webcam disconnect")
            time_module.sleep(0.5)
            continue
        
        frame_count += 1
        
        # Debug feedback every 30 frames
        if frame_count % 30 == 0:
            print(f"Successfully read {frame_count} frames from webcam")
        
        # Show local debug window (close with any key)
        cv2.imshow("Local Webcam Debug - Press any key to close", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Prepare and send frame to browser
        frame_small = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
        _, buffer = cv2.imencode('.jpg', frame_small, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_QUALITY])
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        socketio.emit('video_frame', jpg_as_text)
        
        # Detection logic
        do_detect = (frame_count % PROCESS_EVERY_N_FRAMES == 0) or (frame_count % FORCE_DETECTION_EVERY == 0)
        
        if do_detect:
            print(f"Starting detection on frame {frame_count}")
            start_detect = time_module.time()
            
            now = datetime.now()
            current_period = get_current_period()
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_detect = cv2.resize(rgb, (320, 320))
            
            results = face_detector(
                rgb_detect,
                verbose=False,
                imgsz=320,
                conf=0.20,          # Sensitive for testing
                iou=0.45
            )
            
            detect_time = time_module.time() - start_detect
            detections = len(results[0].boxes) if results and len(results) > 0 else 0
            
            print(f"Frame {frame_count}: YOLO found {detections} faces | time: {detect_time:.3f}s")
            
            current_frame_ids = set()
            
            if detections > 0:
                scale_x = frame.shape[1] / 320.0
                scale_y = frame.shape[0] / 320.0
                
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)
                        
                        conf = float(box.conf)
                        
                        face_crop = rgb[y1:y2, x1:x2]
                        if face_crop.size == 0 or face_crop.shape[0] < 30:
                            continue
                        
                        print(f"Face detected (conf {conf:.2f}) at ({x1},{y1})-({x2},{y2})")
                        
                        face_resized = cv2.resize(face_crop, (160, 160))
                        face_resized = np.expand_dims(face_resized, axis=0)
                        embedding = embedder.embeddings(face_resized)[0]
                        
                        scores = cosine_similarity([embedding], known_embeddings)[0]
                        best_idx = np.argmax(scores)
                        best_score = scores[best_idx]
                        
                        if best_score >= THRESHOLD:
                            student_id = known_ids[best_idx]
                            current_frame_ids.add(student_id)
                            
                            if student_id not in active_students:
                                student = student_db.get(student_id, {})
                                if student:
                                    allowed, reason = is_student_allowed_now(
                                        student_id, current_period, student.get("category", "")
                                    )
                                    active_students[student_id] = {
                                        "name": student.get("name", "Unknown"),
                                        "course": student.get("course", ""),
                                        "period": current_period,
                                        "access": "PERMITTED" if allowed else "NOT PERMITTED",
                                        "reason": reason
                                    }
                            
                            box_color = (0, 255, 0) if active_students[student_id]["access"] == "PERMITTED" else (0, 0, 255)
                            label = f"{student_id} ({active_students[student_id]['access']})"
                        else:
                            box_color = (0, 255, 255)
                            label = f"UNKNOWN ({conf:.2f})"
                        
                        cv2.rectangle(frame_small, (x1, y1), (x2, y2), box_color, 2)
                        cv2.putText(frame_small, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
            
            for sid in list(active_students.keys()):
                if sid not in current_frame_ids:
                    del active_students[sid]
            
            socketio.emit('update_panel', active_students)
            
            for sid, info in list(active_students.items()):
                if info["access"] != "PERMITTED":
                    socketio.emit('log_event', {
                        "time": now.strftime("%H:%M:%S"),
                        "id": sid,
                        "name": info["name"],
                        "access": info["access"],
                        "reason": info["reason"]
                    })
        
        socketio.sleep(0.033)  # Target ~30 fps
    
    print("Camera thread stopping")
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def handle_connect():
    print("Browser client connected")

if __name__ == '__main__':
    thread = threading.Thread(target=camera_thread, daemon=True)
    thread.start()
    
    print("\nStarting web interface...")
    print("Open in browser: http://127.0.0.1:5000\n")
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)   