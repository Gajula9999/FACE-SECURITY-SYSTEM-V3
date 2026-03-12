import cv2
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

from mtcnn import MTCNN
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity

from timetable_utils import get_current_period, is_student_allowed_now

# ===============================
# CONFIG
# ===============================
EMBEDDINGS_PATH = "embeddings/face_embeddings.pkl"
STUDENT_CSV_PATH = "student_data/students.csv"

THRESHOLD = 0.6
PANEL_WIDTH = 420
SCROLL_STEP = 40

# 🔒 FIXED COLORS (DO NOT CHANGE LOGICALLY)
COLOR_PERMITTED = (0, 255, 0)     # GREEN
COLOR_NOT_PERMITTED = (0, 0, 255) # RED
COLOR_UNKNOWN = (0, 255, 255)

# ===============================
# LOAD MODELS
# ===============================
print("🔄 Loading models...")
detector = MTCNN()
embedder = FaceNet()

with open(EMBEDDINGS_PATH, "rb") as f:
    known_embeddings, known_ids = pickle.load(f)

student_df = pd.read_csv(STUDENT_CSV_PATH)
student_df["student_id"] = student_df["student_id"].astype(str)
student_db = student_df.set_index("student_id").to_dict(orient="index")

print("✅ System ready")

# ===============================
# STATE
# ===============================
active_students = {}   # student_id -> info
scroll_offset = 0

# ===============================
# CAMERA
# ===============================
cap = cv2.VideoCapture(0)
print("🎥 Camera started (Q=Quit | W/S=Scroll)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = datetime.now()
    current_period = get_current_period()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    current_frame_ids = set()

    # ===============================
    # FACE LOOP
    # ===============================
    for res in faces:
        x, y, w, h = res["box"]
        x, y = max(0, x), max(0, y)

        face = rgb[y:y+h, x:x+w]
        if face.size == 0 or face.shape[0] < 30 or face.shape[1] < 30:
            continue

        face = cv2.resize(face, (160, 160))
        face = np.expand_dims(face, axis=0)

        embedding = embedder.embeddings(face)[0]

        scores = cosine_similarity([embedding], known_embeddings)[0]
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]

        if best_score >= THRESHOLD:
            student_id = known_ids[best_idx]
            current_frame_ids.add(student_id)

            student = student_db.get(student_id)
            if not student:
                continue

            # ADD ONLY ONCE
            if student_id not in active_students:
                allowed, reason = is_student_allowed_now(
                    student_id,
                    current_period,
                    student["category"]
                )

                active_students[student_id] = {
                    "name": student["name"],
                    "course": student["course"],
                    "category": student["category"],
                    "period": current_period,
                    "access": "PERMITTED" if allowed else "NOT PERMITTED",
                    "reason": reason,
                    "color": COLOR_PERMITTED if allowed else COLOR_NOT_PERMITTED
                }

            box_color = active_students[student_id]["color"]
            label = student_id
        else:
            box_color = COLOR_UNKNOWN
            label = "UNKNOWN"

        cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2
        )

    # ===============================
    # REMOVE EXITED STUDENTS
    # ===============================
    for sid in list(active_students.keys()):
        if sid not in current_frame_ids:
            del active_students[sid]

    # ===============================
    # RIGHT PANEL
    # ===============================
    panel = np.zeros((frame.shape[0], PANEL_WIDTH, 3), dtype=np.uint8)

    y = 40 - scroll_offset
    cv2.putText(
        panel,
        "ACTIVE STUDENTS",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    for sid, info in active_students.items():
        if y < -120 or y > panel.shape[0]:
            y += 150
            continue

        cv2.putText(panel, f"ID: {sid}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_UNKNOWN, 2)
        y += 22

        cv2.putText(panel, f"NAME: {info['name']}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y += 20

        cv2.putText(panel, f"COURSE: {info['course']}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y += 20

        cv2.putText(panel, f"PERIOD: {info['period']}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y += 20

        # 🔴🟢 ACCESS (STRICT COLOR)
        cv2.putText(
            panel,
            f"ACCESS: {info['access']}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            info["color"],
            2
        )
        y += 22

        cv2.putText(
            panel,
            f"REASON: {info['reason']}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )
        y += 30

        cv2.line(panel, (10, y),
                 (PANEL_WIDTH - 10, y), (100, 100, 100), 1)
        y += 20

    combined = np.hstack((frame, panel))
    cv2.imshow("Campus Face Access System", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("w"):
        scroll_offset = max(0, scroll_offset - SCROLL_STEP)
    elif key == ord("s"):
        scroll_offset += SCROLL_STEP

cap.release()
cv2.destroyAllWindows()
