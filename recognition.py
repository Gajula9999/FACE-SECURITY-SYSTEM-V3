# YOUR EXACT UTILS (copied from timetable_utils.py)
from datetime import datetime, time
import pandas as pd
import cv2
import numpy as np
import pickle
import os

# ===============================
# YOUR PERIOD TIME DEFINITIONS (EXACT)
# ===============================
PERIODS = {
    "P1": (time(7, 10), time(8, 0)),
    "P2": (time(8, 0), time(8, 50)),
    "P3": (time(9, 20), time(10, 10)),
    "P4": (time(10, 10), time(11, 0)),
    "P5": (time(11, 10), time(12, 0)),
    "P6": (time(12, 0), time(12, 50)),
    "P7": (time(13, 0), time(13, 50)),
    "P8": (time(13, 50), time(14, 40)),
    "P9": (time(14, 50), time(15, 40)),
    "P10": (time(15, 50), time(16, 40)),
    "P11": (time(16, 40), time(17, 30)),
}

BREAKS = {
    "BREAK1": (time(8, 50), time(9, 20), "P3"),
    "BREAK2": (time(11, 0), time(11, 10), "P5"),
    "BREAK3": (time(12, 50), time(13, 0), "P7"),
    "BREAK4": (time(14, 40), time(14, 50), "P9"),
    "BREAK5": (time(15, 40), time(15, 50), "P10"),
}

# YOUR EXACT FUNCTIONS
def get_current_period():
    now = datetime.now().time()
    for p, (start, end) in PERIODS.items():
        if start <= now < end:
            return p
    for b, (start, end, _) in BREAKS.items():
        if start <= now < end:
            return b
    return "OUTSIDE_COLLEGE_HOURS"

def is_student_allowed_now(student_id, current_period, category):
    """YOUR EXACT LOGIC - NO CHANGES"""
    if category.strip().lower() == "hostel":
        return False, "Hostel student – exit not allowed"
    
    if current_period == "OUTSIDE_COLLEGE_HOURS":
        return True, "Outside college hours"
    
    df = pd.read_csv('timetable/timetable.csv')
    df["student_id"] = df["student_id"].astype(str)
    today = datetime.now().strftime("%A").upper()[:3]
    row = df[(df["student_id"] == str(student_id)) & (df["day"] == today)]
    
    if row.empty:
        return True, "No timetable entry for today"
    
    if current_period.startswith("P"):
        col = current_period.lower()
        if col in row.columns and int(row.iloc[0][col]) == 1:
            return False, "Class in progress"
        return True, "No class in this period"
    
    if current_period.startswith("BREAK"):
        _, _, next_period = BREAKS[current_period]
        next_col = next_period.lower()
        if next_col in row.columns and int(row.iloc[0][next_col]) == 1:
            return False, "Next period has class"
        return True, "No class now or next"
    
    return True, "Allowed"

# Global status for web UI
status_data = [{'count': 0, 'students': []}]

# Load YOUR models + data (from your realtimerecognition.py)
print("🔄 Loading YOUR models...")
try:
    from mtcnn import MTCNN
    from keras_facenet import FaceNet
    from sklearn.metrics.pairwise import cosine_similarity
    detector = MTCNN()
    embedder = FaceNet()
    print("✅ MTCNN + FaceNet loaded")
except ImportError:
    print("⚠️ Using OpenCV fallback - install: pip install mtcnn keras-facenet scikit-learn")
    detector = None
    embedder = None

# Load YOUR embeddings
EMBEDDINGS_PATH = "embeddings/face_embeddings.pkl"
known_embeddings = []
known_ids = []

if os.path.exists(EMBEDDINGS_PATH):
    with open(EMBEDDINGS_PATH, "rb") as f:
        known_embeddings, known_ids = pickle.load(f)
    print(f"✅ Loaded {len(known_embeddings)} YOUR embeddings")
else:
    print("⚠️ Embeddings not found - using dummy IDs")

student_df = pd.read_csv('student_data/students.csv')
student_df["student_id"] = student_df["student_id"].astype(str)
student_db = student_df.set_index("student_id").to_dict(orient="index")

# Flask generator (YOUR logic in web format)
def generate_frames(frame):
    global status_data
    
    active_students = {}
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # YOUR FACE DETECTION
    if detector:
        faces = detector.detect_faces(rgb)
    else:
        # OpenCV fallback
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = [{'box': cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').detectMultiScale(gray, 1.1, 4)[0].tolist()}]
    
    count = len(faces)
    students = []
    current_period = get_current_period()
    
    for res in faces:
        x, y, w, h = res["box"]
        x, y = max(0, x), max(0, y)
        
        face = rgb[y:y+h, x:x+w]
        if face.size == 0 or face.shape[0] < 30 or face.shape[1] < 30:
            continue
        
        face = cv2.resize(face, (160, 160))
        face = np.expand_dims(face, axis=0)
        
        if embedder:
            embedding = embedder.embeddings(face)[0]
            scores = cosine_similarity([embedding], known_embeddings)[0]
            best_idx = np.argmax(scores)
            best_score = scores[best_idx]
            
            if best_score >= 0.6:
                student_id = known_ids[best_idx]
                student = student_db.get(str(student_id))
                if student:
                    allowed, reason = is_student_allowed_now(student_id, current_period, student["category"])
                    
                    # YOUR COLORS
                    color = (0, 255, 0) if allowed else (0, 0, 255)  # Green/Red
                    label = f"ID:{student_id}"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.rectangle(frame, (x, y-35), (x+w, y), color, -1)
                    cv2.putText(frame, label, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    
                    active_students[str(student_id)] = {
                        'name': student['name'], 'id': student_id, 
                        'status': "PERMITTED" if allowed else "NOT PERMITTED",
                        'reason': reason, 'color': "🟢" if allowed else "🔴"
                    }
                    students.append({'name': student['name'], 'id': student_id, 'status': f"{reason} ({current_period})"})
            else:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                cv2.rectangle(frame, (x, y-35), (x+w, y), (0, 255, 255), -1)
                cv2.putText(frame, "UNKNOWN", (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
                students.append({'name': 'Unknown', 'id': 'N/A', 'status': 'Not in Database'})
        else:
            # Fallback dummy
            student_ids = student_df['student_id'].tolist()
            student_id = student_ids[0]
            student = student_db.get(student_id)
            color = (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"ID:{student_id}", (x+5, y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            students.append({'name': student['name'], 'id': student_id, 'status': 'Demo'})
    
    status_data[0] = {'count': count, 'students': students}
    return frame, status_data[0]

print("🚀 YOUR EXACT LOGIC integrated into Flask web!")
