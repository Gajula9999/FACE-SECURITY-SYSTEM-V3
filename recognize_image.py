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
TEST_IMAGE_PATH = "datasets/test_images/test.jpg"
THRESHOLD = 0.6

# ===============================
# LOAD MODELS
# ===============================
print("🔄 Loading models...")
detector = MTCNN()
embedder = FaceNet()

with open(EMBEDDINGS_PATH, "rb") as f:
    known_embeddings, known_ids = pickle.load(f)

print("✅ Face embeddings loaded")

# ===============================
# LOAD STUDENT DATA
# ===============================
student_df = pd.read_csv(STUDENT_CSV_PATH)
student_df["student_id"] = student_df["student_id"].astype(str)
student_db = student_df.set_index("student_id").to_dict(orient="index")

print("✅ Student database loaded")

# ===============================
# TIME CONTEXT
# ===============================
now = datetime.now()
current_date = now.strftime("%d-%m-%Y")
current_time = now.strftime("%H:%M:%S")
current_day = now.strftime("%A")
current_period = get_current_period()

# ===============================
# READ IMAGE
# ===============================
img = cv2.imread(TEST_IMAGE_PATH)
if img is None:
    raise FileNotFoundError("❌ Test image not found")

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
faces = detector.detect_faces(rgb)

if not faces:
    raise ValueError("❌ No face detected")

# ===============================
# FACE PROCESSING
# ===============================
x, y, w, h = faces[0]["box"]
x, y = max(0, x), max(0, y)

face = rgb[y:y+h, x:x+w]

if face.size == 0 or face.shape[0] < 20 or face.shape[1] < 20:
    raise ValueError("❌ Invalid face crop")

face = cv2.resize(face, (160, 160))
face = np.expand_dims(face, axis=0)

embedding = embedder.embeddings(face)[0]

# ===============================
# MATCH FACE
# ===============================
scores = cosine_similarity([embedding], known_embeddings)[0]
best_idx = np.argmax(scores)
best_score = scores[best_idx]

print("\n🎯 FACE RECOGNITION RESULT")
print("--------------------------------------------------")
print(f"DATE     : {current_date}")
print(f"TIME     : {current_time}")
print(f"DAY      : {current_day}")
print("--------------------------------------------------")

if best_score >= THRESHOLD:
    student_id = known_ids[best_idx]
    student = student_db.get(student_id)

    print("STATUS   : STUDENT FOUND")
    print(f"ID       : {student_id}")
    print(f"NAME     : {student['name']}")
    print(f"YEAR     : {student['year']}")
    print(f"COURSE   : {student['course']}")
    print(f"CATEGORY : {student['category']}")
    print(f"SCORE    : {best_score:.3f}")
    print(f"PERIOD   : {current_period}")

    allowed, reason = is_student_allowed_now(
        student_id,
        current_period,
        student["category"]
    )

    if allowed:
        print("ACCESS   : 🟢 PERMITTED TO GO OUT")
    else:
        print("ACCESS   : 🔴 NOT PERMITTED")

    print(f"REASON   : {reason}")

else:
    print("STATUS   : UNKNOWN PERSON")
    print(f"SCORE    : {best_score:.3f}")

print("--------------------------------------------------")
