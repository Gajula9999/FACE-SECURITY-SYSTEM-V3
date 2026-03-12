import os
import pickle
import numpy as np
import cv2

from mtcnn import MTCNN
from keras_facenet import FaceNet

# ===============================
# CONFIG
# ===============================
DATASET_PATH = "datasets/students"
EMBEDDINGS_PATH = "embeddings/face_embeddings.pkl"

IMAGE_SIZE = 160

# ===============================
# INIT MODELS
# ===============================
detector = MTCNN()
embedder = FaceNet()

known_embeddings = []
known_ids = []

total_images = 0
success = 0
failed = 0

# ===============================
# PROCESS STUDENTS
# ===============================
for student_id in os.listdir(DATASET_PATH):
    student_folder = os.path.join(DATASET_PATH, student_id)

    if not os.path.isdir(student_folder):
        continue

    print(f"\nProcessing Student ID: {student_id}")

    for img_name in os.listdir(student_folder):
        img_path = os.path.join(student_folder, img_name)
        total_images += 1

        try:
            img = cv2.imread(img_path)
            if img is None:
                failed += 1
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = detector.detect_faces(img_rgb)

            if len(results) == 0:
                print(f"  ⚠️ No face detected: {img_name}")
                failed += 1
                continue

            x, y, w, h = results[0]['box']
            x, y = abs(x), abs(y)

            face = img_rgb[y:y+h, x:x+w]
            face = cv2.resize(face, (IMAGE_SIZE, IMAGE_SIZE))

            face = np.expand_dims(face, axis=0)
            embedding = embedder.embeddings(face)[0]

            known_embeddings.append(embedding)
            known_ids.append(student_id)

            success += 1
            print(f"  ✅ {img_name}")

        except Exception as e:
            print(f"  ❌ Error {img_name}: {e}")
            failed += 1

# ===============================
# SAVE EMBEDDINGS
# ===============================
os.makedirs("embeddings", exist_ok=True)

with open(EMBEDDINGS_PATH, "wb") as f:
    pickle.dump((known_embeddings, known_ids), f)

print("\n" + "-"*50)
print("✅ EMBEDDING GENERATION COMPLETE")
print(f"Total images     : {total_images}")
print(f"Successful       : {success}")
print(f"Failed           : {failed}")
print(f"Saved to         : {EMBEDDINGS_PATH}")
print("-"*50)
