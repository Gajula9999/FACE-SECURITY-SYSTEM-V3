from keras_facenet import FaceNet
import numpy as np

embedder = FaceNet()

# Dummy image (RGB, 160x160)
dummy = np.random.randint(0, 255, (1, 160, 160, 3), dtype=np.uint8)

embedding = embedder.embeddings(dummy)

print("Embedding shape:", embedding.shape)
print("FaceNet loaded successfully ✅")
