import os
import cv2
from embedding import get_embedding

def load_blocked_db(path="blocked_db"):
    blocked_embeddings = []

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"❌ Failed to load: {img_name}")
            continue

        emb = get_embedding(img)

        if emb is None:
            print(f"❌ No face found in: {img_name}")
        else:
            print(f"✅ Loaded: {img_name}")
            blocked_embeddings.append(emb)

    print("Total blocked embeddings:", len(blocked_embeddings))
    return blocked_embeddings