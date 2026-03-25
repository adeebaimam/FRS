import numpy as np
from numpy.linalg import norm

def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


def is_blocked(face_emb, blocked_embeddings, threshold=0.45):
    for emb in blocked_embeddings:
        score = cosine_similarity(face_emb, emb)
        print("Similarity:", score)  
        if score > threshold:
            return True

    return False