import cv2
from detector import detect_faces
from embedding import get_embedding
from database import load_blocked_db
from blocked_checker import is_blocked

blocked_embeddings = load_blocked_db()

cap = cv2.VideoCapture(0)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    boxes = detect_faces(frame)

    for (x1, y1, x2, y2, conf) in boxes:

        face_crop = frame[y1:y2, x1:x2]

        if face_crop is None or face_crop.size == 0:
            continue

        #default 
        color = (0, 255, 0)

        if frame_count % 10 == 0:
            print("Extracting embedding...")
            emb = get_embedding(face_crop)

            if emb is not None:
                if is_blocked(emb, blocked_embeddings):
                    color = (0,0,255)  # RED
            else:
                print("embedding failed")

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            # DRAW CONF
            cv2.putText(frame, f"{conf:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

    cv2.imshow("FRS", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()