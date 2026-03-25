import cv2

# Initialize webcam (0 is usually the default camera)
cam = cv2.VideoCapture(0)

# Create a window to display the camera feed
cv2.namedWindow("Webcam Capture")

while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame")
        break
    cv2.imshow("Webcam Capture", frame)

    # Press 's' to save the picture
    k = cv2.waitKey(1)
    if k%256 == 27: # ESC pressed
        break
    elif k%256 == ord('s'):
        img_name = "captured_photo.png"
        cv2.imwrite(img_name, frame)
        print(f"{img_name} saved!")
        break

# Release the camera and close windows
cam.release()
cv2.destroyAllWindows()
