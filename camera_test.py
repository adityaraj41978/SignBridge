
import cv2

# Open MacBook webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera could not be opened!")
    exit()

print("SignBridge camera started!")

while True:
    success, frame = cap.read()

    if not success:
        print("Unable to capture frame")
        break

    # Mirror the camera
    frame = cv2.flip(frame, 1)

    cv2.imshow("SignBridge - Live Camera", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
