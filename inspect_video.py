import cv2
from pathlib import Path

video = Path(
    "isl_dataset/hello/"
    "hello__ISL500__00195__Hello__session152__clip002.mp4"
)

cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    print("Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("FPS:", fps)
print("Total frames:", total)
print("Duration:", round(total / fps, 2), "seconds")

while True:
    success, frame = cap.read()

    if not success:
        break

    current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

    cv2.putText(
        frame,
        f"Frame: {current}/{total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Video inspection", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()