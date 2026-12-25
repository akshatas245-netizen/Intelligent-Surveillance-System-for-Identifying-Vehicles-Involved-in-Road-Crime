import cv2
import supervision as sv
from ultralytics import YOLO

from config import IN_VIDEO_PATH, YOLO_MODEL_PATH

print("===================================")
print("NEW MAIN.PY IS RUNNING")
print("===================================")

# Load model
model = YOLO(YOLO_MODEL_PATH)

print("Model loaded:", YOLO_MODEL_PATH)
print("Model classes:", model.names)

# Get video information
video_info = sv.VideoInfo.from_video_path(IN_VIDEO_PATH)
print(video_info)

# Read video
cap = cv2.VideoCapture(IN_VIDEO_PATH)

frame_number = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Run YOLO
    results = model(frame, verbose=False)[0]

    detections = sv.Detections.from_ultralytics(results)

    # Print information every 30 frames
    if frame_number % 30 == 0:
        print("\n-----------------------------")
        print("Frame:", frame_number)
        print("YOLO detections:", len(detections))

        if len(detections) > 0:
            print("Class IDs:", detections.class_id)
            print("Confidence:", detections.confidence)

            for class_id, confidence in zip(
                detections.class_id,
                detections.confidence
            ):
                print(
                    "Detected:",
                    model.names[int(class_id)],
                    "Confidence:",
                    round(float(confidence), 2)
                )
        else:
            print("NO DETECTIONS")

    # Draw detections manually
    for xyxy, class_id, confidence in zip(
        detections.xyxy,
        detections.class_id,
        detections.confidence
    ):
        x1, y1, x2, y2 = map(int, xyxy)

        class_name = model.names[int(class_id)]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"{class_name} {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("YOLO Detection Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\n===================================")
print("TEST COMPLETE")
print("===================================")