import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open webcam.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        conf=0.5,
        iou=0.4,
        verbose=False
    )

    annotated_frame = frame.copy()

    if results and results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()

        ids = results[0].boxes.id
        ids = ids.cpu().numpy() if ids is not None else [None] * len(boxes)

        for box, cls, score, track_id in zip(boxes, classes, scores, ids):
            x1, y1, x2, y2 = map(int, box)

            label = model.names[int(cls)]

            text = f"{label} {score:.2f}"
            if track_id is not None:
                text += f" ID:{int(track_id)}"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    cv2.imshow("Object Detection and Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()