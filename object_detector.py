import cv2
import os
from datetime import datetime
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self):
        self.model = YOLO("yolov8n.pt")

        self.output_dir = "outputs/evidence"
        os.makedirs(self.output_dir, exist_ok=True)

        self.detected_objects = []
        
    

    def detect_objects(self, frame, frame_time):

        results = self.model(frame, verbose=False)

        detections = []

        for result in results:

            for box in result.boxes:

                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if confidence < 0.5:
                    continue

                class_name = self.model.names[cls_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    class_name,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

                crop = frame[y1:y2, x1:x2]

                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                image_path = os.path.join(
                    self.output_dir,
                    f"{class_name}_{timestamp_str}.jpg"
                )

                if crop.size > 0:
                    cv2.imwrite(image_path, crop)

                detections.append({
                    "timestamp": frame_time,
                    "object": class_name,
                    "confidence": round(confidence, 2),
                    "image_path": image_path
                })

        self.detected_objects.extend(detections)

        return frame, detections
    
    
    def get_person_boxes(self, frame):

        results = self.model(frame, verbose=False)

        person_boxes = []

        for result in results:

            for box in result.boxes:

                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if confidence < 0.5:
                    continue

                class_name = self.model.names[cls_id]

                if class_name != "person":
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                person_boxes.append(
                    (x1, y1, x2, y2)
                )

        return person_boxes
    
    
