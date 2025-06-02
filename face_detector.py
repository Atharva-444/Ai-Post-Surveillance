import os
import cv2
import numpy as np
from datetime import datetime
import face_recognition



class FaceDetector:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_counter = 0
        self.output_dir = "outputs/faces"
        os.makedirs(self.output_dir, exist_ok=True)

    def detect_faces(self, frame, frame_time):
        """
        Detect faces in a frame and record timestamps

        Args:
            frame: Video frame
            frame_time: Timestamp of the frame

        Returns:
            List of detected faces with timestamps
        """
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Find faces in the frame
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        detected_faces = []

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale back to original size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # See if the face matches any known faces
            matches = []
            if len(self.known_face_encodings) > 0:
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)

            face_id = None

            # If we found a match
            if True in matches:
                first_match_index = matches.index(True)
                face_id = self.known_face_names[first_match_index]
            else:
                # New face
                self.face_counter += 1
                face_id = f"Person_{self.face_counter}"
                self.known_face_encodings.append(face_encoding)
                self.known_face_names.append(face_id)

            # Save face image
            face_img = frame[top:bottom, left:right]
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            face_img_path = f"{self.output_dir}/{face_id}_{timestamp_str}.jpg"
            cv2.imwrite(face_img_path, face_img)

            # Add to results
            detected_faces.append({
                'timestamp': frame_time,
                'face_id': face_id,
                'location': (top, right, bottom, left),
                'image_path': face_img_path
            })

            # Draw rectangle on frame for visualization
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, face_id, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        return frame, detected_faces