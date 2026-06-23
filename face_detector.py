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

        # Load known faces from known_faces folder
        known_faces_folder = "known_faces"

        if os.path.exists(known_faces_folder):

            for filename in os.listdir(known_faces_folder):

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue

                img_path = os.path.join(
                    known_faces_folder,
                    filename
                )

                try:
                    image = face_recognition.load_image_file(
                        img_path
                    )

                    encodings = face_recognition.face_encodings(
                        image
                    )

                    if len(encodings) == 0:
                        print(
                            f"No face found in {filename}"
                        )
                        continue

                    self.known_face_encodings.append(
                        encodings[0]
                    )

                    self.known_face_names.append(
                        os.path.splitext(filename)[0]
                    )

                except Exception as e:
                    print(
                        f"Error loading {filename}: {e}"
                    )

        print(
            "Loaded known faces:",
            self.known_face_names
        )

    def detect_faces(self, frame, frame_time):
        """
        Detect faces in a frame and record timestamps

        Args:
            frame: Video frame
            frame_time: Timestamp of the frame

        Returns:
            frame, detected_faces
        """

        # Resize frame for faster processing
        small_frame = cv2.resize(
            frame,
            (0, 0),
            fx=0.25,
            fy=0.25
        )

        rgb_small_frame = cv2.cvtColor(
            small_frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect faces
        face_locations = face_recognition.face_locations(
            rgb_small_frame
        )

        face_encodings = face_recognition.face_encodings(
            rgb_small_frame,
            face_locations
        )

        detected_faces = []

        for (top, right, bottom, left), face_encoding in zip(
            face_locations,
            face_encodings
        ):

            # Scale coordinates back
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            face_id = None

            # Match against known faces
            if len(self.known_face_encodings) > 0:

                face_distances = (
                    face_recognition.face_distance(
                        self.known_face_encodings,
                        face_encoding
                    )
                )

                best_match_index = np.argmin(
                    face_distances
                )

                if face_distances[
                    best_match_index
                ] < 0.50:

                    face_id = self.known_face_names[
                        best_match_index
                    ]

            # Unknown face
            if face_id is None:

                self.face_counter += 1

                face_id = (
                    f"Person_{self.face_counter}"
                )

                self.known_face_encodings.append(
                    face_encoding
                )

                self.known_face_names.append(
                    face_id
                )

            # Save face image
            face_img = frame[
                top:bottom,
                left:right
            ]

            timestamp_str = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            face_img_path = (
                f"{self.output_dir}/"
                f"{face_id}_{timestamp_str}.jpg"
            )

            if face_img.size > 0:
                cv2.imwrite(
                    face_img_path,
                    face_img
                )

            detected_faces.append({
                "timestamp": frame_time,
                "face_id": face_id,
                "location": (
                    top,
                    right,
                    bottom,
                    left
                ),
                "image_path": face_img_path
            })

            # Draw box
            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                face_id,
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

        return frame, detected_faces