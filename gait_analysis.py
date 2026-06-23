import cv2
import mediapipe as mp
import numpy as np
import math
import os
from datetime import datetime


class GaitAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Store person data
        self.person_data = {}
        self.output_dir = "outputs/gait"
        os.makedirs(self.output_dir, exist_ok=True)

    def analyze_frame(self, frame, frame_time, person_boxes):
        """
        Analyze pose and gait in a single frame

        Args:
            frame: Video frame
            frame_time: Timestamp of the frame

        Returns:
            Frame with annotations, gait data
        """
        annotated_frame = frame.copy()
        
        for idx, (x1, y1, x2, y2) in enumerate(person_boxes):

            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size == 0:
                continue

            crop_rgb = cv2.cvtColor( person_crop,cv2.COLOR_BGR2RGB)

            results = self.pose.process(crop_rgb)

            if not results.pose_landmarks:

           
                print(f"No pose detected for Person_{idx+1}")
                continue

            landmarks = results.pose_landmarks.landmark

            # Extract key measurements
            landmarks = results.pose_landmarks.landmark

            # Calculate height if possible (using head to heel distance)
            if (landmarks[self.mp_pose.PoseLandmark.NOSE].visibility > 0.5 and
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL].visibility > 0.5):

                nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
                right_heel = landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL]

                height_pixels = math.sqrt(
                    (nose.x - right_heel.x) ** 2 +
                    (nose.y - right_heel.y) ** 2
                ) * person_crop.shape[0]

                # Rough conversion to cm (this is approximate)
                height_cm = height_pixels * 1.8  # Approximation
            else:
                height_cm = None

            # Calculate shoulder width
            if (landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].visibility > 0.5 and
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].visibility > 0.5):

                left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
                right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]

                shoulder_width = math.sqrt(
                    (left_shoulder.x - right_shoulder.x) ** 2 +
                    (left_shoulder.y - right_shoulder.y) ** 2
                ) * person_crop.shape[1]

                # Convert to cm (approximate)
                shoulder_width_cm = shoulder_width * 0.5  # Approximation
            else:
                shoulder_width_cm = None

            # Calculate step length
            if (landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE].visibility > 0.5 and
                    landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE].visibility > 0.5):

                left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE]
                right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE]

                step_length = math.sqrt(
                    (left_ankle.x - right_ankle.x) ** 2 +
                    (left_ankle.y - right_ankle.y) ** 2
                ) * person_crop.shape[1]

                # Convert to cm (approximate)
                step_length_cm = step_length * 0.5  # Approximation
            else:
                step_length_cm = None

            # Store data for this person using a simple ID based on position
            # In a real implementation, you'd correlate this with face recognition
            person_id = f"Person_{idx + 1}"
            gait_img_path = f"{self.output_dir}/{person_id}.jpg"

            if not os.path.exists(gait_img_path):
                cv2.imwrite(gait_img_path, person_crop)
            cv2.rectangle( annotated_frame,(x1, y1),(x2, y2),(0, 255, 0),2)

            cv2.putText(
            annotated_frame,person_id,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0, 255, 0),2
            )
            if person_id not in self.person_data:
                self.person_data[person_id] = {
                    'heights': [],
                    'shoulder_widths': [],
                    'step_lengths': [],
                    'timestamps': [],
                    'image_path': gait_img_path
                }

            if height_cm:
                self.person_data[person_id]['heights'].append(height_cm)
            if shoulder_width_cm:
                self.person_data[person_id]['shoulder_widths'].append(shoulder_width_cm)
            if step_length_cm:
                self.person_data[person_id]['step_lengths'].append(step_length_cm)

            self.person_data[person_id]['timestamps'].append(frame_time)

            # Add text annotations to the frame
            info_text = f"Height: {height_cm:.1f}cm" if height_cm else "Height: N/A"
            cv2.putText(annotated_frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            info_text = f"Shoulder width: {shoulder_width_cm:.1f}cm" if shoulder_width_cm else "Shoulder width: N/A"
            cv2.putText(annotated_frame, info_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            info_text = f"Step length: {step_length_cm:.1f}cm" if step_length_cm else "Step length: N/A"
            cv2.putText(annotated_frame, info_text, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Save a visualization
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            img_path = f"{self.output_dir}/gait_{person_id}_{timestamp_str}.jpg"
            cv2.imwrite(img_path, annotated_frame)

        return annotated_frame, self.person_data

    def get_gait_summary(self):
        """Get summary statistics for each person's gait"""
        summary = []

        for person_id, data in self.person_data.items():
            # Calculate averages
            avg_height = np.mean(data['heights']) if data['heights'] else None
            avg_shoulder_width = np.mean(data['shoulder_widths']) if data['shoulder_widths'] else None
            avg_step_length = np.mean(data['step_lengths']) if data['step_lengths'] else None

            # Calculate additional metrics (arm swing, symmetry, etc.)
            # This is simplified - in a real system you'd calculate more sophisticated metrics
            metrics = {
                'walking_speed': 'Normal',  # Placeholder - would be calculated from frames
                'symmetry': 'Normal',  # Placeholder - would analyze left vs right
            }

            summary.append({
                'person_id': person_id,
                'height': f"{avg_height:.1f} cm" if avg_height else "Unknown",
                'shoulder_width': f"{avg_shoulder_width:.1f} cm" if avg_shoulder_width else "Unknown",
                'step_length': f"{avg_step_length:.1f} cm" if avg_step_length else "Unknown",
                'image_path': data['image_path'],
                'metrics': metrics
            })

        return summary