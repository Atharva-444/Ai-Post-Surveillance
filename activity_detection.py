import os
import cv2
import numpy as np
from datetime import datetime

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout


class ActivityDetector:
    def __init__(self):

        print("Loading Theft Detection Model...")

        base_model = ResNet50(
            weights=None,
            include_top=False,
            input_shape=(224, 224, 3)
        )

        base_model.trainable = True

        for layer in base_model.layers[:-30]:
            layer.trainable = False

        self.model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid")
        ])

        self.model.load_weights(
            "theft_weights.weights.h5"
        )

        self.classes = [
            "Normal",
            "Theft"
        ]

        self.risk_levels = {
            "Normal": "Low",
            "Theft": "High"
        }

        self.detected_activities = []

        # Used to avoid saving the same theft event repeatedly
        self.theft_active = False

        self.output_dir = "outputs/suspicious_activities"
        os.makedirs(self.output_dir, exist_ok=True)

        print("Model Loaded Successfully")

    def detect_activity(self, frame, frame_time):

        # Preprocess frame
        img = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        img = cv2.resize(
            img,
            (224, 224)
        )

        img = img.astype("float32") / 255.0

        img = np.expand_dims(
            img,
            axis=0
        )

        # Predict
        prediction = self.model.predict(
            img,
            verbose=0
        )[0][0]

        if prediction > 0.5:
            class_name = "Theft"
            confidence = float(prediction)
        else:
            class_name = "Normal"
            confidence = float(1 - prediction)

        # Save only when a NEW theft event starts
        if class_name == "Theft" and confidence > 0.70:

            if not self.theft_active:

                self.theft_active = True

                timestamp_str = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                img_path = os.path.join(
                    self.output_dir,
                    f"Theft_{timestamp_str}.jpg"
                )

                cv2.imwrite(
                    img_path,
                    frame
                )

                self.detected_activities.append({
                    "timestamp": frame_time,
                    "activity_type": "Theft",
                    "risk_level": "High",
                    "confidence": round(confidence, 2),
                    "image_path": img_path
                })

        else:
            self.theft_active = False

        # Draw result on frame
        color = (
            (0, 0, 255)
            if class_name == "Theft"
            else (0, 255, 0)
        )

        cv2.putText(
            frame,
            f"{class_name}: {confidence:.2f}",
            (frame.shape[1] - 250, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        if class_name == "Theft":

            cv2.putText(
                frame,
                "Risk: HIGH",
                (frame.shape[1] - 250, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        return (
            frame,
            class_name,
            confidence,
            self.detected_activities
        )