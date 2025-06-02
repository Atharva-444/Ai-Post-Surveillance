import os
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50
from datetime import datetime


class ActivityDetector:
    def __init__(self):
        # Initialize model (in a real implementation, you'd use a model trained on UCF Crime dataset)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load a pre-trained ResNet model (for demo purposes)
        self.model = resnet50(pretrained=True)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 13)  # 13 UCF Crime classes
        self.model = self.model.to(self.device)
        self.model.eval()

        # Define transformation
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # UCF Crime dataset classes (simplified list)
        self.classes = [
            'Normal', 'Abuse', 'Arrest', 'Arson', 'Assault',
            'Burglary', 'Explosion', 'Fighting', 'RoadAccidents',
            'Robbery', 'Shooting', 'Stealing', 'Vandalism'
        ]

        # Risk level mapping
        self.risk_levels = {
            'Normal': 'Low',
            'Abuse': 'High',
            'Arrest': 'Medium',
            'Arson': 'High',
            'Assault': 'High',
            'Burglary': 'High',
            'Explosion': 'High',
            'Fighting': 'High',
            'RoadAccidents': 'Medium',
            'Robbery': 'High',
            'Shooting': 'High',
            'Stealing': 'High',
            'Vandalism': 'Medium'
        }

        # Store detected activities
        self.detected_activities = []

        # Create output directory
        self.output_dir = "outputs/suspicious_activities"
        os.makedirs(self.output_dir, exist_ok=True)

    def detect_activity(self, frame, frame_time):
        """
        Detect suspicious activities in a frame

        Args:
            frame: Video frame
            frame_time: Timestamp of the frame

        Returns:
            Class prediction and confidence
        """
        # Transform the frame
        input_tensor = self.transform(frame)
        input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        # In a real implementation, you'd have a proper trained model
        # Here we simulate detection with random predictions
        with torch.no_grad():
            # This is a placeholder. In real implementation, use:
            # outputs = self.model(input_tensor)
            # For demo purposes, we'll just generate random outputs
            outputs = torch.rand(1, len(self.classes))
            outputs = outputs.to(self.device)

            # Make the "Normal" class more likely for demo purposes
            outputs[0][0] *= 3

            # Every 30 frames (approximately 1 second at 30fps),
            # make a suspicious activity more likely
            if np.random.random() < 0.03:  # 3% chance of suspicious activity
                # Pick a random suspicious activity
                suspicious_idx = np.random.randint(1, len(self.classes))
                outputs[0][suspicious_idx] *= 10  # Make it much more likely

        # Get predictions
        _, predicted = torch.max(outputs, 1)
        class_id = predicted.item()
        class_name = self.classes[class_id]

        # Calculate "confidence" (softmax)
        softmax = torch.nn.Softmax(dim=1)
        probabilities = softmax(outputs)
        confidence = probabilities[0][class_id].item()

        # Only record non-normal activities with good confidence
        if class_name != 'Normal' and confidence > 0.7:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            img_path = f"{self.output_dir}/{class_name}_{timestamp_str}.jpg"
            cv2.imwrite(img_path, frame)

            self.detected_activities.append({
                'timestamp': frame_time,
                'activity_type': class_name,
                'risk_level': self.risk_levels[class_name],
                'confidence': confidence,
                'image_path': img_path
            })

        # Draw on frame
        color = (0, 0, 255) if class_name != 'Normal' else (0, 255, 0)
        cv2.putText(frame, f"{class_name}: {confidence:.2f}",
                    (frame.shape[1] - 200, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        if class_name != 'Normal':
            risk_level = self.risk_levels[class_name]
            risk_color = (0, 0, 255) if risk_level == 'High' else (0, 165, 255) if risk_level == 'Medium' else (
            0, 255, 0)
            cv2.putText(frame, f"Risk: {risk_level}",
                        (frame.shape[1] - 200, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, risk_color, 2)

        return frame, class_name, confidence, self.detected_activities