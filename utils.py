import os
import time
from datetime import datetime

import pandas as pd


def create_output_folders():
    """Create necessary folders for outputs"""
    folders = ['outputs', 'outputs/faces', 'outputs/suspicious_activities', 'outputs/gait']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    return "Output folders created successfully!"


def timestamp_to_string(timestamp):
    """Convert timestamp to formatted string"""
    return time.strftime('%H:%M:%S', time.gmtime(timestamp))


def generate_report(video_path, faces_data, gait_data, activity_data):
    """Generate a comprehensive report with all detected events"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"outputs/report_{timestamp}.md"

    with open(report_path, 'w') as f:
        # Header
        f.write("# Video Analysis Report\n\n")
        f.write(f"**Video:** {os.path.basename(video_path)}\n")
        f.write(f"**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Face Recognition Section
        f.write("## Face Recognition Results\n\n")
        if len(faces_data) > 0:
            f.write("| Time | Face ID | Image |\n")
            f.write("|------|---------|-------|\n")
            for face in faces_data:
                f.write(f"| {face['timestamp']} | {face['face_id']} | ![Face](file://{face['image_path']}) |\n")
        else:
            f.write("No faces detected in the video.\n\n")

        # Gait Analysis Section
        f.write("\n## Gait Analysis Results\n\n")
        if len(gait_data) > 0:
            f.write("| Person ID | Image | Average Step Length | Height | Shoulder Width | Additional Metrics |\n")
            f.write("|-----------|-------|---------------------|--------|---------------|-------------------|\n")
            for person in gait_data:
                metrics = ', '.join([f"{k}: {v}" for k, v in person['metrics'].items()])
                f.write(
                    f"| {person['person_id']} |![Person](file://{person['image_path']}) | {person['step_length']} | {person['height']} | {person['shoulder_width']} | {metrics} |\n")
        else:
            f.write("No gait analysis data available.\n\n")

        # Suspicious Activity Section
        f.write("\n## Suspicious Activity Detection\n\n")
        if len(activity_data) > 0:
            f.write("| Time | Activity | Risk Level | Screenshot |\n")
            f.write("|------|----------|------------|------------|\n")
            for activity in activity_data:
                f.write(
                    f"| {activity['timestamp']} | {activity['activity_type']} | {activity['risk_level']} | ![Activity](file://{activity['image_path']}) |\n")
        else:
            f.write("No suspicious activities detected.\n\n")

    # Also create a CSV version for easier data handling
    df_faces = pd.DataFrame(faces_data)
    df_gait = pd.DataFrame(gait_data)
    df_activity = pd.DataFrame(activity_data)

    csv_path = f"outputs/report_{timestamp}.csv"

    # Save each dataframe to separate sheets in an Excel file
    with pd.ExcelWriter(f"outputs/report_{timestamp}.xlsx") as writer:
        if not df_faces.empty:
            df_faces.to_excel(writer, sheet_name='Faces')
        if not df_gait.empty:
            df_gait.to_excel(writer, sheet_name='Gait')
        if not df_activity.empty:
            df_activity.to_excel(writer, sheet_name='Activities')

    return report_path