import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
import time
from utils import create_output_folders, timestamp_to_string, generate_report
from activity_detection import ActivityDetector
from gait_analysis import GaitAnalyzer
from face_detector import FaceDetector

from object_detector import ObjectDetector


import torch
import openpyxl

# Set page config
st.set_page_config(
    page_title="Video Analysis System",
    page_icon="🎥",
    layout="wide"
)

# Sidebar
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7e/Video_Camera_Icon.svg/1200px-Video_Camera_Icon.svg.png",
    width=100)
st.sidebar.title("Video Analysis System")
st.sidebar.markdown("Upload a video to analyze for suspicious activities, faces, and gait.")

# Check if MPS (Metal Performance Shaders) is available for M1 Mac acceleration
if torch.backends.mps.is_available():
    st.sidebar.success("🚀 MPS acceleration is available")
    st.sidebar.info(f"Using device: MPS (Apple Silicon)")
else:
    st.sidebar.warning("⚠️ MPS acceleration is not available")
    st.sidebar.info(f"Using device: CPU")

# Create output folders
create_output_folders()

if "report_content" not in st.session_state:
    st.session_state.report_content = ""
    
if "all_object_detections" not in st.session_state:
    st.session_state.all_object_detections = []
    
if "all_face_detections" not in st.session_state:
    st.session_state.all_face_detections = []
    
if "report_path" not in st.session_state:
    st.session_state.report_path = ""

# Main content
st.title("Advanced Post-Event Video Analysis")

# File uploader
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    # Save the uploaded file to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # Get video information
    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    # Display video info
    col1, col2, col3 = st.columns(3)
    col1.metric("FPS", f"{fps:.2f}")
    col2.metric("Duration", f"{duration:.2f}s")
    col3.metric("Total Frames", total_frames)

    # Initialize detection modules
    activity_detector = ActivityDetector()
    gait_analyzer = GaitAnalyzer()
    face_detector = FaceDetector()
    
    object_detector = ObjectDetector()
    
    

    # Analysis options
    st.sidebar.header("Analysis Options")
    detect_faces = st.sidebar.checkbox("Detect Faces", value=True)
    analyze_gait = st.sidebar.checkbox("Analyze Gait", value=True)
    detect_activities = st.sidebar.checkbox("Detect Suspicious Activities", value=True)
    
    evidence_search = st.sidebar.checkbox("Evidence Search", value=True)
    
    

    # Start analysis button
    if st.sidebar.button("Start Analysis"):
        # Create progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Create a placeholder for the video frame
        frame_placeholder = st.empty()

        # Create columns for statistics
        col1, col2, col3, col4 = st.columns(4)
        faces_counter = col1.empty()
        activities_counter = col2.empty()
        
        objects_counter = col3.empty()
        
        
        frame_counter = col4.empty()

        # Variables to store results
        all_face_detections = []
        all_activities = []
        
        all_object_detections = []
        
        

        # Process the video
        video = cv2.VideoCapture(video_path)
        frame_count = 0

        while video.isOpened():
            ret, frame = video.read()
            if not ret:
                break

            # Calculate current time in video
            current_time = frame_count / fps
            current_time_str = timestamp_to_string(current_time)

            # Process frame based on selected options
            processed_frame = frame.copy()

            # Face detection
            if detect_faces:
                processed_frame, faces = face_detector.detect_faces(processed_frame, current_time_str)
                all_face_detections.extend(faces)

            # Gait analysis
            if analyze_gait:
                person_boxes = object_detector.get_person_boxes( processed_frame)
                processed_frame, _ = gait_analyzer.analyze_frame(processed_frame, current_time_str,person_boxes)

            # Activity detection
            if detect_activities:
                processed_frame, activity, confidence, activities = activity_detector.detect_activity(
                    processed_frame, current_time_str)
                all_activities = activities  # This already contains all activities
                
            # Evidence Search
            if evidence_search:
                processed_frame, objects = object_detector.detect_objects(
                    processed_frame,
                    current_time_str
                )

                all_object_detections.extend(objects)
                
                

            # Add timestamp to frame
            cv2.putText(processed_frame, f"Time: {current_time_str}",
                        (10, processed_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

            # Display the processed frame
            frame_placeholder.image(processed_frame, channels="BGR", use_container_width=True)

            # Update counters
            faces_counter.metric("Faces Detected", len(all_face_detections))
            activities_counter.metric("Suspicious Activities", len(all_activities))
            
            objects_counter.metric("Objects Found", len(all_object_detections))
            
            
            frame_counter.metric("Current Frame", f"{frame_count}/{total_frames}")

            # Update progress
            progress = int(100 * frame_count / total_frames)
            progress_bar.progress(progress)
            status_text.text(f"Processing: {progress}% complete")

            frame_count += 1

            # Skip frames for faster processing (adjust as needed)
            if frame_count % 5 != 0:  # Process every 5th frame
                continue

        # Release the video capture object
        video.release()

        # Complete the progress bar
        progress_bar.progress(100)
        status_text.text("Analysis complete!")
        
        
        st.session_state.all_object_detections = all_object_detections
        
        st.session_state.all_face_detections = all_face_detections
        
        

        # Generate report
        st.header("Analysis Results")
        


        
        
        
        

        # Get gait summary
        gait_summary = gait_analyzer.get_gait_summary()

        # Generate comprehensive report
        report_path = generate_report(
            video_path,
            all_face_detections,
            gait_summary,
            all_activities
        )

        # Display report download link
       
        with open(report_path, 'r') as f:
            report_content = f.read()

        st.session_state.report_content = report_content

        st.session_state.report_path = report_path

        xlsx_report_path = report_path.replace('.md', '.xlsx')

       

        # Clean up
        os.unlink(video_path)
        
if st.session_state.report_content:

     st.header("Report")

     st.markdown(st.session_state.report_content)

# ==========================
# Download Reports
# ==========================

if st.session_state.report_path:

    st.subheader("📄 Download Reports")

    report_path = st.session_state.report_path

    with open(report_path, "r") as f:
        report_content = f.read()

    st.download_button(
        label="Download Report (Markdown)",
        data=report_content,
        file_name=os.path.basename(report_path),
        mime="text/markdown"
    )

    xlsx_report_path = report_path.replace(".md", ".xlsx")

    if os.path.exists(xlsx_report_path):

        with open(xlsx_report_path, "rb") as f:
            excel_data = f.read()

        st.download_button(
            label="Download Report (Excel)",
            data=excel_data,
            file_name=os.path.basename(xlsx_report_path),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
       
# Evidence Search
if uploaded_file is not None and len(st.session_state.all_object_detections) > 0:

    st.subheader("🔍 Search Evidence")

    search_query = st.text_input(
        "Search object (car, person, bicycle, truck, backpack...)"
    )

    if search_query:

        matches = []
        seen_timestamps = set()

        for item in st.session_state.all_object_detections:

            if search_query.lower() in item["object"].lower():

                if item["timestamp"] not in seen_timestamps:
                    matches.append(item)
                    seen_timestamps.add(item["timestamp"])

        if matches:

            st.success(f"Found {len(matches)} matches")

            for match in matches:

                st.write(
                    f"Timestamp: {match['timestamp']} | Object: {match['object']} | Confidence: {match['confidence']}"
                )

                if os.path.exists(match["image_path"]):
                    st.image(
                        match["image_path"],
                        width=250
                    )

        else:
            st.warning("No matches found")
            
            
if st.session_state.report_path:

    st.subheader("👤 Search Person")

    person_query = st.text_input(
        "Enter Person ID (e.g. Person_1)"
    )

    if person_query:

        matches = []
        seen_timestamps = set()

        for face in st.session_state.all_face_detections:

            if person_query.lower() == face["face_id"].lower():

                if face["timestamp"] not in seen_timestamps:
                    matches.append(face)
                    seen_timestamps.add(face["timestamp"])

        if matches:

            st.success(f"Found {len(matches)} appearances")

            for match in matches:

                st.write(
                    f"Timestamp: {match['timestamp']} | ID: {match['face_id']}"
                )

                if os.path.exists(match["image_path"]):
                    st.image(
                        match["image_path"],
                        width=250
                    )

        else:
            st.warning("Person not found")
            


if uploaded_file is None:

    st.info("Please upload a video file to begin analysis.")

    st.header("Key Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🔍 Suspicious Activity Recognition")
        st.write("Detects activities like fighting, theft, and vandalism using the UCF Crime dataset.")

    with col2:
        st.subheader("👤 Face Recognition")
        st.write("Identifies individuals in footage and records timestamps when faces are detected.")

    with col3:
        st.subheader("🚶 Gait Analysis")
        st.write("Analyzes walking patterns, step length, shoulder width, and other body parameters.")