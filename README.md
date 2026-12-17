Installation & Usage
Install dependencies:
pip install opencv-python mediapipe numpy streamlit pandas openpyxl
Generate the ArUco part marker (optional for dynamic tracking):
python generate_marker.py
Start the Assembly Station QC Detector:
python qc_detector.py
Enter Operator ID, Name, and Shift in the login prompt.
Press M to toggle between ArUco Dynamic Mode and Fixed Screen Zones.
Press R to reset for the next vehicle part; press Q to exit.
Launch the Supervisor Dashboard:
streamlit run dashboard.py