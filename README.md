 AI Accident Detection System

A real-time computer vision system that detects vehicle collisions using deep learning and automated emergency alerts.

## ✨ Key Features
* **YOLOv8 Detection:** Real-time vehicle tracking and classification.
* **Collision Logic:** Uses IoU (Intersection over Union) and sudden speed-drop analysis to confirm accidents.
* **Web Dashboard:** Interactive Flask UI for video uploads and live monitoring.
* **Instant Alerts:** Background threading sends email notifications with severity classification.

## 🛠️ Tech Stack
* **AI:** Ultralytics YOLOv8, OpenCV, NumPy
* **Backend:** Python, Flask
* **Communication:** SMTP for automated email alerts

## 🚀 How to Run
1. Install dependencies: `pip install ultralytics flask opencv-python`
2. Start the server: `python app.py`
3. Visit `http://127.0.0.1:7860`