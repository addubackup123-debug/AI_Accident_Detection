from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import defaultdict, deque
from datetime import datetime
import json
import os
from werkzeug.utils import secure_filename
import smtplib
from email.message import EmailMessage
import threading # Required for background emails

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

camera = None
detector_instance = None
current_video_path = None
video_mode = 'live'  

latest_stats = {
    'vehicles': 0,
    'accidents': 0,
    'fps': 0,
    'status': 'Normal',
    'severity': 'Normal',
    'progress': 0,
    'total_frames': 0,
    'current_frame': 0
}
accident_history = deque(maxlen=50)
processing_active = False

class WebAccidentDetector:
    def __init__(self):
        print("🚀 Loading YOLO model...")
        self.model = YOLO('yolov8n.pt') # Change to 'yolov8n_openvino_model/' if you got it working
        
        self.vehicle_tracks = defaultdict(lambda: {
            'positions': [],
            'speeds': [],
            'last_seen': 0
        })
        
        self.speed_threshold = 5
        self.overlap_threshold = 0.3
        
        self.stats = {
            'total_detections': 0,
            'accidents_detected': 0,
            'frame_count': 0,
            'start_time': time.time()
        }
        
        self.reported_pairs = set()
        print("✅ Model loaded successfully!")

    def _send_email_thread(self, accident):
        """Background thread to send email without freezing the video"""
        try:
             
            sender_email = "emergencytest100@gmail.com" 
            password = "ihnk ddge ysok eiuz" 
            receiver_email = "adweith@gmail.com" 
            
            msg = EmailMessage()
            msg['From'] = sender_email
            msg['To'] = receiver_email
            msg['Subject'] = f"🚨 ACCIDENT ALERT - {accident['severity']}"
            
            body = f"""
            AI Accident Detected from Web Dashboard!
            
            Severity: {accident['severity']}
            Time: {accident['timestamp']}
            Date: {accident['date']}
            Confidence: {accident['confidence']:.1f}%
            Vehicles Involved: {len(accident['vehicles'])}
            
            Please check the live system immediately.
            """
            msg.set_content(body)
            
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
                smtp.login(sender_email, password)
                smtp.send_message(msg)
            print("✅ Alert email sent successfully from the web dashboard!")
        except Exception as e:
            print(f"⚠️ Alert sending failed: {e}")
            
    def reset_stats(self):
        self.vehicle_tracks.clear()
        self.reported_pairs.clear() 
        self.stats = {
            'total_detections': 0,
            'accidents_detected': 0,
            'frame_count': 0,
            'start_time': time.time()
        }
    
    def calculate_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def calculate_speed(self, positions):
        if len(positions) < 2:
            return 0
        pos1 = np.array(positions[-1])
        pos2 = np.array(positions[-2])
        return np.linalg.norm(pos1 - pos2)
    
    def classify_severity(self, speed_drop, overlap):
        if speed_drop > 50 and overlap > 0.5:
            return "Critical", (0, 0, 255)
        elif speed_drop > 30 and overlap > 0.3:
            return "Moderate", (0, 165, 255)
        else:
            return "Minor", (0, 255, 255)
    
    def detect_accident(self, detections, frame_count):
        accidents = []
        current_vehicles = []
        
        for detection in detections:
            bbox = detection['bbox']
            track_id = detection['track_id']
            center = detection['center']
            
            self.vehicle_tracks[track_id]['positions'].append(center)
            self.vehicle_tracks[track_id]['last_seen'] = frame_count
            
            if len(self.vehicle_tracks[track_id]['positions']) > 30:
                self.vehicle_tracks[track_id]['positions'].pop(0)
            
            speed = self.calculate_speed(self.vehicle_tracks[track_id]['positions'])
            self.vehicle_tracks[track_id]['speeds'].append(speed)
            
            current_vehicles.append({
                'id': track_id,
                'bbox': bbox,
                'speed': speed,
                'center': center
            })
        
        for i, vehicle1 in enumerate(current_vehicles):
            for vehicle2 in current_vehicles[i+1:]:
                iou = self.calculate_iou(vehicle1['bbox'], vehicle2['bbox'])
                
                stationary1 = vehicle1['speed'] < self.speed_threshold
                stationary2 = vehicle2['speed'] < self.speed_threshold
                
                speed_history1 = self.vehicle_tracks[vehicle1['id']]['speeds']
                speed_history2 = self.vehicle_tracks[vehicle2['id']]['speeds']
                
                avg_speed1 = np.mean(speed_history1[-5:]) if len(speed_history1) > 5 else vehicle1['speed']
                avg_speed2 = np.mean(speed_history2[-5:]) if len(speed_history2) > 5 else vehicle2['speed']
                
                speed_drop = max(avg_speed1 - vehicle1['speed'], avg_speed2 - vehicle2['speed'])
                
                if iou > self.overlap_threshold and (stationary1 or stationary2) and speed_drop > 10:
                    severity, color = self.classify_severity(speed_drop, iou)
                    
                    pair_id = tuple(sorted([vehicle1['id'], vehicle2['id']]))
                    
                    accident = {
                        'vehicles': [vehicle1['id'], vehicle2['id']],
                        'location': 'Main St & 5th Ave',
                        'severity': severity,
                        'confidence': min(iou * 100, 95),
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'date': datetime.now().strftime("%Y-%m-%d"),
                        'color': color,
                        'bboxes': [vehicle1['bbox'], vehicle2['bbox']],
                        'frame_number': frame_count,
                        'is_new': False 
                    }
                    
                    if pair_id not in self.reported_pairs:
                        self.reported_pairs.add(pair_id)
                        self.stats['accidents_detected'] += 1
                        accident['is_new'] = True
                        
                        # 🌟 THIS TRIGGERS THE EMAIL
                        threading.Thread(target=self._send_email_thread, args=(accident,)).start()
                    
                    accidents.append(accident)
        
        return accidents
    
    def process_frame(self, frame):
        global latest_stats
        
        self.stats['frame_count'] += 1
        
        results = self.model.track(frame, persist=True, verbose=False, imgsz=320)
        
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                if cls in [2, 3, 5, 7]:
                    track_id = int(box.id[0]) if box.id is not None else i
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'center': center,
                        'conf': conf,
                        'class': self.model.names[cls],
                        'track_id': track_id
                    })
                    
                    self.stats['total_detections'] += 1
        
        accidents = self.detect_accident(detections, self.stats['frame_count'])
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            is_accident = False
            color = (0, 255, 0)
            
            for acc in accidents:
                if any(np.array_equal(det['bbox'], ab) for acc_bboxes in acc['bboxes'] for ab in acc['bboxes']):
                    is_accident = True
                    color = acc['color']
                    break
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class']} {det['conf']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        for acc in accidents:
            x, y = 50, 100
            cv2.putText(frame, f"ACCIDENT DETECTED - {acc['severity']}!", (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, acc['color'], 3)
            
            if acc['is_new']:
                accident_history.append(acc)
        
        elapsed = time.time() - self.stats['start_time']
        fps = self.stats['frame_count'] / elapsed if elapsed > 0 else 0
        
        latest_stats = {
            'vehicles': len(detections),
            'accidents': self.stats['accidents_detected'],
            'fps': round(fps, 1),
            'status': accidents[0]['severity'] if accidents else 'Normal',
            'severity': accidents[0]['severity'] if accidents else 'Normal',
            'total_detections': self.stats['total_detections'],
            'current_frame': self.stats['frame_count']
        }
        
        frame = self.draw_dashboard(frame, fps, len(detections), accidents)
        
        return frame, detections, accidents
    
    def draw_dashboard(self, frame, fps, vehicle_count, accidents):
        h, w = frame.shape[:2]
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        
        cv2.putText(frame, "AI ACCIDENT DETECTION SYSTEM", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        cv2.circle(frame, (w-40, 35), 10, (0, 0, 255), -1)
        cv2.putText(frame, "LIVE", (w-100, 42),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-60), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, h-30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Vehicles: {vehicle_count}", (180, h-30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Accidents: {self.stats['accidents_detected']}", (380, h-30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
        
        status_text = "ALERT" if accidents else "NORMAL"
        status_color = (0, 0, 255) if accidents else (0, 255, 0)
        cv2.putText(frame, f"Status: {status_text}", (w-250, h-30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        return frame

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_frames():
    global camera, detector_instance, processing_active, latest_stats
    
    if detector_instance is None:
        detector_instance = WebAccidentDetector()
    
    total_frames = 0
    if camera is not None and camera.isOpened():
        total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
        latest_stats['total_frames'] = total_frames
    
    while processing_active and camera is not None and camera.isOpened():
        success, frame = camera.read()
        
        if not success:
            if video_mode == 'upload' and camera is not None:
                camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                detector_instance.reset_stats()
                continue
            else:
                break
        
        if frame is None or frame.size == 0:
            continue
        
        try:
            frame, detections, accidents = detector_instance.process_frame(frame)
            
            if total_frames > 0:
                progress = (latest_stats['current_frame'] / total_frames) * 100
                latest_stats['progress'] = round(progress, 1)
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            continue

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    try:
        return Response(generate_frames(),
                       mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        return "Video feed error", 500

@app.route('/stats')
def get_stats():
    return jsonify(latest_stats)

@app.route('/accidents')
def get_accidents():
    return jsonify(list(accident_history))

@app.route('/start')
def start_detection():
    global camera, processing_active, video_mode, detector_instance
    
    if detector_instance:
        detector_instance.reset_stats()
    
    if camera is None:
        camera = cv2.VideoCapture(0)
    
    video_mode = 'live'
    processing_active = True
    accident_history.clear()
    
    return jsonify({'status': 'started', 'mode': 'webcam'})

@app.route('/stop')
def stop_detection():
    global processing_active, camera
    
    processing_active = False
    
    if camera is not None:
        camera.release()
        camera = None
    
    return jsonify({'status': 'stopped'})

@app.route('/upload', methods=['POST'])
def upload_video():
    global camera, processing_active, current_video_path, video_mode, detector_instance
    
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type.'}), 400
    
    try:
        processing_active = False
        time.sleep(0.5) 
        
        if camera is not None:
            camera.release()
            camera = None
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'Failed to save video file'}), 400
        
        camera = cv2.VideoCapture(filepath)
        
        if not camera.isOpened():
            return jsonify({'error': 'Failed to open video file.'}), 400
        
        ret, test_frame = camera.read()
        if not ret or test_frame is None:
            camera.release()
            camera = None
            return jsonify({'error': 'Cannot read video frames.'}), 400
        
        camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(camera.get(cv2.CAP_PROP_FPS))
        width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        if detector_instance is None:
            detector_instance = WebAccidentDetector()
        else:
            detector_instance.reset_stats()
        
        accident_history.clear()
        
        current_video_path = filepath
        video_mode = 'upload'
        processing_active = True
        
        latest_stats['total_frames'] = total_frames
        latest_stats['progress'] = 0
        latest_stats['current_frame'] = 0
        
        return jsonify({
            'status': 'success',
            'filename': filename,
            'total_frames': total_frames,
            'fps': fps,
            'resolution': f"{width}x{height}",
            'duration': f"{duration:.1f}s"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download_report')
def download_report():
    report = {
        'generated_at': datetime.now().isoformat(),
        'video_mode': video_mode,
        'statistics': {
            'total_vehicles_detected': latest_stats.get('total_detections', 0),
            'total_accidents': latest_stats.get('accidents', 0),
            'average_fps': latest_stats.get('fps', 0)
        },
        'accidents': list(accident_history)
    }
    
    report_path = 'accident_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    return jsonify(report)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)