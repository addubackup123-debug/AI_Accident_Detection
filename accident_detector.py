import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import defaultdict
import smtplib
from email.message import EmailMessage
from datetime import datetime
import json
import threading # 🌟 NEW: Required for background emails

class AccidentDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """Initialize the accident detection system"""
        print("🚀 Initializing Accident Detection System...")
        
        # Load YOLO model 
        # 🌟 NEW: Force it to use a lower resolution for better performance on Integrated Graphics
        self.model = YOLO(model_path)
        
        # Tracking data
        self.vehicle_tracks = defaultdict(lambda: {
            'positions': [],
            'speeds': [],
            'last_seen': 0
        })
        
        # Detection parameters
        self.speed_threshold = 5  
        self.overlap_threshold = 0.3  
        self.stationary_frames = 10  
        
        # 🌟 NEW: Confidence Filter & Cooldown Variables
        self.candidate_accidents = defaultdict(int) # Tracks how many frames a crash is seen
        self.required_frames = 5 # Accident must be visible for 5 frames to be "confirmed"
        self.last_alert_time = 0
        self.cooldown_seconds = 60 # Wait 60 seconds before sending another email
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'accidents_detected': 0,
            'false_positives': 0,
            'start_time': time.time()
        }
        
        self.accident_log = []
        print("✅ System initialized successfully!")
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union between two boxes"""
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
        """Calculate speed from position history"""
        if len(positions) < 2:
            return 0
        
        pos1 = np.array(positions[-1])
        pos2 = np.array(positions[-2])
        return np.linalg.norm(pos1 - pos2)
    
    def classify_severity(self, speed_drop, overlap, num_vehicles):
        """Classify accident severity"""
        if speed_drop > 50 and overlap > 0.5 and num_vehicles > 2:
            return "Critical", (0, 0, 255)  
        elif speed_drop > 30 and overlap > 0.3:
            return "Moderate", (0, 165, 255)  
        else:
            return "Minor", (0, 255, 255)  
    
    def detect_accident(self, detections, frame_count):
        """Main accident detection logic"""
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
                
                # 🌟 NEW: Create a unique ID for this pair of vehicles
                pair_id = tuple(sorted([vehicle1['id'], vehicle2['id']]))

                if iou > self.overlap_threshold and (stationary1 or stationary2) and speed_drop > 10:
                    # 🌟 NEW: Increment the verification counter
                    self.candidate_accidents[pair_id] += 1
                    
                    # 🌟 NEW: Only trigger if we have seen it for X consecutive frames
                    if self.candidate_accidents[pair_id] >= self.required_frames:
                        severity, color = self.classify_severity(speed_drop, iou, 2)
                        
                        accident = {
                            'vehicles': [vehicle1['id'], vehicle2['id']],
                            'location': vehicle1['center'],
                            'severity': severity,
                            'confidence': min(iou * 100, 95),
                            'timestamp': datetime.now().strftime("%H:%M:%S"),
                            'color': color,
                            'bboxes': [vehicle1['bbox'], vehicle2['bbox']]
                        }
                        
                        accidents.append(accident)
                        # We only count it as a new stat if it's the first time we confirmed it
                        if self.candidate_accidents[pair_id] == self.required_frames:
                            self.stats['accidents_detected'] += 1
                else:
                    # Reset if they aren't crashing anymore
                    self.candidate_accidents[pair_id] = 0
        
        return accidents
    
    # 🌟 NEW: Background thread function for sending emails
    def _send_email_thread(self, accident):
        try:
            sender_email = "emergencytest100@gmail.com"
            password = "your-16-char-app-password" # UPDATE THIS
            receiver_email = "your-personal-email@gmail.com" # UPDATE THIS
            
            msg = EmailMessage()
            msg['From'] = sender_email
            msg['To'] = receiver_email
            msg['Subject'] = f"🚨 ACCIDENT ALERT - {accident['severity']}"
            
            body = f"""
            AI Accident Detected!
            
            Severity: {accident['severity']}
            Time: {accident['timestamp']}
            Confidence: {accident['confidence']:.1f}%
            Vehicles Involved: {len(accident['vehicles'])}
            
            Please check the dashboard immediately.
            """
            msg.set_content(body)
            
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
                smtp.login(sender_email, password)
                smtp.send_message(msg)
            print("✅ Alert email sent successfully in the background!")
        except Exception as e:
            print(f"⚠️ Alert sending failed: {e}")

    def send_alert(self, accident):
        """Send email/SMS alert with a cooldown timer"""
        current_time = time.time()
        
        # 🌟 NEW: Check if the cooldown period has passed
        if current_time - self.last_alert_time > self.cooldown_seconds:
            print(f"\n🚨 NEW ACCIDENT ALERT INITIATED!")
            self.last_alert_time = current_time # Reset the timer
            self.accident_log.append(accident)
            
            # 🌟 NEW: Start the email in a separate thread so the video doesn't freeze
            threading.Thread(target=self._send_email_thread, args=(accident,)).start()
        else:
            # Silently log it, but don't spam emails
            pass
    
    def draw_detections(self, frame, detections, accidents):
        # [Keeping your exact original drawing code]
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            is_accident = False
            for acc in accidents:
                if any(np.array_equal(bbox, ab) for ab in acc['bboxes']):
                    is_accident = True
                    color = acc['color']
                    break
            if not is_accident:
                color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class']} {det['conf']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        for acc in accidents:
            x, y = map(int, acc['location'])
            cv2.putText(frame, f"ACCIDENT - {acc['severity']}", (x-50, y-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, acc['color'], 2)
            cv2.circle(frame, (x, y), 10, acc['color'], -1)
        return frame
    
    def draw_dashboard(self, frame, fps, vehicle_count, accidents):
        # [Keeping your exact original dashboard code]
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 180), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        cv2.putText(frame, "AI Accident Detection System", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Accidents Detected: {self.stats['accidents_detected']}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if accidents:
            status = f"ALERT: {accidents[0]['severity']}"
            color = accidents[0]['color']
        else:
            status = "Status: Normal"
            color = (0, 255, 0)
        cv2.putText(frame, status, (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        return frame
    
    def process_video(self, video_path, output_path=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Error: Could not open video file")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"📹 Processing video: {width}x{height} @ {fps}fps")
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        fps_counter = 0
        fps_start = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 🌟 NEW: Resize the frame to speed up integrated graphics
            frame = cv2.resize(frame, (640, 480))
            
            frame_count += 1
            fps_counter += 1
            
            # 🌟 NEW: Added imgsz=640 to force a smaller processing size
            results = self.model.track(frame, persist=True, verbose=False, imgsz=640)
            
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
            
            accidents = self.detect_accident(detections, frame_count)
            
            for accident in accidents:
                self.send_alert(accident)
            
            frame = self.draw_detections(frame, detections, accidents)
            
            if time.time() - fps_start > 1:
                current_fps = fps_counter / (time.time() - fps_start)
                fps_counter = 0
                fps_start = time.time()
            else:
                current_fps = fps
            
            frame = self.draw_dashboard(frame, current_fps, len(detections), accidents)
            cv2.imshow('Accident Detection System', frame)
            
            if output_path:
                out.write(frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
        self.print_statistics()
    
    def print_statistics(self):
        # [Keeping your exact original stats print code]
        runtime = time.time() - self.stats['start_time']
        print("\n" + "="*50)
        print("📊 FINAL STATISTICS")
        print("="*50)
        print(f"Runtime: {runtime:.1f} seconds")
        print(f"Total Detections: {self.stats['total_detections']}")
        print(f"Accidents Detected: {self.stats['accidents_detected']}")
        print(f"Average FPS: {self.stats['total_detections']/runtime if runtime > 0 else 0:.1f}")
        print("="*50)
        if self.accident_log:
            with open('accident_log.json', 'w') as f:
                json.dump(self.accident_log, f, indent=2, default=str)
            print("💾 Accident log saved to 'accident_log.json'")

def main():
    print("""
    ╔══════════════════════════════════════════════╗
    ║   AI-Powered Accident Detection System      ║
    ║   Final Year Project Implementation         ║
    ╚══════════════════════════════════════════════╝
    """)
    detector = AccidentDetector(model_path='yolov8n.pt')
    video_path = input("Enter video file path (or 'demo' for webcam): ").strip()
    
    if video_path.lower() == 'demo':
        print("🎥 Using webcam for demo...")
        detector.process_video(0)  
    else:
        output_path = input("Save output video? (y/n): ").strip().lower()
        if output_path == 'y':
            output_path = 'output_accident_detection.mp4'
        else:
            output_path = None
        detector.process_video(video_path, output_path)
    print("\n✅ Processing complete!")

if __name__ == "__main__":
    main()