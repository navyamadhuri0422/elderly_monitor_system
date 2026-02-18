"""
Video-Based Real-Time Elderly Activity Monitoring
Uses skeleton extraction from video and skeleton-based GCN model
Designed for real-time video/camera input
"""

import cv2
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Tuple
import warnings
import sys
import time
warnings.filterwarnings('ignore')

print("=" * 80)
print("VIDEO-BASED REAL-TIME ELDERLY ACTIVITY MONITORING")
print("=" * 80)

# Import components
try:
    from skeleton_extractor import SkeletonExtractor
    from skeleton_model_wrapper import SkeletonModelWrapper
    from personalized_monitor import UserProfile, AlertSystem, PersonalizationEngine
    COMPONENTS_AVAILABLE = True
except ImportError as e:
    print(f"[ERROR] Missing component: {e}")
    COMPONENTS_AVAILABLE = False


class VideoBasedMonitor:
    """
    Real-time monitoring using video-based skeleton detection.
    Uses MediaPipe for skeleton extraction and GCN model for activity recognition.
    """
    
    def __init__(
        self,
        user_profile: UserProfile,
        skeleton_model_path: Optional[str] = None,
        camera_id: int = 0,
        sequence_length: int = 300  # Frames needed for skeleton model
    ):
        """
        Initialize video-based monitor.
        
        Args:
            user_profile: User profile
            skeleton_model_path: Path to pretrained skeleton GCN model (.pth)
            camera_id: Camera device ID (0 for default webcam)
            sequence_length: Number of frames for skeleton sequence (default 300)
        """
        self.user_profile = user_profile
        self.camera_id = camera_id
        self.sequence_length = sequence_length
        self.personalization_engine = PersonalizationEngine(user_profile)
        
        print(f"\nUser: {user_profile.user_id} (Age: {user_profile.age})")
        print(f"Loaded Profile: {len(user_profile.activity_patterns)} learned activities")
        
        # Initialize skeleton extractor (optional - motion detection will work without it)
        print("\n[*] Initializing skeleton extractor...")
        self.skeleton_extractor = None
        try:
            self.skeleton_extractor = SkeletonExtractor()
            if self.skeleton_extractor.is_available():
                print("[OK] Skeleton extractor ready (MediaPipe)")
            else:
                print("[NOTE] MediaPipe not available - motion detection only mode")
                print("[NOTE] Install MediaPipe for activity recognition: pip install mediapipe")
        except Exception as e:
            print(f"[NOTE] Skeleton extractor unavailable: {e}")
            print("[NOTE] Continuing with motion detection only...")
        
        # Initialize skeleton model
        print("\n[*] Initializing skeleton-based GCN model...")
        try:
            self.skeleton_model = SkeletonModelWrapper(model_path=skeleton_model_path)
            if self.skeleton_model.is_available():
                print("[OK] Skeleton model ready")
            else:
                print("[NOTE] Skeleton model using heuristics (no .pth file)")
        except Exception as e:
            print(f"[NOTE] Skeleton model initialization: {e}")
        
        # Initialize alert system
        from personalized_monitor import AlertSystem
        self.alert_system = AlertSystem(user_profile)
        
        # Camera setup
        print("\n[*] Opening camera...")
        self.camera = cv2.VideoCapture(camera_id)
        if not self.camera.isOpened():
            print(f"[ERROR] Cannot open camera {camera_id}")
            sys.exit(1)
        
        # Set camera properties
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        print("[OK] Camera opened")
        
        # Initialize motion detection (background subtraction)
        print("\n[*] Initializing motion detection...")
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True
        )
        self.motion_detection_enabled = True
        self.motion_threshold = 500  # Minimum pixels for motion detection
        self.motion_history = []  # Track motion over time
        self.last_motion_time = None
        self.stillness_start_time = None
        self.stillness_threshold = timedelta(seconds=30)  # Alert after 30s of no motion
        self.last_motion_centroid = None
        self.motion_speed_history = []
        print("[OK] Motion detection ready")
        
        # Skeleton sequence buffer
        self.skeleton_sequence = []
        self.frame_count = 0
        self.prediction_count = 0
        self.detection_history = []
        self.alert_history = []
        self.motion_alerts = []
        
        print("\n" + "=" * 80)
        print("VIDEO-BASED MONITORING READY")
        print("=" * 80)
        print("\nComponents:")
        if self.skeleton_extractor and self.skeleton_extractor.is_available():
            print("  [OK] Skeleton extraction: MediaPipe")
            print(f"  [OK] Skeleton model: {'Available' if self.skeleton_model.is_available() else 'Heuristics'}")
        else:
            print("  [NOTE] Skeleton extraction: Disabled (MediaPipe not available)")
            print("  [NOTE] Running in motion detection only mode")
        print("  [OK] Motion detection: Background Subtraction (MOG2)")
        print("  [OK] Alert system: Ready")
        print("  [OK] Camera: Ready")
        print()
    
    def detect_motion(self, frame: np.ndarray) -> Dict:
        """
        Detect motion in frame using background subtraction.
        
        Args:
            frame: Video frame (BGR format)
        
        Returns:
            Dictionary with motion information
        """
        current_time = datetime.now()
        
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Apply morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Calculate motion statistics
        motion_pixels = cv2.countNonZero(fg_mask)
        has_motion = motion_pixels > self.motion_threshold
        
        # Calculate motion centroid (center of motion)
        motion_centroid = None
        motion_area = 0
        motion_bbox = None
        
        if has_motion:
            # Find contours of moving objects
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # Get largest contour (main moving object)
                largest_contour = max(contours, key=cv2.contourArea)
                motion_area = cv2.contourArea(largest_contour)
                
                # Calculate centroid
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    motion_centroid = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
                
                # Get bounding box
                motion_bbox = cv2.boundingRect(largest_contour)
        
        # Calculate motion speed (if centroid available)
        motion_speed = 0.0
        if has_motion and motion_centroid and self.last_motion_centroid:
            # Euclidean distance between centroids
            dx = motion_centroid[0] - self.last_motion_centroid[0]
            dy = motion_centroid[1] - self.last_motion_centroid[1]
            motion_speed = np.sqrt(dx*dx + dy*dy)
            self.motion_speed_history.append(motion_speed)
            # Keep only last 30 speed measurements
            if len(self.motion_speed_history) > 30:
                self.motion_speed_history.pop(0)
        
        # Update motion history
        motion_data = {
            'timestamp': current_time,
            'has_motion': has_motion,
            'motion_pixels': motion_pixels,
            'motion_area': motion_area,
            'motion_centroid': motion_centroid,
            'motion_speed': motion_speed,
            'motion_bbox': motion_bbox
        }
        self.motion_history.append(motion_data)
        # Keep only last 100 motion records
        if len(self.motion_history) > 100:
            self.motion_history.pop(0)
        
        # Update timestamps
        if has_motion:
            self.last_motion_time = current_time
            self.stillness_start_time = None
            self.last_motion_centroid = motion_centroid
        else:
            if self.last_motion_time is None:
                self.stillness_start_time = current_time
            elif self.stillness_start_time is None:
                self.stillness_start_time = self.last_motion_time
        
        # Calculate average motion speed
        avg_speed = np.mean(self.motion_speed_history) if self.motion_speed_history else 0.0
        max_speed = np.max(self.motion_speed_history) if self.motion_speed_history else 0.0
        
        # Detect motion anomalies
        anomalies = self._detect_motion_anomalies(motion_data, avg_speed, max_speed, current_time)
        
        return {
            'has_motion': has_motion,
            'motion_pixels': motion_pixels,
            'motion_area': motion_area,
            'motion_centroid': motion_centroid,
            'motion_speed': motion_speed,
            'avg_speed': avg_speed,
            'max_speed': max_speed,
            'motion_bbox': motion_bbox,
            'fg_mask': fg_mask,
            'anomalies': anomalies,
            'stillness_duration': (current_time - self.stillness_start_time).total_seconds() if self.stillness_start_time else 0.0
        }
    
    def _detect_motion_anomalies(
        self, 
        motion_data: Dict, 
        avg_speed: float, 
        max_speed: float,
        current_time: datetime
    ) -> List[Dict]:
        """
        Detect unusual motion patterns.
        
        Returns:
            List of detected anomalies
        """
        anomalies = []
        
        # 1. Extended stillness detection
        if self.stillness_start_time:
            stillness_duration = (current_time - self.stillness_start_time).total_seconds()
            if stillness_duration > self.stillness_threshold.total_seconds():
                anomalies.append({
                    'type': 'EXTENDED_STILLNESS',
                    'severity': 'HIGH',
                    'duration': stillness_duration,
                    'message': f'No motion detected for {stillness_duration:.1f} seconds'
                })
        
        # 2. Rapid/sudden movement detection
        if motion_data['has_motion'] and len(self.motion_speed_history) >= 5:
            recent_speeds = self.motion_speed_history[-5:]
            if max_speed > 0 and avg_speed > 0:
                speed_ratio = max_speed / (avg_speed + 1e-6)  # Avoid division by zero
                if speed_ratio > 3.0:  # Sudden 3x speed increase
                    anomalies.append({
                        'type': 'RAPID_MOVEMENT',
                        'severity': 'MEDIUM',
                        'speed': motion_data['motion_speed'],
                        'avg_speed': avg_speed,
                        'message': f'Rapid movement detected: {motion_data["motion_speed"]:.1f} pixels/frame (avg: {avg_speed:.1f})'
                    })
        
        # 3. Unusual motion area (too large or too small)
        if motion_data['has_motion'] and motion_data['motion_area'] > 0:
            # Large motion area might indicate fall or unusual position
            frame_area = 640 * 480  # Assuming frame size
            motion_ratio = motion_data['motion_area'] / frame_area
            if motion_ratio > 0.4:  # More than 40% of frame
                anomalies.append({
                    'type': 'LARGE_MOTION_AREA',
                    'severity': 'MEDIUM',
                    'ratio': motion_ratio,
                    'message': f'Unusually large motion area: {motion_ratio:.1%} of frame'
                })
        
        # 4. Erratic motion pattern
        if len(self.motion_speed_history) >= 10:
            speeds = np.array(self.motion_speed_history[-10:])
            speed_variance = np.var(speeds)
            if speed_variance > 500:  # High variance indicates erratic motion
                anomalies.append({
                    'type': 'ERRATIC_MOTION',
                    'severity': 'MEDIUM',
                    'variance': speed_variance,
                    'message': f'Erratic motion pattern detected (variance: {speed_variance:.1f})'
                })
        
        return anomalies
    
    def process_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Process single video frame.
        Extracts skeleton and builds sequence for model prediction.
        
        Args:
            frame: Video frame (BGR format)
        
        Returns:
            Detection result or None
        """
        self.frame_count += 1
        
        # Check if skeleton extractor is available
        if not self.skeleton_extractor or not self.skeleton_extractor.is_available():
            return None
        
        # Extract skeleton from frame
        skeleton_result = self.skeleton_extractor.extract_skeleton(frame)
        
        if skeleton_result and skeleton_result['has_person']:
            # Add to sequence buffer
            skeleton = skeleton_result['skeleton']  # (25, 3) array
            self.skeleton_sequence.append(skeleton)
            
            # Keep sequence within length limit
            if len(self.skeleton_sequence) > self.sequence_length:
                self.skeleton_sequence.pop(0)
            
            # Make prediction when we have enough frames
            if len(self.skeleton_sequence) >= 10:  # Minimum frames for prediction
                # Convert sequence to numpy array: (T, 25, 3)
                sequence_array = np.array(self.skeleton_sequence)
                
                # If sequence is shorter than required, pad with last frame
                if len(sequence_array) < self.sequence_length:
                    padding = np.repeat(sequence_array[-1:], self.sequence_length - len(sequence_array), axis=0)
                    sequence_array = np.vstack([sequence_array, padding])
                elif len(sequence_array) > self.sequence_length:
                    # Sample evenly if too long
                    indices = np.linspace(0, len(sequence_array) - 1, self.sequence_length, dtype=int)
                    sequence_array = sequence_array[indices]
                
                # Predict using skeleton model
                result = self.skeleton_model.predict(sequence_array)
                
                if result:
                    # Get prediction
                    activity = result.get('activity', 'UNKNOWN')
                    confidence = result.get('confidence', 0.0)
                    
                    # Calculate anomaly score from motion if available
                    anomaly_score = 0.0
                    motion_anomalies = []
                    if hasattr(self, 'motion_history') and self.motion_history:
                        # Use recent motion anomalies to influence anomaly score
                        recent_motions = self.motion_history[-5:]
                        if any(m.get('anomalies') for m in recent_motions):
                            anomaly_score = 0.6  # Moderate anomaly if motion issues detected
                    
                    # Check for time-based anomaly
                    timestamp = datetime.now()
                    time_anomaly = self.personalization_engine.is_activity_anomalous_for_time(activity, timestamp)
                    
                    if time_anomaly:
                        anomaly_score = max(anomaly_score, 0.7) # Force high anomaly score if suspicious time
                        print(f"[NOTE] Time Anomaly: {activity} is unusual for current time")
                        
                    # Generate alert if needed
                    alert = self.alert_system.generate_alert(activity, confidence, anomaly_score, timestamp)
                    
                    # Create result dictionary
                    detection_result = {
                        'frame_count': self.frame_count,
                        'activity': activity,
                        'confidence': confidence,
                        'source': 'VIDEO_SKELETON',
                        'timestamp': datetime.now().isoformat(),
                        'alert': alert,
                        'skeleton_detected': True,
                        'sequence_length': len(self.skeleton_sequence),
                        'motion_anomalies': motion_anomalies,
                        'anomaly_score': anomaly_score
                    }
                    
                    self.detection_history.append(detection_result)
                    if alert:
                        self.alert_history.append(alert)
                        self.prediction_count += 1
                    
                    return detection_result
        
        return None
    
    def start_monitoring(self, display: bool = True):
        """
        Start real-time video monitoring.
        
        Args:
            display: Show video display window
        """
        print("\n" + "=" * 80)
        print("STARTING VIDEO-BASED MONITORING")
        print("=" * 80)
        print("\nInstructions:")
        print("  • Stand in front of camera")
        print("  • System automatically detects motion using camera feed")
        if self.skeleton_extractor and self.skeleton_extractor.is_available():
            print("  • Activity recognition enabled (MediaPipe)")
        else:
            print("  • Running in motion detection mode (install MediaPipe for activity recognition)")
        
        if not self.skeleton_model.is_available():
            print("  • Heuristic Mode Active. Detectable activities:")
            print("    - Sitting, Standing, Walking, Jumping, Falling")
            print("    - (Note: 'Downstairs' is NOT supported in this mode)")
        print("  • Alerts will be triggered for:")
        print("    - Extended stillness (>30 seconds)")
        print("    - Rapid/sudden movements")
        print("    - Erratic motion patterns")
        if self.skeleton_extractor and self.skeleton_extractor.is_available():
            print("    - Unusual activity detection")
        print("  • Press 'q' to quit\n")
        
        prediction_interval = 10  # Predict every N frames (to avoid lag)
        motion_display_interval = 5  # Update motion display every N frames
        
        # Allow background subtractor to initialize (skip first few frames)
        background_warmup_frames = 30
        
        try:
            while True:
                ret, frame = self.camera.read()
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break
                
                self.frame_count += 1
                display_frame = frame.copy()
                
                # Initialize motion_result with default values
                motion_result = {
                    'has_motion': False,
                    'motion_pixels': 0,
                    'motion_area': 0,
                    'motion_centroid': None,
                    'motion_speed': 0.0,
                    'avg_speed': 0.0,
                    'max_speed': 0.0,
                    'motion_bbox': None,
                    'fg_mask': None,
                    'anomalies': [],
                    'stillness_duration': 0.0
                }
                
                # Detect motion first (always do this for real-time monitoring)
                if self.motion_detection_enabled and self.frame_count > background_warmup_frames:
                    motion_result = self.detect_motion(frame)
                    
                    # Draw motion visualization
                    if self.frame_count % motion_display_interval == 0 and motion_result.get('fg_mask') is not None:
                        # Draw motion mask overlay
                        fg_mask_colored = cv2.applyColorMap(motion_result['fg_mask'], cv2.COLORMAP_HOT)
                        display_frame = cv2.addWeighted(display_frame, 0.7, fg_mask_colored, 0.3, 0)
                        
                        # Draw motion bounding box
                        if motion_result['has_motion'] and motion_result['motion_bbox']:
                            x, y, w, h = motion_result['motion_bbox']
                            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            cv2.putText(display_frame, "MOTION DETECTED", (x, y-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # Draw motion centroid
                        if motion_result['motion_centroid']:
                            cx, cy = motion_result['motion_centroid']
                            cv2.circle(display_frame, (cx, cy), 5, (255, 0, 0), -1)
                    
                    # Display motion statistics (only if motion detection is active)
                    motion_info_y = 30
                    if self.motion_detection_enabled and self.frame_count > background_warmup_frames:
                        cv2.putText(display_frame, f"Motion: {'YES' if motion_result['has_motion'] else 'NO'}", 
                                   (10, motion_info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                                   (0, 255, 0) if motion_result['has_motion'] else (0, 0, 255), 2)
                        if motion_result['has_motion']:
                            cv2.putText(display_frame, f"Speed: {motion_result['motion_speed']:.1f} px/frame", 
                                       (10, motion_info_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    else:
                        # During warmup, show initialization message
                        cv2.putText(display_frame, "Initializing motion detection...", 
                                   (10, motion_info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)
                    
                    # Check for motion anomalies and generate alerts (only if motion detection is active)
                    if motion_result.get('anomalies'):
                        for anomaly in motion_result['anomalies']:
                            severity = anomaly['severity']
                            alert_color = (0, 0, 255) if severity == 'HIGH' else (0, 165, 255)
                            
                            # Create motion-based alert
                            motion_alert = {
                                'timestamp': datetime.now().isoformat(),
                                'user_id': self.user_profile.user_id,
                                'alert_type': 'MOTION_ANOMALY',
                                'anomaly_type': anomaly['type'],
                                'severity': severity,
                                'message': anomaly['message'],
                                'motion_data': {
                                    'has_motion': motion_result['has_motion'],
                                    'motion_speed': motion_result['motion_speed'],
                                    'stillness_duration': motion_result['stillness_duration']
                                }
                            }
                            
                            # Add to motion alerts (avoid duplicates)
                            if not self.motion_alerts or self.motion_alerts[-1]['anomaly_type'] != anomaly['type']:
                                self.motion_alerts.append(motion_alert)
                                print(f"[MOTION ALERT] {severity}: {anomaly['type']} - {anomaly['message']}")
                            
                            # Display on frame
                            alert_y = motion_info_y + 60 + len(self.motion_alerts) * 30
                            cv2.putText(display_frame, f"ALERT: {anomaly['type']}", 
                                       (10, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, alert_color, 2)
                    
                    # Alert for extended stillness (only if motion detection is active)
                    if self.motion_detection_enabled and motion_result.get('stillness_duration', 0) > self.stillness_threshold.total_seconds():
                        stillness_alert = {
                            'timestamp': datetime.now().isoformat(),
                            'user_id': self.user_profile.user_id,
                            'alert_type': 'NO_MOTION',
                            'alert_level': 'HIGH',
                            'duration': motion_result['stillness_duration'],
                            'message': f'No motion detected for {motion_result["stillness_duration"]:.1f} seconds'
                        }
                        # Check if we already have this alert
                        if not self.motion_alerts or self.motion_alerts[-1]['alert_type'] != 'NO_MOTION':
                            self.motion_alerts.append(stillness_alert)
                            self.alert_history.append(stillness_alert)
                            print(f"[CRITICAL] No motion detected for {motion_result['stillness_duration']:.1f} seconds!")
                    
                    # Only process skeleton if motion detected (more efficient) and skeleton extractor available
                    # Skip this check during warmup
                    if self.frame_count > background_warmup_frames and not motion_result['has_motion']:
                        cv2.putText(display_frame, "Waiting for motion...", (10, display_frame.shape[0] - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                        if display:
                            cv2.imshow('Video-Based Elderly Monitoring', display_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            break
                        continue
                
                # Extract skeleton and draw on frame (only if skeleton extractor is available)
                skeleton_result = None
                if self.skeleton_extractor and self.skeleton_extractor.is_available():
                    skeleton_result = self.skeleton_extractor.extract_skeleton(frame)
                    if skeleton_result and skeleton_result['has_person']:
                        # Draw skeleton on display
                        display_frame = self.skeleton_extractor.draw_skeleton(frame, skeleton_result)
                        
                        # Process frame for prediction (every N frames)
                        if self.frame_count % prediction_interval == 0:
                            result = self.process_frame(frame)
                            
                            if result:
                                activity = result['activity']
                                confidence = result['confidence']
                                
                                # Display prediction
                                text_color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.5 else (0, 0, 255)
                                
                                cv2.putText(display_frame, f"Activity: {activity}", (10, 30),
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
                                cv2.putText(display_frame, f"Confidence: {confidence:.1%}", (10, 70),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
                                cv2.putText(display_frame, f"Frames: {self.frame_count}", (10, 110),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                                
                                # Show alert if any
                                if result['alert']:
                                    alert_level = result['alert'].get('alert_level', 'UNKNOWN')
                                    alert_color = (0, 0, 255) if alert_level == 'CRITICAL' else (0, 165, 255)
                                    cv2.putText(display_frame, f"ALERT: {alert_level}", (10, 150),
                                               cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 3)
                                    print(f"[ALERT] {alert_level}: {activity} (Confidence: {confidence:.1%})")
                                else:
                                    print(f"[{self.frame_count:5d}] {activity:20s} | {confidence:6.1%} | Skeleton: {result['sequence_length']} frames")
                    else:
                        # No person detected by skeleton extractor
                        if self.motion_detection_enabled and self.frame_count > background_warmup_frames and motion_result.get('has_motion', False):
                            cv2.putText(display_frame, "Motion detected - analyzing...", (10, 80),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    # Skeleton extractor not available - motion detection only mode
                    if self.motion_detection_enabled and self.frame_count > background_warmup_frames and motion_result.get('has_motion', False):
                        cv2.putText(display_frame, "Motion Detection Mode", (10, 80),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.putText(display_frame, "Install MediaPipe for activity recognition", (10, 110),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                    elif self.frame_count <= background_warmup_frames:
                        cv2.putText(display_frame, "Initializing...", (10, 80),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                
                if display:
                    cv2.imshow('Video-Based Elderly Monitoring', display_frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\n[INTERRUPTED] Monitoring stopped")
        
        finally:
            self.stop_monitoring()
    
    def stop_monitoring(self):
        """Stop monitoring and cleanup."""
        if self.camera:
            self.camera.release()
        cv2.destroyAllWindows()
        
        if self.skeleton_extractor:
            self.skeleton_extractor.close()
        
        print("\n" + "=" * 80)
        print("MONITORING SUMMARY")
        print("=" * 80)
        print(f"Total frames: {self.frame_count}")
        print(f"Total predictions: {len(self.detection_history)}")
        print(f"Total alerts: {len(self.alert_history)}")
        print(f"Motion alerts: {len(self.motion_alerts)}")
        
        if self.detection_history:
            activities = [d['activity'] for d in self.detection_history]
            from collections import Counter
            activity_dist = Counter(activities)
            print(f"\nActivity distribution:")
            for activity, count in activity_dist.items():
                print(f"  {activity:25s}: {count}")
        
        print("\n[OK] Monitoring stopped")
    
    def get_summary(self) -> Dict:
        """Get monitoring summary statistics."""
        from collections import Counter
        
        activities = [d['activity'] for d in self.detection_history]
        confidences = [d['confidence'] for d in self.detection_history]
        
        # Motion statistics
        motion_stats = {}
        if hasattr(self, 'motion_history') and self.motion_history:
            motions_with_motion = [m for m in self.motion_history if m.get('has_motion', False)]
            motion_stats = {
                'total_motion_detections': len(motions_with_motion),
                'total_motion_checks': len(self.motion_history),
                'motion_ratio': len(motions_with_motion) / len(self.motion_history) if self.motion_history else 0.0
            }
            if motions_with_motion:
                speeds = [m.get('motion_speed', 0) for m in motions_with_motion if m.get('motion_speed')]
                if speeds:
                    motion_stats['avg_motion_speed'] = float(np.mean(speeds))
                    motion_stats['max_motion_speed'] = float(np.max(speeds))
        
        # Activity distribution using Counter
        activity_distribution = dict(Counter(activities)) if activities else {}
        
        return {
            'user_id': self.user_profile.user_id,
            'total_frames': self.frame_count,
            'total_predictions': len(self.detection_history),
            'total_alerts': len(self.alert_history),
            'motion_alerts': len(self.motion_alerts) if hasattr(self, 'motion_alerts') else 0,
            'activity_distribution': activity_distribution,
            'average_confidence': float(np.mean(confidences)) if confidences else 0.0,
            'motion_statistics': motion_stats,
            'alerts': self.alert_history,
            'motion_alert_details': self.motion_alerts if hasattr(self, 'motion_alerts') else []
        }


def main():
    """Main function for video-based monitoring."""
    if not COMPONENTS_AVAILABLE:
        print("[ERROR] Required components not available")
        sys.exit(1)
    
    print("\nVideo-Based Elderly Activity Monitoring System")
    print("Uses skeleton extraction from video for real-time activity detection")
    print()
    
    
    # Try to load existing profile first
    import os
    if os.path.exists("user_profile.pkl"):
        print("\n[*] Found existing user profile 'user_profile.pkl'")
        try:
            profile_input = input("Load this profile? (Y/n): ").strip().lower()
            if profile_input not in ('n', 'no'):
                user = UserProfile.load_profile("user_profile.pkl")
                if user:
                    print(f"[OK] Loaded profile for {user.user_id}")
                    # Skip manual creation
                    user_id = user.user_id 
                    age = user.age
                    medical_history = user.medical_history
                    # We already have the 'user' object, so we can jump to monitor creation
                    # But the code below creates a NEW UserProfile object named 'user'
                    # So we should just use this loaded object.
            else:
                user = None
        except (EOFError, KeyboardInterrupt):
            user = UserProfile.load_profile("user_profile.pkl")
            
    if 'user' not in locals() or user is None:
        # Create user profile with defaults (handles EOFError for non-interactive environments)
        try:
            user_id = input("Enter User ID (or press Enter for 'USER_001'): ").strip() or "USER_001"
        except (EOFError, KeyboardInterrupt):
            user_id = "USER_001"
            print("[NOTE] Using default User ID: USER_001")
        
        try:
            age_input = input("Enter age (or press Enter for 75): ").strip() or "75"
            age = int(age_input)
        except (ValueError, EOFError, KeyboardInterrupt):
            age = 75
            print("[NOTE] Using default age: 75")
        
        # Ask for medical history
        try:
            print("\nEnter valid medical conditions (comma-separated):")
            print("  Options: history_of_falls, heart_condition, none")
            history_input = input("Conditions: ").strip()
            medical_history = [h.strip() for h in history_input.split(',')] if history_input else []
        except (EOFError, KeyboardInterrupt):
            medical_history = []
            print("[NOTE] No medical history provided")
            
        user = UserProfile(user_id, age, medical_history)
        

    
    # Ask about skeleton model (optional)
    try:
        skeleton_path = input("\nEnter path to skeleton model .pth file (or press Enter to use heuristics): ").strip()
        if not skeleton_path:
            skeleton_path = None
    except (EOFError, KeyboardInterrupt):
        skeleton_path = None
        print("[NOTE] Using motion analysis (no pretrained model)")
    
    # Create monitor
    monitor = VideoBasedMonitor(
        user_profile=user,
        skeleton_model_path=skeleton_path,
        camera_id=0
    )
    
    # Start monitoring
    try:
        monitor.start_monitoring(display=True)
    except Exception as e:
        print(f"[ERROR] Monitoring failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Show summary
        summary = monitor.get_summary()
        print("\n" + "=" * 80)
        print("MONITORING SUMMARY")
        print("=" * 80)
        for key, value in summary.items():
            if key != 'alerts':
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
