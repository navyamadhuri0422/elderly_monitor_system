"""
Skeleton Extraction Module
Extracts human pose skeletons from video/camera using MediaPipe
Converts to format compatible with skeleton-based GCN models
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Try to import MediaPipe for pose estimation
try:
    import mediapipe as mp
    mp_solutions = mp.solutions
    MEDIAPIPE_AVAILABLE = True
except ImportError as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"[WARNING] MediaPipe import failed: {e}")
    print("[WARNING] Install with: pip install mediapipe")
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"[WARNING] MediaPipe initialization error: {e}")


class SkeletonExtractor:
    """
    Extracts human skeleton pose from video frames using MediaPipe.
    Converts to format suitable for skeleton-based GCN models.
    """
    
    # MediaPipe pose landmarks (33 points)
    # Map to common skeleton joint structure
    JOINT_MAPPING = {
        # Head/Torso
        0: 'nose',
        2: 'left_eye', 5: 'right_eye',
        7: 'left_ear', 8: 'right_ear',
        # Upper body
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        # Lower body  
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle'
    }
    
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize skeleton extractor.
        
        Args:
            min_detection_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for pose tracking
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.available = False
        
        if MEDIAPIPE_AVAILABLE:
            try:
                self.mp_pose = mp.solutions.pose
                self.pose = self.mp_pose.Pose(
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                    model_complexity=1  # 0, 1, or 2 (1 is balanced)
                )
                self.mp_drawing = mp.solutions.drawing_utils
                self.available = True
                print("[SKELETON] MediaPipe pose estimation initialized")
            except Exception as e:
                print(f"[SKELETON] Failed to initialize MediaPipe: {e}")
                self.available = False
        else:
            print("[SKELETON] MediaPipe not available - skeleton extraction disabled")
    
    def extract_skeleton(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Extract skeleton from a single frame.
        
        Args:
            frame: BGR image frame (numpy array)
        
        Returns:
            Dictionary with skeleton data or None if no person detected
        """
        if not self.available:
            return None
        
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            results = self.pose.process(rgb_frame)
            
            if results.pose_landmarks:
                # Extract 33 landmark points (x, y, z, visibility)
                landmarks = results.pose_landmarks.landmark
                
                # Convert to numpy array format: (num_joints, 3) - (x, y, z)
                # Normalize coordinates to [0, 1] range
                skeleton_data = np.zeros((33, 3))
                visibility_scores = np.zeros(33)
                
                for i, landmark in enumerate(landmarks):
                    skeleton_data[i] = [landmark.x, landmark.y, landmark.z]
                    visibility_scores[i] = landmark.visibility
                
                # Select key joints for skeleton model (25 joints commonly used)
                # Map MediaPipe 33 points to 25-joint skeleton format
                key_joints = self._extract_key_joints(skeleton_data, visibility_scores)
                
                return {
                    'skeleton': key_joints,  # (25, 3) array
                    'full_skeleton': skeleton_data,  # (33, 3) array
                    'visibility': visibility_scores,
                    'has_person': True,
                    'landmarks': results.pose_landmarks
                }
            else:
                return {
                    'skeleton': None,
                    'full_skeleton': None,
                    'visibility': None,
                    'has_person': False,
                    'landmarks': None
                }
        
        except Exception as e:
            print(f"[SKELETON] Error extracting skeleton: {e}")
            return None
    
    def _extract_key_joints(self, skeleton_data: np.ndarray, visibility: np.ndarray) -> np.ndarray:
        """
        Extract key 25 joints from 33 MediaPipe landmarks.
        Maps to common skeleton formats used in GCN models.
        """
        # Key joint indices for 25-joint skeleton
        # Common format: head, neck, shoulders, elbows, wrists, hips, knees, ankles
        key_indices = [
            0,   # nose
            2, 5,   # eyes (use nose as head center)
            7, 8,   # ears
            11, 12, # shoulders
            13, 14, # elbows
            15, 16, # wrists
            23, 24, # hips
            25, 26, # knees
            27, 28, # ankles
        ]
        
        # Take 25 most important joints (prioritize visible ones)
        # Sort by visibility and take top 25
        visible_indices = np.argsort(visibility)[::-1][:25]
        
        # Create 25-joint skeleton
        key_joints = np.zeros((25, 3))
        for i, idx in enumerate(visible_indices[:25]):
            key_joints[i] = skeleton_data[idx]
        
        return key_joints
    
    def extract_sequence(self, frames: List[np.ndarray], sequence_length: int = 300) -> Optional[np.ndarray]:
        """
        Extract skeleton sequence from multiple frames.
        
        Args:
            frames: List of video frames
            sequence_length: Target sequence length (padding/trimming as needed)
        
        Returns:
            Skeleton sequence array: (sequence_length, num_joints, 3) or None
        """
        if not self.available:
            return None
        
        skeletons = []
        for frame in frames:
            result = self.extract_skeleton(frame)
            if result and result['has_person']:
                skeletons.append(result['skeleton'])
            else:
                # Pad with zeros if no person detected
                skeletons.append(np.zeros((25, 3)))
        
        if not skeletons:
            return None
        
        # Convert to numpy array
        sequence = np.array(skeletons)
        
        # Ensure sequence length matches target
        if len(sequence) > sequence_length:
            # Sample evenly from sequence
            indices = np.linspace(0, len(sequence) - 1, sequence_length, dtype=int)
            sequence = sequence[indices]
        elif len(sequence) < sequence_length:
            # Pad with last frame
            padding = np.repeat(sequence[-1:], sequence_length - len(sequence), axis=0)
            sequence = np.vstack([sequence, padding])
        
        # Reshape to (sequence_length, num_joints, 3)
        return sequence.reshape(sequence_length, 25, 3)
    
    def draw_skeleton(self, frame: np.ndarray, skeleton_result: Optional[Dict]) -> np.ndarray:
        """
        Draw skeleton landmarks on frame.
        
        Args:
            frame: Original frame
            skeleton_result: Result from extract_skeleton()
        
        Returns:
            Frame with skeleton drawn
        """
        if not self.available or not skeleton_result or not skeleton_result['has_person']:
            return frame
        
        try:
            annotated_frame = frame.copy()
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                skeleton_result['landmarks'],
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            return annotated_frame
        except Exception as e:
            print(f"[SKELETON] Error drawing skeleton: {e}")
            return frame
    
    def is_available(self) -> bool:
        """Check if skeleton extraction is available."""
        return self.available
    
    def close(self):
        """Close resources."""
        if self.available:
            self.pose.close()


def create_skeleton_extractor():
    """Factory function to create skeleton extractor."""
    return SkeletonExtractor()


# Test function
if __name__ == "__main__":
    print("=" * 70)
    print("SKELETON EXTRACTOR - TEST")
    print("=" * 70)
    
    extractor = SkeletonExtractor()
    
    if not extractor.is_available():
        print("\n[ERROR] Skeleton extraction not available")
        print("Install MediaPipe: pip install mediapipe")
        exit(1)
    
    print("\n[OK] Skeleton extractor initialized")
    print("\nOpening webcam for testing...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        exit(1)
    
    print("[OK] Webcam opened")
    print("Press 'q' to quit\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract skeleton
            result = extractor.extract_skeleton(frame)
            
            if result and result['has_person']:
                skeleton = result['skeleton']
                print(f"[SKELETON] Detected - Shape: {skeleton.shape}, Mean visibility: {result['visibility'].mean():.2f}")
                
                # Draw skeleton
                frame = extractor.draw_skeleton(frame, result)
                
                # Display info
                cv2.putText(frame, "Skeleton Detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No Person Detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Skeleton Extraction Test', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
        print("\n[OK] Test completed")
