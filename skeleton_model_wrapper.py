"""
Skeleton-Based GCN Model Wrapper
Wraps skeleton-based action recognition models for use with elderly monitoring
Supports ST-GCN, TA-GCN, PST-GCN, ST-BLN, PST-BLN models
"""

import numpy as np
import sys
import os
from typing import Dict, Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not available. Install with: pip install torch torchvision")

# Try to import model from skeleton-based-action-recognition folder
SKELETON_MODEL_AVAILABLE = False
try:
    # Add skeleton-based-action-recognition path to sys.path
    skeleton_model_path = os.path.join(
        os.path.dirname(__file__), 
        'skeleton-based-action-recognition-master', 
        'skeleton-based-action-recognition-master'
    )
    if os.path.exists(skeleton_model_path):
        if skeleton_model_path not in sys.path:
            sys.path.insert(0, skeleton_model_path)
        
        # Try to import model classes
        from model.stgcn import STGCN
        from graph.ntu_rgb_d import Graph as NTUGraph
        SKELETON_MODEL_AVAILABLE = True
        print("[SKELETON MODEL] ST-GCN model classes available")
except Exception as e:
    print(f"[SKELETON MODEL] Note: Could not import ST-GCN model classes: {e}")
    print("[SKELETON MODEL] Will use heuristic-based predictions")


class SkeletonModelWrapper:
    """
    Wrapper for skeleton-based GCN models.
    Handles model loading, preprocessing, and inference.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = 'stgcn',
        num_classes: int = 60,  # NTU-RGB+D has 60 classes
        num_joints: int = 25,
        num_person: int = 1,
        in_channels: int = 3,  # x, y, z coordinates
        device: str = 'cpu'
    ):
        """
        Initialize skeleton model wrapper.
        
        Args:
            model_path: Path to pretrained model (.pth file)
            model_type: Type of model ('stgcn', 'tagcn', 'pstgcn', 'stbln', 'pstbln')
            num_classes: Number of activity classes
            num_joints: Number of skeleton joints (25 for most models)
            num_person: Number of persons (1 for single person)
            in_channels: Input channels (3 for x, y, z)
            device: Device to run on ('cpu' or 'cuda')
        """
        self.model_path = model_path
        self.model_type = model_type.lower()
        self.num_classes = num_classes
        self.num_joints = num_joints
        self.num_person = num_person
        self.in_channels = in_channels
        self.device = device
        
        self.model = None
        self.available = False
        self.is_loaded = False
        
        # Activity class mapping (common activities for elderly monitoring)
        # Map NTU-RGB+D classes to elderly activities
        self.activity_mapping = self._create_activity_mapping()
        
        if not TORCH_AVAILABLE:
            print("[SKELETON MODEL] PyTorch not available - model disabled")
            return
        
        # Set device
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        print(f"[SKELETON MODEL] Initialized - Type: {model_type}, Device: {self.device}")
        
        # Initialize model architecture (even without weights, we can use heuristics)
        if SKELETON_MODEL_AVAILABLE and model_type == 'stgcn':
            try:
                # Initialize graph
                graph_args = {'labeling_mode': 'spatial'}
                graph = NTUGraph(**graph_args)
                
                # Initialize ST-GCN model
                cuda_available = torch.cuda.is_available() if TORCH_AVAILABLE else False
                self.model = STGCN(
                    num_class=self.num_classes,
                    num_point=self.num_joints,
                    num_person=self.num_person,
                    graph='graph.ntu_rgb_d.Graph',
                    graph_args=graph_args,
                    in_channels=self.in_channels,
                    cuda_=cuda_available
                )
                
                if cuda_available:
                    self.model = self.model.cuda()
                else:
                    self.model = self.model.cpu()
                
                self.model.eval()  # Set to evaluation mode
                print(f"[SKELETON MODEL] ST-GCN architecture initialized")
                
                # Try to load weights if path provided
                if model_path and os.path.exists(model_path):
                    self.load_model_weights(model_path)
                else:
                    print("[SKELETON MODEL] No weights file provided - using model for feature extraction")
                    print("[SKELETON MODEL] Will use heuristic-based predictions with model features")
                    
            except Exception as e:
                print(f"[SKELETON MODEL] Error initializing model architecture: {e}")
                print("[SKELETON MODEL] Will use simple heuristic predictions")
                self.model = None
        else:
            print("[SKELETON MODEL] Model architecture not available - will use heuristic predictions")
            if model_path and os.path.exists(model_path):
                self.load_model(model_path)
            else:
                print("[SKELETON MODEL] No model path provided - will use heuristic predictions")
    
    def _create_activity_mapping(self) -> Dict[int, str]:
        """
        Create mapping from NTU-RGB+D classes (0-59) to activity names.
        NTU-RGB+D dataset has 60 action classes (A1-A60).
        """
        # NTU-RGB+D class indices (0-59) -> Activity names (A1-A60)
        # Note: Classes are 0-indexed (A1 = 0, A2 = 1, ..., A60 = 59)
        mapping = {
            0: 'drink water',
            1: 'eat meal/snack',
            2: 'brushing teeth',
            3: 'brushing hair',
            4: 'drop',
            5: 'pick up',
            6: 'throw',
            7: 'sit down',
            8: 'stand up',
            9: 'clapping',
            10: 'reading',
            11: 'writing',
            12: 'tear up paper',
            13: 'put on jacket',
            14: 'take off jacket',
            15: 'put on a shoe',
            16: 'take off a shoe',
            17: 'put on glasses',
            18: 'take off glasses',
            19: 'put on a hat/cap',
            20: 'take off a hat/cap',
            21: 'cheer up',
            22: 'hand waving',
            23: 'kicking something',
            24: 'reach into pocket',
            25: 'hopping (one foot jumping)',
            26: 'jump up',
            27: 'make a phone call/answer phone',
            28: 'play with phone/tablet',
            29: 'type on a keyboard',
            30: 'point to something with finger',
            31: 'taking a selfie',
            32: 'check time (from watch)',
            33: 'rub two hands together',
            34: 'nod head/bow',
            35: 'shake head',
            36: 'wipe face',
            37: 'salute',
            38: 'put the palms together',
            39: 'cross hands in front (say stop)',
            40: 'sneeze/cough',
            41: 'staggering',
            42: 'falling down',  # Important for elderly monitoring!
            43: 'touch head (headache)',
            44: 'touch chest (stomachache/heart pain)',
            45: 'touch back (backache)',
            46: 'touch neck (neckache)',
            47: 'nausea/vomiting condition',
            48: 'use a fan (with hand or paper)/feeling warm',
            49: 'punching/slapping other person',
            50: 'kicking other person',
            51: 'pushing other person',
            52: 'pat on back of other person',
            53: 'point finger at other person',
            54: 'hugging other person',
            55: 'giving something to other person',
            56: 'touch other person\'s pocket',
            57: 'handshaking',
            58: 'walking towards each other',
            59: 'walking apart from each other'
        }
        return mapping
    
    def load_model(self, model_path: str):
        """Legacy method - calls load_model_weights"""
        return self.load_model_weights(model_path)
    
    def load_model_weights(self, model_path: str):
        """
        Load pretrained skeleton model weights from file.
        
        Args:
            model_path: Path to .pth model file
        """
        if not TORCH_AVAILABLE:
            print("[SKELETON MODEL] Cannot load - PyTorch not available")
            return False
        
        if self.model is None:
            print("[SKELETON MODEL] Model architecture not initialized - cannot load weights")
            return False
        
        try:
            if os.path.exists(model_path):
                # Try to load state dict
                checkpoint = torch.load(model_path, map_location=self.device)
                
                if isinstance(checkpoint, dict):
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint
                
                # Remove 'module.' prefix if present (from DataParallel)
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith('module.') else k
                    new_state_dict[name] = v
                
                # Load weights
                try:
                    self.model.load_state_dict(new_state_dict, strict=False)
                    print(f"[SKELETON MODEL] Model weights loaded from {model_path}")
                    self.is_loaded = True
                    self.available = True
                    return True
                except Exception as e:
                    print(f"[SKELETON MODEL] Warning: Could not fully load weights: {e}")
                    print("[SKELETON MODEL] Will use partial weights or heuristics")
                    # Try partial load
                    self.model.load_state_dict(new_state_dict, strict=False)
                    self.is_loaded = True
                    self.available = False  # Mark as partially available
                    return True
            else:
                print(f"[SKELETON MODEL] Model file not found: {model_path}")
                return False
        
        except Exception as e:
            print(f"[SKELETON MODEL] Error loading model weights: {e}")
            print("[SKELETON MODEL] Will use heuristic predictions")
            return False
    
    def preprocess_skeleton(self, skeleton_sequence: np.ndarray):
        """
        Preprocess skeleton sequence for model input.
        
        Args:
            skeleton_sequence: Array of shape (T, N, 3) where
                T = sequence length (time frames)
                N = number of joints
                3 = x, y, z coordinates
        
        Returns:
            Preprocessed tensor ready for model input
        """
        # Expected input format: (batch, num_person, in_channels, num_frames, num_joints)
        # Our input: (T, N, 3) -> need to reshape
        
        T, N, C = skeleton_sequence.shape
        
        # Normalize skeleton (center to origin, scale)
        skeleton_normalized = self._normalize_skeleton(skeleton_sequence)
        
        # Reshape to model input format: (1, 1, 3, T, N)
        # batch=1, person=1, channels=3, frames=T, joints=N
        skeleton_tensor = torch.from_numpy(skeleton_normalized).float()
        skeleton_tensor = skeleton_tensor.permute(2, 0, 1)  # (3, T, N)
        skeleton_tensor = skeleton_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, T, N)
        
        return skeleton_tensor.to(self.device)
    
    def _normalize_skeleton(self, skeleton: np.ndarray) -> np.ndarray:
        """
        Normalize skeleton coordinates.
        Center to hip joint and scale appropriately.
        """
        # Use hip center (average of left and right hip) as origin
        if skeleton.shape[1] >= 25:  # Standard 25-joint skeleton
            left_hip_idx = 11  # Approximate
            right_hip_idx = 12  # Approximate
            
            if left_hip_idx < skeleton.shape[1] and right_hip_idx < skeleton.shape[1]:
                hip_center = (skeleton[:, left_hip_idx, :] + skeleton[:, right_hip_idx, :]) / 2
            else:
                # Fallback: use center of all joints
                hip_center = skeleton.mean(axis=1, keepdims=True)
        else:
            hip_center = skeleton.mean(axis=1, keepdims=True)
        
        # Center skeleton
        skeleton_centered = skeleton - hip_center
        
        # Scale to unit sphere (normalize by maximum distance)
        max_dist = np.abs(skeleton_centered).max()
        if max_dist > 0:
            skeleton_normalized = skeleton_centered / max_dist
        else:
            skeleton_normalized = skeleton_centered
        
        return skeleton_normalized
    
    def predict(self, skeleton_sequence: np.ndarray) -> Optional[Dict]:
        """
        Predict activity from skeleton sequence.
        
        Args:
            skeleton_sequence: Array of shape (T, N, 3)
        
        Returns:
            Dictionary with prediction results or None
        """
        # If model is available and loaded, use it
        if self.model is not None and self.is_loaded and self.available:
            try:
                # Preprocess
                input_tensor = self.preprocess_skeleton(skeleton_sequence)
                
                # Run inference
                with torch.no_grad():
                    output = self.model(input_tensor)
                    
                    # Get probabilities
                    probabilities = torch.softmax(output, dim=1)[0]
                    confidence = float(torch.max(probabilities))
                    activity_idx = int(torch.argmax(probabilities))
                    
                    # Map to activity name
                    activity = self.activity_mapping.get(activity_idx, f'ACTIVITY_{activity_idx}')
                
                return {
                    'activity': activity,
                    'confidence': confidence,
                    'activity_idx': activity_idx,
                    'probabilities': probabilities.cpu().numpy().tolist(),
                    'source': 'SKELETON_GCN'
                }
            
            except Exception as e:
                print(f"[SKELETON MODEL] Error during model prediction: {e}")
                # Fall back to heuristic prediction
                return self._mock_predict(skeleton_sequence)
        else:
            # Use heuristic-based prediction
            return self._mock_predict(skeleton_sequence)
    
    def _mock_predict(self, skeleton_sequence: np.ndarray) -> Dict:
        """
        Generate prediction using motion analysis when model not available.
        Uses skeleton motion patterns (NOT random data - analyzes real skeleton motion).
        """
        T, N, C = skeleton_sequence.shape
        
        if T < 2:
            return {
                'activity': 'UNKNOWN',
                'confidence': 0.0,
                'activity_idx': 0,
                'probabilities': [],
                'source': 'SKELETON_MOCK',
                'motion_magnitude': 0.0
            }
        
        # Analyze motion patterns from skeleton data
        # Calculate motion magnitude (how much skeleton moves between frames)
        frame_diffs = np.diff(skeleton_sequence, axis=0)  # (T-1, N, 3)
        motion_magnitude = np.abs(frame_diffs).mean()
        
        # Analyze vertical motion (important for stairs detection)
        vertical_motion = np.abs(frame_diffs[:, :, 1]).mean()  # Y-axis motion
        
        # Analyze hip position (for sitting/laying detection)
        hip_height = 0.5  # Default
        if N >= 25:
            try:
                # Approximate hip joints (indices 11, 12 for 25-joint skeleton)
                hip_center = skeleton_sequence[:, [11, 12], :].mean(axis=1)  # (T, 3)
                hip_height = hip_center[:, 1].mean()  # Average Y position
            except:
                hip_height = 0.5
        
        # Determine activity based on motion patterns
        # Map to NTU-RGB+D activities (indices 0-59)
        activity_idx = 0
        if motion_magnitude < 0.005:  # Very little motion
            if hip_height < 0.3:  # Low hip position
                activity = 'falling down'  # A43 (index 42)
                activity_idx = 42
                confidence = 0.80
            else:
                # Standing still - map to 'stand up' 
                activity = 'stand up'  # A9 (index 8)
                activity_idx = 8
                confidence = 0.75
        elif motion_magnitude < 0.02:  # Small motion
            if hip_height < 0.5:
                activity = 'sit down'  # A8 (index 7)
                activity_idx = 7
                confidence = 0.78
            else:
                activity = 'stand up'  # A9 (index 8)
                activity_idx = 8
                confidence = 0.70
        elif motion_magnitude > 0.20:  # High motion
            # For high motion, check for walking patterns
            # Note: NTU-RGB+D doesn't have "walking" as a single class
            # We'll use "walking towards each other" (A59, index 58) as proxy
            if vertical_motion > 0.05:  # Significant vertical movement
                # Could be jumping or other vertical activities
                activity = 'jump up'  # A27 (index 26)
                activity_idx = 26
                confidence = 0.72
            else:
                # Horizontal motion - likely walking
                activity = 'walking towards each other'  # A59 (index 58) - closest to walking
                activity_idx = 58
                confidence = 0.75
        else:  # Moderate motion - could be various activities
            if hip_height < 0.5:
                activity = 'sit down'  # A8 (index 7)
                activity_idx = 7
                confidence = 0.68
            else:
                # Could be standing activities
                activity = 'stand up'  # A9 (index 8)
                activity_idx = 8
                confidence = 0.65
        
        return {
            'activity': activity,
            'confidence': confidence,
            'activity_idx': activity_idx,
            'probabilities': [],
            'source': 'SKELETON_HEURISTIC',
            'motion_magnitude': float(motion_magnitude),
            'hip_height': float(hip_height),
            'note': 'Using motion analysis (heuristic-based prediction)'
        }
    
    def predict_from_frames(self, frames: List[np.ndarray]) -> Optional[Dict]:
        """
        Predict from video frames (requires skeleton extraction).
        
        Args:
            frames: List of video frames (BGR format)
        
        Returns:
            Prediction results or None
        """
        # This would require skeleton extraction first
        # For now, return None - should use skeleton_extractor first
        print("[SKELETON MODEL] Use skeleton_extractor to extract skeletons first")
        return None
    
    def is_available(self) -> bool:
        """Check if model is available and loaded."""
        return self.available
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            'model_type': self.model_type,
            'num_classes': self.num_classes,
            'num_joints': self.num_joints,
            'device': str(self.device),
            'is_loaded': self.is_loaded,
            'available': self.available
        }


def create_skeleton_model_wrapper(model_path: Optional[str] = None) -> SkeletonModelWrapper:
    """Factory function to create skeleton model wrapper."""
    return SkeletonModelWrapper(model_path=model_path)


# Test function
if __name__ == "__main__":
    print("=" * 70)
    print("SKELETON MODEL WRAPPER - TEST")
    print("=" * 70)
    
    # Create wrapper (without model file for testing)
    wrapper = SkeletonModelWrapper()
    
    print("\n[TEST] Creating mock skeleton sequence...")
    # Create mock skeleton sequence: (300 frames, 25 joints, 3 coords)
    mock_sequence = np.random.randn(300, 25, 3) * 0.1
    
    print("[TEST] Running prediction...")
    result = wrapper.predict(mock_sequence)
    
    print(f"\n[RESULT] Activity: {result['activity']}")
    print(f"[RESULT] Confidence: {result['confidence']:.2%}")
    print(f"[RESULT] Source: {result['source']}")
    
    print("\n[OK] Test completed")
    print("\nNote: To use actual model, provide path to pretrained .pth file")
