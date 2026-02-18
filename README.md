# Video-Based Elderly Activity Monitoring System

Real-time activity monitoring for elderly care using skeleton extraction from video.

## Features

- **Video-Based Detection**: Uses skeleton extraction from real-time video/camera
- **Activity Recognition**: Detects activities (Walking, Sitting, Standing, Laying, Stairs)
- **Alert System**: Sends alerts for unusual activities
- **Progressive Personalization**: Learns individual patterns over time (generic → specific)
- **Real-Time Processing**: Works with live camera feed

## Requirements

```bash
pip install opencv-python mediapipe numpy
```

Optional (for pretrained skeleton models):
```bash
pip install torch torchvision
```

## Quick Start

1. **Run the video-based monitor:**
   ```bash
   python video_based_monitor.py
   ```

2. **Or use programmatically:**
   ```python
   from video_based_monitor import VideoBasedMonitor
   from personalized_monitor import UserProfile
   
   user = UserProfile("USER_001", 75)
   monitor = VideoBasedMonitor(user_profile=user)
   monitor.start_monitoring(display=True)
   ```

## How It Works

```
Video Frame (Camera)
    ↓
Skeleton Extraction (MediaPipe)
    ↓
Skeleton Sequence (300 frames × 25 joints × 3 coords)
    ↓
Skeleton GCN Model (Prediction)
    ↓
Activity Detection + Alerts
```

## Project Structure

- `video_based_monitor.py` - Main video monitoring script
- `skeleton_extractor.py` - Skeleton extraction from video using MediaPipe
- `skeleton_model_wrapper.py` - Wrapper for skeleton-based GCN models
- `personalized_monitor.py` - User profiles, alerts, personalization engine
- `config.py` - Configuration settings
- `utils.py` - Utility functions

## Usage

The system starts in **generic state** and progressively personalizes based on regular activities:
- **Days 1-3**: Generic recognition
- **Days 4-10**: Learning patterns
- **Days 11+**: Fully personalized

## Alert System

- **CRITICAL**: Falls, emergencies
- **HIGH**: High-risk activities
- **MEDIUM**: Unusual patterns
- **LOW**: Informational

## License

See LICENSE file for details.
