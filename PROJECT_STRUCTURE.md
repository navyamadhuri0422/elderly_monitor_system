# Project Structure

## Core Files (Required for Video-Based Monitoring)

### Main Application:
- `video_based_monitor.py` - **MAIN FILE**: Video-based real-time monitoring

### Core Components:
- `skeleton_extractor.py` - Skeleton extraction from video using MediaPipe
- `skeleton_model_wrapper.py` - Wrapper for skeleton-based GCN models
- `personalized_monitor.py` - User profiles, alert system, personalization

### Configuration:
- `config.py` - Configuration template (optional)
- `utils.py` - Utility functions (optional)

### Documentation:
- `README.md` - Main documentation
- `requirements.txt` - Python dependencies

## Folders:

- `models/` - Trained models (if any)
- `skeleton-based-action-recognition-master/` - Skeleton GCN model code
- `data/` - Generated data (users, logs, reports)

## How to Use:

1. Install dependencies: `pip install -r requirements.txt`
2. Run: `python video_based_monitor.py`
