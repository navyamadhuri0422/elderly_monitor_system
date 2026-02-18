"""
Quick launcher for video-based monitoring
Runs with default settings - no user input required
"""

import sys
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("VIDEO-BASED ELDERLY ACTIVITY MONITORING")
print("=" * 80)

# Import main monitor
try:
    from video_based_monitor import VideoBasedMonitor
    from personalized_monitor import UserProfile
    print("[OK] Components imported successfully")
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    print("\nMake sure all dependencies are installed:")
    print("  pip install mediapipe opencv-python numpy")
    sys.exit(1)

# Create user with defaults
print("\n[*] Creating user profile...")
user = UserProfile("USER_001", 75)
print(f"[OK] User: {user.user_id} (Age: {user.age})")

# Create monitor with default settings
print("\n[*] Initializing video-based monitor...")
try:
    monitor = VideoBasedMonitor(
        user_profile=user,
        skeleton_model_path=None,  # Use motion analysis (no model file needed)
        camera_id=0
    )
except Exception as e:
    print(f"[ERROR] Failed to initialize monitor: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Start monitoring
try:
    print("\n" + "=" * 80)
    print("MONITORING STARTED")
    print("=" * 80)
    print("\nInstructions:")
    print("  • Stand in front of the camera")
    print("  • Move naturally - system will detect your activities")
    print("  • Press 'q' to quit")
    print("\nStarting camera...\n")
    
    monitor.start_monitoring(display=True)
except KeyboardInterrupt:
    print("\n[INTERRUPTED] Monitoring stopped by user")
except Exception as e:
    print(f"\n[ERROR] Monitoring failed: {e}")
    import traceback
    traceback.print_exc()
finally:
    # Show summary
    try:
        summary = monitor.get_summary()
        print("\n" + "=" * 80)
        print("MONITORING SUMMARY")
        print("=" * 80)
        print(f"  User ID: {summary.get('user_id', 'N/A')}")
        print(f"  Total frames: {summary.get('total_frames', 0)}")
        print(f"  Total predictions: {summary.get('total_predictions', 0)}")
        print(f"  Total alerts: {summary.get('total_alerts', 0)}")
        
        if summary.get('activity_distribution'):
            print(f"\n  Activity distribution:")
            for activity, count in summary['activity_distribution'].items():
                print(f"    {activity:25s}: {count}")
        
        print(f"\n  Average confidence: {summary.get('average_confidence', 0):.1%}")
    except Exception as e:
        print(f"[NOTE] Could not generate summary: {e}")

print("\n[OK] Monitoring session completed")
print("=" * 80)
