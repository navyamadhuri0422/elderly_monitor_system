
import argparse
import os
import sys
from datetime import datetime
from personalized_monitor import UserProfile, AlertSystem, PersonalizationEngine

def parse_activity_log(file_path):
    """
    Parses a text file containing activity logs.
    Format: YYYY-MM-DD HH:MM:SS, ACTIVITY_NAME
    OR: HH:MM, ACTIVITY_NAME (assumes today's date)
    """
    activities = []
    try:
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                try:
                    parts = line.split(',', 1)
                    if len(parts) != 2:
                        print(f"[WARNING] Skipping line {line_num}: Invalid format")
                        continue
                    
                    time_str, activity_name = parts
                    time_str = time_str.strip()
                    activity_name = activity_name.strip()
                    
                    # Try full timestamp format first
                    try:
                        timestamp = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        # Try HH:MM format (assume today's date)
                        try:
                            t = datetime.strptime(time_str, "%H:%M").time()
                            now = datetime.now()
                            timestamp = datetime.combine(now.date(), t)
                        except ValueError:
                            print(f"[WARNING] Skipping line {line_num}: Invalid time format (use 'YYYY-MM-DD HH:MM:SS' or 'HH:MM')")
                            continue
                    
                    activities.append({
                        'timestamp': timestamp,
                        'activity': activity_name
                    })
                except ValueError as e:
                    print(f"[WARNING] Skipping line {line_num}: {e}")
                    
    except FileNotFoundError:
        print(f"[ERROR] File not found: {file_path}")
        sys.exit(1)
        
    return activities

def main():
    parser = argparse.ArgumentParser(description="Text-Based Elderly Activity Monitor")
    parser.add_argument('input_file', help="Path to input text file with activity logs")
    parser.add_argument('--mode', choices=['train', 'monitor'], required=True, help="Mode: train (learn patterns) or monitor (detect anomalies)")
    parser.add_argument('--profile', default='user_profile.pkl', help="Path to save/load user profile")
    parser.add_argument('--user_id', default='USER_001', help="User ID for new profile")
    
    args = parser.parse_args()
    
    # Initialize User Profile
    if os.path.exists(args.profile):
        print(f"[*] Loading profile from {args.profile}...")
        user_profile = UserProfile.load_profile(args.profile)
        if not user_profile:
            print("[ERROR] Failed to load profile. creating new one.")
            user_profile = UserProfile(args.user_id, 75)
    else:
        if args.mode == 'monitor':
            print("[WARNING] No existing profile found for monitoring. creating new default profile.")
        user_profile = UserProfile(args.user_id, 75)
    
    # Initialize Components
    personalization_engine = PersonalizationEngine(user_profile)
    alert_system = AlertSystem(user_profile)
    
    # Parse Input Data
    print(f"[*] Reading activities from {args.input_file}...")
    log_entries = parse_activity_log(args.input_file)
    print(f"[*] Found {len(log_entries)} entries.")
    
    if args.mode == 'train':
        print("\n=== STARTING TRAINING MODE ===")
        print("Learning user's daily routine patterns...")
        
        for entry in log_entries:
            timestamp = entry['timestamp']
            activity = entry['activity']
            
            # Learn the pattern
            # For text input, we simulate a "high confidence" since it's ground truth data
            confidence = 1.0 
            personalization_engine.learn_pattern(activity, timestamp, confidence)
            # print(f"  [LEARNED] {timestamp}: {activity}")
            
        # Save updated profile
        user_profile.save_profile(args.profile)
        print("\n[OK] Training complete. Profile saved.")
        print(f"Learned patterns for {len(user_profile.normal_activities)} unique activities.")
        
    elif args.mode == 'monitor':
        print("\n=== STARTING MONITORING MODE ===")
        print("Checking for anomalies and generating alerts...")
        
        alerts_generated = 0
        
        for entry in log_entries:
            timestamp = entry['timestamp']
            activity = entry['activity']
            
            # Check for Time-Based Anomalies
            is_time_anomaly = personalization_engine.is_activity_anomalous_for_time(activity, timestamp)
            expected_activity = personalization_engine.get_expected_activity_at_time(timestamp)
            
            # Check for Alert Conditions
            # We assume confidence 1.0 for reported text data, but if it's an anomaly, we flag it
            anomaly_score = 0.0
            if is_time_anomaly:
                anomaly_score = 0.8 # High anomaly score for wrong time
            
            # Generate Alert
            alert = alert_system.generate_alert(activity, 1.0, anomaly_score, timestamp)
            
            if alert:
                print(f"\n[ALERT] {timestamp} - {alert['reason']}")
                print(f"        Activity: {activity}")
                if is_time_anomaly:
                    print(f"        (Unusual for this time. Expected: {expected_activity})")
                alerts_generated += 1
            else:
                # Optional: specific verbose logging
                # print(f"[OK] {timestamp}: {activity}")
                pass
                
        print(f"\n[SUMMARY] Monitoring complete.")
        print(f"Total entries processed: {len(log_entries)}")
        print(f"Total alerts generated: {alerts_generated}")

if __name__ == "__main__":
    main()
