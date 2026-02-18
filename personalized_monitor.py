import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from collections import defaultdict
from datetime import datetime, timedelta
import json

# ===========================
# User Profile
# ===========================

def create_activity_pattern():
    return {
        'count': 0,
        'times': [],
        'avg_duration': 0,
        'confidence_scores': []
    }

class UserProfile:
    """Stores user-specific information and learned patterns"""
    def __init__(self, user_id, age, medical_history=None):
        self.user_id = user_id
        self.age = age
        self.medical_history = medical_history if medical_history else []
        self.normal_activities = {}  # Activity patterns learned over time
        self.activity_patterns = defaultdict(create_activity_pattern)
        self.anomaly_threshold = 0.5  # Confidence threshold for alerts
        self.adaptation_rate = 0.05  # How quickly model adapts to user

        # Adjust threshold based on age and history
        if self.age > 80:
            self.anomaly_threshold = 0.4  # More sensitive for older users
        if self.medical_history:
            self.anomaly_threshold -= 0.1  # More sensitive if valid history exists
        
    def update_profile(self, activities):
        """Update user profile with new activity patterns"""
        for activity, count in activities.items():
            if activity not in self.normal_activities:
                self.normal_activities[activity] = 0
            self.normal_activities[activity] += count * self.adaptation_rate
    
    def to_dict(self):
        return {
            'user_id': self.user_id,
            'age': self.age,
            'medical_history': self.medical_history,
            'normal_activities': self.normal_activities,
            'anomaly_threshold': self.anomaly_threshold
        }

    def save_profile(self, filepath):
        """Save user profile to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"[PROFILE] Saved profile for {self.user_id} to {filepath}")

    @staticmethod
    def load_profile(filepath):
        """Load user profile from file"""
        try:
            with open(filepath, 'rb') as f:
                profile = pickle.load(f)
            print(f"[PROFILE] Loaded profile for {profile.user_id} from {filepath}")
            return profile
        except Exception as e:
            print(f"[PROFILE] Error loading profile: {e}")
            return None

# ===========================
# Alert System
# ===========================
class AlertSystem:
    """Generates alerts for unusual activities"""
    
    ALERT_LEVELS = {
        'LOW': 0,
        'MEDIUM': 1,
        'HIGH': 2,
        'CRITICAL': 3
    }
    
    # Activities of concern for elderly
    HIGH_RISK_ACTIVITIES = {
        'FALLING': 3,  # CRITICAL
        'FALLING_DOWN_STAIRS': 3,  # CRITICAL
        'RAPID_DESCENT': 2,  # HIGH
        'LYING_DOWN_UNEXPECTED': 2,  # HIGH - if not during normal sleep hours
        'STANDING_STILL_EXTENDED': 1,  # MEDIUM - possible freeze
        'UNUSUAL_GAIT': 1,  # MEDIUM
    }
    
    def __init__(self, user_profile):
        self.user_profile = user_profile
        self.alert_history = []
        self.last_alert_time = None
        self.alert_cooldown = timedelta(minutes=5)  # Prevent alert spam
    
    def should_alert(self, activity, confidence, anomaly_score):
        """Determine if alert should be triggered"""
        current_time = datetime.now()
        
        # Check cooldown period
        if self.last_alert_time and (current_time - self.last_alert_time) < self.alert_cooldown:
            return False, "COOLDOWN"
        
        # Check anomaly score
        if anomaly_score > 0.7:
            return True, "ANOMALY_DETECTED"
        
        # Check high-risk activities
        if activity in self.HIGH_RISK_ACTIVITIES:
            risk_level = self.HIGH_RISK_ACTIVITIES[activity]
            
            # Adjust risk based on medical history
            if "history_of_falls" in self.user_profile.medical_history:
                if "GAIT" in activity or "STAIRS" in activity:
                    risk_level = max(risk_level, 3)  # Elevate to CRITICAL
            
            if "heart_condition" in self.user_profile.medical_history:
                if "RAPID" in activity or "BREATH" in activity:
                    risk_level = max(risk_level, 3)  # Elevate to CRITICAL

            if risk_level >= 2 and confidence > 0.8:
                return True, f"HIGH_RISK_ACTIVITY: {activity} (Risk Level: {risk_level})"
        
        # Check against user's normal patterns
        if activity not in self.user_profile.normal_activities:
            if confidence < self.user_profile.anomaly_threshold:
                return True, f"UNUSUAL_ACTIVITY: {activity} (confidence: {confidence:.2f})"
        
        return False, "NORMAL"
    
    def generate_alert(self, activity, confidence, anomaly_score, timestamp=None):
        """Generate an alert message"""
        if timestamp is None:
            timestamp = datetime.now()
        
        should_alert, reason = self.should_alert(activity, confidence, anomaly_score)
        
        if should_alert:
            self.last_alert_time = timestamp
            
            alert = {
                'timestamp': timestamp.isoformat(),
                'user_id': self.user_profile.user_id,
                'activity': activity,
                'confidence': confidence,
                'anomaly_score': anomaly_score,
                'reason': reason,
                'user_age': self.user_profile.age
            }
            
            self.alert_history.append(alert)
            return alert
        
        return None

# ===========================
# Anomaly Detection System
# ===========================
class AnomalyDetector:
    """Detects unusual activity patterns using Isolation Forest"""
    def __init__(self, contamination=0.05):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_fitted = False
    
    def fit(self, X):
        """Fit anomaly detector on normal activity data"""
        self.model.fit(X)
        self.is_fitted = True
    
    def predict(self, X):
        """Returns 1 for normal, -1 for anomaly"""
        if not self.is_fitted:
            return np.ones(len(X))
        return self.model.predict(X)
    
    def anomaly_score(self, X):
        """Returns anomaly score (0-1, higher = more anomalous)"""
        if not self.is_fitted:
            return np.zeros(len(X))
        scores = self.model.score_samples(X)
        # Normalize scores to 0-1 range
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        return scores

# ===========================
# Personalization Engine
# ===========================
class PersonalizationEngine:
    """Adapts model to user-specific patterns"""
    
    def __init__(self, user_profile):
        self.user_profile = user_profile
        # activity_patterns is now in user_profile for persistence
        self.adaptation_history = []
    
    def learn_pattern(self, activity, timestamp, confidence, duration=None):
        """Learn user's activity patterns"""
        pattern = self.user_profile.activity_patterns[activity]
        pattern['count'] += 1
        pattern['times'].append(timestamp)
        pattern['confidence_scores'].append(confidence)
        
        if duration:
            # Update average duration
            old_avg = pattern['avg_duration']
            pattern['avg_duration'] = (old_avg * (pattern['count'] - 1) + duration) / pattern['count']
        
        # Update user profile
        self.user_profile.update_profile({activity: 1})
    
    def get_expected_activity_at_time(self, current_time):
        """Predict which activity is most likely at given time"""
        hour = current_time.hour
        day_of_week = current_time.weekday()
        
        # Find most common activities at this time
        likely_activities = {}
        for activity, pattern in self.user_profile.activity_patterns.items():
            if not pattern['times']:
                continue
            
            # Count occurrences at similar times
            count = sum(1 for t in pattern['times'] if t.hour == hour)
            if count > 0:
                likely_activities[activity] = count / len(pattern['times'])
        
        if likely_activities:
            return max(likely_activities, key=likely_activities.get)
        return None
    
    def is_activity_anomalous_for_time(self, activity, timestamp):
        """Check if activity is unusual for this time of day"""
        hour = timestamp.hour
        
        # Check if we have any datafor this activity
        pattern = self.user_profile.activity_patterns.get(activity)
        if not pattern or not pattern['times']:
            # New activity - unusual if we have learned a lot of other things
            # For now, simplistic check: if we know other things for this hour, this is anomalous
            pass
        else:
            # Check if we've seen this activity at this hour before
            count_at_hour = sum(1 for t in pattern['times'] if t.hour == hour)
            if count_at_hour > 0:
                return False  # We've seen it at this hour, so it's normal
        
        # If never seen at this hour, check if we have a strong expectation for something else
        expected = self.get_expected_activity_at_time(timestamp)
        if expected and expected != activity:
            return True
            
        return False

# ===========================
# Real-Time Monitoring System
# ===========================
class ElderlyCareMonitor:
    """Main monitoring system for elderly activity"""
    
    def __init__(self, user_profile, model_path="models/har_lstm_model.h5"):
        self.user_profile = user_profile
        
        # Load trained model
        self.model = tf.keras.models.load_model(model_path)
        
        # Load preprocessing tools
        with open("models/label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)
        with open("models/scaler.pkl", 'rb') as f:
            self.scaler = pickle.load(f)
        with open("models/anomaly_detector.pkl", 'rb') as f:
            self.anomaly_detector = pickle.load(f)
        
        # Initialize systems
        self.alert_system = AlertSystem(user_profile)
        self.personalization_engine = PersonalizationEngine(user_profile)
        
        self.monitoring_data = {
            'predictions': [],
            'alerts': [],
            'learned_patterns': {}
        }
    
    def process_sensor_data(self, sensor_features, timestamp=None):
        """
        Process incoming sensor data and detect activity
        
        Args:
            sensor_features: Array of 561 features from IMU sensors
            timestamp: datetime object (optional)
        
        Returns:
            Dictionary with activity, confidence, alert info
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        # Validate input
        if len(sensor_features) != 561:
            raise ValueError(f"Expected 561 features, got {len(sensor_features)}")
        
        # Scale features
        features_scaled = self.scaler.transform([sensor_features])[0]
        
        # Check for anomaly (loaded model is a sklearn IsolationForest, not our wrapper)
        try:
            # Try calling as wrapper first
            if hasattr(self.anomaly_detector, 'anomaly_score'):
                anomaly_score = self.anomaly_detector.anomaly_score([features_scaled])[0]
            else:
                # If loaded from pickle as raw IsolationForest, use score_samples
                scores = self.anomaly_detector.score_samples([features_scaled])
                anomaly_score = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
                anomaly_score = anomaly_score[0]
        except:
            anomaly_score = 0.0
        
        # Reshape for LSTM
        features_lstm = features_scaled.reshape(1, 1, 561)
        
        # Predict activity and anomaly
        activity_pred, anomaly_pred = self.model.predict(features_lstm, verbose=0)
        
        # Get activity with highest confidence
        activity_idx = np.argmax(activity_pred[0])
        activity = self.label_encoder.classes_[activity_idx]
        confidence = float(activity_pred[0][activity_idx])
        
        # Learn pattern
        self.personalization_engine.learn_pattern(activity, timestamp, confidence)
        
        # Generate alert if needed
        alert = self.alert_system.generate_alert(activity, confidence, anomaly_score, timestamp)
        
        # Check if activity is anomalous for time of day
        time_anomaly = self.personalization_engine.is_activity_anomalous_for_time(activity, timestamp)
        
        result = {
            'timestamp': timestamp.isoformat(),
            'activity': activity,
            'confidence': confidence,
            'anomaly_score': float(anomaly_score),
            'anomaly_detected': bool(anomaly_score > 0.7),
            'time_anomaly': time_anomaly,
            'alert': alert,
            'adaptation_level': len(self.personalization_engine.activity_patterns) / len(self.label_encoder.classes_)
        }
        
        self.monitoring_data['predictions'].append(result)
        if alert:
            self.monitoring_data['alerts'].append(alert)
        
        return result
    
    def get_health_summary(self):
        """Get summary of user's activity patterns"""
        if not self.monitoring_data['predictions']:
            return {}
        
        activities = [p['activity'] for p in self.monitoring_data['predictions']]
        activity_counts = pd.Series(activities).value_counts().to_dict()
        
        return {
            'total_observations': len(self.monitoring_data['predictions']),
            'total_alerts': len(self.monitoring_data['alerts']),
            'activity_distribution': activity_counts,
            'learned_activities': len(self.personalization_engine.activity_patterns),
            'adaptation_progress': self.user_profile.adaptation_rate * len(self.personalization_engine.activity_patterns),
            'user_profile': self.user_profile.to_dict()
        }
    
    def get_recent_alerts(self, n=10):
        """Get last N alerts"""
        return self.monitoring_data['alerts'][-n:]
    
    def export_monitoring_data(self, filename):
        """Export monitoring data to JSON"""
        data = {
            'user_profile': self.user_profile.to_dict(),
            'monitoring_summary': self.get_health_summary(),
            'recent_alerts': self.get_recent_alerts(),
            'total_predictions': len(self.monitoring_data['predictions'])
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"✅ Data exported to {filename}")

# ===========================
# Example Usage
# ===========================
if __name__ == "__main__":
    # Create user profile
    user_profile = UserProfile(
        user_id="USER_001",
        age=75,
    )
    
    # Initialize monitor
    print("🏥 Initializing Elderly Care Monitor...")
    monitor = ElderlyCareMonitor(user_profile)
    
    print("✅ Monitor initialized successfully!")
    print(f"\nMonitoring for: {user_profile.user_id} (Age: {user_profile.age})")
    
    # Simulate sensor data
    print("\n📊 Simulating sensor data (DEMO MODE)...")
    print("NOTE: This simulates random activities to test the profile system.")
    print("      For real monitoring, run 'video_based_monitor.py'.")
    
    # Get available classes
    available_classes = monitor.label_encoder.classes_
    
    for i in range(20):
        # Simulate alternating activities for demo purposes
        # We manually construct a result to show profile adaptation
        # (Real sensor data would require valid sensor readings)
        
        simulated_activity = available_classes[i % len(available_classes)]
        confidence = 0.85 + (np.random.random() * 0.1)
        
        # Manually trigger learning for demo
        monitor.personalization_engine.learn_pattern(simulated_activity, datetime.now(), confidence)
        
        # Check simple alerts
        alert = None
        if "FALLING" in simulated_activity or "UNUSUAL" in simulated_activity:
            alert = {
                'reason': f"Simulated {simulated_activity}",
                'activity': simulated_activity,
                'timestamp': datetime.now()
            }
            monitor.alert_system.alert_history.append(alert)
        
        if alert:
            print(f"\n🚨 ALERT: {alert['reason']}")
        else:
            print(f"✓ Activity: {simulated_activity} (confidence: {confidence:.2f})")
    
    # Get summary
    print("\n📈 Health Summary:")
    summary = monitor.get_health_summary()
    print(json.dumps(summary, indent=2, default=str))
    
    # Export data
    monitor.export_monitoring_data("data/monitoring_report.json")
