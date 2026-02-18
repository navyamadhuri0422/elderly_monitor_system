"""
Configuration Template for Elderly Care Monitoring System

Copy this file and customize for your specific setup.
Then use it in your monitoring scripts.
"""

# ===========================
# USER PROFILES
# ===========================

USERS = {
    "USER_001": {
        "name": "John Doe",
        "age": 75,
        "emergency_contacts": [
            {
                "name": "Sarah Doe",
                "relationship": "Daughter",
                "phone": "+1-555-0100",
                "email": "sarah@example.com"
            },
            {
                "name": "Emergency",
                "relationship": "Hospital",
                "phone": "911",
                "email": None
            }
        ],
        "normal_sleep_hours": "10:00 PM - 7:00 AM",
        "mobility_concerns": "Arthritis - limited stair climbing",
        "fall_risk": "HIGH"  # LOW, MEDIUM, HIGH, CRITICAL
    },
    
    "USER_002": {
        "name": "Jane Smith",
        "age": 82,
        "emergency_contacts": [
            {
                "name": "Michael Smith",
                "relationship": "Son",
                "phone": "+1-555-0101",
                "email": "michael@example.com"
            }
        ],
        "normal_sleep_hours": "11:00 PM - 6:00 AM",
        "mobility_concerns": "Heart disease - avoid strenuous activity",
        "fall_risk": "CRITICAL"
    }
}

# ===========================
# ALERT THRESHOLDS
# ===========================

ALERT_CONFIG = {
    # Anomaly detection thresholds
    "anomaly_score_threshold": 0.7,      # 0-1, higher = more strict
    "activity_confidence_threshold": 0.5, # 0-1, lower = more alerts
    
    # Alert cooldown (prevent spam)
    "alert_cooldown_minutes": 5,
    
    # High-risk activities (consider severity)
    "high_risk_activities": {
        "FALLING": {
            "severity": "CRITICAL",
            "alert_probability": 1.0,  # Always alert
            "notify_emergency": True
        },
        "FALLING_DOWN_STAIRS": {
            "severity": "CRITICAL",
            "alert_probability": 1.0,
            "notify_emergency": True
        },
        "RAPID_DESCENT": {
            "severity": "HIGH",
            "alert_probability": 0.9,
            "notify_emergency": True
        },
        "LYING_DOWN_UNEXPECTED": {
            "severity": "HIGH",
            "alert_probability": 0.8,
            "notify_emergency": False
        },
        "STANDING_STILL_EXTENDED": {
            "severity": "MEDIUM",
            "alert_probability": 0.6,
            "notify_emergency": False
        }
    }
}

# ===========================
# PERSONALIZATION SETTINGS
# ===========================

PERSONALIZATION_CONFIG = {
    # How fast the model adapts to user patterns
    "adaptation_rate": 0.05,  # 0.01 (slow) to 0.2 (fast)
    
    # Time required to establish a pattern (in days)
    "pattern_learning_days": 3,
    
    # How many different activities before considered "normal"
    "min_activities_for_pattern": 5,
    
    # Adjust confidence thresholds per user (by fall risk)
    "confidence_by_risk": {
        "LOW": 0.6,      # More lenient for low-risk
        "MEDIUM": 0.5,
        "HIGH": 0.4,     # More strict for high-risk (catch more)
        "CRITICAL": 0.3  # Very strict for critical
    }
}

# ===========================
# NOTIFICATION SETTINGS
# ===========================

NOTIFICATION_CONFIG = {
    # Email settings (optional)
    "email_enabled": False,
    "email_provider": "gmail",  # gmail, sendgrid, aws_ses
    "email_from": "alerts@elderly-care.com",
    
    # SMS settings (optional)
    "sms_enabled": False,
    "sms_provider": "twilio",
    "sms_from": "+1-555-ALERT1",
    
    # Push notification (optional)
    "push_enabled": False,
    "push_service": "firebase",
    
    # Local log only (default)
    "log_enabled": True,
    "log_file": "data/alerts.log"
}

# ===========================
# MODEL SETTINGS
# ===========================

MODEL_CONFIG = {
    # LSTM model parameters
    "lstm_units_layer1": 128,
    "lstm_units_layer2": 64,
    "dense_units": 64,
    "activity_dense_units": 32,
    "anomaly_dense_units": 16,
    
    # Dropout rates
    "dropout_rate_lstm": 0.3,
    "dropout_rate_dense": 0.2,
    
    # Loss weights (activity vs anomaly)
    "activity_loss_weight": 1.0,
    "anomaly_loss_weight": 0.3,
    
    # Training parameters
    "batch_size": 32,
    "epochs": 30,
    "learning_rate": 0.001,
    "validation_split": 0.2
}

# ===========================
# ANOMALY DETECTOR SETTINGS
# ===========================

ANOMALY_DETECTOR_CONFIG = {
    # Isolation Forest contamination rate
    "contamination_rate": 0.05,  # Expect 5% anomalies in normal data
    
    # What constitutes an anomaly
    "outlier_threshold": 0.7,    # 0-1, higher = stricter
    
    # Retrain frequency
    "retrain_days": 30,          # Retrain anomaly detector monthly
}

# ===========================
# LOGGING & REPORTING
# ===========================

LOGGING_CONFIG = {
    # Log level: DEBUG, INFO, WARNING, ERROR
    "log_level": "INFO",
    
    # Log format
    "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    
    # Report generation
    "daily_report": True,
    "weekly_report": True,
    "monthly_report": True,
    
    # Report destination
    "report_path": "data/reports/",
    
    # Data retention (days)
    "retention_days": 90
}

# ===========================
# INTEGRATION SETTINGS
# ===========================

INTEGRATION_CONFIG = {
    # IoT/Wearable devices
    "devices": {
        "wearable_1": {
            "type": "fitbit",
            "user_id": "USER_001",
            "api_token": "YOUR_TOKEN_HERE"
        },
        "smartwatch_1": {
            "type": "apple_watch",
            "user_id": "USER_002",
            "api_token": "YOUR_TOKEN_HERE"
        }
    },
    
    # External services
    "hospital_system": {
        "enabled": False,
        "api_url": "https://hospital-api.example.com",
        "api_key": "YOUR_KEY_HERE"
    },
    
    # Cloud storage (optional)
    "cloud_storage": {
        "enabled": False,
        "provider": "aws_s3",  # aws_s3, azure_blob, gcp
        "bucket": "elderly-care-backup"
    }
}

# ===========================
# USAGE EXAMPLE
# ===========================

if __name__ == "__main__":
    from monitoring_hub import MonitoringHub
    
    # Initialize hub
    hub = MonitoringHub()
    
    # Register users from config
    for user_id, user_config in USERS.items():
        hub.register_user(
            user_id=user_id,
            name=user_config["name"],
            age=user_config["age"],
            emergency_contacts=user_config["emergency_contacts"]
        )
    
    # Configure alert system for each user
    for user_id, monitor in hub.monitors.items():
        monitor.alert_system.anomaly_threshold = (
            ALERT_CONFIG["activity_confidence_threshold"]
        )
        monitor.user_profile.anomaly_threshold = (
            ALERT_CONFIG["activity_confidence_threshold"]
        )
        monitor.user_profile.adaptation_rate = (
            PERSONALIZATION_CONFIG["adaptation_rate"]
        )
    
    print("✅ System configured with custom settings!")
    print(f"📝 Monitoring {len(USERS)} users:")
    for user_id, user_config in USERS.items():
        print(f"   - {user_config['name']} ({user_id})")
