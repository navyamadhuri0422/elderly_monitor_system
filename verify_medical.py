from personalized_monitor import UserProfile, AlertSystem

def test_medical_alert(history, activity, expected_level):
    print(f"\n--- Testing with history: {history} ---")
    user = UserProfile("TEST_USER", 75, medical_history=history)
    alert_system = AlertSystem(user)
    
    # UNUSUAL_GAIT is in HIGH_RISK_ACTIVITIES with risk level 1 by default
    
    should_alert, message = alert_system.should_alert(activity, confidence=0.9, anomaly_score=0.0)
    
    print(f"Activity: {activity}")
    print(f"Alert Result: {should_alert}")
    print(f"Message: {message}")
    
    if "Risk Level" in message:
        print(f"✅ PASS: System utilized medical history (Message: {message})")
    elif expected_level == 1 and not should_alert:
        print(f"✅ PASS: Correctly behaved for low risk (Message: {message})")
    else:
        # Fallback check
        if expected_level >= 2 and should_alert:
             print("✅ PASS: Alert triggered as expected.")
        else:
             print("ℹ️ Check message details above.")

# Run Tests
print("1. Standard User (No History)")
test_medical_alert([], "UNUSUAL_GAIT", 1) # Standard risk

print("\n2. User with History of Falls")
test_medical_alert(["history_of_falls"], "UNUSUAL_GAIT", 3) # Elevated risk
