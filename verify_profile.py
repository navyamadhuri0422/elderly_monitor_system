
from personalized_monitor import UserProfile
import sys

def verify():
    print("Testing profile load...")
    profile = UserProfile.load_profile("user_profile.pkl")
    if not profile:
        print("FAIL: Could not load profile")
        sys.exit(1)
        
    print(f"User: {profile.user_id}")
    print(f"Activities found: {len(profile.activity_patterns)}")
    
    expected = ["Breakfast", "Reading", "Lunch", "Watching TV", "Sleeping"]
    found = list(profile.activity_patterns.keys())
    
    print("Found activities:", found)
    
    for activity in expected:
        if activity not in found:
            print(f"FAIL: Expected activity '{activity}' not found")
            sys.exit(1)
            
    # Check if times are stored
    for activity, pattern in profile.activity_patterns.items():
        if not pattern['times']:
            print(f"FAIL: No times stored for {activity}")
            sys.exit(1)
            
    print("SUCCESS: Profile verification passed")

if __name__ == "__main__":
    verify()
