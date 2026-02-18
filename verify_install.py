import sys
import os

print(f"Python Executable: {sys.executable}")
print(f"Python Version: {sys.version}")

print("\nAttempting to import mediapipe...")
try:
    import mediapipe
    print(f"✅ Success! MediaPipe location: {os.path.dirname(mediapipe.__file__)}")
except ImportError as e:
    print(f"❌ ImportError: {e}")
except Exception as e:
    print(f"❌ Other Error: {e}")

print("\nChecking pip packages visible to this python:")
try:
    import pkg_resources
    installed_packages = [d.project_name for d in pkg_resources.working_set]
    print(f"Found {len(installed_packages)} packages.")
    if 'mediapipe' in installed_packages:
        print("✅ 'mediapipe' is in the installed package list.")
    else:
        print("❌ 'mediapipe' is NOT in the installed package list.")
except ImportError:
    print("pkg_resources not available.")
