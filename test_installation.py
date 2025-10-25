#!/usr/bin/env python3
"""
Test script to verify installation and camera access
"""

import sys
import cv2
import numpy as np

def test_imports():
    """Test if all required packages are installed"""
    print("🔍 Testing package imports...")
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
        print(f"   OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
        print(f"   NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    return True

def test_camera():
    """Test camera access"""
    print("\n📷 Testing camera access...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Camera could not be opened")
        print("   Possible solutions:")
        print("   1. Grant camera permission in System Preferences")
        print("   2. Make sure no other app is using the camera")
        print("   3. Try running from a different terminal")
        return False
    
    print("✅ Camera opened successfully")
    
    # Try to read a frame
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not read from camera")
        cap.release()
        return False
    
    print("✅ Successfully read frame from camera")
    print(f"   Frame size: {frame.shape[1]}x{frame.shape[0]}")
    
    cap.release()
    return True

def main():
    print("🧪 Hand Gesture Detection - Installation Test")
    print("=" * 50)
    
    # Test Python version
    print(f"🐍 Python version: {sys.version}")
    
    # Test imports
    if not test_imports():
        print("\n❌ Installation test failed - missing packages")
        print("Run: pip3 install opencv-python numpy")
        return
    
    # Test camera
    if not test_camera():
        print("\n❌ Camera test failed")
        print("Check camera permissions in System Preferences")
        return
    
    print("\n🎉 All tests passed! Your system is ready!")
    print("\nTo run the hand gesture detector:")
    print("python3 simple_hand_detector.py")

if __name__ == "__main__":
    main()
