#!/bin/bash

echo "Installing Hand Gesture Detection System..."
echo "=========================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Python 3 is not installed. Please install Python 3.7+ first."
    exit 1
fi

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "pip3 is not installed. Please install pip first."
    exit 1
fi

# Install requirements
echo "Installing required packages..."
pip3 install -r requirements.txt

echo ""
echo "Installation complete!"
echo ""
echo "To run the hand gesture detector:"
echo "python3 hand_gesture_detector.py"
echo ""
echo "Make sure your camera is connected and not being used by other applications."
