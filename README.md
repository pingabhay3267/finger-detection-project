# Hand Gesture Detection System

A real-time hand gesture detection system that uses computer vision to count fingers and provide suggestions based on hand gestures.

## Features

- Real-time finger counting using laptop camera
- Hand detection and landmark tracking
- Visual feedback with finger count display
- Gesture suggestions based on finger count
- Easy-to-use interface

## Requirements

- Python 3.7+
- OpenCV
- MediaPipe
- NumPy

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Run the hand gesture detector:
```bash
python hand_gesture_detector.py
```

## Usage

1. Run the script
2. Show your hand to the camera
3. The system will detect and count your fingers
4. Suggestions will be displayed based on the finger count
5. Press 'q' to quit

## How it Works

The system uses MediaPipe's hand detection model to:
1. Detect hands in the camera feed
2. Track hand landmarks (21 points per hand)
3. Analyze finger positions to count extended fingers
4. Display real-time feedback with finger count and suggestions

## Gesture Recognition

- **0 fingers**: Fist or no fingers extended
- **1 finger**: One finger extended
- **2 fingers**: Two fingers extended (like peace sign)
- **3 fingers**: Three fingers extended
- **4 fingers**: Four fingers extended
- **5 fingers**: All fingers extended

## Troubleshooting

- Make sure your camera is not being used by other applications
- Ensure good lighting for better hand detection
- Keep your hand within the camera frame
- The system works best with one hand at a time
