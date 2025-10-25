import cv2
import mediapipe as mp
import numpy as np
import math

class HandGestureDetector:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
    def count_fingers(self, landmarks):
        """
        Count the number of extended fingers based on hand landmarks
        """
        # Landmark indices for fingertips and joints
        tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        pip_ids = [3, 6, 10, 14, 18]  # PIP joints (second joint from tip)
        
        fingers = []
        
        # Thumb (special case - compare x coordinates)
        if landmarks[tip_ids[0]].x > landmarks[tip_ids[0] - 1].x:
            fingers.append(1)
        else:
            fingers.append(0)
            
        # Other fingers (compare y coordinates)
        for id in range(1, 5):
            if landmarks[tip_ids[id]].y < landmarks[pip_ids[id]].y:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return sum(fingers)
    
    def detect_gesture(self, image):
        """
        Detect hand gesture and return finger count
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(rgb_image)
        
        finger_count = 0
        hand_detected = False
        
        if results.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_drawing.draw_landmarks(
                    image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Count fingers
                finger_count = self.count_fingers(hand_landmarks.landmark)
                
                # Get hand bounding box
                h, w, c = image.shape
                x_coords = [landmark.x for landmark in hand_landmarks.landmark]
                y_coords = [landmark.y for landmark in hand_landmarks.landmark]
                
                x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
                y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
                
                # Draw bounding box
                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        return image, finger_count, hand_detected

def main():
    # Initialize the detector
    detector = HandGestureDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Hand Gesture Detector Started!")
    print("Show your hand to the camera to detect finger count")
    print("Press 'q' to quit")
    
    while True:
        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect gesture
        processed_frame, finger_count, hand_detected = detector.detect_gesture(frame)
        
        # Display finger count
        if hand_detected:
            # Create a semi-transparent overlay
            overlay = processed_frame.copy()
            cv2.rectangle(overlay, (10, 10), (300, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, processed_frame, 0.3, 0, processed_frame)
            
            # Display finger count with large text
            cv2.putText(processed_frame, f"Fingers: {finger_count}", 
                       (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            
            # Display suggestion
            if finger_count == 0:
                suggestion = "Make a fist or show fingers"
            elif finger_count == 1:
                suggestion = "One finger detected"
            elif finger_count == 2:
                suggestion = "Two fingers detected"
            elif finger_count == 3:
                suggestion = "Three fingers detected"
            elif finger_count == 4:
                suggestion = "Four fingers detected"
            elif finger_count == 5:
                suggestion = "Five fingers detected"
            else:
                suggestion = "Multiple hands detected"
                
            cv2.putText(processed_frame, suggestion, 
                       (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            # No hand detected
            cv2.putText(processed_frame, "No hand detected", 
                       (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(processed_frame, "Show your hand to the camera", 
                       (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display the frame
        cv2.imshow('Hand Gesture Detector', processed_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Hand Gesture Detector stopped!")

if __name__ == "__main__":
    main()
