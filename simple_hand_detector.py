import cv2
import numpy as np

class SimpleHandDetector:
    def __init__(self):
        # Initialize background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        
    def detect_hand_contour(self, frame):
        """
        Detect hand using contour analysis
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define skin color range in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create mask for skin color
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest contour (likely the hand)
        if contours:
            hand_contour = max(contours, key=cv2.contourArea)
            return hand_contour, mask
        return None, mask
    
    def count_fingers_simple(self, contour):
        """
        Simple finger counting using contour analysis
        """
        if contour is None:
            return 0
        
        try:
            # Approximate the contour
            epsilon = 0.0005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Find convex hull
            hull = cv2.convexHull(approx, returnPoints=False)
            
            if len(hull) > 3:
                try:
                    # Find convexity defects
                    defects = cv2.convexityDefects(approx, hull)
                    
                    if defects is not None:
                        finger_count = 0
                        for i in range(defects.shape[0]):
                            s, e, f, d = defects[i, 0]
                            start = tuple(approx[s][0])
                            end = tuple(approx[e][0])
                            far = tuple(approx[f][0])
                            
                            # Calculate the angle between the lines
                            a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                            b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                            c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                            
                            # Calculate angle using cosine rule
                            if b != 0 and c != 0:
                                angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c))
                                
                                # If angle is less than 90 degrees, it's a finger
                                if angle <= np.pi/2:
                                    finger_count += 1
                        
                        return min(finger_count, 5)  # Cap at 5 fingers
                except cv2.error:
                    # If convexity defects fail, use simple contour analysis
                    return self.count_fingers_alternative(contour)
            
            return 0
            
        except Exception as e:
            print(f"Error in finger counting: {e}")
            return 0
    
    def count_fingers_alternative(self, contour):
        """
        Alternative finger counting method using contour moments
        """
        try:
            # Get contour moments
            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                return 0
            
            # Get contour area and perimeter
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Simple heuristic based on contour complexity
            if area < 1000:
                return 0
            elif area < 5000:
                return 1
            elif area < 10000:
                return 2
            elif area < 15000:
                return 3
            elif area < 20000:
                return 4
            else:
                return 5
                
        except Exception:
            return 0
    
    def detect_gesture(self, frame):
        """
        Detect hand gesture and return finger count
        """
        try:
            # Detect hand contour
            hand_contour, mask = self.detect_hand_contour(frame)
            
            finger_count = 0
            hand_detected = False
            
            if hand_contour is not None and cv2.contourArea(hand_contour) > 5000:
                hand_detected = True
                
                # Draw contour
                cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
                
                # Count fingers with error handling
                try:
                    finger_count = self.count_fingers_simple(hand_contour)
                except Exception as e:
                    print(f"Finger counting error: {e}")
                    finger_count = 0
                
                # Get bounding rectangle
                try:
                    x, y, w, h = cv2.boundingRect(hand_contour)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                except Exception:
                    pass  # Skip drawing if there's an error
            
            return frame, finger_count, hand_detected
            
        except Exception as e:
            print(f"Detection error: {e}")
            return frame, 0, False

def main():
    # Initialize the detector
    detector = SimpleHandDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Simple Hand Gesture Detector Started!")
    print("Show your hand to the camera to detect finger count")
    print("Press 'q' to quit")
    print("Note: This is a simplified version without MediaPipe")
    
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
            cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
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
        cv2.imshow('Simple Hand Gesture Detector', processed_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Simple Hand Gesture Detector stopped!")

if __name__ == "__main__":
    main()
