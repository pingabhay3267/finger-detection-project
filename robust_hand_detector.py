import cv2
import numpy as np

class RobustHandDetector:
    def __init__(self):
        # Initialize background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.finger_count_history = []
        
    def detect_hand_contour(self, frame):
        """
        Detect hand using improved contour analysis
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define skin color range in HSV (more inclusive)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create mask for skin color
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest contour (likely the hand)
        if contours:
            # Filter contours by area
            valid_contours = [c for c in contours if cv2.contourArea(c) > 3000]
            if valid_contours:
                hand_contour = max(valid_contours, key=cv2.contourArea)
                return hand_contour, mask
        return None, mask
    
    def count_fingers_robust(self, contour):
        """
        Robust finger counting with multiple fallback methods
        """
        if contour is None:
            return 0
        
        try:
            # Method 1: Convex hull defects (most accurate when it works)
            finger_count = self.count_fingers_convex_hull(contour)
            if finger_count > 0:
                return finger_count
                
            # Method 2: Contour area analysis (fallback)
            finger_count = self.count_fingers_area_based(contour)
            if finger_count > 0:
                return finger_count
                
            # Method 3: Simple heuristic (last resort)
            return self.count_fingers_heuristic(contour)
            
        except Exception as e:
            print(f"Error in finger counting: {e}")
            return 0
    
    def count_fingers_convex_hull(self, contour):
        """
        Count fingers using convex hull defects
        """
        try:
            # Approximate the contour
            epsilon = 0.0005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(approx) < 5:
                return 0
                
            # Find convex hull
            hull = cv2.convexHull(approx, returnPoints=False)
            
            if len(hull) > 3:
                # Find convexity defects
                defects = cv2.convexityDefects(approx, hull)
                
                if defects is not None and len(defects) > 0:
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
                            angle = np.arccos(np.clip((b**2 + c**2 - a**2) / (2*b*c), -1, 1))
                            
                            # If angle is less than 90 degrees, it's a finger
                            if angle <= np.pi/2:
                                finger_count += 1
                    
                    return min(finger_count, 5)  # Cap at 5 fingers
            
            return 0
            
        except Exception:
            return 0
    
    def count_fingers_area_based(self, contour):
        """
        Count fingers based on contour area and complexity
        """
        try:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if area < 1000:
                return 0
            
            # Calculate contour complexity
            if perimeter > 0:
                complexity = area / (perimeter * perimeter)
                
                # Map complexity to finger count
                if complexity < 0.1:
                    return 5  # Very complex, likely open hand
                elif complexity < 0.15:
                    return 4
                elif complexity < 0.2:
                    return 3
                elif complexity < 0.25:
                    return 2
                elif complexity < 0.3:
                    return 1
                else:
                    return 0  # Very simple, likely fist
            
            return 0
            
        except Exception:
            return 0
    
    def count_fingers_heuristic(self, contour):
        """
        Simple heuristic based on contour area
        """
        try:
            area = cv2.contourArea(contour)
            
            if area < 2000:
                return 0
            elif area < 5000:
                return 1
            elif area < 8000:
                return 2
            elif area < 12000:
                return 3
            elif area < 16000:
                return 4
            else:
                return 5
                
        except Exception:
            return 0
    
    def smooth_finger_count(self, finger_count):
        """
        Smooth finger count using history to reduce jitter
        """
        self.finger_count_history.append(finger_count)
        
        # Keep only last 5 readings
        if len(self.finger_count_history) > 5:
            self.finger_count_history.pop(0)
        
        # Return most common value
        if len(self.finger_count_history) >= 3:
            return max(set(self.finger_count_history), key=self.finger_count_history.count)
        
        return finger_count
    
    def detect_gesture(self, frame):
        """
        Detect hand gesture and return finger count
        """
        try:
            # Detect hand contour
            hand_contour, mask = self.detect_hand_contour(frame)
            
            finger_count = 0
            hand_detected = False
            
            if hand_contour is not None and cv2.contourArea(hand_contour) > 3000:
                hand_detected = True
                
                # Draw contour
                cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
                
                # Count fingers
                finger_count = self.count_fingers_robust(hand_contour)
                
                # Smooth the result
                finger_count = self.smooth_finger_count(finger_count)
                
                # Get bounding rectangle
                try:
                    x, y, w, h = cv2.boundingRect(hand_contour)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                except Exception:
                    pass
            
            return frame, finger_count, hand_detected
            
        except Exception as e:
            print(f"Detection error: {e}")
            return frame, 0, False

def main():
    # Initialize the detector
    detector = RobustHandDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Robust Hand Gesture Detector Started!")
    print("Show your hand to the camera to detect finger count")
    print("Press 'q' to quit")
    print("This version has improved error handling and smoothing")
    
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
        cv2.imshow('Robust Hand Gesture Detector', processed_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Robust Hand Gesture Detector stopped!")

if __name__ == "__main__":
    main()
