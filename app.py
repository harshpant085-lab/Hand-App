import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import sys
import time

# Configure PyAutoGUI settings
pyautogui.FAILSAFE = False # Prevent errors moving mouse to edges

# Setup MediaPipe Tasks setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Create a hand landmarker instance with the live stream mode:
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
landmarker = HandLandmarker.create_from_options(options)

# Get screen resolution
screen_width, screen_height = pyautogui.size()

# Initialize Camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera.")
    sys.exit()

cam_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
cam_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Variables for smoothing movement
smoothening = 5
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

# Track the grabbing state
is_grabbing = False

# Function to calculate distance between two landmarks
def calculate_distance(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

print("Started Camera. Move your hand to control the mouse.")
print("Pinch your index finger and thumb to GRAB any window.")
print("Unpinch to RELEASE.")
print("Press 'q' in the camera window to quit.")

while True:
    success, frame = cap.read()
    if not success:
        continue

    # Flip the frame horizontally for a more natural interaction (mirror view)
    frame = cv2.flip(frame, 1)
    
    # Optional active frame where the mouse actually moves (to make reaching edges easier)
    frame_r = 100 
    cv2.rectangle(frame, (frame_r, frame_r), (cam_width - frame_r, cam_height - frame_r), (255, 0, 255), 2)
    
    # Convert the BGR image to RGB before processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Get the current timestamp in milliseconds
    timestamp_ms = int(time.time() * 1000)
    
    # Process the video frame
    try:
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
    except Exception as e:
        print(f"Error processing frame: {e}")
        continue

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0] # Get first hand
        
        # Get landmarks for Index Tip (8) and Thumb Tip (4)
        index_tip = hand_landmarks[8]
        thumb_tip = hand_landmarks[4]
        
        # Distance calculated normalized to make it scale invariant
        distance = calculate_distance(index_tip, thumb_tip)

        # Map index finger coordinates to screen coordinates
        index_x, index_y = int(index_tip.x * cam_width), int(index_tip.y * cam_height)
        thumb_x, thumb_y = int(thumb_tip.x * cam_width), int(thumb_tip.y * cam_height)
        
        # Convert coordinates
        screen_x = np.interp(index_x, (frame_r, cam_width - frame_r), (0, screen_width))
        screen_y = np.interp(index_y, (frame_r, cam_height - frame_r), (0, screen_height))
        
        # Smooth cursor movement to prevent jitter
        curr_x = prev_x + (screen_x - prev_x) / smoothening
        curr_y = prev_y + (screen_y - prev_y) / smoothening
        
        # Move the mouse
        try:
            pyautogui.moveTo(curr_x, curr_y)
        except Exception:
            pass
            
        prev_x, prev_y = curr_x, curr_y

        # Visual feedback on fingers
        cv2.circle(frame, (index_x, index_y), 10, (255, 0, 0), cv2.FILLED)
        cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 0, 255), cv2.FILLED)
        cv2.line(frame, (index_x, index_y), (thumb_x, thumb_y), (0, 255, 0), 3)

        # If distance is small, it's a GRAB (like holding down left mouse button)
        if distance < 0.05: # Pinch threshold
            cx, cy = (index_x + thumb_x) // 2, (index_y + thumb_y) // 2
            cv2.circle(frame, (cx, cy), 15, (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, "GRABBING!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            
            if not is_grabbing:
                pyautogui.mouseDown()
                is_grabbing = True
        else:
            cv2.putText(frame, "OPEN (Move Mouse)", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            if is_grabbing:
                pyautogui.mouseUp()
                is_grabbing = False
                
    # Display the tracking window
    cv2.imshow("Hand Tracking App Mover (Press 'q' to Exit)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
if is_grabbing:
    pyautogui.mouseUp() # Ensure mouse is released if script exits while dragging

cap.release()
cv2.destroyAllWindows()
landmarker.close()
