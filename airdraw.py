import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = np.ones((720, 1280, 3), dtype=np.uint8) * 255  # White background

# Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Drawing vars
prev_x, prev_y = 0, 0
drawing = False
mode = 'draw'  # 'draw' or 'erase'
brush_color = (0, 0, 0)  # Black
eraser_color = (255, 255, 255)
brush_thickness = 5
eraser_thickness = 50

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = handLms.landmark

            x_tip = int(lmList[8].x * 1280)
            y_tip = int(lmList[8].y * 720)
            x_base = int(lmList[6].x * 1280)
            y_base = int(lmList[6].y * 720)

            # Visualize finger tip
            cv2.circle(frame, (x_tip, y_tip), 10, (255, 0, 255), -1)

            dist = np.hypot(x_tip - x_base, y_tip - y_base)
            drawing = dist < 80  # Gesture: finger pressed down

            if drawing:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x_tip, y_tip

                if mode == 'draw':
                    cv2.line(canvas, (prev_x, prev_y), (x_tip, y_tip), brush_color, brush_thickness)
                else:
                    cv2.line(canvas, (prev_x, prev_y), (x_tip, y_tip), eraser_color, eraser_thickness)

                prev_x, prev_y = x_tip, y_tip
            else:
                prev_x, prev_y = 0, 0

            # Show hand landmarks (optional)
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Combine frame and canvas
    overlay = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

    # Show current mode
    cv2.rectangle(overlay, (10, 10), (300, 60), (255, 255, 255), -1)
    cv2.putText(overlay, f"Mode: {mode.upper()}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Air Drawing", overlay)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 255  # Clear to white
    elif key == ord('e'):
        mode = 'erase' if mode == 'draw' else 'draw'

cap.release()
cv2.destroyAllWindows()
