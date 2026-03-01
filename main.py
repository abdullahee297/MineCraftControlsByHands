from cProfile import label

import cv2
import time 
import mediapipe as mp 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision 

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisualRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path = "hand_landmarker.task"),
    running_mode = VisualRunningMode.IMAGE,
    num_hands = 2
)

detector = HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                  # Thumb
    (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),      # Wist
    (5, 6), (6, 7), (7, 8),                          # Index
    (9, 10), (10, 11), (11, 12),                     # Middle
    (13, 14), (14, 15), (15, 16),                    # Ring
    (17, 18), (18, 19), (19, 20)                     # Pinky
]

p_time = 0
hand_label = "No Hand"


cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    
    if not success:
        break
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(mp.ImageFormat.SRGB,rgb)
    
    result = detector.detect(mp_img)
    
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            h, w, _ = img.shape
            lm_list = []
            x_list = []
            y_list = []
            left_finger = []
            right_finger = []

            
            for lm in hand:
                lm_list.append((int(lm.x*w), int(lm.y*h)))
                x_list.append(int(lm.x*w))
                y_list.append(int(lm.y*h))
            
            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)

            for start, end in HAND_CONNECTIONS:
                cv2.line(img, lm_list[start], lm_list[end], (0, 255, 0), 2)
            
            for x, y in lm_list:
                cv2.circle(img, (x, y), 6, (255, 0, 0), -1)

            if result.handedness:
                labels = []
                for hand_info in result.handedness:
                    labels.append(hand_info[0].category_name)
                    
                
                if len(labels) == 2:
                    hand_label = "Both Hands"
                else:
                    hand_label = labels[0]

                hand_label = hand_label.lower()
                if hand_label == "left":
                    if lm_list[4][0] < lm_list[3][0]:
                        left_finger.append(1)
                    else:
                        left_finger.append(0)

                    tips = [8, 12, 16, 20]
                    pips = [6, 10, 14, 18]

                    for tip, pip in zip(tips, pips):
                        if lm_list[tip][1] < lm_list[pip][1]:
                            left_finger.append(1)
                        else:
                            left_finger.append(0)
                    print(left_finger)

                if hand_label == "right":
                    if lm_list[4][0] > lm_list[3][0]:
                        right_finger.append(1)
                    else:
                        right_finger.append(0)

                    tips = [8, 12, 16, 20]
                    pips = [6, 10, 14, 18]

                    for tip, pip in zip(tips, pips):
                        if lm_list[tip][1] < lm_list[pip][1]:
                            right_finger.append(1)
                        else:
                            right_finger.append(0)
                    print(right_finger)
                    
                    
            # print(f"Hand : {hand_label}")

            cv2.rectangle(img,
                          (x_min, y_min),
                          (x_max, y_max),
                          (0, 255, 0),
                          2)
            
            font = cv2.FONT_HERSHEY_COMPLEX
            font_scale = 0.8
            thickness = 2
            padding = 6

            (tw, th), _ = cv2.getTextSize(hand_label, font, font_scale, thickness)

            text_x = x_min
            text_y = y_min - 10

            # Background rectangle
            cv2.rectangle(
                img,
                (text_x - padding, text_y - th - padding),
                (text_x + tw + padding, text_y + padding),
                (0, 255, 0),
                cv2.FILLED
            )

            # Text on top
            cv2.putText(
                img,
                hand_label,
                (text_x, text_y),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )
            
    c_time = time.time()
    fps = 1 / (c_time - p_time)
    p_time = c_time
    cv2.putText(img,
                f'FPS: {int(fps)}',
                (10, 50),
                cv2.FONT_HERSHEY_COMPLEX,
                1,
                (255, 0, 255),
                2
                )

    
                
    cv2.imshow("MineCraft Controls", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()