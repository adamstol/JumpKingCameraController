import cv2
import numpy as np
import mediapipe as mp
from pynput.keyboard import Key, Controller
import time

keyboard = Controller()

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

left_down = False
right_down = False
jump_down = False

def press(k):
    keyboard.press(k)

def release(k):
    keyboard.release(k)

def draw_label(img, text, x, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2

    # strong outline for contrast
    cv2.putText(img, text, (x, y),
                font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y),
                font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)

    hands = []
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            hands.append(hand[8])

    # ----------------------------
    # ZONES
    # ----------------------------
    LEFT_X  = 0.25
    RIGHT_X = 0.75
    MID_L   = 0.40
    MID_R   = 0.60
    TOP_Y   = 0.30
    BOT_Y   = 0.70

    move_left = move_right = False
    jump_left = jump_center = jump_right = False

    for hnd in hands:
        x, y = hnd.x, hnd.y

        if y > BOT_Y:
            if x < LEFT_X:
                move_left = True
            elif x > RIGHT_X:
                move_right = True

        if y < TOP_Y:
            if x < LEFT_X:
                jump_left = True
            elif x > RIGHT_X:
                jump_right = True
            elif MID_L < x < MID_R:
                jump_center = True

    # ----------------------------
    # INPUT (UNCHANGED)
    # ----------------------------
    if move_left:
        if not left_down:
            press(Key.left)
            left_down = True
        if right_down:
            release(Key.right)
            right_down = False
    elif move_right:
        if not right_down:
            press(Key.right)
            right_down = True
        if left_down:
            release(Key.left)
            left_down = False
    else:
        if left_down:
            release(Key.left)
            left_down = False
        if right_down:
            release(Key.right)
            right_down = False

    any_jump = jump_left or jump_center or jump_right

    if any_jump:
        if not jump_down:
            press(Key.space)
            jump_down = True

        if jump_left:
            press(Key.left)
            release(Key.right)
        elif jump_right:
            press(Key.right)
            release(Key.left)
        else:
            release(Key.left)
            release(Key.right)

    else:
        if jump_down:
            release(Key.space)
            jump_down = False
            release(Key.left)
            release(Key.right)

    # =========================================================
    # RENDER PIPELINE (FIXED ORDER)
    # =========================================================

    overlay = frame.copy()

    MOVE_COLOR = (255, 180, 0)
    JUMP_COLOR = (0, 80, 255)

    def fill(x1, x2, y1, y2, color):
        cv2.rectangle(
            overlay,
            (int(x1 * w), int(y1 * h)),
            (int(x2 * w), int(y2 * h)),
            color,
            -1
        )

    def border(x1, x2, y1, y2, color):
        cv2.rectangle(
            frame,
            (int(x1 * w), int(y1 * h)),
            (int(x2 * w), int(y2 * h)),
            color,
            2
        )

    # STEP 1: fills
    fill(0.0, LEFT_X, BOT_Y, 1.0, MOVE_COLOR)
    fill(RIGHT_X, 1.0, BOT_Y, 1.0, MOVE_COLOR)

    fill(0.0, LEFT_X, 0.0, TOP_Y, JUMP_COLOR)
    fill(MID_L, MID_R, 0.0, TOP_Y, JUMP_COLOR)
    fill(RIGHT_X, 1.0, 0.0, TOP_Y, JUMP_COLOR)

    # STEP 2: blend ONCE
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # STEP 3: borders
    border(0.0, LEFT_X, BOT_Y, 1.0, MOVE_COLOR)
    border(RIGHT_X, 1.0, BOT_Y, 1.0, MOVE_COLOR)

    border(0.0, LEFT_X, 0.0, TOP_Y, JUMP_COLOR)
    border(MID_L, MID_R, 0.0, TOP_Y, JUMP_COLOR)
    border(RIGHT_X, 1.0, 0.0, TOP_Y, JUMP_COLOR)

    # STEP 4: TEXT LAST (FORCED ON TOP)
    draw_label(frame, "MOVE LEFT",  int(0.02 * w), int((BOT_Y * h) + 25))
    draw_label(frame, "MOVE RIGHT", int((RIGHT_X * w) + 10), int((BOT_Y * h) + 25))

    draw_label(frame, "JUMP LEFT",  int(0.02 * w), int(0.05 * h))
    draw_label(frame, "JUMP",       int(MID_L * w) + 10, int(0.05 * h))
    draw_label(frame, "JUMP RIGHT", int((RIGHT_X * w) + 10), int(0.05 * h))

    # hand markers
    for hnd in hands:
        cv2.circle(frame, (int(hnd.x * w), int(hnd.y * h)), 8, (0, 255, 0), -1)

    cv2.imshow("Jump King Camera Controls", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# cleanup
if left_down:
    release(Key.left)
if right_down:
    release(Key.right)
if jump_down:
    release(Key.space)
    release(Key.left)
    release(Key.right)

cap.release()
cv2.destroyAllWindows()