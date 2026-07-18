import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# VIDEO
cap = cv2.VideoCapture("input_video.mp4")
# cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error opening video")
    exit()

# MEDIAPIPE

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# LANDMARKS
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [472, 473, 474, 475]

LEFT_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EAR = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

# BUFFERS

iris_buffer = deque(maxlen=7)
ear_buffer = deque(maxlen=7)
#CALIB
CALIB_FRAMES = 30
calib_count = 0
iris_center = 0.0
calibrated = False

# THRESHOLDS (RELATIVE)
IRIS_MOVE_THRESHOLD = 0.04   # relative to your center
EAR_DOWN_THRESHOLD = 0.18

print("Calibration: look straight at the camera for 2 seconds")

# MAIN LOOP

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "Calibrating..."

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # -------------------------
        # EAR (DOWN)
        # -------------------------
        left_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in LEFT_EAR])
        right_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in RIGHT_EAR])
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2
        ear_buffer.append(ear)
        ear_s = np.mean(ear_buffer)

        # -------------------------
        # IRIS RATIO
        # -------------------------
        le_l, le_r = lm[LEFT_EYE_CORNERS[0]].x, lm[LEFT_EYE_CORNERS[1]].x
        re_l, re_r = lm[RIGHT_EYE_CORNERS[0]].x, lm[RIGHT_EYE_CORNERS[1]].x

        left_iris_x = np.mean([lm[i].x for i in LEFT_IRIS])
        right_iris_x = np.mean([lm[i].x for i in RIGHT_IRIS])

        left_ratio = (left_iris_x - le_l) / (le_r - le_l)
        right_ratio = (right_iris_x - re_l) / (re_r - re_l)
        iris_ratio = (left_ratio + right_ratio) / 2

        iris_buffer.append(iris_ratio)
        iris_s = np.mean(iris_buffer)

        # -------------------------
        # CALIBRATION PHASE
        # -------------------------
        if not calibrated:
            iris_center += iris_s
            calib_count += 1

            if calib_count >= CALIB_FRAMES:
                iris_center /= calib_count
                calibrated = True
        else:
            if ear_s < EAR_DOWN_THRESHOLD:
                status = "Looking Down"
            elif iris_s < iris_center - IRIS_MOVE_THRESHOLD:
                status = "Looking Right"
            elif iris_s > iris_center + IRIS_MOVE_THRESHOLD:
                status = "Looking Left"

            else:
                status = "Eye Contact"

    color = (0, 255, 0) if status == "Eye Contact" else (0, 0, 255)
    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Eye Contact Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
