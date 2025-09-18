import cv2
import numpy as np
import face_recognition
import mediapipe as mp
from collections import deque
import subprocess

# === CONFIG ===
KNOWN_FACE_PATH = "known_face.jpg"   # your saved face image
FACE_MATCH_THRESHOLD = 0.5           # smaller = stricter
BLINK_FRAMES_THRESHOLD = 2
BLINK_WINDOW = 30

# === LOAD KNOWN FACE ===
known_image = face_recognition.load_image_file(KNOWN_FACE_PATH)
known_encoding = face_recognition.face_encodings(known_image)[0]

# === MEDIAPIPE MODELS ===
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)

# === VIDEO CAPTURE ===
cap = cv2.VideoCapture(0)
blink_deque = deque(maxlen=BLINK_WINDOW)
authenticated = False

print("🔒 Jarvis Security System started... Look at the camera.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Face Recognition ---
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    face_match = False
    for face_encoding in face_encodings:
        results = face_recognition.compare_faces([known_encoding], face_encoding, tolerance=FACE_MATCH_THRESHOLD)
        if True in results:
            face_match = True
            break

    # --- Blink Detection (using eye landmarks) ---
    results_face = face_mesh.process(rgb_frame)
    blink_detected = False

    if results_face.multi_face_landmarks:
        for face_landmarks in results_face.multi_face_landmarks:
            # Left eye landmarks: 33, 159, 145, 133
            left_eye = [face_landmarks.landmark[i] for i in [33, 159, 145, 133]]
            eye_aspect_ratio = abs(left_eye[1].y - left_eye[2].y) / (abs(left_eye[0].x - left_eye[3].x) + 1e-6)
            blink_detected = eye_aspect_ratio < 0.2  # tweak threshold

    blink_deque.append(blink_detected)
    recent_blinks = sum(blink_deque)

    # --- Hand Detection ---
    results_hands = hands.process(rgb_frame)
    hand_detected = results_hands.multi_hand_landmarks is not None

    # --- Authentication Check ---
    if face_match and recent_blinks >= BLINK_FRAMES_THRESHOLD and hand_detected:
        authenticated = True
        print("✅ Identity confirmed. Unlocking system...")
        try:
            subprocess.run(["sudo", "/usr/local/bin/jarvis_unlock.sh"], check=True)
            print("🔓 Unlock command sent.")
        except subprocess.CalledProcessError as e:
            print("‼️ Unlock command failed:", e)
        break

    # --- Display Camera Feed ---
    cv2.imshow("Jarvis Security", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
