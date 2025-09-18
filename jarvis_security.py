import cv2
import face_recognition
import mediapipe as mp

# --- CONFIG ---
KNOWN_FACE_PATH = "known_face.jpg"

# --- LOAD AND CHECK KNOWN FACE ---
known_image = face_recognition.load_image_file(KNOWN_FACE_PATH)
face_locations = face_recognition.face_locations(known_image)

if len(face_locations) == 0:
    print("❌ No face detected in known_face.jpg. Please use a clear front-facing photo.")
else:
    print(f"✅ Face detected in known_face.jpg ({len(face_locations)} face(s))")

# --- SETUP MEDIAPIPE FOR BODY/HAND GESTURES ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)
print("🖐 Show your hands in front of the camera to test detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_hands = hands.process(rgb_frame)

    hand_detected = results_hands.multi_hand_landmarks is not None

    status_text = "Hand Detected ✅" if hand_detected else "No Hands ❌"
    color = (0, 255, 0) if hand_detected else (0, 0, 255)

    cv2.putText(frame, status_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Gesture Validation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

