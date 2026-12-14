import cv2
import mediapipe as mp
import os
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==============================
# MODEL
# ==============================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "face_landmarker.task"
)

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)


# ==============================
# CAMERA
# ==============================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera open nahi ho raha!")
    landmarker.close()
    exit()


# ==============================
# REGISTRATION
# ==============================

samples = []
TOTAL_SAMPLES = 30

print("\n================================")
print("       FACE REGISTRATION")
print("================================")
print("Camera ke saamne dekho.")
print("ENTER press karke registration start karo.")
input()

print("\nRegistration started...\n")


while len(samples) < TOTAL_SAMPLES:

    ret, frame = camera.read()

    if not ret:
        print("Camera se frame nahi mil raha!")
        break

    # Mirror
    frame = cv2.flip(frame, 1)

    # RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Face landmarks
    result = landmarker.detect(mp_image)

    status = "NO FACE"

    if result.face_landmarks:

        status = "FACE DETECTED"

        # First face
        landmarks = result.face_landmarks[0]

        # Convert landmarks to numerical data
        face_data = []

        for landmark in landmarks:
            face_data.append([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        samples.append(np.array(face_data, dtype=np.float32))

        print(
            f"Sample captured: "
            f"{len(samples)}/{TOTAL_SAMPLES}"
        )

        # Small delay between samples
        cv2.waitKey(150)

    # ==============================
    # UI
    # ==============================

    height, width = frame.shape[:2]

    # Header
    cv2.rectangle(
        frame,
        (0, 0),
        (width, 75),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        "FACE REGISTRATION",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        status,
        (25, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0) if result.face_landmarks else (0, 0, 255),
        2
    )

    # Progress
    progress = f"{len(samples)}/{TOTAL_SAMPLES}"

    cv2.putText(
        frame,
        progress,
        (width - 100, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Progress bar
    bar_x = 25
    bar_y = height - 55
    bar_width = width - 50
    bar_height = 15

    cv2.rectangle(
        frame,
        (bar_x, bar_y),
        (bar_x + bar_width, bar_y + bar_height),
        (80, 80, 80),
        2
    )

    filled = int(
        bar_width * len(samples) / TOTAL_SAMPLES
    )

    cv2.rectangle(
        frame,
        (bar_x, bar_y),
        (bar_x + filled, bar_y + bar_height),
        (0, 255, 0),
        -1
    )

    cv2.putText(
        frame,
        "Look at camera and slowly change your angle",
        (25, height - 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1
    )

    cv2.imshow("Face Registration", frame)

    # Q -> cancel
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("\nRegistration cancelled.")
        samples = []
        break


# ==============================
# SAVE DATA
# ==============================

if len(samples) == TOTAL_SAMPLES:

    face_data = np.array(samples, dtype=np.float32)

    np.save("face_data.npy", face_data)

    print("\n================================")
    print("   REGISTRATION SUCCESSFUL!")
    print("================================")
    print(f"Samples saved: {len(samples)}")
    print("File created: face_data.npy")

else:
    print("\nNo face data saved.")


# ==============================
# CLEANUP
# ==============================

camera.release()
landmarker.close()
cv2.destroyAllWindows()