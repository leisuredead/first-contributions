import cv2
import mediapipe as mp
import os
import math
import time
import numpy as np
import threading

from deepface import DeepFace

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DETECTOR_MODEL = os.path.join(
    BASE_DIR,
    "face_detector.tflite"
)

LANDMARKER_MODEL = os.path.join(
    BASE_DIR,
    "face_landmarker.task"
)

REGISTERED_FOLDER = os.path.join(
    BASE_DIR,
    "registered_faces"
)


# ============================================================
# RECOGNITION SETTINGS
# ============================================================

RECOGNITION_THRESHOLD = 0.90

RECOGNITION_INTERVAL = 1.0

REQUIRED_MATCHES = 4

REQUIRED_UNKNOWN = 3


# ============================================================
# REGISTERED FACES
# ============================================================

if not os.path.exists(REGISTERED_FOLDER):

    print("\nERROR: registered_faces folder not found!")
    print(REGISTERED_FOLDER)
    exit()


registered_images = [
    os.path.join(
        REGISTERED_FOLDER,
        file
    )
    for file in os.listdir(REGISTERED_FOLDER)
    if file.lower().endswith(
        (".jpg", ".jpeg", ".png")
    )
]


if len(registered_images) == 0:

    print("\nERROR: No registered images found!")

    print(
        "Put your images inside:"
    )

    print(REGISTERED_FOLDER)

    exit()


print("\n======================================")
print("FACE UNLOCK")
print(
    "REGISTERED IMAGES:",
    len(registered_images)
)
print("======================================\n")


# ============================================================
# MEDIAPIPE FACE DETECTOR
# ============================================================

detector_options = vision.FaceDetectorOptions(

    base_options=python.BaseOptions(
        model_asset_path=DETECTOR_MODEL
    ),

    running_mode=vision.RunningMode.IMAGE,

    min_detection_confidence=0.5
)


detector = vision.FaceDetector.create_from_options(
    detector_options
)


# ============================================================
# MEDIAPIPE FACE LANDMARKER
# ============================================================

landmarker_options = vision.FaceLandmarkerOptions(

    base_options=python.BaseOptions(
        model_asset_path=LANDMARKER_MODEL
    ),

    running_mode=vision.RunningMode.IMAGE,

    num_faces=1
)


landmarker = vision.FaceLandmarker.create_from_options(
    landmarker_options
)


# ============================================================
# LOAD REGISTERED EMBEDDINGS
# ============================================================

registered_embeddings = []


print("Loading registered faces...\n")


for image_path in registered_images:

    try:

        print(
            "Processing:",
            os.path.basename(image_path)
        )


        result = DeepFace.represent(

            img_path=image_path,

            model_name="Facenet512",

            detector_backend="skip",

            enforce_detection=False,

            align=False,

            normalization="Facenet"
        )


        if not result:

            print("  FAILED")
            continue


        embedding = np.array(
            result[0]["embedding"],
            dtype=np.float32
        )


        norm = np.linalg.norm(
            embedding
        )


        if norm == 0:

            print("  FAILED")
            continue


        embedding = (
            embedding / norm
        )


        registered_embeddings.append(
            embedding
        )


        print("  OK")


    except Exception as e:

        print(
            "  ERROR:",
            str(e)
        )


if len(registered_embeddings) == 0:

    print(
        "\nERROR: Could not create embeddings."
    )

    detector.close()
    landmarker.close()

    exit()


print(
    "\nSuccessfully loaded",
    len(registered_embeddings),
    "face embeddings."
)

print(
    "Embedding size:",
    len(registered_embeddings[0])
)

print()


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


if not camera.isOpened():

    print("Camera open nahi ho raha!")

    detector.close()
    landmarker.close()

    exit()


camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


# ============================================================
# RECOGNITION STATE
# ============================================================

recognized = False

recognized_name = "UNKNOWN"

recognition_status = "SEARCHING"

match_distance = None


# ============================================================
# THREAD CONTROL
# ============================================================

recognition_lock = threading.Lock()

recognition_running = False

recognition_thread = None

last_recognition_time = 0

match_count = 0

unknown_count = 0


# ============================================================
# ACCESS GRANTED ANIMATION STATE
# ============================================================

access_animation_start = None

previous_recognized = False


# ============================================================
# HUD COLOR
# ============================================================

hud_color = (
    255,
    170,
    0
)


# ============================================================
# TIMER
# ============================================================

start_time = time.time()


# ============================================================
# COSINE DISTANCE
# ============================================================

def cosine_distance(a, b):

    a = a / np.linalg.norm(a)

    b = b / np.linalg.norm(b)

    similarity = np.dot(
        a,
        b
    )

    return float(
        1.0 - similarity
    )


# ============================================================
# COLOR SMOOTHING
# ============================================================

def smooth_color_transition(
    current,
    target,
    speed=0.12
):

    return (

        int(
            current[0]
            + (
                target[0]
                - current[0]
            ) * speed
        ),

        int(
            current[1]
            + (
                target[1]
                - current[1]
            ) * speed
        ),

        int(
            current[2]
            + (
                target[2]
                - current[2]
            ) * speed
        )
    )


# ============================================================
# DISTANCE COLOR
# ============================================================

def get_target_color(
    face_width,
    frame_width
):

    ratio = (
        face_width
        / frame_width
    )


    # VERY CLOSE
    if ratio >= 0.22:

        return (
            255,
            170,
            0
        )


    # CLOSE
    elif ratio >= 0.16:

        return (
            255,
            220,
            0
        )


    # NORMAL
    elif ratio >= 0.11:

        return (
            0,
            255,
            255
        )


    # FAR
    elif ratio >= 0.07:

        return (
            0,
            165,
            255
        )


    # VERY FAR
    else:

        return (
            0,
            0,
            255
        )


# ============================================================
# CORNER BOX
# ============================================================

def draw_corner_box(
    frame,
    x,
    y,
    w,
    h,
    color
):

    length = 35

    thickness = 2


    # TOP LEFT
    cv2.line(
        frame,
        (x, y),
        (x + length, y),
        color,
        thickness
    )

    cv2.line(
        frame,
        (x, y),
        (x, y + length),
        color,
        thickness
    )


    # TOP RIGHT
    cv2.line(
        frame,
        (x + w, y),
        (x + w - length, y),
        color,
        thickness
    )

    cv2.line(
        frame,
        (x + w, y),
        (x + w, y + length),
        color,
        thickness
    )


    # BOTTOM LEFT
    cv2.line(
        frame,
        (x, y + h),
        (x + length, y + h),
        color,
        thickness
    )

    cv2.line(
        frame,
        (x, y + h),
        (x, y + h - length),
        color,
        thickness
    )


    # BOTTOM RIGHT
    cv2.line(
        frame,
        (x + w, y + h),
        (x + w - length, y + h),
        color,
        thickness
    )

    cv2.line(
        frame,
        (x + w, y + h),
        (x + w, y + h - length),
        color,
        thickness
    )


# ============================================================
# ROTATING HUD
# ============================================================

def draw_circle_hud(
    frame,
    cx,
    cy,
    radius,
    rotation,
    color
):

    cv2.circle(
        frame,
        (cx, cy),
        radius,
        color,
        1
    )


    cv2.circle(
        frame,
        (cx, cy),
        max(
            1,
            radius - 8
        ),
        color,
        1
    )


    start_angle = (
        int(rotation)
        % 360
    )


    cv2.ellipse(

        frame,

        (cx, cy),

        (
            radius + 5,
            radius + 5
        ),

        0,

        start_angle,

        start_angle + 90,

        color,

        2
    )


    cv2.ellipse(

        frame,

        (cx, cy),

        (
            radius + 5,
            radius + 5
        ),

        0,

        start_angle + 180,

        start_angle + 250,

        color,

        2
    )


# ============================================================
# FACE LANDMARK MESH
# ============================================================

def draw_landmark_mesh(
    frame,
    landmarks,
    color
):

    height, width = (
        frame.shape[:2]
    )


    selected = [

        10,

        33,
        133,

        263,
        362,

        1,

        61,
        291,

        152,

        234,
        454
    ]


    points = {}


    for index in selected:

        if index >= len(landmarks):

            continue


        landmark = landmarks[index]


        px = int(
            landmark.x
            * width
        )


        py = int(
            landmark.y
            * height
        )


        points[index] = (
            px,
            py
        )


        cv2.circle(

            frame,

            (px, py),

            3,

            color,

            -1
        )


    connections = [

        (10, 33),
        (10, 263),

        (33, 133),
        (263, 362),

        (33, 1),
        (263, 1),

        (1, 61),
        (1, 291),

        (61, 291),

        (234, 10),
        (10, 454),

        (234, 152),
        (152, 454)
    ]


    for a, b in connections:

        if (
            a in points
            and b in points
        ):

            cv2.line(

                frame,

                points[a],

                points[b],

                color,

                1
            )


# ============================================================
# FACE CROP
# ============================================================

def get_face_crop(
    frame,
    x,
    y,
    w,
    h
):

    height, width = (
        frame.shape[:2]
    )


    margin_x = int(
        w * 0.25
    )


    margin_y = int(
        h * 0.30
    )


    x1 = max(
        0,
        x - margin_x
    )


    y1 = max(
        0,
        y - margin_y
    )


    x2 = min(
        width,
        x + w + margin_x
    )


    y2 = min(
        height,
        y + h + margin_y
    )


    crop = frame[
        y1:y2,
        x1:x2
    ]


    if crop.size == 0:

        return None


    return crop


# ============================================================
# RECOGNITION WORKER
# ============================================================

def recognition_worker(
    face_crop
):

    global recognition_running

    global recognized

    global recognized_name

    global recognition_status

    global match_distance

    global match_count

    global unknown_count


    try:

        # --------------------------------------------
        # Resize face crop
        # --------------------------------------------

        h, w = (
            face_crop.shape[:2]
        )


        if w > 400:

            scale = (
                400 / w
            )


            face_crop = cv2.resize(

                face_crop,

                (
                    int(w * scale),
                    int(h * scale)
                ),

                interpolation=cv2.INTER_AREA
            )


        # --------------------------------------------
        # DeepFace
        # --------------------------------------------

        result = DeepFace.represent(

            img_path=face_crop,

            model_name="Facenet512",

            detector_backend="skip",

            enforce_detection=False,

            align=False,

            normalization="Facenet"
        )


        if not result:

            return


        live_embedding = np.array(

            result[0]["embedding"],

            dtype=np.float32
        )


        norm = np.linalg.norm(
            live_embedding
        )


        if norm == 0:

            return


        live_embedding = (

            live_embedding
            / norm
        )


        # --------------------------------------------
        # Compare
        # --------------------------------------------

        distances = []


        for registered_embedding in (
            registered_embeddings
        ):

            distance = cosine_distance(

                registered_embedding,

                live_embedding
            )


            distances.append(
                distance
            )


        best_distance = min(
            distances
        )


        match_distance = (
            best_distance
        )


        print(
            f"EMBEDDING DISTANCE: "
            f"{best_distance:.4f}"
        )


        # --------------------------------------------
        # MATCH
        # --------------------------------------------

        if (
            best_distance
            <= RECOGNITION_THRESHOLD
        ):

            match_count += 1

            unknown_count = 0


            if (
                match_count
                >= REQUIRED_MATCHES
            ):

                recognized = True

                recognized_name = (
                    "KRISHNA"
                )

                recognition_status = (
                    "IDENTITY VERIFIED"
                )

            else:

                recognition_status = (
                    "VERIFYING..."
                )


        # --------------------------------------------
        # UNKNOWN
        # --------------------------------------------

        else:

            unknown_count += 1

            match_count = 0


            if (
                unknown_count
                >= REQUIRED_UNKNOWN
            ):

                recognized = False

                recognized_name = (
                    "UNKNOWN"
                )

                recognition_status = (
                    "UNKNOWN FACE"
                )

            else:

                recognition_status = (
                    "VERIFYING..."
                )


    except Exception as e:

        print(
            "Recognition error:",
            str(e)
        )

        recognition_status = (
            "ALIGNING..."
        )


    finally:

        with recognition_lock:

            recognition_running = False


# ============================================================
# START RECOGNITION
# ============================================================

def start_recognition(
    face_crop
):

    global recognition_running

    global recognition_thread


    if face_crop is None:

        return


    with recognition_lock:

        if recognition_running:

            return


        recognition_running = True


    recognition_thread = threading.Thread(

        target=recognition_worker,

        args=(face_crop.copy(),),

        daemon=True
    )


    recognition_thread.start()


# ============================================================
# ACCESS GRANTED CINEMATIC ANIMATION
# ============================================================

def draw_access_granted_animation(
    frame,
    name,
    distance,
    animation_start
):

    height, width = (
        frame.shape[:2]
    )


    elapsed = (
        time.time()
        - animation_start
    )


    cx = width // 2

    cy = height // 2


    # ========================================================
    # PULSE
    # ========================================================

    pulse = (

        math.sin(
            elapsed * 8
        )
        + 1
    ) / 2


    # ========================================================
    # EXPANDING RINGS
    # ========================================================

    for i in range(3):

        ring_progress = (

            (
                elapsed * 0.8
                + i * 0.33
            )
            % 1.0
        )


        radius = int(

            70
            + ring_progress * 300
        )


        alpha = int(

            170
            * (
                1.0
                - ring_progress
            )
        )


        if alpha <= 0:

            continue


        ring_overlay = (
            frame.copy()
        )


        cv2.circle(

            ring_overlay,

            (cx, cy),

            radius,

            (
                255,
                220,
                80
            ),

            2
        )


        frame = cv2.addWeighted(

            ring_overlay,

            alpha / 255.0,

            frame,

            1 - alpha / 255.0,

            0
        )


    # ========================================================
    # CENTRAL HUD
    # ========================================================

    rotation = (
        elapsed * 120
    )


    draw_circle_hud(

        frame,

        cx,
        cy,

        115,

        rotation,

        (
            255,
            220,
            80
        )
    )


    draw_circle_hud(

        frame,

        cx,
        cy,

        145,

        -rotation,

        (
            255,
            170,
            0
        )
    )


    # ========================================================
    # SCANNING BEAM
    # ========================================================

    beam_y = int(

        cy
        - 150
        + (

            (
                math.sin(
                    elapsed * 3
                )
                + 1
            )
            / 2
            * 300
        )
    )


    cv2.line(

        frame,

        (
            cx - 220,
            beam_y
        ),

        (
            cx + 220,
            beam_y
        ),

        (
            255,
            220,
            80
        ),

        2
    )


    # ========================================================
    # MAIN TITLE
    # ========================================================

    title = "ACCESS GRANTED"


    font = (
        cv2.FONT_HERSHEY_SIMPLEX
    )


    title_scale = (

        1.15
        + pulse * 0.08
    )


    title_size = cv2.getTextSize(

        title,

        font,

        title_scale,

        3
    )[0]


    title_x = (

        cx
        - title_size[0] // 2
    )


    title_y = (
        cy - 170
    )


    # ========================================================
    # GLOW
    # ========================================================

    glow = frame.copy()


    cv2.putText(

        glow,

        title,

        (
            title_x,
            title_y
        ),

        font,

        title_scale,

        (
            255,
            220,
            80
        ),

        7,

        cv2.LINE_AA
    )


    frame = cv2.addWeighted(

        glow,

        0.35,

        frame,

        0.65,

        0
    )


    # ========================================================
    # SHARP TITLE
    # ========================================================

    cv2.putText(

        frame,

        title,

        (
            title_x,
            title_y
        ),

        font,

        title_scale,

        (
            255,
            235,
            130
        ),

        2,

        cv2.LINE_AA
    )


    # ========================================================
    # IDENTITY
    # ========================================================

    identity_text = (

        "IDENTITY VERIFIED  //  "
        + name
    )


    identity_size = cv2.getTextSize(

        identity_text,

        font,

        0.60,

        2
    )[0]


    cv2.putText(

        frame,

        identity_text,

        (
            cx
            - identity_size[0] // 2,

            cy - 115
        ),

        font,

        0.60,

        (
            255,
            200,
            50
        ),

        2,

        cv2.LINE_AA
    )


    # ========================================================
    # MATCH
    # ========================================================

    if distance is not None:

        match_percentage = max(

            0,

            min(

                100,

                int(
                    (
                        1
                        - distance
                    )
                    * 100
                )
            )
        )


        match_text = (

            f"BIOMETRIC MATCH  "
            f"{match_percentage}%"
        )

    else:

        match_text = (
            "BIOMETRIC MATCH  VERIFIED"
        )


    match_size = cv2.getTextSize(

        match_text,

        font,

        0.50,

        1
    )[0]


    cv2.putText(

        frame,

        match_text,

        (
            cx
            - match_size[0] // 2,

            cy + 175
        ),

        font,

        0.50,

        (
            255,
            180,
            0
        ),

        1,

        cv2.LINE_AA
    )


    # ========================================================
    # MAIN CORNER FRAME
    # ========================================================

    box_w = 420

    box_h = 330


    x1 = (
        cx
        - box_w // 2
    )


    y1 = (
        cy
        - box_h // 2
    )


    draw_corner_box(

        frame,

        x1,
        y1,

        box_w,
        box_h,

        (
            255,
            220,
            80
        )
    )


    # ========================================================
    # VERIFIED
    # ========================================================

    verified_text = (
        "✓ VERIFIED"
    )


    verified_size = cv2.getTextSize(

        verified_text,

        font,

        0.55,

        2
    )[0]


    cv2.putText(

        frame,

        verified_text,

        (
            cx
            - verified_size[0] // 2,

            cy + 225
        ),

        font,

        0.55,

        (
            255,
            220,
            80
        ),

        2,

        cv2.LINE_AA
    )


    return frame
    
# ============================================================
# ACCESS DENIED CINEMATIC ANIMATION
# ============================================================

def draw_access_denied_animation(
    frame,
    animation_start
):

    height, width = frame.shape[:2]

    elapsed = time.time() - animation_start

    cx = width // 2
    cy = height // 2

    red = (0, 0, 255)
    dark_red = (0, 0, 120)

    # ========================================================
    # PULSE
    # ========================================================

    pulse = (
        math.sin(elapsed * 10) + 1
    ) / 2

    # ========================================================
    # WARNING FLASH
    # ========================================================

    if int(elapsed * 8) % 2 == 0:

        flash = frame.copy()

        cv2.rectangle(
            flash,
            (0, 0),
            (width, height),
            dark_red,
            -1
        )

        frame = cv2.addWeighted(
            flash,
            0.10,
            frame,
            0.90,
            0
        )

    # ========================================================
    # EXPANDING WARNING RINGS
    # ========================================================

    for i in range(3):

        progress = (
            elapsed * 0.9
            + i * 0.33
        ) % 1.0

        radius = int(
            80 + progress * 300
        )

        alpha = int(
            150 * (1.0 - progress)
        )

        if alpha <= 0:
            continue

        ring = frame.copy()

        cv2.circle(
            ring,
            (cx, cy),
            radius,
            red,
            2
        )

        frame = cv2.addWeighted(
            ring,
            alpha / 255.0,
            frame,
            1 - alpha / 255.0,
            0
        )

    # ========================================================
    # ROTATING RED HUD
    # ========================================================

    rotation = elapsed * 150

    draw_circle_hud(
        frame,
        cx,
        cy,
        115,
        rotation,
        red
    )

    draw_circle_hud(
        frame,
        cx,
        cy,
        145,
        -rotation,
        dark_red
    )

    # ========================================================
    # CROSSHAIR
    # ========================================================

    cross_size = int(
        65 + pulse * 15
    )

    cv2.line(
        frame,
        (cx - cross_size, cy),
        (cx + cross_size, cy),
        red,
        2
    )

    cv2.line(
        frame,
        (cx, cy - cross_size),
        (cx, cy + cross_size),
        red,
        2
    )

    # ========================================================
    # SCAN LINE
    # ========================================================

    scan_y = int(
        cy - 150
        + (
            (
                math.sin(elapsed * 4)
                + 1
            ) / 2
        ) * 300
    )

    cv2.line(
        frame,
        (cx - 220, scan_y),
        (cx + 220, scan_y),
        red,
        2
    )

    # ========================================================
    # MAIN TITLE
    # ========================================================

    title = "ACCESS DENIED"

    font = cv2.FONT_HERSHEY_SIMPLEX

    title_scale = (
        1.15 + pulse * 0.08
    )

    title_size = cv2.getTextSize(
        title,
        font,
        title_scale,
        3
    )[0]

    title_x = (
        cx - title_size[0] // 2
    )

    title_y = cy - 170

    # ========================================================
    # RED GLOW
    # ========================================================

    glow = frame.copy()

    cv2.putText(
        glow,
        title,
        (title_x, title_y),
        font,
        title_scale,
        red,
        7,
        cv2.LINE_AA
    )

    frame = cv2.addWeighted(
        glow,
        0.40,
        frame,
        0.60,
        0
    )

    # ========================================================
    # SHARP TITLE
    # ========================================================

    cv2.putText(
        frame,
        title,
        (title_x, title_y),
        font,
        title_scale,
        (50, 50, 255),
        2,
        cv2.LINE_AA
    )

    # ========================================================
    # WARNING TEXT
    # ========================================================

    warning = "UNAUTHORIZED USER DETECTED"

    warning_size = cv2.getTextSize(
        warning,
        font,
        0.55,
        2
    )[0]

    cv2.putText(
        frame,
        warning,
        (
            cx - warning_size[0] // 2,
            cy - 115
        ),
        font,
        0.55,
        red,
        2,
        cv2.LINE_AA
    )

    # ========================================================
    # SECURITY STATUS
    # ========================================================

    status = "BIOMETRIC MATCH FAILED"

    status_size = cv2.getTextSize(
        status,
        font,
        0.50,
        1
    )[0]

    cv2.putText(
        frame,
        status,
        (
            cx - status_size[0] // 2,
            cy + 175
        ),
        font,
        0.50,
        red,
        1,
        cv2.LINE_AA
    )

    # ========================================================
    # MAIN FRAME
    # ========================================================

    box_w = 450
    box_h = 330

    x1 = cx - box_w // 2
    y1 = cy - box_h // 2

    draw_corner_box(
        frame,
        x1,
        y1,
        box_w,
        box_h,
        red
    )

    # ========================================================
    # WARNING ICON
    # ========================================================

    triangle = np.array([
        [cx, cy + 20],
        [cx - 28, cy + 70],
        [cx + 28, cy + 70]
    ])

    cv2.polylines(
        frame,
        [triangle],
        True,
        red,
        2
    )

    cv2.putText(
        frame,
        "!",
        (cx - 7, cy + 60),
        font,
        0.55,
        red,
        2,
        cv2.LINE_AA
    )

    # ========================================================
    # SECURITY ALERT
    # ========================================================

    alert = "SECURITY ALERT"

    alert_size = cv2.getTextSize(
        alert,
        font,
        0.55,
        2
    )[0]

    cv2.putText(
        frame,
        alert,
        (
            cx - alert_size[0] // 2,
            cy + 225
        ),
        font,
        0.55,
        red,
        2,
        cv2.LINE_AA
    )

    return frame    


# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        # ====================================================
        # CAMERA
        # ====================================================

        ret, frame = camera.read()


        if not ret:

            break


        frame = cv2.flip(
            frame,
            1
        )


        height, width = (
            frame.shape[:2]
        )


        clean_frame = frame.copy()


        # ====================================================
        # MEDIAPIPE IMAGE
        # ====================================================

        rgb_frame = cv2.cvtColor(

            clean_frame,

            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(

            image_format=(
                mp.ImageFormat.SRGB
            ),

            data=rgb_frame
        )


        # ====================================================
        # DETECTION
        # ====================================================

        detection_result = (
            detector.detect(
                mp_image
            )
        )


        # ====================================================
        # LANDMARKS
        # ====================================================

        landmark_result = (
            landmarker.detect(
                mp_image
            )
        )


        # ====================================================
        # ANIMATION
        # ====================================================

        elapsed = (

            time.time()
            - start_time
        )


        rotation = (
            elapsed * 80
        )


        scan_position = int(

            (
                math.sin(
                    elapsed * 2
                )
                + 1
            )
            / 2
            * height
        )


        # ====================================================
        # DARK HUD HEADER / FOOTER
        # ====================================================

        overlay = frame.copy()


        cv2.rectangle(

            overlay,

            (0, 0),

            (width, 75),

            (5, 15, 25),

            -1
        )


        cv2.rectangle(

            overlay,

            (0, height - 55),

            (width, height),

            (5, 15, 25),

            -1
        )


        frame = cv2.addWeighted(

            overlay,

            0.65,

            frame,

            0.35,

            0
        )


        # ====================================================
        # FACE FOUND
        # ====================================================

        if detection_result.detections:

            detection = (
                detection_result
                .detections[0]
            )


            bbox = (
                detection.bounding_box
            )


            x = max(
                0,
                bbox.origin_x
            )


            y = max(
                0,
                bbox.origin_y
            )


            w = min(

                bbox.width,

                width - x
            )


            h = min(

                bbox.height,

                height - y
            )


            if w > 0 and h > 0:

                # ==========================================
                # DISTANCE COLOR
                # ==========================================

                target_color = (
                    get_target_color(
                        w,
                        width
                    )
                )


                hud_color = (
                    smooth_color_transition(

                        hud_color,

                        target_color
                    )
                )


                # ==========================================
                # DETECTION CONFIDENCE
                # ==========================================

                confidence = int(

                    detection
                    .categories[0]
                    .score
                    * 100
                )


                # ==========================================
                # FACE CENTER
                # ==========================================

                center_x = (
                    x + w // 2
                )


                center_y = (
                    y + h // 2
                )


                # ==========================================
                # CORNER HUD
                # ==========================================

                draw_corner_box(

                    frame,

                    x,
                    y,
                    w,
                    h,

                    hud_color
                )


                # ==========================================
                # ROTATING HUD
                # ==========================================

                draw_circle_hud(

                    frame,

                    center_x,
                    center_y,

                    max(

                        60,

                        min(
                            w,
                            h
                        ) // 2
                    ),

                    rotation,

                    hud_color
                )


                # ==========================================
                # LANDMARK MESH
                # ==========================================

                if landmark_result.face_landmarks:

                    landmarks = (

                        landmark_result
                        .face_landmarks[0]
                    )


                    draw_landmark_mesh(

                        frame,

                        landmarks,

                        hud_color
                    )


                # ==========================================
                # SCAN LINE
                # ==========================================

                if (

                    y
                    <= scan_position
                    <= y + h

                ):

                    cv2.line(

                        frame,

                        (
                            x,
                            scan_position
                        ),

                        (
                            x + w,
                            scan_position
                        ),

                        hud_color,

                        2
                    )


                # ==========================================
                # START RECOGNITION
                # ==========================================

                current_time = (
                    time.time()
                )


                if (

                    current_time
                    - last_recognition_time
                    >= RECOGNITION_INTERVAL

                ):

                    last_recognition_time = (
                        current_time
                    )


                    face_crop = (
                        get_face_crop(

                            clean_frame,

                            x,
                            y,
                            w,
                            h
                        )
                    )


                    start_recognition(
                        face_crop
                    )


                # ==========================================
                # TARGET LOCKED
                # ==========================================

                cv2.putText(

                    frame,

                    "TARGET LOCKED",

                    (
                        x,
                        max(
                            25,
                            y - 45
                        )
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.55,

                    hud_color,

                    2
                )


                cv2.putText(

                    frame,

                    f"DETECTION {confidence}%",

                    (
                        x,
                        max(
                            45,
                            y - 20
                        )
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.45,

                    hud_color,

                    1
                )


                # ==========================================
                # SIDE PANEL
                # ==========================================

                panel_x = min(

                    width - 330,

                    x + w + 30
                )


                panel_y = max(

                    120,

                    y
                )


                cv2.putText(

                    frame,

                    "BIOMETRIC SCAN",

                    (
                        panel_x,
                        panel_y
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.55,

                    hud_color,

                    2
                )


                cv2.putText(

                    frame,

                    "FACE TRACKING : ACTIVE",

                    (
                        panel_x,
                        panel_y + 30
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.40,

                    hud_color,

                    1
                )


                cv2.putText(

                    frame,

                    f"DETECTION : {confidence}%",

                    (
                        panel_x,
                        panel_y + 55
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.40,

                    hud_color,

                    1
                )


                # ==========================================
                # IDENTITY COLOR
                # ==========================================

                if recognized:

                    identity_color = (
                        255,
                        220,
                        80
                    )

                elif (

                    recognition_status
                    == "UNKNOWN FACE"

                ):

                    identity_color = (
                        0,
                        0,
                        255
                    )

                else:

                    identity_color = (
                        hud_color
                    )


                # ==========================================
                # IDENTITY
                # ==========================================

                cv2.putText(

                    frame,

                    f"IDENTITY : "
                    f"{recognized_name}",

                    (
                        panel_x,
                        panel_y + 80
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.40,

                    identity_color,

                    1
                )


                # ==========================================
                # EMBEDDING DISTANCE
                # ==========================================

                if (
                    match_distance
                    is not None
                ):

                    cv2.putText(

                        frame,

                        f"EMBED DIST : "
                        f"{match_distance:.3f}",

                        (
                            panel_x,
                            panel_y + 105
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.40,

                        identity_color,

                        1
                    )

                else:

                    cv2.putText(

                        frame,

                        "EMBED DIST : ---",

                        (
                            panel_x,
                            panel_y + 105
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.40,

                        identity_color,

                        1
                    )


                # ==========================================
                # STATUS
                # ==========================================

                cv2.putText(

                    frame,

                    f"STATUS : "
                    f"{recognition_status}",

                    (
                        panel_x,
                        panel_y + 130
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.40,

                    identity_color,

                    1
                )


                # ==========================================
                # CAMERA DISTANCE
                # ==========================================

                ratio = (
                    w / width
                )


                if ratio >= 0.22:

                    distance_status = (
                        "DISTANCE : VERY CLOSE"
                    )

                elif ratio >= 0.16:

                    distance_status = (
                        "DISTANCE : CLOSE"
                    )

                elif ratio >= 0.11:

                    distance_status = (
                        "DISTANCE : NORMAL"
                    )

                elif ratio >= 0.07:

                    distance_status = (
                        "DISTANCE : FAR"
                    )

                else:

                    distance_status = (
                        "DISTANCE : VERY FAR"
                    )


                cv2.putText(

                    frame,

                    distance_status,

                    (
                        panel_x,
                        panel_y + 155
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.40,

                    hud_color,

                    1
                )


                # ==========================================
                # ACCESS STATUS
                # ==========================================

                if recognized:

                    cv2.putText(

                        frame,

                        "ACCESS GRANTED",

                        (
                            panel_x,
                            panel_y + 195
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.65,

                        (
                            255,
                            220,
                            80
                        ),

                        2
                    )


                elif (

                    recognition_status
                    == "UNKNOWN FACE"

                ):

                    cv2.putText(

                        frame,

                        "ACCESS DENIED",

                        (
                            panel_x,
                            panel_y + 195
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.65,

                        (
                            0,
                            0,
                            255
                        ),

                        2
                    )


                else:

                    cv2.putText(

                        frame,

                        "VERIFYING...",

                        (
                            panel_x,
                            panel_y + 195
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.65,

                        hud_color,

                        2
                    )


        # ====================================================
        # NO FACE
        # ====================================================

        else:

            recognized = False

            recognized_name = (
                "UNKNOWN"
            )

            match_distance = None

            match_count = 0

            unknown_count = 0

            recognition_status = (
                "SEARCHING"
            )


            cv2.putText(

                frame,

                "SEARCHING FOR TARGET...",

                (
                    25,
                    105
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.50,

                hud_color,

                1
            )


        # ====================================================
        # ACCESS GRANTED TRIGGER
        # ====================================================

        if (

            recognized
            and not previous_recognized

        ):

            access_animation_start = (
                time.time()
            )


        previous_recognized = (
            recognized
        )


        # ====================================================
        # CINEMATIC ACCESS GRANTED
        # ====================================================

        if (

            recognized
            and access_animation_start
            is not None

        ):

            animation_elapsed = (

                time.time()
                - access_animation_start
            )


            if animation_elapsed <= 3.0:

                frame = (
                    draw_access_granted_animation(

                        frame,

                        recognized_name,

                        match_distance,

                        access_animation_start
                    )
                )


        # ====================================================
        # HEADER
        # ====================================================

        cv2.putText(

            frame,

            "FACE UNLOCK",

            (
                25,
                32
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.85,

            hud_color,

            2
        )


        cv2.putText(

            frame,

            "BIOMETRIC SECURITY SYSTEM",

            (
                25,
                57
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.40,

            hud_color,

            1
        )


        # ====================================================
        # SYSTEM ONLINE
        # ====================================================

        cv2.putText(

            frame,

            "● SYSTEM ONLINE",

            (
                width - 190,
                32
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            hud_color,

            1
        )


        # ====================================================
        # FOOTER
        # ====================================================

        cv2.putText(

            frame,

            "CAMERA 01",

            (
                20,
                height - 20
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            hud_color,

            1
        )


        cv2.putText(

            frame,

            "PRESS Q TO EXIT",

            (
                width - 150,
                height - 20
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.40,

            hud_color,

            1
        )


        # ====================================================
        # SHOW
        # ====================================================

        cv2.imshow(

            "FACE UNLOCK // HOLOGRAPHIC HUD",

            frame
        )


        # ====================================================
        # EXIT
        # ====================================================

        if (

            cv2.waitKey(1)
            & 0xFF
            == ord("q")

        ):

            break


finally:

    camera.release()

    detector.close()

    landmarker.close()

    cv2.destroyAllWindows()