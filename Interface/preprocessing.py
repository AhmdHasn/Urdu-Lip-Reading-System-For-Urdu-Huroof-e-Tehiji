import cv2
import dlib
import numpy as np

# Configuration
IMAGE_SIZE = 112
MAX_FRAMES = 50
MIN_FRAMES = 8

PREDICTOR_PATH = (
    r"C:\Users\HP\Desktop\Final Year Project"
    r"\shape_predictor_68_face_landmarks.dat"
)

# Dlib initialization
face_detector = dlib.get_frontal_face_detector()

landmark_predictor = dlib.shape_predictor(
    PREDICTOR_PATH
)


def preprocess_frame(frame):

    frame = np.asarray(frame)

    if frame.dtype != np.uint8:
        frame = np.nan_to_num(frame)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    if frame.ndim == 3:

        if frame.shape[2] == 3:
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

        elif frame.shape[2] == 4:
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGRA2GRAY
            )

        else:
            raise ValueError(
                f"Unsupported frame shape: {frame.shape}"
            )

    elif frame.ndim == 2:
        gray = frame

    else:
        raise ValueError(
            f"Unsupported frame dimensions: {frame.shape}"
        )

    gray = np.ascontiguousarray(
        gray, dtype=np.uint8
    )

    # Face detection
    faces = face_detector(gray, 1)

    if len(faces) == 0:
        return None

    # Largest face
    face = max(
        faces,
        key=lambda r:
        (r.right() - r.left()) *
        (r.bottom() - r.top())
    )

    # 68 landmarks
    landmarks = landmark_predictor(gray, face)

    # Mouth landmarks 48-67
    points = np.array([
        (landmarks.part(i).x, landmarks.part(i).y)
        for i in range(48, 68)
    ])

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    # EXACT JUPYTER PADDING: 30 PIXELS
    padding = 30

    h, w = gray.shape

    x1 = max(0, x_min - padding)
    y1 = max(0, y_min - padding)

    x2 = min(w, x_max + padding)
    y2 = min(h, y_max + padding)

    roi = gray[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    # Histogram Equalization
    roi = cv2.equalizeHist(roi)

    # Resize AFTER equalization
    roi = cv2.resize(
        roi,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    roi = np.ascontiguousarray(
        roi, dtype=np.uint8
    )

    # Normalize
    roi = roi.astype(np.float32) / 255.0

    return roi


def preprocess_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            "Unable to open uploaded video."
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        cap.release()
        raise ValueError(
            "Unable to determine video frame count."
        )

    # EXACT JUPYTER TEMPORAL SAMPLING
    if total_frames > MAX_FRAMES:

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            MAX_FRAMES,
            dtype=int
        )

    else:
        frame_indices = np.arange(total_frames)

    processed_frames = []

    # Sample original video frames FIRST
    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success or frame is None:
            continue

        roi = preprocess_frame(frame)

        if roi is not None:
            processed_frames.append(roi)

    cap.release()

    if len(processed_frames) < MIN_FRAMES:
        raise ValueError(
            f"Only {len(processed_frames)} valid frames detected. "
            f"At least {MIN_FRAMES} are required."
        )

    frames_array = np.asarray(
        processed_frames,
        dtype=np.float32
    )

    # [T,H,W] -> [T,1,H,W]
    frames_array = np.expand_dims(
        frames_array, axis=1
    )

    print("\nPreprocessing completed!")
    print("Original frames:", total_frames)
    print("Video FPS:", fps)
    print("Selected frames:", len(frame_indices))
    print("Valid mouth frames:", len(frames_array))
    print("Final shape:", frames_array.shape)

    return frames_array