import cv2
import time
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from math import degrees
import os

# Try to import FaceMesh from legacy solutions or newer API
try:
    from mediapipe.python.solutions import face_mesh as face_mesh_legacy
    from mediapipe.python.solutions.face_mesh import FaceMesh
    USE_LEGACY = True
except ImportError:
    try:
        from mediapipe.solutions import face_mesh as face_mesh_legacy
        from mediapipe.solutions.face_mesh import FaceMesh
        USE_LEGACY = True
    except ImportError:
        print("Legacy FaceMesh not available, using Tasks API")
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        from mediapipe import Image, ImageFormat
        USE_LEGACY = False

# -------------------- PARAMETERS (tune these) --------------------
VIDEO_SOURCE = "0"  # Specify path to video file (e.g., "video.mp4") or "rtsp://...") or 0 for local webcam (not recommended in Colab)
IMG_SZ = 640
MIN_CONF = 0.25  # Reduced for better person detection from overhead view

LOOK_YAW_THRESH_DEG = 15.0     # Reduced for overhead camera - less extreme angle needed
LOOK_DURATION_SEC = 0.5        # Reduced from 2.0s to 0.5s - faster detection for bird's eye view
PROXIMITY_PIX = 150            # Increased slightly for overhead perspective
PROXIMITY_DURATION_SEC = 2.0   # Reduced from 5.0s to 2.0s - faster proximity detection
OUTPUT_DIR = "events_snapshots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- MODEL & TRACKER INIT --------------------
yolo = YOLO("yolov8n.pt")  # use yolov8n (nano) for speed; change to yolov8s / yolov8m if GPU available
tracker = DeepSort(max_age=30)  # adjust parameters as needed
# Initialize FaceMesh
if USE_LEGACY:
    print("Using legacy FaceMesh API")
    face_mesh = FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.3,  # Reduced from 0.5 for overhead view
        min_tracking_confidence=0.3    # Reduced from 0.5 for overhead view
    )
else:
    print("Downloading MediaPipe Face Landmarker model...")
    MODEL_ASSET_PATH = 'face_landmarker.task'
    
    if not os.path.exists(MODEL_ASSET_PATH):
        try:
            import urllib.request
            url = 'https://storage.googleapis.com/mediapipe-models/vision_transformer/face_landmarker/float16/latest/face_landmarker.task'
            print(f"Downloading from: {url}")
            urllib.request.urlretrieve(url, MODEL_ASSET_PATH)
            print(f"✓ Model downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download: {e}")
            exit(1)
    
    base_options = python.BaseOptions(model_asset_path=MODEL_ASSET_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3  # Reduced from default 0.5
    )
    face_landmarker = vision.FaceLandmarker.create_from_options(options)

# 3D model points for solvePnP (simple generic face model)
FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),      # nose tip
    (0.0, -330.0, -65.0), # chin
    (-225.0, 170.0, -135.0), # left eye left corner
    (225.0, 170.0, -135.0),  # right eye right corner
    (-150.0, -150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0)   # right mouth corner
], dtype=np.float64)

# -------------------- Helpers --------------------
def landmarks_to_2d_points(landmarks, w, h):
    # return 2D image points corresponding to model points
    # indices chosen approximate nose, chin, eyes corners, mouth corners from MediaPipe
    # mediaPipe face_landmark indices reference: see docs
    pts = []
    # nose tip
    pts.append((landmarks[1].x * w, landmarks[1].y * h))   # 1 - approx nose tip
    # chin -> use landmark 152
    pts.append((landmarks[152].x * w, landmarks[152].y * h))
    # left eye outer corner -> 33
    pts.append((landmarks[33].x * w, landmarks[33].y * h))
    # right eye outer corner -> 263
    pts.append((landmarks[263].x * w, landmarks[263].y * h))
    # left mouth corner -> 61
    pts.append((landmarks[61].x * w, landmarks[61].y * h))
    # right mouth corner -> 291
    pts.append((landmarks[291].x * w, landmarks[291].y * h))
    return np.array(pts, dtype=np.float64)

def estimate_head_pose(face_landmarks, crop_w, crop_h):
    """
    Input: mediapipe landmarks (normalized) relative to the crop image.
    Returns yaw, pitch, roll in degrees.
    """
    image_points = landmarks_to_2d_points(face_landmarks, crop_w, crop_h)
    # Camera matrix (approx)
    focal_length = crop_w
    center = (crop_w/2, crop_h/2)
    camera_matrix = np.array([[focal_length, 0, center[0]],
                              [0, focal_length, center[1]],
                              [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4,1))  # assume no lens distortion

    success, rotation_vector, translation_vector = cv2.solvePnP(FACE_3D_MODEL, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        return None, None, None
    # Convert rotation vector to Euler angles
    rmat, _ = cv2.Rodrigues(rotation_vector)
    sy = np.sqrt(rmat[0,0]*rmat[0,0] + rmat[1,0]*rmat[1,0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(rmat[2,1], rmat[2,2])
        y = np.arctan2(-rmat[2,0], sy)
        z = np.arctan2(rmat[1,0], rmat[0,0])
    else:
        x = np.arctan2(-rmat[1,2], rmat[1,1])
        y = np.arctan2(-rmat[2,0], sy)
        z = 0
    # convert to degrees
    pitch = degrees(x)
    yaw = degrees(y)
    roll = degrees(z)
    return yaw, pitch, roll

def save_event_snapshot(frame, note):
    ts = int(time.time()*1000)
    fname = os.path.join(OUTPUT_DIR, f"{note}_{ts}.jpg")
    cv2.imwrite(fname, frame)
    print(f"[INFO] Saved snapshot: {fname}")

# -------------------- STATE --------------------
states = {}  # per track id state: look_start, is_looking, centroid, last_seen
pairs = {}   # pair key -> start_time, is_close

# -------------------- MAIN LOOP --------------------
# Convert VIDEO_SOURCE to int if it's a number (webcam), otherwise keep as string (file path)
try:
    video_source = int(VIDEO_SOURCE)
except ValueError:
    video_source = VIDEO_SOURCE

cap = cv2.VideoCapture(video_source)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    t_frame = time.time()
    h0, w0 = frame.shape[:2]

    # detect persons (YOLO)
    results = yolo.predict(source=frame, imgsz=IMG_SZ, conf=MIN_CONF, classes=[0])  # class 0 = person
    detections_for_tracker = []
    # ultralytics returns results list; use first (single image)
    r = results[0]
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        # deep-sort wants [x1,y1,x2,y2,score]
        detections_for_tracker.append(([x1, y1, x2, y2], conf, "person"))

    # update tracker: expects bbox list in format [[x1,y1,x2,y2], ...] or as provided by wrapper
    tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

    # convert tracks to dict for quick access
    active_tracks = {}
    for tr in tracks:
        if not tr.is_confirmed():
            continue
        tid = tr.track_id
        ltrb = tr.to_ltrb()  # left, top, right, bottom
        x1, y1, x2, y2 = map(int, ltrb)
        active_tracks[tid] = (x1, y1, x2, y2)

    # process each track: head-pose + update states
    for tid, (x1,y1,x2,y2) in active_tracks.items():
        # compute centroid bottom center
        cx, cy = (x1 + x2)//2, y2  # bottom-center as reference
        st = states.get(tid, {"look_start": None, "is_looking": False, "centroid": (cx, cy), "last_seen": t_frame})
        st["centroid"] = (cx, cy)
        st["last_seen"] = t_frame

        # head crop: take upper part of bbox for face
        top = max(y1, 0)
        bottom = min(y1 + int((y2 - y1) * 0.6), h0)
        left = max(x1, 0)
        right = min(x2, w0)
        head_crop = frame[top:bottom, left:right]
        if head_crop.size != 0:
            # Convert the frame to RGB for MediaPipe
            rgb = cv2.cvtColor(head_crop, cv2.COLOR_BGR2RGB)
            
            if USE_LEGACY:
                # Process with legacy FaceMesh
                results = face_mesh.process(rgb)
                if results.multi_face_landmarks:
                    flm = results.multi_face_landmarks[0]
                else:
                    flm = None
            else:
                # Process with Tasks API FaceLandmarker
                mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
                detection_result = face_landmarker.detect(mp_image)
                if detection_result.face_landmarks:
                    flm = detection_result.face_landmarks[0]
                else:
                    flm = None
            
            if flm is not None:
                yaw, pitch, roll = estimate_head_pose(flm, head_crop.shape[1], head_crop.shape[0])
                if yaw is None:
                    # couldn't estimate
                    st["look_start"] = None
                    st["is_looking"] = False
                else:
                    # check yaw
                    if abs(yaw) > LOOK_YAW_THRESH_DEG:
                        if st["look_start"] is None:
                            st["look_start"] = t_frame
                        else:
                            if (not st["is_looking"]) and (t_frame - st["look_start"] >= LOOK_DURATION_SEC):
                                st["is_looking"] = True
                                print(f"[ALERT-VERIFY] ID {tid} LOOK BACK verified (yaw={yaw:.1f})")
                                # save snapshot for review
                                save_event_snapshot(frame.copy(), f"lookback_id{tid}")
                    else:
                        st["look_start"] = None
                        st["is_looking"] = False
            else:
                # no face landmarks found
                st["look_start"] = None
                st["is_looking"] = False
        else:
            st["look_start"] = None
            st["is_looking"] = False

        states[tid] = st

        # draw bbox and info
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 1)
        label = f"ID:{tid}"
        if st["is_looking"]:
            label += " LOOK"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        else:
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # proximity checks between track pairs
    tids = list(active_tracks.keys())
    for i in range(len(tids)):
        for j in range(i+1, len(tids)):
            id1, id2 = tids[i], tids[j]
            c1 = np.array(states[id1]["centroid"])
            c2 = np.array(states[id2]["centroid"])
            dist = np.linalg.norm(c1 - c2)
            key = tuple(sorted((id1, id2)))
            p = pairs.get(key, {"start": None, "is_close": False})
            if dist < PROXIMITY_PIX:
                if p["start"] is None:
                    p["start"] = t_frame
                else:
                    if (not p["is_close"]) and (t_frame - p["start"] >= PROXIMITY_DURATION_SEC):
                        p["is_close"] = True
                        print(f"[ALERT-VERIFY] Pair {key} proximity verified (dist={dist:.1f}px)")
                        save_event_snapshot(frame.copy(), f"prox_{key[0]}_{key[1]}")
            else:
                p["start"] = None
                p["is_close"] = False
            pairs[key] = p

    # cleanup old states for disappeared tracks
    to_delete = []
    for tid, st in states.items():
        if t_frame - st["last_seen"] > 5.0:  # 5s timeout
            to_delete.append(tid)
    for tid in to_delete:
        states.pop(tid, None)

    # display
    cv2.imshow("Proctoring", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()
face_landmarker.close()