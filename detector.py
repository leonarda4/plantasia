"""Local multi-person poses with individual body silhouettes."""
from pathlib import Path
import sys
import urllib.request

from motion import Person

DEFAULT_MODEL = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")


def ensure_model(path):
    path = Path(path)
    if path.is_file():
        return path
    if path.resolve() != DEFAULT_MODEL.resolve():
        raise FileNotFoundError(f"Pose model not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".task.part")
    print("Downloading the MediaPipe pose model (about 6 MB)...", file=sys.stderr)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as source, temporary.open("wb") as dest:
            while chunk := source.read(1024 * 1024):
                dest.write(chunk)
        temporary.replace(path)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Could not download the pose model. Check your connection; "
                           "see README.md for manual setup.") from error
    return path


def people_from_landmarks(poses, width, height, masks=None, mask_threshold=0.5):
    import cv2
    import numpy as np

    people = []
    for index, landmarks in enumerate(poses):
        visible = [point for point in landmarks
                   if point.visibility >= 0.5 and point.presence >= 0.5]
        points = visible or landmarks
        if not points:
            continue
        xs = [min(width - 1, max(0, point.x * width)) for point in points]
        ys = [min(height - 1, max(0, point.y * height)) for point in points]
        mask = None
        if masks is not None and index < len(masks):
            confidence = masks[index].numpy_view()
            if confidence.shape != (height, width):
                confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_LINEAR)
            mask = np.asarray(confidence >= mask_threshold, dtype=bool)
        # Include hands, feet and other silhouette pixels outside the pose landmarks.
        if mask is not None and mask.any():
            rows, cols = np.nonzero(mask)
            box = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
        else:
            box = (min(xs), min(ys), max(xs), max(ys))
        people.append(Person(box, mask))
    return people


class PeopleDetector:
    def __init__(self, model=DEFAULT_MODEL, max_people=16, confidence=0.5,
                 segmentation=True, mask_threshold=0.5):
        import mediapipe as mp

        self.mp = mp
        self.last_timestamp = -1
        self.mask_threshold = mask_threshold
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model(model))),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=max_people,
            min_pose_detection_confidence=confidence,
            min_pose_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            output_segmentation_masks=segmentation,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame, now):
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = max(self.last_timestamp + 1, round(now * 1000))
        self.last_timestamp = timestamp
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp)
        return people_from_landmarks(result.pose_landmarks, frame.shape[1], frame.shape[0],
                                     result.segmentation_masks, self.mask_threshold)

    def close(self):
        self.landmarker.close()
