from pathlib import Path
import sys

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw_videos" / "train"
WINDOW = "Pose preview - N: next, Q: quit"

pose_api = mp.solutions.pose
drawing = mp.solutions.drawing_utils


def preview(video_path):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"영상을 열 수 없어요: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        delay = max(1, round(1000 / fps))
        print(f"재생 중: {video_path.parent.name}/{video_path.name}")

        with pose_api.Pose(model_complexity=1) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return True

                height, width = frame.shape[:2]
                scale = min(1, 720 / max(height, width))
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)

                if result.pose_landmarks:
                    drawing.draw_landmarks(
                        frame, result.pose_landmarks, pose_api.POSE_CONNECTIONS
                    )

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    return False
                if key == ord("n"):
                    return True
    finally:
        cap.release()


if len(sys.argv) > 1:
    videos = [Path(sys.argv[1])]
else:
    videos = sorted(
        path for path in TRAIN.glob("*/*")
        if path.is_file() and path.suffix.lower() in {".mov", ".mp4"}
    )

try:
    for video in videos:
        if not preview(video):
            break
finally:
    cv2.destroyAllWindows()