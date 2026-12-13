from pathlib import Path
import re

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "raw_videos" / "test"
OUTPUT_DIR = ROOT / "data" / "output" / "label_preview"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NAMES = {
    "forward": "Forward leaning",
    "rest": "Chin resting",
    "stretch": "Stretching",
    "upright": "Upright sitting",
}

log = (ROOT / "results" / "independent_test.log").read_text(encoding="utf-8")
pattern = r"^(.+)\.npz \| 정답 (\w+) \| 예측 (\w+) \|"
results = re.findall(pattern, log, flags=re.MULTILINE)
if not results:
    raise SystemExit("independent_test.log에서 예측 결과를 찾지 못했어요.")

for stem, actual, predicted in results:
    matches = [
        path for path in (VIDEO_DIR / actual).iterdir()
        if path.stem == stem and path.suffix.lower() in {".mov", ".mp4"}
    ]
    if len(matches) != 1:
        raise SystemExit(f"원본 영상을 하나로 찾을 수 없어요: {actual}/{stem}")

    cap = cv2.VideoCapture(str(matches[0]))
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"영상을 열 수 없어요: {matches[0]}")

        height, width = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        destination = OUTPUT_DIR / f"{stem}_labeled.mp4"
        writer = cv2.VideoWriter(
            str(destination), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"MP4 파일을 만들 수 없어요: {destination}")

        scale = width / 640
        color = (90, 235, 90) if actual == predicted else (80, 100, 255)

        while ok:
            cv2.rectangle(frame, (0, 0), (width, round(88 * scale)), (24, 24, 24), -1)
            cv2.putText(frame, f"Predicted: {NAMES[predicted]}",
                        (round(16 * scale), round(34 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85 * scale, color,
                        max(1, round(2 * scale)), cv2.LINE_AA)
            cv2.putText(frame, f"Actual: {NAMES[actual]}",
                        (round(16 * scale), round(67 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75 * scale, (255, 255, 255),
                        max(1, round(2 * scale)), cv2.LINE_AA)
            writer.write(frame)
            ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    print(f"저장 완료: {destination.name}")