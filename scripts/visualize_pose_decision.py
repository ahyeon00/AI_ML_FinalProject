import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from scripts.p2_create_dataset import (
    SEQ_LENGTH, STRIDE, create_sequences, load_raw_keypoints,
)
from scripts.p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/output/pose_decisions"

labels = json.loads((ROOT / "data/dataset/labels.json").read_text())
names = sorted(labels, key=labels.get)
checkpoint = ROOT / "checkpoints_baseline_seed42/best_mlp.pth"
state = torch.load(checkpoint, map_location="cpu")
model = ActionMLP(num_classes=len(names))
model.load_state_dict(state.get("model_state_dict", state.get("state_dict", state)))
model.eval()

pose_api = mp.solutions.pose
drawing = mp.solutions.drawing_utils


def draw_panel(frame, actual, title, detail, color, average=None):
    width = frame.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    height = 178 if average is not None else 76
    cv2.rectangle(frame, (0, 0), (width, height), (24, 24, 24), -1)

    actual_text = f"ACTUAL: {actual.upper()}"
    text_width = cv2.getTextSize(actual_text, font, 0.55, 2)[0][0]
    cv2.putText(frame, actual_text, (width - text_width - 14, 27),
                font, 0.55, (100, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, title, (14, 27), font, 0.60, color, 2, cv2.LINE_AA)
    cv2.putText(frame, detail, (14, 54), font, 0.52,
                (255, 255, 255), 1, cv2.LINE_AA)

    if average is not None:
        leader = average.argmax()
        cv2.putText(frame, "Running average", (14, 76), font, 0.47,
                    (200, 200, 200), 1, cv2.LINE_AA)
        for index, name in enumerate(names):
            y = 96 + index * 22
            bar_color = (100, 220, 140) if index == leader else (160, 160, 160)
            cv2.putText(frame, name, (14, y + 4), font, 0.48,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (120, y - 7), (420, y + 5), (60, 60, 60), -1)
            cv2.rectangle(frame, (120, y - 7),
                          (120 + round(300 * average[index]), y + 5), bar_color, -1)
            cv2.putText(frame, f"{average[index]:.1%}", (434, y + 4), font,
                        0.48, (255, 255, 255), 1, cv2.LINE_AA)


def export_video(keypoints):
    actual = keypoints.parent.name
    with np.load(keypoints) as data:
        frame_ids = np.unique(data["data"][:, 0]).astype(int)

    windows = np.asarray(create_sequences(load_raw_keypoints(keypoints)), dtype=np.float32)
    with torch.no_grad():
        scores = model(torch.from_numpy(windows)).softmax(dim=1).numpy()

    # 각 구간의 예측을 그 구간의 마지막 원본 프레임부터 표시
    ends = frame_ids[SEQ_LENGTH - 1::STRIDE][:len(scores)]
    running = np.cumsum(scores, axis=0) / np.arange(1, len(scores) + 1)[:, None]
    final = names[scores.mean(axis=0).argmax()]
    verdict = "CORRECT" if final == actual else "WRONG"
    final_color = (90, 235, 90) if final == actual else (80, 100, 255)

    folder = ROOT / "data/raw_videos/test" / actual
    source, = (p for p in folder.glob(keypoints.stem + ".*")
               if p.suffix.lower() in {".mov", ".mp4"})
    cap = cv2.VideoCapture(str(source))
    writer = None

    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"영상을 열 수 없어요: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        height = round(frame.shape[0] * 540 / frame.shape[1] / 2) * 2
        size = (540, height)
        destination = OUTPUT / f"{source.stem}_decision.mp4"
        writer = cv2.VideoWriter(
            str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
        )
        if not writer.isOpened():
            raise RuntimeError(f"MP4를 만들 수 없어요: {destination}")

        frame_number = 0
        with pose_api.Pose(model_complexity=2) as pose:
            while ok:
                frame = cv2.resize(frame, size)
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_landmarks:
                    drawing.draw_landmarks(
                        frame, result.pose_landmarks, pose_api.POSE_CONNECTIONS
                    )

                last_frame = frame.copy()
                index = np.searchsorted(ends, frame_number, side="right") - 1
                if index < 0:
                    draw_panel(frame, actual, "Collecting pose frames...",
                               "Waiting for the first 30-frame window",
                               (255, 255, 255))
                else:
                    first, second = scores[index].argsort()[-2:][::-1]
                    gap = 100 * (scores[index, first] - scores[index, second])
                    draw_panel(
                        frame, actual,
                        f"Window {index + 1}/{len(scores)}: {names[first]}",
                        f"{names[first]} {scores[index, first]:.1%} vs "
                        f"{names[second]} {scores[index, second]:.1%}  |  Gap {gap:.1f} pp",
                        (255, 255, 255), running[index],
                    )

                writer.write(frame)
                frame_number += 1
                ok, frame = cap.read()

                draw_panel(last_frame, actual, f"FINAL: {final.upper()} | {verdict}",
                           f"Average of {len(scores)} windows", final_color, running[-1])
        for _ in range(round(2 * fps)):
            writer.write(last_frame)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    print(f"저장 완료: {destination.name} ({actual} → {final}, {verdict})")


OUTPUT.mkdir(parents=True, exist_ok=True)
files = sorted((ROOT / "data/test_keypoints").glob("*/*.npz"))
if len(sys.argv) > 1:
    files = [path for path in files if path.stem == sys.argv[1]]
if not files:
    raise SystemExit("해당 테스트 키포인트를 찾지 못했어요.")

for path in files:
    export_video(path)