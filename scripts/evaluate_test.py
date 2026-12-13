"""Evaluate frozen checkpoints on the included test keypoints."""
import argparse
import json

import numpy as np
import torch

from scripts.p2_create_dataset import create_sequences, load_raw_keypoints
from scripts.p3_train_mlp import ActionMLP, ROOT
from utils.body_alignment import align_windows


def evaluate(name):
    labels = json.loads((ROOT / "data/dataset/labels.json").read_text(encoding="utf-8"))
    names = sorted(labels, key=labels.get)
    checkpoint = ROOT / f"checkpoints_{name}_seed42" / "best_mlp.pth"
    model = ActionMLP(num_classes=len(names))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    matrix = np.zeros((len(names), len(names)), dtype=int)

    with torch.inference_mode():
        for actual in names:
            files = sorted((ROOT / "data/test_keypoints" / actual).glob("*.npz"))
            if not files:
                raise FileNotFoundError(f"No test clips for {actual}")
            for path in files:
                windows = np.asarray(create_sequences(load_raw_keypoints(path)), dtype=np.float32)
                if not len(windows):
                    raise ValueError(f"Not enough pose frames in {path.name}")
                if name == "body_alignment":
                    windows = align_windows(windows)
                scores = model(torch.from_numpy(windows)).softmax(dim=1)
                predicted = scores.mean(dim=0).argmax().item()
                matrix[labels[actual], predicted] += 1
                print(f"{path.name} | actual: {actual} | predicted: {names[predicted]}")

    print(f"Video accuracy ({name}): {matrix.trace()}/{matrix.sum()} ({matrix.trace() / matrix.sum():.1%})")
    print("Rows: actual; columns: predicted:", names)
    print(matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("baseline", "body_alignment"), default="baseline")
    evaluate(parser.parse_args().model)
