from pathlib import Path
import shutil

import numpy as np
import torch

from scripts import p3_train_mlp as trainer

source = Path("data/dataset")
output = Path("data/dataset_torso_tilt")
output.mkdir(exist_ok=True)

for split in ("train", "val"):
    x = np.load(source / f"X_{split}.npy")
    joints = x.reshape(*x.shape[:2], 33, 3)
    shoulders = (joints[:, :, 11] + joints[:, :, 12]) / 2
    hips = (joints[:, :, 23] + joints[:, :, 24]) / 2
    torso = shoulders - hips

    horizontal = np.hypot(torso[:, :, 0], torso[:, :, 2])
    tilt = np.arctan2(horizontal, np.abs(torso[:, :, 1])) / (np.pi / 2)
    np.save(output / f"X_{split}.npy", np.concatenate([x, tilt[..., None]], axis=2))
    shutil.copy2(source / f"y_{split}.npy", output)

shutil.copy2(source / "labels.json", output)

OriginalMLP = trainer.ActionMLP

class TorsoTiltMLP(OriginalMLP):
    def __init__(self, num_classes=4):
        super().__init__(input_size=30 * 100, num_classes=num_classes)

trainer.ActionMLP = TorsoTiltMLP
trainer.DATA_DIR = output
trainer.MODEL_DIR = Path("checkpoints_torso_tilt_seed42")
trainer.MODEL_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
trainer.main()