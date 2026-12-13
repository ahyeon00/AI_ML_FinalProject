import shutil

import numpy as np
import torch

from scripts import p3_train_mlp as trainer
from utils.body_alignment import align_windows

source = trainer.ROOT / "data" / "dataset"
output = trainer.ROOT / "data" / "dataset_body_alignment"
output.mkdir(exist_ok=True)

for split in ("train", "val"):
    x = np.load(source / f"X_{split}.npy")
    np.save(output / f"X_{split}.npy", align_windows(x))
    shutil.copy2(source / f"y_{split}.npy", output)

shutil.copy2(source / "labels.json", output)

trainer.DATA_DIR = output
trainer.MODEL_DIR = trainer.ROOT / "checkpoints_body_alignment_retrained"
trainer.MODEL_DIR.mkdir(exist_ok=True)
torch.manual_seed(42)
trainer.main()