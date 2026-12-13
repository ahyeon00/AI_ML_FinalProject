"""Train the comparison model after masking knees, ankles and feet."""
import shutil

import numpy as np

from scripts import p3_train_mlp as trainer


def main():
    source = trainer.ROOT / "data/dataset"
    output = trainer.ROOT / "data/dataset_upper_body"
    output.mkdir(exist_ok=True)
    for split in ("train", "val"):
        windows = np.load(source / f"X_{split}.npy")
        windows[:, :, 25 * 3:33 * 3] = 0.0
        np.save(output / f"X_{split}.npy", windows)
        shutil.copy2(source / f"y_{split}.npy", output)
    shutil.copy2(source / "labels.json", output)
    trainer.DATA_DIR = output
    trainer.MODEL_DIR = trainer.ROOT / "checkpoints_upper_body_retrained"
    trainer.MODEL_DIR.mkdir(exist_ok=True)
    trainer.main()


if __name__ == "__main__":
    main()
