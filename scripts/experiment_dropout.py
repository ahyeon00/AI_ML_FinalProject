from pathlib import Path

import torch
from torch import nn

from scripts import p3_train_mlp as trainer

class DropoutMLP(trainer.ActionMLP):
    def __init__(self, num_classes=4):
        super().__init__(num_classes=num_classes)
        self.network[4] = nn.Sequential(self.network[4], nn.Dropout(0.3))

trainer.ActionMLP = DropoutMLP
trainer.DATA_DIR = Path("data/dataset")
trainer.MODEL_DIR = Path("checkpoints_dropout_seed42")
trainer.MODEL_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
trainer.main()
