"""
Modellarchitektúra kézírott karakterek és matematikai szimbólumok felismerésére.
A projekt 2 különböző gépi tanulási modellt hasonlít össze:
  1. ConvNet: Konvolúciós Neurális Hálózat (PyTorch) — mély tanulás (képfelismerésre optimalizálva)
  2. SGDClassifier + StandardScaler (Scikit-Learn) — a 8. laboron tanult klasszikus lineáris
     modell kiterjesztve többosztályos (19 osztály) felismerésre.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# A támogatott osztályok listája (19 osztály: 0-9 számok, +, -, *, /, =, [, ], x, y)
CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    '+', '-', '*', '/', '=',
    '[', ']',
    'x', 'y'
]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(CLASSES)}


class ConvNet(nn.Module):
    """
    Konvolúciós Neurális Hálózat (CNN)
    - Kifejezetten képi mintázatok és él/alakzat felismerésre tervezve.
    - 2 konvolúciós blokk max poolinggal és dropouttal a túltanulás ellen.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # 28x28 bemenet -> conv1 (28x28) -> pool (14x14) -> conv2 (14x14) -> pool (7x7)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # 1. blokk
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        # 2. blokk
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout1(x)

        # Sűrű rétegek
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x
