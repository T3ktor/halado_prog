"""
Adathalmaz Modul Kézírott Számokhoz és Matematikai Szimbólumokhoz.
Képes:
1. MNIST letöltésére és betöltésére (0-9 számjegyek).
2. Matematikai szimbólumok (+, -, *, /, =, [, ], x, y) nagy felbontású, augmentált
   generálására (különböző betűtípusok, elforgatás, vastagítás, zaj, eltolás).
3. Egységes, 19 osztályos (28x28 méretű) tanító és tesztelő adathalmaz összeállítására.
"""

import os
import sys
# A projekt gyökérkönyvtárának hozzáadása a python útvonalhoz
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from app.models.architectures import CLASSES, CLASS_TO_IDX, NUM_CLASSES


class MathSymbolsDataset(Dataset):
    """PyTorch Dataset 28x28 méretű képekhez és 19 osztályhoz."""
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images  # shape: (N, 28, 28), float32 [0, 1]
        self.labels = labels  # shape: (N,), int64
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        # Tensor konverzió (1, 28, 28)
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        return img_tensor, label


def get_available_fonts():
    """Rendszer betűtípusok keresése Mac/Linux alatt."""
    candidate_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    fonts = []
    for p in candidate_paths:
        if os.path.exists(p):
            fonts.append(p)
    return fonts


def generate_augmented_symbol(char: str, fonts: list, size: int = 28) -> np.ndarray:
    """
    Egyedi szimbólum képi generálása változatos kézírás-szerű torzításokkal:
    - Véletlenszerű betűtípus és méret (16-24 pt)
    - Véletlenszerű elforgatás (-18 és +18 fok között)
    - Képi eltolás és vonalvastagság (dilation / blur)
    - MNIST kompatibilis (fekete alapon fehér vonás, [0, 1] skálán)
    """
    # Nagyobb felbontású vászon a torzításokhoz, hogy ne legyen pixeles
    scale = 2
    canvas_size = size * scale
    img = Image.new('L', (canvas_size, canvas_size), 0)
    draw = ImageDraw.Draw(img)

    # Betűtípus kiválasztása
    font_path = random.choice(fonts) if fonts else None
    font_size = random.randint(int(18 * scale), int(26 * scale))
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    # Szöveg középre igazítása
    bbox = draw.textbbox((0, 0), char, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    
    pos_x = (canvas_size - text_w) // 2 - bbox[0] + random.randint(-2 * scale, 2 * scale)
    pos_y = (canvas_size - text_h) // 2 - bbox[1] + random.randint(-2 * scale, 2 * scale)
    draw.text((pos_x, pos_y), char, font=font, fill=255)

    # Véletlenszerű elforgatás
    angle = random.uniform(-18, 18)
    img = img.rotate(angle, resample=Image.BILINEAR)

    # Visszaméretezés 28x28-ra anti-aliasinggal
    img = img.resize((size, size), Image.LANCZOS)

    # Enyhe Gauss-zaj vagy elmosás
    if random.random() > 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

    arr = np.array(img, dtype=np.float32) / 255.0

    # Kontraszt javítás
    arr = np.clip(arr * random.uniform(1.0, 1.4), 0.0, 1.0)
    return arr


def build_unified_dataset(samples_per_math_class: int = 1500, mnist_max_samples: int = 15000):
    """
    Egyesített adatbázis építése:
    - MNIST 0-9 számok (letöltéssel, ha elérhető)
    - Szintetikus kézzel írott szimbólumok (+, -, *, /, =, [, ], x, y)
    """
    print("Adathalmaz előkészítése...")
    fonts = get_available_fonts()
    print(f"Talált betűtípusok az augmentáláshoz: {len(fonts)} db")

    all_images = []
    all_labels = []

    # 1. MNIST számok (0-9) betöltése
    try:
        print("MNIST letöltése / betöltése...")
        mnist_train = datasets.MNIST(root='./data', train=True, download=True)
        count_per_digit = {d: 0 for d in range(10)}
        target_per_digit = mnist_max_samples // 10

        for img, label in mnist_train:
            if count_per_digit[label] < target_per_digit:
                arr = np.array(img, dtype=np.float32) / 255.0
                all_images.append(arr)
                all_labels.append(CLASS_TO_IDX[str(label)])
                count_per_digit[label] += 1
            if sum(count_per_digit.values()) >= mnist_max_samples:
                break
        print(f"MNIST-ből betöltve: {len(all_images)} minta.")
    except Exception as e:
        print(f"MNIST letöltés sikertelen ({e}), szintetikus számok generálása...")
        for digit in range(10):
            cls_idx = CLASS_TO_IDX[str(digit)]
            for _ in range(samples_per_math_class):
                arr = generate_augmented_symbol(str(digit), fonts)
                all_images.append(arr)
                all_labels.append(cls_idx)

    # 2. Matematikai szimbólumok generálása (+, -, *, /, =, [, ], x, y)
    math_symbols = ['+', '-', '*', '/', '=', '[', ']', 'x', 'y']
    print(f"Matematikai szimbólumok ({len(math_symbols)} osztály) generálása ({samples_per_math_class} minta/osztály)...")

    for sym in math_symbols:
        cls_idx = CLASS_TO_IDX[sym]
        for _ in range(samples_per_math_class):
            arr = generate_augmented_symbol(sym, fonts)
            all_images.append(arr)
            all_labels.append(cls_idx)

    all_images = np.array(all_images, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)

    # Shuffle (véletlen sorrend)
    indices = np.arange(len(all_labels))
    np.random.seed(42)
    np.random.shuffle(indices)
    all_images = all_images[indices]
    all_labels = all_labels[indices]

    # Train / Test split (80% / 20%)
    split_idx = int(0.8 * len(all_labels))
    train_x, test_x = all_images[:split_idx], all_images[split_idx:]
    train_y, test_y = all_labels[:split_idx], all_labels[split_idx:]

    print(f"Összes minta: {len(all_labels)} (Tanító: {len(train_y)}, Teszt: {len(test_y)})")

    train_dataset = MathSymbolsDataset(train_x, train_y)
    test_dataset = MathSymbolsDataset(test_x, test_y)

    return train_dataset, test_dataset, (train_x, train_y, test_x, test_y)
