"""
Képfeldolgozó és Szegmentáló Modul (OpenCV + PIL).
Felelős a rajzvászonról érkező kép feldolgozásáért:
1. Base64 adatfejléc leválasztása és képpé alakítása.
2. Binárizálás és zajszűrés (Otsu küszöbölés).
3. Különálló szimbólumok kontúrjainak keresése és szegmentálása.
4. Többvonásos karakterek összevonása (pl. = jel két külön vonala).
5. Minden szimbólum átméretezése és középre igazítása (MNIST 28x28 szabvány: tömegközéppont / center of mass).
"""

import base64
import io
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Any


def decode_base64_image(base64_str: str) -> np.ndarray:
    """Base64 kódolt kép dekódolása OpenCV grayscale formátumra."""
    if ',' in base64_str:
        base64_str = base64_str.split(',', 1)[1]
    img_bytes = base64.b64decode(base64_str)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
    
    # Fehér háttér biztosítása az átlátszó (alpha) pixelekhez
    canvas = Image.new('RGB', pil_img.size, (255, 255, 255))
    canvas.paste(pil_img, mask=pil_img.split()[3])
    
    # Grayscale konverzió
    gray = np.array(canvas.convert('L'))
    return gray


def binarize_and_invert(gray_img: np.ndarray) -> np.ndarray:
    """
    Fehér alapon fekete rajz -> Fekete alapon fehér rajz (MNIST konvenció).
    Otsu automatikus küszöböléssel.
    """
    # Ha a kép világos alapú (rajzlap), invertáljuk
    # Otsu küszöbölés + bináris invertálás
    _, thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh


def merge_stacked_contours(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """
    Összevonja az egymás felett lévő szimbólum-darabokat (különösen az '=' jelet).
    box: (x, y, w, h)
    """
    if len(boxes) <= 1:
        return boxes

    merged = []
    used = [False] * len(boxes)

    for i in range(len(boxes)):
        if used[i]:
            continue
        x1, y1, w1, h1 = boxes[i]
        merged_box = [x1, y1, w1, h1]

        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            x2, y2, w2, h2 = boxes[j]

            # Ellenőrizzük az x átfedést (egymás alatt/felett vannak-e)
            x_overlap = max(0, min(merged_box[0] + merged_box[2], x2 + w2) - max(merged_box[0], x2))
            min_w = min(merged_box[2], w2)

            # Függőleges távolság a két doboz között
            y_dist = max(0, max(merged_box[1], y2) - min(merged_box[1] + merged_box[3], y2 + h2))

            # Ha szinte azonos x koordinátán vannak (átfedés > 50%), és kicsi a függőleges rés (< 30px)
            if (x_overlap / (min_w + 1e-5) > 0.45) and (y_dist < 40):
                # Összevonás
                nx = min(merged_box[0], x2)
                ny = min(merged_box[1], y2)
                nw = max(merged_box[0] + merged_box[2], x2 + w2) - nx
                nh = max(merged_box[1] + merged_box[3], y2 + h2) - ny
                merged_box = [nx, ny, nw, nh]
                used[j] = True

        merged.append(tuple(merged_box))
        used[i] = True

    return merged


def extract_symbol_boxes(binary_img: np.ndarray, min_area: int = 25) -> List[Tuple[int, int, int, int]]:
    """
    Kontúrok keresése és a különálló szimbólumok befoglaló dobozainak kinyerése.
    Kis zajok kiszűrése min_area alapján.
    """
    # Enyhe morfológiai zárás a szakadt vonalak összefogására
    kernel = np.ones((2, 2), np.uint8)
    closed = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area >= min_area or (w * h >= 35):
            boxes.append((x, y, w, h))

    # Összevonjuk az egy szimbólumhoz tartozó darabokat (pl. egyenlőségjel két vonása)
    merged_boxes = merge_stacked_contours(boxes)

    # Balról jobbra rendezés
    merged_boxes = sorted(merged_boxes, key=lambda b: b[0])
    return merged_boxes


def normalize_to_mnist(char_crop: np.ndarray) -> np.ndarray:
    """
    Egy kivágott karakter 28x28-as MNIST formátumra igazítása:
    - Képarány megőrzése mellett 20x20-as dobozba méretezés.
    - 28x28-as fekete vászon közepére helyezés tömegközéppont (center of mass) szerint.
    """
    h, w = char_crop.shape
    if h == 0 or w == 0:
        return np.zeros((28, 28), dtype=np.float32)

    # Méretezés 20x20-as maximális dobozba képarány tartásával
    if h > w:
        factor = 20.0 / h
        h_new = 20
        w_new = max(1, int(round(w * factor)))
    else:
        factor = 20.0 / w
        w_new = 20
        h_new = max(1, int(round(h * factor)))

    resized = cv2.resize(char_crop, (w_new, h_new), interpolation=cv2.INTER_AREA)

    # 28x28-as fekete alap
    mnist_canvas = np.zeros((28, 28), dtype=np.uint8)

    # Elhelyezés a geometriai középpont közelében
    y_offset = (28 - h_new) // 2
    x_offset = (28 - w_new) // 2
    mnist_canvas[y_offset:y_offset + h_new, x_offset:x_offset + w_new] = resized

    # Tömegközéppont korrekció (MNIST standard eljárás)
    moments = cv2.moments(mnist_canvas)
    if moments['m00'] > 0:
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        shift_x = int(round(14.0 - cx))
        shift_y = int(round(14.0 - cy))
        
        # Max ±4 pixel eltolás engedélyezett
        shift_x = max(-4, min(4, shift_x))
        shift_y = max(-4, min(4, shift_y))
        
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        mnist_canvas = cv2.warpAffine(mnist_canvas, M, (28, 28))

    # [0.0, 1.0] tartományra skálázás
    return mnist_canvas.astype(np.float32) / 255.0


def process_canvas_image(base64_image: str) -> List[Dict[str, Any]]:
    """
    Teljes feldolgozási folyamat:
    Canvas kép -> Binárizálás -> Karakter szegmentálás -> MNIST formátumú 28x28 tömbök
    """
    gray = decode_base64_image(base64_image)
    binary = binarize_and_invert(gray)
    boxes = extract_symbol_boxes(binary)

    symbols = []
    for idx, (x, y, w, h) in enumerate(boxes):
        # Enyhe 2 pixeles padding a kivágás körül
        pad = 2
        y1 = max(0, y - pad)
        y2 = min(binary.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(binary.shape[1], x + w + pad)

        char_crop = binary[y1:y2, x1:x2]
        normalized = normalize_to_mnist(char_crop)

        symbols.append({
            "index": idx,
            "box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
            "image_array": normalized
        })

    return symbols
