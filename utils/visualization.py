import cv2
import numpy as np
from typing import Optional


def create_collage(original_image, sobel_edges, log_edges, canny_edges, hed_edges,
                   ground_truth: Optional[np.ndarray] = None,
                   sobel_ois_binary: Optional[np.ndarray] = None,
                   log_ois_binary: Optional[np.ndarray] = None,
                   hed_ois_binary: Optional[np.ndarray] = None):
    """
    Створює колаж 2x5.

    Ряд 1: Original | Sobel (Soft) | LoG (Soft) | Canny (Binary) | HED (Soft)
    Ряд 2: Ground Truth | Sobel (OIS Binary) | LoG (OIS Binary) | Canny (Binary) | HED (OIS Binary)
    """

    # 1. Приведення всіх контурів до кольорового формату (BGR) для відображення
    def to_bgr(edge_map):
        """Перетворює одноканальне зображення контурів на триканальне BGR."""
        if edge_map is None:
            return None
        if len(edge_map.shape) == 2:
            return cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)
        return edge_map

    # 2. Обробка вхідних даних
    (H, W) = original_image.shape[:2]

    # Зображення Ground Truth та OIS-оптимізовані бінарні карти
    if ground_truth is None:
        ground_truth_bgr = np.zeros((H, W, 3), dtype="uint8")
        label_gt = "NO GROUND TRUTH"
    else:
        if ground_truth.shape[:2] != original_image.shape[:2]:
            ground_truth = cv2.resize(ground_truth, (W, H), interpolation=cv2.INTER_NEAREST)
        ground_truth_bgr = to_bgr(ground_truth)
        label_gt = "Ground Truth"

    # Заповнення порожніх місць або використання бінарних OIS карт
    empty_slot = np.zeros((H, W, 3), dtype="uint8")
    sobel_ois_bgr = to_bgr(sobel_ois_binary) if sobel_ois_binary is not None else empty_slot
    log_ois_bgr = to_bgr(log_ois_binary) if log_ois_binary is not None else empty_slot
    hed_ois_bgr = to_bgr(hed_ois_binary) if hed_ois_binary is not None else empty_slot

    # Canny вже бінарний, але нам потрібна його BGR-версія для колажу
    canny_bgr = to_bgr(canny_edges)

    # Переконаємось, що всі зображення мають однаковий розмір
    def resize_to_original(img):
        if img.shape[:2] != (H, W):
            return cv2.resize(img, (W, H))
        return img

    def add_label(image, text):
        """Додає текстовий підпис до зображення."""
        x = 5
        y = image.shape[0] - 10
        cv2.rectangle(image, (0, y - 20), (image.shape[1], y + 5), (0, 0, 0), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return image

    # Зображення для колажу (всі мають бути BGR та (H, W))
    images_row1 = [
        add_label(original_image.copy(), "1. Original"),
        add_label(to_bgr(sobel_edges), "2. Sobel (Soft)"),
        add_label(to_bgr(log_edges), "3. LoG (Soft)"),
        add_label(canny_bgr.copy(), "4. Canny (Binary)"),
        add_label(to_bgr(hed_edges), "5. HED (Soft)"),
    ]

    images_row2 = [
        add_label(ground_truth_bgr, "6. Ground Truth"),
        add_label(sobel_ois_bgr, "7. Sobel (OIS Binary)"),
        add_label(log_ois_bgr, "8. LoG (OIS Binary)"),
        add_label(canny_bgr.copy(), "9. Canny (Binary)"),
        add_label(hed_ois_bgr, "10. HED (OIS Binary)"),
    ]

    # Перевірка розмірів і ресайз
    images_row1 = [resize_to_original(img) for img in images_row1]
    images_row2 = [resize_to_original(img) for img in images_row2]

    # Колаж 2x5
    row1 = np.hstack(images_row1)
    row2 = np.hstack(images_row2)
    collage = np.vstack([row1, row2])

    return collage