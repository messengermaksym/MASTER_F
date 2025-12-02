import cv2
import numpy as np
from typing import Optional, Tuple, Literal
import time
# import pywt # ВИДАЛЕНО


# Визначення типу для фільтра передобробки (для читабельності)
FilterType = Literal["gaussian", "median", "bilateral"]


def apply_preprocessing_filter(gray_image: np.ndarray, filter_type: FilterType, ksize: int = 5) -> np.ndarray:
    """
    Застосовує обраний фільтр попередньої обробки.
    """
    if gray_image.dtype != np.uint8:
        gray_image = gray_image.astype(np.uint8)

    if filter_type == "gaussian":
        return cv2.GaussianBlur(gray_image, (ksize, ksize), 0)

    elif filter_type == "median":
        return cv2.medianBlur(gray_image, ksize)

    elif filter_type == "bilateral":
        return cv2.bilateralFilter(gray_image, 9, 75, 75)

    else:
        return gray_image


def detect_sobel_edges(image, ksize=3, preprocessing_filter: FilterType = "gaussian") -> Tuple[np.ndarray, float]:
    """Виконує виділення контурів за допомогою оператора Собеля, повертаючи час виконання (мс)."""
    start_time = time.perf_counter()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = apply_preprocessing_filter(gray, preprocessing_filter, ksize=5)

    gradX = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=ksize)
    gradY = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=ksize)
    sobel_edges = cv2.addWeighted(np.absolute(gradX), 0.5, np.absolute(gradY), 0.5, 0)

    sobel_edges = np.uint8(np.clip(sobel_edges, 0, 255))
    sobel_edges = cv2.normalize(sobel_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    end_time = time.perf_counter()
    return sobel_edges, (end_time - start_time) * 1000


def detect_log_edges(image, ksize: int = 5, preprocessing_filter: Literal["gaussian"] = "gaussian") -> Tuple[np.ndarray, float]:
    """
    Виконує виділення контурів за допомогою Laplacian of Gaussian (LoG).
    """
    start_time = time.perf_counter()

    # 1. Перетворення та згладжування Гауса (LoG)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), 0)

    # 2. Застосування Лапласіана
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize)

    # 3. Нормалізація абсолютної величини для Soft Map
    log_edges = np.absolute(laplacian)
    log_edges = cv2.normalize(log_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    end_time = time.perf_counter()
    return log_edges, (end_time - start_time) * 1000


def detect_canny_edges(image, low_threshold: Optional[int] = None, high_threshold: Optional[int] = None,
                       preprocessing_filter: FilterType = "gaussian", ksize_blur: int = 7) -> Tuple[np.ndarray, int, int, float]:
    """Виконує виділення контурів за допомогою Canny, повертаючи контури, пороги та час виконання (мс)."""
    start_time = time.perf_counter()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = apply_preprocessing_filter(gray, preprocessing_filter, ksize=ksize_blur)

    if high_threshold is None or low_threshold is None:
        otsu_thresh_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        high_threshold_val = int(otsu_thresh_val)
        low_threshold_val = int(otsu_thresh_val * 0.5)
    else:
        high_threshold_val = high_threshold
        low_threshold_val = low_threshold

    canny_edges = cv2.Canny(blurred, low_threshold_val, high_threshold_val)

    end_time = time.perf_counter()
    return canny_edges, low_threshold_val, high_threshold_val, (end_time - start_time) * 1000