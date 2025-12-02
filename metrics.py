import numpy as np
import cv2
from typing import Tuple, Callable, Literal, List
import time
import os
from sklearn.metrics import auc, precision_recall_curve
from skimage.metrics import structural_similarity as ssim

FilterType = Literal["gaussian", "median", "bilateral"]


def binarize_image(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """
    Перетворює карту контурів у відтінках сірого на бінарну карту.
    """
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    # Застосування фіксованого порогу
    _, binary_map = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return binary_map


def calculate_metrics_with_tolerance(predicted_edges: np.ndarray, ground_truth: np.ndarray,
                                     threshold: int = 127, tolerance_dilate: int = 2) -> Tuple[float, float, float]:
    """
    Обчислює F-Measure (Recall, Precision, F1-score) з апроксимацією допуску
    для порівняння карти контурів із Ground Truth (Boundary Matching).
    """

    if predicted_edges.shape != ground_truth.shape:
        return 0.0, 0.0, 0.0

    # 1. Бінаризація
    binary_predicted = binarize_image(predicted_edges, threshold=threshold)
    # Бінаризація GT, поріг 1 для обробки можливих невеликих значень
    binary_gt = binarize_image(ground_truth, threshold=1)

    # 2. Апроксимація допуску (Tolerance Approximation)
    kernel = np.ones((3, 3), np.uint8)
    # Розширення Ground Truth (зона допуску для TP)
    dilated_gt = cv2.dilate(binary_gt, kernel, iterations=tolerance_dilate)

    pred_mask = (binary_predicted > 0).astype(np.int32)
    gt_mask = (binary_gt > 0).astype(np.int32)
    dilated_gt_mask = (dilated_gt > 0).astype(np.int32)

    # Розширення Predicted Edges (зона допуску для FN)
    dilated_pred_mask = cv2.dilate(pred_mask.astype(np.uint8), kernel, iterations=tolerance_dilate)
    dilated_pred_mask = (dilated_pred_mask > 0).astype(np.int32)

    # 3. Обчислення TP, FN, FP
    # TP: Збіг predicted_edge з розширеною GT
    TP = np.sum(pred_mask * dilated_gt_mask)
    # FN: Пікселі GT, які не потрапили в розширену predicted_edge
    FN = np.sum(gt_mask * (1 - dilated_pred_mask))
    # FP: Predicted_edge, які не потрапили в розширену GT
    FP = np.sum(pred_mask * (1 - dilated_gt_mask))

    # 4. Обчислення Recall, Precision та F1
    recall = TP / (TP + FN) if (TP + FN) != 0 else 1.0
    precision = TP / (TP + FP) if (TP + FP) != 0 else 1.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0.0

    return float(recall), float(precision), float(f1_score)


def calculate_ssim_score(predicted_edges: np.ndarray, ground_truth: np.ndarray) -> float:
    """
    Обчислює Structural Similarity Index (SSIM) між Soft Map та Ground Truth.
    """
    if predicted_edges.shape != ground_truth.shape:
        return 0.0

    # SSIM вимагає, щоб обидва зображення були uint8
    if predicted_edges.dtype != np.uint8:
        predicted_edges = predicted_edges.astype(np.uint8)

    return ssim(predicted_edges, ground_truth, data_range=255)


def calculate_ap_score(predicted_edges: np.ndarray, ground_truth: np.ndarray, tolerance_dilate: int = 2) -> float:
    """
    Обчислює Average Precision (AP) або Площу під кривою Precision-Recall (AUC-PR).
    """
    if predicted_edges.shape != ground_truth.shape:
        return 0.0

    # 1. Створення маски Ground Truth із зоною допуску
    binary_gt = binarize_image(ground_truth, threshold=1)
    kernel = np.ones((3, 3), np.uint8)
    # Розширення GT для визначення True Positive
    dilated_gt = cv2.dilate(binary_gt, kernel, iterations=tolerance_dilate)

    # Масштабування Soft Map для використання як "confidence score" (від 0 до 1)
    y_scores = predicted_edges.flatten().astype(np.float32) / 255.0

    # Створення "істинних міток": 1, якщо піксель Soft Map потрапляє в зону допуску GT
    y_true = dilated_gt.flatten() / 255

    # Обчислення Precision-Recall кривої
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

    # Обчислення AUC (площі)
    return auc(recall, precision)


def calculate_ois_approximation(predicted_edges: np.ndarray, ground_truth: np.ndarray,
                                num_thresholds: int = 100, tolerance_dilate: int = 2) -> Tuple[
    float, float, float, int]:
    """
    Знаходить оптимальний поріг (Optimal Image Scale - OIS) F1-score для одного зображення.
    """
    best_f1 = 0.0
    best_recall = 0.0
    best_precision = 0.0
    best_threshold = 0

    thresholds = np.linspace(1, 255, num_thresholds, dtype=int)
    thresholds = np.unique(np.sort(thresholds))

    for threshold in thresholds:
        r, p, f1 = calculate_metrics_with_tolerance(predicted_edges, ground_truth,
                                                    threshold=threshold,
                                                    tolerance_dilate=tolerance_dilate)

        if f1 > best_f1:
            best_f1 = f1
            best_recall = r
            best_precision = p
            best_threshold = threshold

    # Повернення до значення за замовчуванням, якщо не знайдено оптимального
    if best_threshold == 0 and best_f1 == 0.0:
        best_threshold = 127
        best_recall, best_precision, best_f1 = calculate_metrics_with_tolerance(predicted_edges, ground_truth,
                                                                                threshold=best_threshold,
                                                                                tolerance_dilate=tolerance_dilate)

    return best_recall, best_precision, best_f1, best_threshold


def calculate_ods_approximation(predicted_edges_list: List[np.ndarray], ground_truth_list: List[np.ndarray],
                                num_thresholds: int = 100, tolerance_dilate: int = 2) -> Tuple[
    float, float, float, int]:
    """
    Знаходить оптимальний глобальний поріг (Optimal Dataset Scale - ODS) F1-score
    для всього набору даних.
    """
    best_avg_f1 = 0.0
    best_threshold = 0

    thresholds = np.linspace(1, 255, num_thresholds, dtype=int)
    thresholds = np.unique(np.sort(thresholds))

    for threshold in thresholds:
        current_f1_sum = 0.0

        for predicted_edges, ground_truth in zip(predicted_edges_list, ground_truth_list):
            # Обчислення F1 для поточного порогу на кожному зображенні
            r, p, f1 = calculate_metrics_with_tolerance(predicted_edges, ground_truth,
                                                        threshold=threshold,
                                                        tolerance_dilate=tolerance_dilate)
            current_f1_sum += f1

        avg_f1 = current_f1_sum / len(predicted_edges_list)

        if avg_f1 > best_avg_f1:
            best_avg_f1 = avg_f1
            best_threshold = threshold

    # Якщо поріг знайдено, обчислимо остаточні середні R та P для ODS
    if best_threshold > 0:
        total_r = []
        total_p = []

        for predicted_edges, ground_truth in zip(predicted_edges_list, ground_truth_list):
            r, p, f1 = calculate_metrics_with_tolerance(predicted_edges, ground_truth,
                                                        threshold=best_threshold,
                                                        tolerance_dilate=tolerance_dilate)
            total_r.append(r)
            total_p.append(p)

        return np.mean(total_r), np.mean(total_p), best_avg_f1, best_threshold

    # Fallback
    return 0.0, 0.0, 0.0, 0


def calculate_canny_ois_approximation(image: np.ndarray, ground_truth: np.ndarray,
                                      detect_canny_func: Callable,
                                      preprocessing_filter: Literal["gaussian", "median", "bilateral"],
                                      tolerance_dilate: int = 2) -> Tuple[float, float, float, int, int, str]:
    """
    Знаходить оптимальну пару порогів (L, H) для Canny на одному зображенні (імітація OIS).
    """
    best_f1 = 0.0
    best_recall = 0.0
    best_precision = 0.0
    best_low_t = 0
    best_high_t = 0
    optimal_ratio_str = ""

    # Діапазон пошуку для High Threshold
    high_thresholds = np.linspace(50, 250, 50, dtype=int)

    # Перевіряємі співвідношення Low/High Threshold
    ratios = [0.5, 0.33333]
    ratio_names = {0.5: "1:2", 0.33333: "1:3"}

    for high_t in high_thresholds:
        for ratio in ratios:
            low_t = int(high_t * ratio)

            # Перевірка на валідність порогів
            if low_t < 1 or low_t >= high_t:
                continue

            # Застосування Canny з поточною парою порогів
            canny_edges, _, _, _ = detect_canny_func(
                image,
                low_threshold=low_t,
                high_threshold=high_t,
                preprocessing_filter=preprocessing_filter,
                ksize_blur=7
            )

            # Обчислення F1 для отриманого бінарного результату
            r, p, f1 = calculate_metrics_with_tolerance(canny_edges, ground_truth,
                                                        # Canny вже бінарний, використовуємо мінімальний поріг
                                                        threshold=1,
                                                        tolerance_dilate=tolerance_dilate)

            if f1 > best_f1:
                best_f1 = f1
                best_recall = r
                best_precision = p
                best_low_t = low_t
                best_high_t = high_t
                optimal_ratio_str = ratio_names[ratio]

    # Fallback: використання стандартних порогів
    if best_low_t == 0:
        best_low_t = 50
        best_high_t = 100
        optimal_ratio_str = "1:2 (Default)"
        best_recall, best_precision, best_f1 = calculate_metrics_with_tolerance(
            detect_canny_func(image, low_threshold=best_low_t, high_threshold=best_high_t,
                              preprocessing_filter=preprocessing_filter)[0],
            ground_truth, threshold=1, tolerance_dilate=tolerance_dilate)

    return float(best_recall), float(best_precision), float(best_f1), int(best_low_t), int(
        best_high_t), optimal_ratio_str