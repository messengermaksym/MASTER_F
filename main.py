import cv2
import numpy as np
import os
import scipy.io
from typing import Optional, List, Dict, Any
import pandas as pd
import time

from algorithms.hed_detector import load_hed_model, detect_hed_edges
from algorithms.classic_detectors import detect_sobel_edges, detect_canny_edges, detect_log_edges
from utils.visualization import create_collage
from metrics import calculate_metrics_with_tolerance, calculate_ois_approximation, calculate_canny_ois_approximation, \
    binarize_image, calculate_ods_approximation, calculate_ap_score, calculate_ssim_score

def add_gaussian_noise(image: np.ndarray, mean: float = 0, std_dev: float = 20) -> np.ndarray:
    """
    Додає адитивний гаусівський шум до кольорового зображення.

    :param image: Вхідне зображення.
    :param mean: Середнє значення (мат. сподівання) шуму.
    :param std_dev: Стандартне відхилення (дисперсія) шуму.
    :return: Зображення із застосованим шумом.
    """
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    row, col, ch = image.shape

    # Генерація шуму з нормальним розподілом
    gauss = np.random.normal(mean, std_dev, (row, col, ch))
    gauss = gauss.reshape(row, col, ch)

    # Додавання шуму та обмеження значень діапазоном [0, 255]
    noisy_image = image + gauss
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    return noisy_image


def read_ground_truth(gt_path: str) -> Optional[np.ndarray]:
    """
    Зчитує Ground Truth карту контурів з .mat файлу (формат BSDS500).

    :param gt_path: Шлях до .mat файлу.
    :return: Карта контурів GT у форматі np.uint8 (0-255) або None.
    """
    if not os.path.exists(gt_path):
        return None

    try:
        mat_data = scipy.io.loadmat(gt_path)
        gt_map = None

        if 'groundTruth' in mat_data and mat_data['groundTruth'].size > 0:
            gt_struct = mat_data['groundTruth'][0, 0]

            if gt_struct.dtype.fields is not None and 'Boundaries' in gt_struct.dtype.fields:
                # Стандартний шлях для завантаження BSDS500
                gt_map = gt_struct['Boundaries'][0, 0]

        if gt_map is None:
            potential_keys = ['edges', 'gt', 'G', 'H', 'groundtruth']
            for key in potential_keys:
                # Пошук альтернативних ключів у .mat файлі
                if key in mat_data and isinstance(mat_data[key], np.ndarray) and len(mat_data[key].shape) >= 2:
                    gt_map = mat_data[key]
                    break

        if gt_map is not None:
            gt_map = gt_map.astype(np.float32)

            if gt_map.max() <= 1.0 and gt_map.min() >= 0.0:
                # Масштабування, якщо дані нормалізовані до [0, 1]
                return (gt_map * 255).astype("uint8")
            # Нормалізація до діапазону [0, 255]
            return cv2.normalize(gt_map, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

    except Exception as e:
        print(f"[WARNING] Не вдалося прочитати GT .mat файл {gt_path}: {e}")
        return None

    return None


def export_metrics_to_csv(results_list: List[Dict[str, Any]], ods_results: Dict[str, Any], output_dir: str,
                          is_noisy: bool = False):
    """
    Експортує зібрані метрики для кожного зображення та усереднені OIS/ODS до CSV файлу.

    :param results_list: Список результатів обробки кожного зображення.
    :param ods_results: Словник з усередненими результатами ODS.
    :param output_dir: Шлях до каталогу для збереження файлу.
    :param is_noisy: Прапорець для визначення імені вихідного CSV.
    """
    if not results_list:
        print(f"[WARNING] Немає даних для експорту.")
        return

    df = pd.DataFrame(results_list)

    # Обчислення середніх значень OIS (середнє F1, R, P, Times)
    df_ois_avg = pd.DataFrame(df.mean(numeric_only=True)).T
    df_ois_avg['Image'] = 'AVERAGE_OIS'

    # Перетворення ODS результатів в DataFrame для конкатенації
    ods_df = pd.DataFrame([ods_results])

    # Злиття результатів: індивідуальні, середні OIS, середні ODS
    df = pd.concat([df, df_ois_avg, ods_df], ignore_index=True)

    csv_name = "bsds500_NOISY_metrics.csv" if is_noisy else "bsds500_metrics.csv"

    csv_path = os.path.join(output_dir, csv_name)
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"[SUCCESS] Збережено повний звіт у CSV: {csv_path}")


def process_images(net_hed, input_dir, output_dir, ground_truth_dir, test_mode: bool = False,
                   noise_std_dev: float = 20):
    """
    Основний цикл обробки зображень: виділення контурів, обчислення метрик та створення колажів.

    :param net_hed: Попередня завантажена модель HED.
    :param input_dir: Каталог вхідних зображень.
    :param output_dir: Каталог для збереження результатів.
    :param ground_truth_dir: Каталог карт Ground Truth.
    :param test_mode: Прапорець для додавання шуму.
    :param noise_std_dev: Стандартне відхилення для Гаусового шуму.
    """

    results_list = []

    # Списки Soft Maps та GT для подальшого обчислення ODS
    hed_edges_list, sobel_edges_list, log_edges_list = [], [], []
    gt_list = []

    if net_hed is None:
        print("[ERROR] Мережа HED не передана. Пропуск обробки.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"[INFO] Створено вихідну папку: {output_dir}")

    ground_truth_exists = os.path.exists(ground_truth_dir)
    if not ground_truth_exists:
        print(f"[WARNING] Папка Ground Truth не знайдена: {ground_truth_dir}. Колаж буде містити пусте місце для GT.")

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not image_files:
        print(f"[WARNING] У вхідній папці ({input_dir}) не знайдено жодного зображення.")
        return

    for filename in image_files:
        input_path = os.path.join(input_dir, filename)

        collage_filename = f"NOISY_collage_{filename}" if test_mode else f"collage_{filename}"
        output_path = os.path.join(output_dir, collage_filename)

        name_without_ext = os.path.splitext(filename)[0]
        gt_path = os.path.join(ground_truth_dir, f"{name_without_ext}.mat")

        print(f"[INFO] Обробка: {filename}...")

        image = cv2.imread(input_path)

        if image is None:
            continue

        current_image_mode = "ORIGINAL"
        if test_mode:
            # Застосування шуму в експериментальному режимі
            image = add_gaussian_noise(image, std_dev=noise_std_dev)
            current_image_mode = f"NOISY_STD{noise_std_dev}"

        # Виділення контурів (Soft Maps)
        hed_edges, hed_time_ms = detect_hed_edges(net_hed, image, invert_colors=False)
        sobel_edges, sobel_time_ms = detect_sobel_edges(image, ksize=3, preprocessing_filter="median")
        log_edges, log_time_ms = detect_log_edges(image, ksize=5, preprocessing_filter="gaussian")

        CANNY_PREPROCESS_FILTER = "bilateral"
        canny_edges, canny_low_t_vis, canny_high_t_vis, canny_time_ms = detect_canny_edges(
            image, low_threshold=100, high_threshold=200, preprocessing_filter=CANNY_PREPROCESS_FILTER
        )

        # Обчислення метрик (OIS Апроксимація) та збір даних
        ground_truth_image = read_ground_truth(gt_path)
        sobel_ois_binary = None
        log_ois_binary = None
        hed_ois_binary = None

        current_result = {'Image': f"{current_image_mode}_{filename}"}
        current_result['Time_HED_ms'] = hed_time_ms
        current_result['Time_Sobel_ms'] = sobel_time_ms
        current_result['Time_LoG_ms'] = log_time_ms
        current_result['Time_Canny_ms'] = canny_time_ms

        if ground_truth_image is not None:
            TOLERANCE_R = 2

            # SSIM (Structural Similarity Index) для порівняння Soft Maps
            current_result['HED_SSIM'] = calculate_ssim_score(hed_edges, ground_truth_image)
            current_result['Sobel_SSIM'] = calculate_ssim_score(sobel_edges, ground_truth_image)
            current_result['LoG_SSIM'] = calculate_ssim_score(log_edges, ground_truth_image)

            # AP (Average Precision / AUC-PR)
            current_result['HED_AP'] = calculate_ap_score(hed_edges, ground_truth_image)
            current_result['Sobel_AP'] = calculate_ap_score(sobel_edges, ground_truth_image)
            current_result['LoG_AP'] = calculate_ap_score(log_edges, ground_truth_image)

            # OIS (Optimal Image Scale) F1-score для кожного детектора
            r_hed_ois, p_hed_ois, f1_hed_ois, th_hed = calculate_ois_approximation(hed_edges, ground_truth_image,
                                                                                   num_thresholds=100,
                                                                                   tolerance_dilate=TOLERANCE_R)
            # Бінаризація з оптимальним порогом для візуалізації
            hed_ois_binary = binarize_image(hed_edges, threshold=th_hed)
            current_result.update({'HED_OIS_F1': f1_hed_ois, 'HED_R': r_hed_ois, 'HED_P': p_hed_ois, 'HED_TH': th_hed})

            r_sobel_ois, p_sobel_ois, f1_sobel_ois, th_sobel = calculate_ois_approximation(sobel_edges,
                                                                                           ground_truth_image,
                                                                                           num_thresholds=100,
                                                                                           tolerance_dilate=TOLERANCE_R)
            sobel_ois_binary = binarize_image(sobel_edges, threshold=th_sobel)
            current_result.update(
                {'Sobel_OIS_F1': f1_sobel_ois, 'Sobel_R': r_sobel_ois, 'Sobel_P': p_sobel_ois, 'Sobel_TH': th_sobel})

            r_log_ois, p_log_ois, f1_log_ois, th_log = calculate_ois_approximation(log_edges, ground_truth_image,
                                                                                   num_thresholds=100,
                                                                                   tolerance_dilate=TOLERANCE_R)
            log_ois_binary = binarize_image(log_edges, threshold=th_log)
            current_result.update({'LoG_OIS_F1': f1_log_ois, 'LoG_R': r_log_ois, 'LoG_P': p_log_ois, 'LoG_TH': th_log})

            # Апроксимація OIS для Canny, що включає пошук оптимальних порогів (Low/High)
            r_canny_ois, p_canny_ois, f1_canny_ois, low_t_ois, high_t_ois, optimal_ratio_ois = calculate_canny_ois_approximation(
                image, ground_truth_image, detect_canny_edges, CANNY_PREPROCESS_FILTER, tolerance_dilate=TOLERANCE_R)
            current_result.update({
                'Canny_OIS_F1': f1_canny_ois, 'Canny_R': r_canny_ois, 'Canny_P': p_canny_ois,
                'Canny_L_TH': low_t_ois, 'Canny_H_TH': high_t_ois, 'Canny_Ratio': optimal_ratio_ois
            })

            # Збір Soft Maps та GT для подальшого обчислення ODS
            hed_edges_list.append(hed_edges)
            sobel_edges_list.append(sobel_edges)
            log_edges_list.append(log_edges)
            gt_list.append(ground_truth_image)

        else:
            print("[INFO] Пропущено обчислення метрик: Ground Truth не завантажено.")

        results_list.append(current_result)

        # Створення колажу 2x5 з оригіналом, GT, Soft Maps та OIS бінарними картами
        collage = create_collage(
            image, sobel_edges, log_edges, canny_edges, hed_edges,
            ground_truth=ground_truth_image,
            sobel_ois_binary=sobel_ois_binary,
            log_ois_binary=log_ois_binary,
            hed_ois_binary=hed_ois_binary
        )

        cv2.imwrite(output_path, collage)

    print("\n[INFO] Обробку всіх зображень завершено.")

    # Обчислення ODS (Optimal Dataset Scale) F1-score для Soft Maps
    ods_results = {}
    if gt_list:
        TOLERANCE_R = 2

        # HED ODS
        r, p, f1, th = calculate_ods_approximation(hed_edges_list, gt_list, tolerance_dilate=TOLERANCE_R)
        ods_results.update({'Image': 'AVERAGE_ODS', 'HED_ODS_F1': f1, 'HED_ODS_TH': th})

        # Sobel ODS
        r, p, f1, th = calculate_ods_approximation(sobel_edges_list, gt_list, tolerance_dilate=TOLERANCE_R)
        ods_results.update({'Sobel_ODS_F1': f1, 'Sobel_ODS_TH': th})

        # LoG ODS
        r, p, f1, th = calculate_ods_approximation(log_edges_list, gt_list, tolerance_dilate=TOLERANCE_R)
        ods_results.update({'LoG_ODS_F1': f1, 'LoG_ODS_TH': th})

    export_metrics_to_csv(results_list, ods_results, output_dir, is_noisy=test_mode)
    print("[INFO] ODS метрики (ODS-F1) додано до CSV.")


if __name__ == "__main__":
    # Налаштування робочих каталогів
    HED_MODEL_DIR = "hed"
    INPUT_DIR = os.path.join("data", "images")
    OUTPUT_DIR = "output_edges"
    GROUND_TRUTH_DIR = os.path.join("data", "groundTruth")

    print("=============================================")
    print("Оберіть режим виконання:")
    print("1. BSDS500 (Оригінал)")
    print("2. BSDS500 (З шумом, STD=20)")
    print("3. Пройтись по обом (Оригінал, потім Шум)")
    print("=============================================")

    choice = input("Введіть 1, 2 або 3: ")

    TEST_MODE_ORIGINAL = False
    TEST_MODE_NOISY = False

    if choice == '1':
        TEST_MODE_ORIGINAL = True
        print("[INFO] ОБРАНО: ЗВИЧАЙНИЙ РЕЖИМ.")
    elif choice == '2':
        TEST_MODE_NOISY = True
        print("[INFO] ОБРАНО: ЕКСПЕРИМЕНТАЛЬНИЙ РЕЖИМ (ШУМ: STD=20).")
    elif choice == '3':
        TEST_MODE_ORIGINAL = True
        TEST_MODE_NOISY = True
        print("[INFO] ОБРАНО: ПОВНИЙ ЕКСПЕРИМЕНТ (ОРИГІНАЛ + ШУМ).")
    else:
        print("[ERROR] Невірний вибір. Виконується ЗВИЧАЙНИЙ РЕЖИМ.")
        TEST_MODE_ORIGINAL = True

    # Перевірка та створення необхідних папок
    if not os.path.exists(INPUT_DIR): os.makedirs(INPUT_DIR)
    if not os.path.exists(GROUND_TRUTH_DIR): os.makedirs(GROUND_TRUTH_DIR)
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

    # Одноразове завантаження DNN моделі HED
    try:
        net_hed = load_hed_model(HED_MODEL_DIR)
    except FileNotFoundError as e:
        print(f"[ERROR] Не вдалося завантажити модель HED: {e}")
        net_hed = None

    if net_hed is None:
        print("[FATAL] Нейромережа HED не завантажена. Програму не буде виконано.")
        exit(1)

    NOISE_STD_DEV = 20

    # Запуск конвеєра обробки для оригінальних зображень
    if TEST_MODE_ORIGINAL:
        print("\n--- Запуск: ОРИГІНАЛЬНИЙ BSDS500 ---")
        process_images(net_hed, INPUT_DIR, OUTPUT_DIR, GROUND_TRUTH_DIR,
                       test_mode=False, noise_std_dev=0)
        print("Звіт буде збережено у bsds500_metrics.csv")

    # Запуск конвеєра обробки для зашумлених зображень
    if TEST_MODE_NOISY:
        print(f"\n--- Запуск: ЗАШУМЛЕНИЙ BSDS500 (STD={NOISE_STD_DEV}) ---")
        process_images(net_hed, INPUT_DIR, OUTPUT_DIR, GROUND_TRUTH_DIR,
                       test_mode=True, noise_std_dev=NOISE_STD_DEV)
        print("Звіт буде збережено у bsds500_NOISY_metrics.csv")