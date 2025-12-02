import cv2
import numpy as np
import os
import time
from typing import Tuple


# Клас для реалізації CropLayer, який виправляє зміщення у HED
class CropLayer(object):
    def __init__(self, params, blobs):
        self.startX = 0
        self.startY = 0
        self.endX = 0
        self.endY = 0

    def getMemoryShapes(self, inputs):
        (inputShape, targetShape) = (inputs[0], inputs[1])
        (batchSize, numChannels) = (inputShape[0], inputShape[1])
        (H, W) = (targetShape[2], targetShape[3])

        self.startX = int((inputShape[3] - targetShape[3]) / 2)
        self.startY = int((inputShape[2] - targetShape[2]) / 2)
        self.endX = self.startX + W
        self.endY = self.startY + H

        return [[batchSize, numChannels, H, W]]

    def forward(self, inputs):
        return [inputs[0][:, :, self.startY:self.endY, self.startX:self.endX]]


# Функція для завантаження моделі HED
def load_hed_model(model_dir):
    """Завантажує модель HED з файлів .prototxt та .caffemodel."""
    protoPath = os.path.join(model_dir, "deploy.prototxt")
    modelPath = os.path.join(model_dir, "hed_pretrained_bsds.caffemodel")

    if not os.path.exists(protoPath):
        raise FileNotFoundError(f"Файл конфігурації моделі не знайдено: {protoPath}")
    if not os.path.exists(modelPath):
        raise FileNotFoundError(f"Файл ваг моделі не знайдено: {modelPath}")

    print("[INFO] Завантаження моделі HED...")
    net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
    # Реєстрація CropLayer з мережею
    cv2.dnn_registerLayer("Crop", CropLayer)
    print("[INFO] Модель HED завантажено успішно.")
    return net


# Функція для виділення контурів на одному зображенні за допомогою HED
def detect_hed_edges(net, image, invert_colors=False) -> Tuple[np.ndarray, float]:
    """Виконує виділення контурів HED на заданому зображенні, повертаючи час виконання (мс)."""
    start_time = time.perf_counter()  # <-- Старт вимірювання

    (H, W) = image.shape[:2]
    mean_pixel_values = np.array([104.00698793, 116.66876762, 122.67891434])

    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1.0,
        size=(W, H),
        mean=mean_pixel_values,
        swapRB=False,
        crop=False
    )

    # Встановлення входу в мережу та виконання прямого проходу
    net.setInput(blob)
    hed_output = net.forward("sigmoid-fuse")

    # Зміна форми вихідного результату та нормалізація
    hed_output = np.squeeze(hed_output)

    if invert_colors:
        hed_output = 255 * (1.0 - hed_output)
    else:
        hed_output = 255 * hed_output

    hed_output = np.clip(hed_output, 0, 255).astype("uint8")

    end_time = time.perf_counter()  # <-- Кінець вимірювання
    return hed_output, (end_time - start_time) * 1000  # Повертаємо час у мс