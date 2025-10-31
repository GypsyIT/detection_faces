import random
import numpy as np
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn.functional as F
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional.detection.iou import intersection_over_union
from torch import nn

from PIL import Image, ImageOps
from src.mnist_localization import get_dataloaders
import os
import torchutils as tu
import gc
import pandas as pd
from ultralytics import YOLO
import streamlit as st
import requests
from io import BytesIO

p = '/home/nikita/ds-phase-2/09-cv/app_09_05.py'

choice = st.radio('***Выбери раздел***', ['Информация о модели', 'Обработка изображения'])

if choice == 'Обработка изображения':
    uploaded_files = st.file_uploader(
        "Загрузите одно или несколько изображений",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        accept_multiple_files=True
    )

    url = st.text_input("Введите URL изображения:", value="")

    if (url != ""):
        if url:
            try:
                response = requests.get(url)
                response.raise_for_status()

                if response.headers.get('content-type', '').startswith('image/'):
                    image = Image.open(BytesIO(response.content))
                    st.image(image, caption="Исходное изображение", use_container_width=True)  # ← ИЗМЕНЕНО

                    img_array = np.array(image)
                    img_array_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

                    model = YOLO('/home/nikita/ds-phase-2/runs/detect/train7/weights/best.pt')
                    results = model(img_array_bgr)

                    for result in results:
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            face_roi = img_array_bgr[y1:y2, x1:x2]
                            blurred_face = cv2.GaussianBlur(face_roi, (51, 51), 0)
                            img_array_bgr[y1:y2, x1:x2] = blurred_face

                    final_image_rgb = cv2.cvtColor(img_array_bgr, cv2.COLOR_BGR2RGB)
                    final_pil_image = Image.fromarray(final_image_rgb)

                    st.image(final_pil_image, caption="Изображение с заблюренными лицами", use_container_width=True)  # ← ИЗМЕНЕНО
                else:
                    st.error("URL не ведёт на изображение. Проверьте ссылку.")
            except requests.exceptions.RequestException as e:
                st.error(f"Ошибка при загрузке изображения: {e}")
            except Exception as e:
                st.error(f"Не удалось обработать изображение: {e}")

    elif uploaded_files != 0:
        for uploaded_file in uploaded_files:
            try:
                # Читаем файл в байты
                file_bytes = uploaded_file.read()
                
                # Открываем изображение через PIL
                image = Image.open(BytesIO(file_bytes))
                
                # Отображаем исходное изображение
                st.image(image, caption=f"Исходное изображение: {uploaded_file.name}", use_container_width=True)
                
                # Конвертируем в массив NumPy (RGB)
                img_array = np.array(image)
                
                # Переводим в BGR для OpenCV
                img_array_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                # Загружаем модель YOLO
                model = YOLO('/home/nikita/ds-phase-2/runs/detect/train7/weights/best.pt')
                
                # Выполняем детектирование
                results = model(img_array_bgr)
                
                # Проходим по результатам и заблюриваем лица
                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        face_roi = img_array_bgr[y1:y2, x1:x2]
                        blurred_face = cv2.GaussianBlur(face_roi, (51, 51), 0)
                        img_array_bgr[y1:y2, x1:x2] = blurred_face
                
                # Конвертируем обратно в RGB для отображения
                final_image_rgb = cv2.cvtColor(img_array_bgr, cv2.COLOR_BGR2RGB)
                final_pil_image = Image.fromarray(final_image_rgb)
                
                # Отображаем результат
                st.image(final_pil_image, caption=f"Изображение с заблюренными лицами: {uploaded_file.name}", use_container_width=True)
                
            except Exception as e:
                st.error(f"Не удалось обработать файл {uploaded_file.name}: {e}")
            
            # Обязательно закрываем файл после обработки
            uploaded_file.close()

elif choice == 'Информация о модели':
    st.title('Yolo11-Small Detection')
    st.markdown('***1. Итоговые графики после обучения***')
    st.image('09-cv/archive/copy/runs/detect/train7/results.png')

    st.markdown('***2. Precision-Recall Curve***')
    st.image('09-cv/archive/copy/runs/detect/train7/BoxPR_curve.png')

    st.markdown('***3. Confusion Matrix***')
    st.image('09-cv/archive/copy/runs/detect/train7/confusion_matrix.png')

    st.markdown('***4. Train Batch***')
    st.image('09-cv/archive/copy/runs/detect/train7/train_batch19142.jpg')
 
    st.markdown('***5. Valid Batch-Predict***')
    st.image('09-cv/archive/copy/runs/detect/train7/val_batch2_pred.jpg')