# main.py
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import pandas as pd
from time import time
import warnings

warnings.filterwarnings("ignore")

# мои файлы
from data_loader import create_data_loaders, create_train_loader
from config import settings
from neuralnetwork import NeuralNet


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Одна эпоха обучения"""
    model.train()
    running_loss = 0.0
    all_targets = []
    all_preds = []

    for batch_idx, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        all_targets.extend(targets.cpu().numpy())
        all_preds.extend(outputs.detach().cpu().numpy())

        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")

    epoch_loss = running_loss / len(train_loader)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)

    return epoch_loss, rmse, mae, r2


def validate_on_train(model, train_loader, criterion, device, val_ratio=0.2):
    """Валидация на части тренировочных данных"""
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_preds = []
    val_samples = int(len(train_loader.dataset) * val_ratio)

    # Берем случайные samples из train для валидации
    indices = torch.randperm(len(train_loader.dataset))[:val_samples]
    val_subset = torch.utils.data.Subset(train_loader.dataset, indices)
    val_loader = DataLoader(val_subset, batch_size=settings.BATCH_SIZE, shuffle=False)

    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(outputs.cpu().numpy())

    if len(all_targets) == 0:  # Защита от пустого датасета
        return 0, 0, 0, 0

    epoch_loss = running_loss / len(val_loader)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)

    return epoch_loss, rmse, mae, r2


def main():
    # Проверка доступности GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство: {device}")

    if device.type != "cuda":
        raise RuntimeError("CUDA недоступна.")

    # Создание только train лоадера
    train_loader = create_train_loader(
        batch_size=settings.BATCH_SIZE,
        num_workers=settings.NUM_WORKERS,
        csv_path_train="data/train.csv",
    )

    # Инициализация модели, функции потерь и оптимизатора
    model = NeuralNet(num_metadata_features=2, use_metadata=True)
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=settings.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    # Для отслеживания лучшей модели
    best_rmse = float("inf")
    best_model_path = "best_model.pth"
    train_history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_rmse": [],
        "val_rmse": [],
        "train_mae": [],
        "val_mae": [],
        "train_r2": [],
        "val_r2": [],
        "learning_rate": [],
    }

    print("Начинаем обучение...")
    print(f"Количество эпох: {settings.NUM_EPOCHS}")
    print(f"Размер батча: {settings.BATCH_SIZE}")
    print(f"Learning rate: {settings.LEARNING_RATE}")
    print("Используем часть train данных для валидации")

    # Цикл обучения
    for epoch in range(settings.NUM_EPOCHS):
        start_time = time()

        # Обучение
        train_loss, train_rmse, train_mae, train_r2 = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Валидация на части train данных
        val_loss, val_rmse, val_mae, val_r2 = validate_on_train(
            model, train_loader, criterion, device, val_ratio=0.2
        )

        # Обновление learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Сохранение истории
        train_history["epoch"].append(epoch + 1)
        train_history["train_loss"].append(train_loss)
        train_history["val_loss"].append(val_loss)
        train_history["train_rmse"].append(train_rmse)
        train_history["val_rmse"].append(val_rmse)
        train_history["train_mae"].append(train_mae)
        train_history["val_mae"].append(val_mae)
        train_history["train_r2"].append(train_r2)
        train_history["val_r2"].append(val_r2)
        train_history["learning_rate"].append(current_lr)

        # Сохранение лучшей модели
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_rmse": val_rmse,
                    "train_history": train_history,
                },
                best_model_path,
            )
            print(f"✅ Новая лучшая модель сохранена! RMSE: {val_rmse:.4f}")

        epoch_time = time() - start_time

        print(f"\nEpoch {epoch+1}/{settings.NUM_EPOCHS} [{epoch_time:.1f}s]")
        print(
            f"LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )
        print(f"Train RMSE: {train_rmse:.4f} | Val RMSE: {val_rmse:.4f}")
        print(f"Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f}")
        print(f"Train R²: {train_r2:.4f} | Val R²: {val_r2:.4f}")
        print("-" * 60)

        # Early stopping (опционально)
        if current_lr < 1e-7:
            print("Learning rate слишком низкий, останавливаем обучение")
            break

    # Финальная оценка на всех train данных
    print("\nФинальная оценка на всех тренировочных данных:")
    final_loss, final_rmse, final_mae, final_r2 = validate_on_train(
        model, train_loader, criterion, device, val_ratio=1.0
    )
    print(f"Final RMSE: {final_rmse:.4f}")
    print(f"Final MAE: {final_mae:.4f}")
    print(f"Final R²: {final_r2:.4f}")

    # Сохранение истории обучения
    history_df = pd.DataFrame(train_history)
    history_df.to_csv("training_history.csv", index=False)
    print("История обучения сохранена в training_history.csv")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
