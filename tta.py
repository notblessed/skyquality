import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from typing import List, Callable


class TTAWrapper:
    def __init__(self, model: torch.nn.Module, tta_transforms: List[Callable]):
        self.model = model
        self.tta_transforms = tta_transforms
        self.model.eval()  # Переводим модель в режим оценки

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            all_predictions = []

            # Оригинальное изображение
            pred = self.model(x)
            all_predictions.append(pred)

            # Аугментированные версии
            for transform in self.tta_transforms:
                augmented_x = transform(x)
                pred = self.model(augmented_x)
                all_predictions.append(pred)

            # Усредняем все предсказания
            stacked_preds = torch.stack(all_predictions)
            return torch.mean(stacked_preds, dim=0)


# Определяем TTA трансформации
def get_tta_transforms():
    """Возвращает список TTA трансформаций"""
    return [
        lambda x: F.hflip(x),  # Горизонтальное отражение
        lambda x: F.vflip(x),  # Вертикальное отражение
        lambda x: F.rotate(x, 90),  # Поворот на 90°
        lambda x: F.rotate(x, -90),  # Поворот на -90°
        lambda x: F.rotate(x, 180),  # Поворот на 180°
        lambda x: F.adjust_brightness(x, 1.2),  # +20% яркости
        lambda x: F.adjust_brightness(x, 0.8),  # -20% яркости
    ]


# Альтернативная реализация - более простая версия
def predict_with_tta(model, dataloader, device, n_tta=8):
    """Предсказание с TTA для всего даталоадера"""
    model.eval()
    all_predictions = []
    all_filenames = []

    tta_transforms = get_tta_transforms()

    with torch.no_grad():
        for batch in dataloader:
            images, filenames = batch
            images = images.to(device)

            batch_predictions = []

            # Предсказание для оригинальных изображений
            preds = model(images)
            batch_predictions.append(preds.cpu())

            # TTA аугментации
            for i in range(n_tta - 1):
                augmented_images = images.clone()

                # Применяем случайную трансформацию
                if i % 4 == 0:
                    augmented_images = F.hflip(augmented_images)
                elif i % 4 == 1:
                    augmented_images = F.vflip(augmented_images)
                elif i % 4 == 2:
                    augmented_images = F.rotate(augmented_images, 10)
                else:
                    augmented_images = F.adjust_contrast(augmented_images, 1.1)

                preds = model(augmented_images)
                batch_predictions.append(preds.cpu())

            # Усредняем предсказания
            avg_preds = torch.mean(torch.stack(batch_predictions), dim=0)
            all_predictions.extend(avg_preds.numpy())
            all_filenames.extend(filenames)

    return all_filenames, all_predictions
