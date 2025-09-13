# astro_dataset.py
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class AstroDataset(Dataset):
    def __init__(
        self,
        images_dir,
        metadata_path=None,
        transform=None,
        is_test=False,
        use_metadata=True,
        metadata_columns=["altitude_m", "exposure_time"],
        target_datasets=None,
    ):
        """
        Args:
            filter_csv_path (str): Путь к CSV файлу для фильтрации (например, train.csv)
            Если указан, включаются только файлы, присутствующие в этом CSV
        """
        self.images_dir = images_dir
        self.transform = transform
        self.is_test = is_test
        self.use_metadata = use_metadata
        self.metadata_columns = metadata_columns
        self.target_datasets = target_datasets
        if not is_test:
            self.metadata_df = pd.read_csv(metadata_path, sep=",")
            # Фильтрация по датасетам
            if target_datasets is not None:
                self.metadata_df = self.metadata_df[
                    self.metadata_df["dataset"].isin(target_datasets)
                ]
                print(
                    f"Отфильтровано датасетов по названию датасета: {target_datasets}"
                )

            # Применяем фильтр по train.csv если указан
            if metadata_path is not None:
                filter_df = pd.read_csv(metadata_path, sep=",")
                filter_filenames = filter_df["filename"].tolist()

                self.metadata_df = self.metadata_df[
                    self.metadata_df["filename"].isin(filter_filenames)
                ]
                print(
                    f"Отфильтровано по {metadata_path}: {len(self.metadata_df)} файлов"
                )

            self.file_names = self.metadata_df["filename"].tolist()
            self.labels = self.metadata_df["NSB_mpsas"].tolist()

            if self.use_metadata:
                numeric_columns = [col for col in metadata_columns if col != "dataset"]
                self.metadata_values = self._preprocess_metadata(numeric_columns)
        else:
            self.file_names = [
                f
                for f in os.listdir(images_dir)
                if f.endswith((".jpg", ".png", ".jpeg"))
            ]

            if metadata_path is not None:
                filter_df = pd.read_csv(metadata_path, sep=",")
                filter_filenames = filter_df["filename"].tolist()
                self.file_names = [f for f in self.file_names if f in filter_filenames]
                print(f"Тестовые файлы отфильтрованы: {len(self.file_names)}")

    def _preprocess_metadata(self, numeric_columns):
        """Нормализация только числовых метаданных"""
        metadata_values = []

        for _, row in self.metadata_df.iterrows():
            meta_tensor = []
            for col in numeric_columns:
                if col in self.metadata_df.columns and not pd.isna(row[col]):
                    try:
                        value = float(row[col])
                        meta_tensor.append(value)
                    except (ValueError, TypeError):
                        meta_tensor.append(0.0)
                else:
                    meta_tensor.append(0.0)

            metadata_values.append(torch.tensor(meta_tensor, dtype=torch.float32))

        return metadata_values

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        img_name = self.file_names[idx]
        img_path = os.path.join(self.images_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, img_name
        else:
            label = torch.tensor(self.labels[idx], dtype=torch.float32)
            if self.use_metadata:
                metadata = self.metadata_values[idx]
                return image, metadata, label
            return image, label
