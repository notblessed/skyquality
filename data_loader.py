# data_loader.py
from torch.utils.data import DataLoader
from torchvision import transforms
from preprecessing import MyTransform
from astro_dataset import AstroDataset


# loaders.py
def create_data_loaders(
    batch_size=32,
    num_workers=4,
    target_datasets=None,
    csv_path_train=None,
    csv_path_test=None,
):
    """
    Создает и возвращает DataLoader для тренировки и теста
    """
    # Только числовые метаданные (исключаем 'dataset')
    metadata_columns = ["altitude_m", "exposure_time"]

    # Трансформации
    train_transform = transforms.Compose(
        [
            MyTransform(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    test_transform = transforms.Compose(
        [
            MyTransform(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Создание датасетов
    train_dataset = AstroDataset(
        images_dir="data/images/",
        metadata_path=csv_path_train,
        transform=train_transform,
        is_test=False,
        use_metadata=True,
        metadata_columns=metadata_columns,
        target_datasets=target_datasets,
    )

    test_dataset = AstroDataset(
        images_dir="data/images/",
        transform=test_transform,
        is_test=True,
        use_metadata=False,
        metadata_columns=metadata_columns,
        metadata_path=csv_path_test,
    )

    # Создание DataLoader'ов
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    return train_loader, test_loader


# data_loader.py
def create_train_loader(
    batch_size,
    num_workers,
    csv_path_train,
    target_datasets=None,
):
    """Создает только train loader без validation"""
    metadata_columns = ["altitude_m", "exposure_time"]

    # Трансформации
    train_transform = transforms.Compose(
        [
            MyTransform(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Создание датасетов
    train_dataset = AstroDataset(
        images_dir="data/images/",
        metadata_path=csv_path_train,
        transform=train_transform,
        is_test=False,
        use_metadata=True,
        metadata_columns=metadata_columns,
        target_datasets=target_datasets,
    )

    # Создание DataLoader'ов
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    return train_loader
