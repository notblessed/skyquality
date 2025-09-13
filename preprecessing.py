import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import cv2
import numpy as np


class MyTransform:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        # Конвертируем PIL Image в numpy array
        img_np = np.array(img)

        # Если изображение цветное, применяем CLAHE к каждому каналу
        if len(img_np.shape) == 3:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
            )
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            # Для grayscale изображений
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
            )
            img_np = clahe.apply(img_np)

        return F.to_pil_image(img_np)


