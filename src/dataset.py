import os
import cv2
import numpy as np
from torch.utils.data import Dataset

class SegmentationDataset(Dataset):
    """Dataset images/masques pour segmentation.
    data/<split>/images/*.png|jpg
    data/<split>/masks/*.png
    """
    def __init__(self, images_dir, masks_dir, transforms=None):
        self.image_paths = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir)])
        self.mask_paths = sorted([os.path.join(masks_dir, f) for f in os.listdir(masks_dir)])
        assert len(self.image_paths) == len(self.mask_paths), 'Nb images != nb masques'
        self.transforms = transforms

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        if self.transforms:
            augmented = self.transforms(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']

        return img, mask.long()
