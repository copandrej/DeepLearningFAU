from torch.utils.data import Dataset
import torch
from pathlib import Path
from skimage.io import imread
from skimage.color import gray2rgb
import numpy as np
import torchvision as tv

train_mean = [0.59685254, 0.59685254, 0.59685254]
train_std = [0.16043035, 0.16043035, 0.16043035]


class ChallengeDataset(Dataset):
    def __init__(self, data, mode: str):
        self.data = data
        self.mode = mode  # either val or train

        self._transform = tv.transforms.Compose([
            tv.transforms.ToPILImage(),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=train_mean, std=train_std)
        ])

    @property
    def transform(self):
        return self._transform

    @transform.setter
    def transform(self, transform):
        self._transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # data is pd dataframe structured as
        # filename;crack;inactive
        img_path = Path(self.data.iloc[index, 0])
        label = torch.tensor(self.data.iloc[index, 1:].values.astype(np.float32))
        img = imread(img_path)
        img = gray2rgb(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, label
