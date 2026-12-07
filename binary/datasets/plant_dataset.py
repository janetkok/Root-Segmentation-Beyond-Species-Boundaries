import os
import random

import cv2
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from utils.features import read_gray
from utils.inference import to_tensor

CHANNEL_DIRS = ('images_R', 'images_G', 'images_B')


def stem(name):
    return os.path.splitext(name)[0]


def find_labelled_images(data_dir, names):
    """Keep the images that have a mask in <data_dir>/masks; report the ones that do not."""
    labelled = [n for n in names if os.path.exists(os.path.join(data_dir, 'masks', stem(n) + '.png'))]
    missing = sorted(set(names) - set(labelled))
    if missing:
        print('Skipping {} image(s) without a mask: {}'.format(len(missing), ', '.join(missing)))
    return labelled


class BinaryRootDataset(data.Dataset):
    """Binary root dataset.

    Expects, for each image name `<n>`:
        <data_dir>/images_R/<n>.png, images_G/<n>.png, images_B/<n>.png   (made by process.py)
        <data_dir>/masks/<n>.png                                           (any non-zero pixel = root)
    """

    def __init__(self, data_dir, names, train=True, crop_size=768):
        self.data_dir = data_dir
        self.names = list(names)
        self.train = train
        self.crop_size = crop_size
        missing = [d for d in CHANNEL_DIRS if not os.path.isdir(os.path.join(data_dir, d))]
        if missing:
            raise FileNotFoundError('{} not found in {}. Run binary/process.py --data-dir {} first.'.format(
                ', '.join(missing), data_dir, data_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = stem(self.names[index]) + '.png'
        img = np.stack([read_gray(os.path.join(self.data_dir, d, name)) for d in CHANNEL_DIRS], axis=2)
        mask = np.array(Image.open(os.path.join(self.data_dir, 'masks', name)).convert('L'))
        labels = (mask > 127).astype(np.uint8)
        if self.train:
            img, labels = random_resize_or_crop(img, labels, self.crop_size)
        return to_tensor(img), torch.from_numpy(labels).long().unsqueeze(0)


def random_resize_or_crop(img, labels, size):
    """With p=0.5 resize the whole image to size x size, otherwise take a random size x size crop.
    Then flip horizontally with p=0.5."""
    h, w = labels.shape
    if random.random() < 0.5 or h < size or w < size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        labels = cv2.resize(labels, (size, size), interpolation=cv2.INTER_NEAREST)
    else:
        i = random.randint(0, h - size)
        j = random.randint(0, w - size)
        img = img[i:i + size, j:j + size]
        labels = labels[i:i + size, j:j + size]
    if random.random() < 0.5:
        img = np.fliplr(img)
        labels = np.fliplr(labels)
    return np.ascontiguousarray(img), np.ascontiguousarray(labels)
