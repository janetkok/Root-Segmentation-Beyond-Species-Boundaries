import os
import random

import cv2
import numpy as np
import torch
import torch.utils.data as data

from utils.features import read_gray
from utils.inference import to_tensor

GRADIENT_DIRS = ('images_gradient3', 'images_gradient7')


def stem(name):
    return os.path.splitext(name)[0]


class MulticlassRootDataset(data.Dataset):
    """Multiclass root dataset.

    Expects, for each image name `<n>`:
        <data_dir>/images_gradient3/<n>.png, images_gradient7/<n>.png   (made by prepare.py)
        <data_dir>/masks/<n>.npy                                         (integer labels 0..num_classes-1)

    The binary channel is the ground-truth root mask (label > 0), as used to train the paper's model.
    """

    def __init__(self, data_dir, names, train=True, crop_size=768):
        self.data_dir = data_dir
        self.names = list(names)
        self.train = train
        self.crop_size = crop_size
        missing = [d for d in GRADIENT_DIRS if not os.path.isdir(os.path.join(data_dir, d))]
        if missing:
            raise FileNotFoundError('{} not found in {}. Run paint/prepare.py --data-dir {} first.'.format(
                ', '.join(missing), data_dir, data_dir))
        absent = [n for n in self.names if not os.path.exists(os.path.join(data_dir, 'masks', stem(n) + '.npy'))]
        if absent:
            raise FileNotFoundError('No mask in {}/masks for: {}'.format(data_dir, ', '.join(absent)))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = stem(self.names[index])
        grad3, grad7 = (read_gray(os.path.join(self.data_dir, d, name + '.png')) for d in GRADIENT_DIRS)
        labels = np.load(os.path.join(self.data_dir, 'masks', name + '.npy')).astype(np.uint8)
        binary = (labels > 0).astype(np.uint8) * 255
        img = np.stack([grad3, binary, grad7], axis=2)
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
