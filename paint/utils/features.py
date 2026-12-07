"""Hand-crafted input channels for the multiclass (stage 2) model.

The model input is a 3-channel image:
    R: gradient orientation, Sobel kernel 3
    G: binary root mask (0 / 255). Ground truth (label > 0) for training, binary-model prediction at test time
    B: gradient orientation, Sobel kernel 7

`prepare.py` uses these functions to precompute the gradients for training and `test.py` uses
them to compute the gradients on the fly, so both see identical inputs.
"""
import os

import cv2
import numpy as np

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')


def gradient_orientation(gray, ksize):
    """Gradient orientation scaled to 0-255, kept only where the gradient magnitude is in the top 25%."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    orientation = np.arctan2(gy, gx)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    threshold = np.percentile(magnitude, 75)
    orientation_norm = ((orientation + np.pi) / (2 * np.pi) * 255).astype(np.uint8)
    orientation_norm[magnitude < threshold] = 0
    return cv2.normalize(orientation_norm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def compute_gradients(gray):
    """Return the (kernel 3, kernel 7) gradient orientation channels for a grayscale uint8 image."""
    return gradient_orientation(gray, 3), gradient_orientation(gray, 7)


def read_gray(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError('Could not read image: {}'.format(path))
    return gray


def list_images(directory, names_file=None):
    """Image filenames in `directory` (sorted), or the names listed in `names_file`, one per line."""
    if not os.path.isdir(directory):
        raise FileNotFoundError('Image directory not found: {}'.format(directory))
    if names_file:
        with open(names_file) as f:
            return [line.strip() for line in f if line.strip()]
    return sorted(f for f in os.listdir(directory)
                  if not f.startswith('.') and f.lower().endswith(IMAGE_EXTENSIONS))
