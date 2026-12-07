"""Hand-crafted input channels for the binary (stage 1) model.

The model input is a 3-channel image:
    R: gradient orientation, Sobel kernel 3
    G: adaptive threshold (Gaussian blur 15x15, Gaussian-weighted 35x35 block, C=1, inverted)
    B: gradient orientation, Sobel kernel 7

`process.py` uses these functions to precompute the channels for training and
`test.py` uses them to compute the channels on the fly, so both see identical inputs.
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


def adaptive_threshold(gray):
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    return cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 1)


def compute_channels(gray):
    """Return the (R, G, B) input channels for a grayscale uint8 image."""
    return gradient_orientation(gray, 3), adaptive_threshold(gray), gradient_orientation(gray, 7)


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
