"""Precompute the binary model's input channels for training.

Reads   <data-dir>/images/*
Writes  <data-dir>/images_R/<name>.png   gradient orientation, Sobel kernel 3
        <data-dir>/images_G/<name>.png   adaptive threshold
        <data-dir>/images_B/<name>.png   gradient orientation, Sobel kernel 7

Example:
    python binary/process.py --data-dir plant_data/binary
"""
import argparse
import os

import cv2
from tqdm import tqdm

from utils.features import compute_channels, list_images, read_gray


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', required=True, help='folder that contains images/')
    args = parser.parse_args()

    image_dir = os.path.join(args.data_dir, 'images')
    names = list_images(image_dir)
    out_dirs = [os.path.join(args.data_dir, d) for d in ('images_R', 'images_G', 'images_B')]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    for name in tqdm(names, desc='Computing input channels'):
        channels = compute_channels(read_gray(os.path.join(image_dir, name)))
        out_name = os.path.splitext(name)[0] + '.png'
        for out_dir, channel in zip(out_dirs, channels):
            if not cv2.imwrite(os.path.join(out_dir, out_name), channel):
                raise IOError('Failed to write {}'.format(os.path.join(out_dir, out_name)))
    print('Wrote {} images to {}'.format(len(names), ', '.join(out_dirs)))


if __name__ == '__main__':
    main()
