"""Run the binary (stage 1) model on a folder of images.

Writes one mask per image to <out-dir>/<name>.png (0 = background, 255 = root), keeping the
original file name. These masks are the binary input for the multiclass model at test time.
If --mask-dir is given, also reports Dice / IoU against the ground-truth masks in it.

Example:
    python binary/test.py --weights weights/binary.pth \
        --input-dir plant_data/multiclass/images --out-dir plant_data/multiclass/images_binary
"""
import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from models.unet import UnetResnet34
from utils.features import compute_channels, list_images, read_gray
from utils.inference import get_device, predict, to_tensor
from utils.metrics import SegmentationMetrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', required=True, help='binary model weights (.pth)')
    parser.add_argument('--input-dir', required=True, help='folder of raw images (png, jpg, tif)')
    parser.add_argument('--out-dir', required=True, help='where to write the predicted masks')
    parser.add_argument('--list', default=None, help='optional text file of image names to process (default: all)')
    parser.add_argument('--mask-dir', default=None, help='optional ground-truth masks (<name>.png) to evaluate against')
    parser.add_argument('--resize', type=int, default=1024, help='images are resized to this for prediction')
    parser.add_argument('--device', default='auto', help="'auto', 'cuda', 'mps', 'cpu', ...")
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(args.device)
    model = UnetResnet34(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location='cpu'))
    model.to(device).eval()

    names = list_images(args.input_dir, args.list)
    os.makedirs(args.out_dir, exist_ok=True)
    metrics = SegmentationMetrics(2) if args.mask_dir else None
    print('Predicting {} images on {}'.format(len(names), device))

    for name in tqdm(names):
        channels = compute_channels(read_gray(os.path.join(args.input_dir, name)))
        inputs = to_tensor(np.stack(channels, axis=2)).unsqueeze(0).to(device)
        pred = predict(model, inputs, resize=args.resize)
        out_name = os.path.splitext(name)[0] + '.png'
        cv2.imwrite(os.path.join(args.out_dir, out_name), pred * 255)
        if metrics is not None:
            mask = np.array(Image.open(os.path.join(args.mask_dir, out_name)).convert('L')) > 127
            metrics.update(pred, mask)

    print('Masks written to {}'.format(args.out_dir))
    if metrics is not None:
        iou, dice = metrics.per_class()
        s = metrics.summary()
        print('Scores per image, averaged over {} images'.format(len(names)))
        print('Background   IoU {:.2f}  Dice {:.2f}'.format(iou[0] * 100, dice[0] * 100))
        print('Root         IoU {:.2f}  Dice {:.2f}'.format(iou[1] * 100, dice[1] * 100))
        print('Mean         IoU {:.2f}  Dice {:.2f}  (std over images: IoU {:.2f}, Dice {:.2f})'.format(
            s['mIoU'] * 100, s['mDice'] * 100, s['mIoU_std'] * 100, s['mDice_std'] * 100))
        print('Pooled mean  IoU {:.2f}  Dice {:.2f}  (alternative: pixels pooled over all images)'.format(
            s['pooled_mIoU'] * 100, s['pooled_mDice'] * 100))

if __name__ == '__main__':
    main()
