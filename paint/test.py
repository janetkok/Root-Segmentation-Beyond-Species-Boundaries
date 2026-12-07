"""Run the multiclass (stage 2) model and, optionally, evaluate it.

The binary input channel comes from the binary model's predictions (binary/test.py), stored as
<binary-dir>/<name>.png. Writes a colour-coded prediction per image to <out-dir>/<name>.png.
If --mask-dir is given, reports per-class IoU / Dice and their mean over all classes (including
background), computed per image and averaged over images. The pooled-pixel mean is also shown.

Example:
    python paint/test.py --weights weights/multiclass.pth \
        --input-dir plant_data/multiclass/images --binary-dir plant_data/multiclass/images_binary \
        --list plant_data/test_joint.txt --mask-dir plant_data/multiclass/masks \
        --out-dir outputs/multiclass_joint
"""
import argparse
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm

from models.unet import UnetResnet34
from utils.features import compute_gradients, list_images, read_gray
from utils.inference import get_device, predict, to_tensor
from utils.metrics import SegmentationMetrics

CLASS_NAMES = ['background', 'cortex', 'metaxylem', 'stele tissue', 'aerenchyma',
               'vascular bundle', 'sclerenchyma', 'epidermis', 'endodermis']
# RGB colour of each class in the saved predictions
COLOURS = np.array([[0, 0, 0], [255, 156, 0], [0, 0, 255], [255, 0, 255], [255, 0, 0],
                    [255, 255, 0], [125, 60, 152], [255, 3, 127], [3, 252, 69]], dtype=np.uint8)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', required=True, help='multiclass model weights (.pth)')
    parser.add_argument('--input-dir', required=True, help='folder of raw images (png, jpg, tif)')
    parser.add_argument('--binary-dir', required=True, help='binary masks predicted by binary/test.py')
    parser.add_argument('--out-dir', required=True, help='where to write the colour-coded predictions')
    parser.add_argument('--list', default=None, help='optional text file of image names to process (default: all)')
    parser.add_argument('--mask-dir', default=None, help='optional ground-truth label maps (<name>.npy) to evaluate')
    parser.add_argument('--resize', type=int, default=1024, help='images are resized to this for prediction')
    parser.add_argument('--device', default='auto', help="'auto', 'cuda', 'mps', 'cpu', ...")
    return parser.parse_args()


def main():
    args = parse_args()
    num_classes = len(CLASS_NAMES)
    device = get_device(args.device)
    model = UnetResnet34(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location='cpu'))
    model.to(device).eval()

    names = list_images(args.input_dir, args.list)
    os.makedirs(args.out_dir, exist_ok=True)
    metrics = SegmentationMetrics(num_classes) if args.mask_dir else None
    print('Predicting {} images on {}'.format(len(names), device))

    for name in tqdm(names):
        base = os.path.splitext(name)[0]
        gray = read_gray(os.path.join(args.input_dir, name))
        grad3, grad7 = compute_gradients(gray)
        binary = read_gray(os.path.join(args.binary_dir, base + '.png'))
        if binary.shape != gray.shape:
            raise ValueError('Binary mask for {} is {} but the image is {}'.format(name, binary.shape, gray.shape))
        inputs = to_tensor(np.stack([grad3, binary, grad7], axis=2)).unsqueeze(0).to(device)
        pred = predict(model, inputs, resize=args.resize)
        cv2.imwrite(os.path.join(args.out_dir, base + '.png'), cv2.cvtColor(COLOURS[pred], cv2.COLOR_RGB2BGR))
        if metrics is not None:
            metrics.update(pred, np.load(os.path.join(args.mask_dir, base + '.npy')))

    print('Predictions written to {}'.format(args.out_dir))
    if metrics is not None:
        iou, dice = metrics.per_class()
        s = metrics.summary()
        print('Scores per image, averaged over {} images (classes absent from an image are skipped)'.format(len(names)))
        print('{:<16} {:>7} {:>7}'.format('class', 'IoU', 'Dice'))
        for cls, i, d in zip(CLASS_NAMES, iou, dice):
            print('{:<16} {:>7.2f} {:>7.2f}'.format(cls, i * 100, d * 100))
        print('{:<16} {:>7.2f} {:>7.2f}   (std over images: IoU {:.2f}, Dice {:.2f})'.format(
            'mean', s['mIoU'] * 100, s['mDice'] * 100, s['mIoU_std'] * 100, s['mDice_std'] * 100))
        print('{:<16} {:>7.2f} {:>7.2f}   (alternative: pixels pooled over all images)'.format(
            'pooled mean', s['pooled_mIoU'] * 100, s['pooled_mDice'] * 100))

if __name__ == '__main__':
    main()
