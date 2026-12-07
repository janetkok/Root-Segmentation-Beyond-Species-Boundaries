"""Train the binary (stage 1) root segmentation model.

By default every image in <data-dir>/images that has a mask in <data-dir>/masks is used for
training and there is no validation, as in the paper. The final weights are written to
<save-dir>/<name>/final_model.pth.

Example:
    python binary/process.py --data-dir plant_data/binary     # once, to make the input channels
    python binary/train.py --name binary --data-dir plant_data/binary
"""
import argparse
import os

from datasets.plant_dataset import BinaryRootDataset, find_labelled_images
from utils.features import list_images
from utils.trainer import SegTrainer, add_training_args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', required=True, help='folder containing images/, masks/ and images_R|G|B/')
    parser.add_argument('--train-list', default=None,
                        help='optional text file of image names to train on (default: all images with a mask)')
    add_training_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = os.path.join(args.data_dir, 'images')
    train_names = find_labelled_images(args.data_dir, list_images(image_dir, args.train_list))
    val_set = None
    if args.val_list:
        val_names = find_labelled_images(args.data_dir, list_images(image_dir, args.val_list))
        if not args.train_list:  # hold the validation images out of the default "all images" training set
            train_names = [n for n in train_names if n not in set(val_names)]
        val_set = BinaryRootDataset(args.data_dir, val_names, train=False)
    train_set = BinaryRootDataset(args.data_dir, train_names, train=True, crop_size=args.crop_size)
    SegTrainer(args, train_set, val_set, num_classes=2).train()


if __name__ == '__main__':
    main()
