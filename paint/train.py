"""Train the multiclass (stage 2) root anatomy model.

The model's binary input channel is the ground-truth root mask (label > 0). There is no
validation by default, as in the paper. The final weights are written to
<save-dir>/<name>/final_model.pth.

Example:
    python paint/prepare.py --data-dir plant_data/multiclass     # once, to make the gradient channels
    python paint/train.py --name multiclass_joint --data-dir plant_data/multiclass \
        --train-list plant_data/train_joint.txt
"""
import argparse
import os

from datasets.plant_dataset import MulticlassRootDataset
from utils.features import list_images
from utils.trainer import SegTrainer, add_training_args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', required=True,
                        help='folder containing images/, masks/ and images_gradient3|7/')
    parser.add_argument('--train-list', required=True, help='text file of image names to train on')
    parser.add_argument('--num-cls', type=int, default=9, help='number of classes, including background')
    add_training_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = os.path.join(args.data_dir, 'images')
    train_set = MulticlassRootDataset(args.data_dir, list_images(image_dir, args.train_list),
                                      train=True, crop_size=args.crop_size)
    val_set = None
    if args.val_list:
        val_set = MulticlassRootDataset(args.data_dir, list_images(image_dir, args.val_list), train=False)
    SegTrainer(args, train_set, val_set, num_classes=args.num_cls).train()


if __name__ == '__main__':
    main()
