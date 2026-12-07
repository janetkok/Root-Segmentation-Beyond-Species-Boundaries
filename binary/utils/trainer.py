import logging
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from losses.diceloss import DiceLoss
from models.unet import UnetResnet34
from utils.inference import get_device, predict
from utils.logger import setlogger
from utils.metrics import SegmentationMetrics


def add_training_args(parser):
    """Arguments shared by the binary and multiclass training scripts. Defaults follow the paper."""
    parser.add_argument('--name', required=True, help='experiment name; outputs go to <save-dir>/<name>')
    parser.add_argument('--save-dir', default='./logs', help='where to write checkpoints and the training log')
    parser.add_argument('--val-list', default=None,
                        help='optional text file of image names to validate on during training. '
                             'If given, the checkpoint with the best validation Dice is also saved as best_model.pth')
    parser.add_argument('--max-epoch', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--crop-size', type=int, default=768, help='training crop / resize size')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--ce-weight', type=float, default=0.1, help='loss = Dice + ce_weight * CrossEntropy')
    parser.add_argument('--val-resize', type=int, default=1024, help='images are resized to this for prediction')
    parser.add_argument('--val-start', type=int, default=0, help='first epoch to validate on')
    parser.add_argument('--val-every', type=int, default=1, help='validate every N epochs')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=15, help='-1 for no fixed seed')
    parser.add_argument('--device', default='auto', help="'auto', 'cuda', 'cuda:1', 'cpu', ...")
    parser.add_argument('--resume', default='', help='resume from a last_checkpoint.tar written by a previous run')
    return parser


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class SegTrainer:
    def __init__(self, args, train_set, val_set, num_classes):
        self.args = args
        self.num_classes = num_classes
        self.save_dir = os.path.join(args.save_dir, args.name)
        os.makedirs(self.save_dir, exist_ok=True)
        setlogger(os.path.join(self.save_dir, 'train.log'))
        for k, v in vars(args).items():
            logging.info('{}: {}'.format(k, v))

        if args.seed != -1:
            set_seed(args.seed)
        else:
            torch.backends.cudnn.benchmark = True

        self.device = get_device(args.device)
        logging.info('Device: {}'.format(self.device))
        if self.device.type == 'cpu':
            logging.warning('Training on CPU will be very slow. A CUDA GPU is strongly recommended.')

        logging.info('Training images: {}, validation images: {}'.format(
            len(train_set), len(val_set) if val_set is not None else 'none'))
        self.train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                       num_workers=args.num_workers, pin_memory=self.device.type == 'cuda',
                                       persistent_workers=args.num_workers > 0)
        self.val_loader = None
        if val_set is not None:
            self.val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.num_workers)

        self.model = UnetResnet34(num_classes=num_classes, pretrained=True).to(self.device)
        self.dice_loss = DiceLoss(num_classes)
        self.ce_loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        self.start_epoch = 0
        self.best_dice = -1.0
        if args.resume:
            checkpoint = torch.load(args.resume, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_dice = checkpoint.get('best_dice', -1.0)
            logging.info('Resumed from {} at epoch {}'.format(args.resume, self.start_epoch))

    def train(self):
        args = self.args
        for epoch in range(self.start_epoch, args.max_epoch):
            self.train_epoch(epoch)
            if self.val_loader is not None and epoch >= args.val_start and (epoch - args.val_start) % args.val_every == 0:
                self.validate(epoch)
            self.save_checkpoint(epoch)

        final_path = os.path.join(self.save_dir, 'final_model.pth')
        torch.save(self.model.state_dict(), final_path)
        logging.info('Training finished. Final model saved to {}'.format(final_path))

    def train_epoch(self, epoch):
        self.model.train()
        start = time.time()
        total_dice, total_ce, count = 0.0, 0.0, 0
        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)  # [B, 1, H, W]
            outputs = self.model(inputs)
            dice = self.dice_loss(outputs, targets, softmax=True)
            ce = self.ce_loss(outputs, targets.squeeze(1))
            loss = dice + self.args.ce_weight * ce

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            n = inputs.size(0)
            total_dice += dice.item() * n
            total_ce += ce.item() * n
            count += n
        logging.info('Epoch {}/{} train: dice loss {:.4f}, CE loss {:.4f}, {:.1f}s'.format(
            epoch, self.args.max_epoch - 1, total_dice / count, total_ce / count, time.time() - start))

    def validate(self, epoch):
        self.model.eval()
        start = time.time()
        metrics = SegmentationMetrics(self.num_classes)
        for inputs, labels in self.val_loader:
            pred = predict(self.model, inputs.to(self.device), resize=self.args.val_resize)
            metrics.update(pred, labels.squeeze().numpy())
        scores = metrics.summary()
        logging.info('Epoch {} val: mDice {:.2f}, mIoU {:.2f}, accuracy {:.2f}, {:.1f}s'.format(
            epoch, scores['mDice'] * 100, scores['mIoU'] * 100, scores['accuracy'] * 100, time.time() - start))
        if scores['mDice'] > self.best_dice:
            self.best_dice = scores['mDice']
            torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
            logging.info('New best validation mDice {:.2f}, saved best_model.pth'.format(self.best_dice * 100))

    def save_checkpoint(self, epoch):
        """Overwrite last_checkpoint.tar so training can be resumed with --resume."""
        path = os.path.join(self.save_dir, 'last_checkpoint.tar')
        torch.save({'epoch': epoch, 'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(), 'best_dice': self.best_dice}, path + '.tmp')
        os.replace(path + '.tmp', path)
