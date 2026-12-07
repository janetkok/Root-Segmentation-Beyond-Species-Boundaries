import warnings

import numpy as np


class SegmentationMetrics:
    """Per-class IoU and Dice for segmentation, accumulated image by image.

    IoU_c  = TP / (TP + FP + FN)
    Dice_c = 2TP / (2TP + FP + FN)
    Means are taken over all classes, including background.

    Default (per image): scores are computed for each image and then averaged over images, so every
    image counts equally. A class that is absent from both the prediction and the ground truth of an
    image is skipped for that image.
    Also available (pooled): pixel counts of all images are added up before computing the scores.
    """

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.image_iou = []   # per-class IoU of each image
        self.image_dice = []  # per-class Dice of each image

    def update(self, pred, target):
        """pred, target: integer label maps of one image, same shape."""
        pred = np.asarray(pred).ravel().astype(np.int64)
        target = np.asarray(target).ravel().astype(np.int64)
        valid = (target >= 0) & (target < self.num_classes)
        confusion = np.bincount(self.num_classes * target[valid] + pred[valid],
                                minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
        self.confusion += confusion
        iou, dice = self._scores(confusion)
        self.image_iou.append(iou)
        self.image_dice.append(dice)

    @staticmethod
    def _scores(confusion):
        tp = np.diag(confusion).astype(np.float64)
        fp = confusion.sum(axis=0) - tp
        fn = confusion.sum(axis=1) - tp
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = tp / (tp + fp + fn)
            dice = 2 * tp / (2 * tp + fp + fn)
        return iou, dice  # NaN for a class absent from both prediction and ground truth

    def per_class(self, pooled=False):
        """Per-class IoU and Dice: mean over the images where the class appears in the prediction or
        ground truth (default), or computed from pooled pixels."""
        if pooled:
            return self._scores(self.confusion)
        with warnings.catch_warnings():  # a class that never occurs gives NaN, not a warning
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(self.image_iou, axis=0), np.nanmean(self.image_dice, axis=0)

    def summary(self):
        """mIoU / mDice per image (class mean of each image, averaged over images), plus pooled versions."""
        image_miou = [np.nanmean(x) for x in self.image_iou]
        image_mdice = [np.nanmean(x) for x in self.image_dice]
        pooled_iou, pooled_dice = self._scores(self.confusion)
        return {'mIoU': float(np.mean(image_miou)), 'mDice': float(np.mean(image_mdice)),
                'mIoU_std': float(np.std(image_miou)), 'mDice_std': float(np.std(image_mdice)),
                'pooled_mIoU': float(np.nanmean(pooled_iou)), 'pooled_mDice': float(np.nanmean(pooled_dice)),
                'accuracy': float(np.diag(self.confusion).sum() / max(self.confusion.sum(), 1))}

