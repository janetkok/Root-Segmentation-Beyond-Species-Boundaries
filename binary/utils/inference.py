import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

# ImageNet statistics, matching the pretrained ResNet-34 encoder.
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@torch.no_grad()
def predict(model, inputs, resize=1024):
    """Full-image prediction: resize to `resize` x `resize`, predict, and map back to the input size.

    inputs: normalised tensor [1, 3, H, W] on the model's device. Returns an [H, W] numpy label map.
    """
    _, _, h, w = inputs.shape
    resized = F.interpolate(inputs, size=(resize, resize), mode='bilinear')
    logits = model(resized)
    logits = F.interpolate(logits, size=(h, w), mode='nearest')
    return logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
