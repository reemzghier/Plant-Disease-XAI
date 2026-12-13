"""Grad-CAM for the Plant-Disease-XAI ResNet18 model.

The model, preprocessing and class mapping are the same as in notebooks 01-03:
ResNet18 with a 17-class `fc` layer, images resized to 224x224 and normalized
with the ImageNet mean and std, and labels from `data/class_mapping.json`.

Grad-CAM (Selvaraju et al., 2017) shows which parts of an image a CNN used for
a prediction:
    1. Run the image forward and keep the feature maps A^k of a conv layer.
    2. Backpropagate the score y^c of the class c to those feature maps.
    3. Average each gradient map over its pixels: alpha_k = mean(dy^c / dA^k).
    4. Heatmap = ReLU(sum_k alpha_k * A^k), upsampled to the image size.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from matplotlib.colors import rgb_to_hsv
from PIL import Image
from scipy import ndimage
from torch import nn
from torchvision import models, transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Same as `test_transform` in notebooks 02 and 03.
TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ---------------------------------------------------------------------------
# Model, classes and images
# ---------------------------------------------------------------------------

def load_class_mapping(path):
    """Return (class_to_idx, class_names) where class_names[i] is class i."""
    with open(path, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    return class_to_idx, class_names


def load_model(checkpoint_path, num_classes, device="cpu"):
    """Build ResNet18 exactly as in notebook 02 and load the trained weights."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def load_image(path):
    """Return (input tensor [3, 224, 224], RGB image as float array [224, 224, 3] in 0-1)."""
    with Image.open(path) as img:
        img = img.convert("RGB")
    tensor = TEST_TRANSFORM(img)
    rgb = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return tensor, rgb


def short_name(class_name):
    """'Corn_(maize)___Common_rust_' -> 'Corn: Common rust'."""
    name = class_name.replace("Corn_(maize)", "Corn").replace("___", ": ").replace("_", " ")
    return " ".join(name.split())


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

class GradCAM:
    """Grad-CAM on one layer of a model.

    Usage:
        with GradCAM(model, model.layer4[-1]) as cam:
            heatmaps, logits, classes = cam(images)            # predicted class
            heatmaps, logits, classes = cam(images, labels)    # a chosen class
    """

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self._handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:      # skipped in torch.no_grad() passes
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, images, class_idx=None):
        """Return heatmaps [N, H, W] scaled to 0-1, the logits and the explained classes.

        images: normalized batch [N, 3, H, W].
        class_idx: None (use the predicted class), an int, or a tensor/list of N ints.
        """
        device = next(self.model.parameters()).device
        images = images.to(device)

        with torch.enable_grad():
            logits = self.model(images)
            if class_idx is None:
                classes = logits.argmax(dim=1)
            elif isinstance(class_idx, int):
                classes = torch.full((images.size(0),), class_idx, device=device)
            else:
                classes = torch.as_tensor(class_idx, device=device).view(-1)

            self.model.zero_grad(set_to_none=True)
            # The samples are independent in eval mode, so one backward pass
            # gives every sample the gradient of its own class score.
            logits.gather(1, classes.view(-1, 1)).sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # alpha_k
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[:, 0]

        # Scale each heatmap to 0-1 so they can be shown and compared.
        flat = cam.view(cam.size(0), -1)
        low = flat.min(dim=1).values.view(-1, 1, 1)
        high = flat.max(dim=1).values.view(-1, 1, 1)
        cam = (cam - low) / (high - low).clamp(min=1e-8)

        return cam.detach().cpu(), logits.detach().cpu(), classes.detach().cpu()

    def remove(self):
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def overlay_heatmap(rgb, cam, alpha=0.45, cmap="jet"):
    """Blend a 0-1 heatmap [H, W] over an RGB image [H, W, 3] in 0-1."""
    cam = cam.numpy() if torch.is_tensor(cam) else cam
    heat = colormaps[cmap](cam)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * heat, 0, 1)


# ---------------------------------------------------------------------------
# Measuring where the model looks
# ---------------------------------------------------------------------------
# PlantVillage leaves are photographed on a plain grey background, so simple
# colour rules give a usable leaf mask and a rough lesion mask. Both are
# approximations: they are used to compare classes and correct vs wrong
# predictions, not as exact ground truth.

def leaf_mask(rgb, sat_threshold=0.15, val_threshold=0.12):
    """Boolean mask of the leaf: coloured pixels, cleaned up, largest region kept."""
    hsv = rgb_to_hsv(rgb)
    mask = (hsv[..., 1] > sat_threshold) & (hsv[..., 2] > val_threshold)
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    labels, count = ndimage.label(mask)
    if count > 1:
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        mask = labels == (np.argmax(sizes) + 1)
    return mask


def lesion_mask(rgb, leaf=None):
    """Rough mask of diseased tissue: leaf pixels that are not healthy green.

    Healthy tissue is green (hue about 70-170 degrees) and fairly saturated.
    Brown, yellow, black, white and grey spots on the leaf count as lesions.
    """
    if leaf is None:
        leaf = leaf_mask(rgb)
    hsv = rgb_to_hsv(rgb)
    hue_deg = hsv[..., 0] * 360
    healthy_green = (hue_deg > 70) & (hue_deg < 170) & (hsv[..., 1] > 0.25)
    mask = leaf & ~healthy_green
    mask = ndimage.binary_opening(mask, iterations=1)   # drop single-pixel noise
    return mask


def focus_metrics(cam, rgb, top_fraction=0.2):
    """Numbers that describe where one heatmap points.

    leaf_energy      share of the heatmap's total weight that falls on the leaf
    lesion_energy    share of the heatmap's total weight that falls on lesion pixels
    lesion_area      share of the leaf that the lesion mask covers
    lesion_lift      lesion_energy / lesion_area of the image (>1: the model looks at
                     lesions more than if it looked everywhere equally)
    peak_on_leaf     the hottest pixel is on the leaf
    peak_on_lesion   the hottest pixel is on a lesion (the "pointing game")
    top_on_lesion    share of the hottest `top_fraction` pixels that are lesion pixels
    """
    cam = cam.numpy() if torch.is_tensor(cam) else cam
    leaf = leaf_mask(rgb)
    lesion = lesion_mask(rgb, leaf)
    total = cam.sum() + 1e-8

    lesion_energy = float((cam * lesion).sum() / total)
    lesion_share_of_image = lesion.mean()
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    top = cam >= np.quantile(cam, 1 - top_fraction)

    return {
        "leaf_energy": float((cam * leaf).sum() / total),
        "lesion_energy": lesion_energy,
        "lesion_area": float(lesion.sum() / max(leaf.sum(), 1)),
        "lesion_lift": float(lesion_energy / lesion_share_of_image) if lesion_share_of_image > 0 else np.nan,
        "peak_on_leaf": bool(leaf[peak]),
        "peak_on_lesion": bool(lesion[peak]),
        "top_on_lesion": float(lesion[top].mean()),
    }


@torch.no_grad()
def deletion_scores(model, images, cams, classes, fraction):
    """Probability of `classes` after hiding part of each image.

    Returns (prob_original, prob_hide_top, prob_hide_bottom): the model's probability
    for the class with nothing hidden, with the `fraction` most important pixels
    (by Grad-CAM) hidden, and with the `fraction` least important pixels hidden.
    Hidden pixels are set to 0 in normalized space, which is the dataset mean colour.
    If the heatmap is faithful, hiding the top pixels should hurt far more.
    """
    device = next(model.parameters()).device
    images = images.to(device)
    cams = cams.to(device)
    classes = classes.to(device).view(-1, 1)

    flat = cams.view(cams.size(0), -1)
    k = max(1, int(round(fraction * flat.size(1))))
    top_idx = flat.topk(k, dim=1).indices
    bottom_idx = (-flat).topk(k, dim=1).indices

    def hide(indices):
        keep = torch.ones_like(flat).scatter_(1, indices, 0.0).view_as(cams).unsqueeze(1)
        return images * keep

    def prob(x):
        return F.softmax(model(x), dim=1).gather(1, classes).squeeze(1).cpu()

    return prob(images), prob(hide(top_idx)), prob(hide(bottom_idx))
