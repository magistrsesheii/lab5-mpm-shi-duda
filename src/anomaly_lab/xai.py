"""Explainability, faithfulness and robustness tools for the lab4 anomaly models.

The module is deliberately self-contained: it reuses the lab4 pipeline (feature
extractor, autoencoders, patch assembly) and adds

* attribution methods -- Grad-CAM on the frozen backbone and Integrated
  Gradients for the feature autoencoder and for the convolutional autoencoder;
* attribution quality metrics against the ground-truth masks;
* perturbation analysis (deletion / insertion, patch and pixel level);
* stability checks under input transforms and parameter randomisation;
* synthetic distribution shifts for the edge-case study.

All functions take and return plain numpy arrays at the image boundary, so the
notebook can stay readable.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score

from .config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from .data import Sample, load_mask, load_rgb
from .evaluation import load_cae_checkpoint, load_feature_checkpoint
from .features import PatchFeatureExtractor
from .models import ConvAutoEncoder, FeatureAnomalyModel
from .patches import assemble, extract_patches, top_fraction_mean

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def to_device(tensor: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    return tensor.to(device)


def image_tensor(sample: Sample, size: int = IMAGE_SIZE) -> torch.Tensor:
    return load_rgb(sample.image_path, size)


def mask_array(sample: Sample, size: int = IMAGE_SIZE) -> np.ndarray:
    return load_mask(sample.mask_path, size).squeeze(0).numpy().astype(np.uint8)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    value = spearmanr(np.asarray(a).ravel(), np.asarray(b).ravel()).statistic
    return float(value) if np.isfinite(value) else 0.0


def normalise_map(array: np.ndarray) -> np.ndarray:
    low, high = float(np.min(array)), float(np.max(array))
    if high - low < 1e-12:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - low) / (high - low)).astype(np.float32)


def top_fraction_mean_torch(values: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    """Differentiable top-fraction mean of a per-patch map (B, H, W)."""
    flat = values.flatten(1)
    k = max(1, round(flat.shape[1] * fraction))
    return flat.topk(k, dim=1).values.mean(dim=1)


# ---------------------------------------------------------------------------
# model bundle
# ---------------------------------------------------------------------------


class Lab4Models:
    """The two final lab4 checkpoints plus the frozen feature extractor."""

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        category: str = "screw",
        device: str | None = None,
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.category = category
        self.feature_model, self.feature_config = load_feature_checkpoint(
            Path(checkpoint_dir) / "feature_ae_best.pt"
        )
        self.cae_model, self.cae_config = load_cae_checkpoint(
            Path(checkpoint_dir) / "cae_best.pt"
        )
        self.feature_model.to(self.device).eval()
        self.cae_model.to(self.device).eval()
        for parameter in self.feature_model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.cae_model.parameters():
            parameter.requires_grad_(False)
        self.extractor = PatchFeatureExtractor(
            backbone=self.feature_config.backbone,
            patch_size=self.feature_config.patch_size,
            stride=self.feature_config.stride,
            upscale=self.feature_config.upscale,
            image_size=IMAGE_SIZE,
            device=self.device,
        )
        self.extractor.model.eval()
        for parameter in self.extractor.model.parameters():
            parameter.requires_grad_(False)

    # -- score helpers ------------------------------------------------------

    @torch.inference_mode()
    def cae_maps(
        self, samples: list[Sample], batch_size: int = 128
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        scores, maps = [], []
        for sample in samples:
            image = image_tensor(sample)
            patches, coords = extract_patches(
                image, self.cae_config.patch_size, self.cae_config.stride
            )
            outputs = []
            for start in range(0, len(patches), batch_size):
                outputs.append(
                    self.cae_model.pixel_scores(
                        patches[start : start + batch_size].to(self.device)
                    ).cpu()
                )
            score_map = assemble(
                torch.cat(outputs).numpy(),
                coords,
                IMAGE_SIZE,
                self.cae_config.patch_size,
            )
            maps.append(score_map)
            scores.append(top_fraction_mean(score_map))
        return np.asarray(scores), maps

    @torch.inference_mode()
    def feature_maps(
        self, samples: list[Sample], batch_size: int = 256
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        scores, maps = [], []
        for sample in samples:
            image = image_tensor(sample)
            patches, coords = extract_patches(
                image, self.feature_config.patch_size, self.feature_config.stride
            )
            features = self.extractor.extract_patches(patches).to(self.device)
            patch_scores = self.feature_model(features).cpu().numpy()
            score_map = assemble(
                patch_scores,
                coords,
                IMAGE_SIZE,
                self.feature_config.patch_size,
            )
            maps.append(score_map)
            scores.append(top_fraction_mean(score_map))
        return np.asarray(scores), maps

    def feature_cache(self, samples: list[Sample]) -> dict[str, np.ndarray]:
        return self.extractor.extract_samples(samples)

    @torch.inference_mode()
    def cae_image_score(self, image: torch.Tensor) -> float:
        patches, coords = extract_patches(
            image.cpu(), self.cae_config.patch_size, self.cae_config.stride
        )
        scores = self.cae_model.pixel_scores(patches.to(self.device)).cpu().numpy()
        return top_fraction_mean(
            assemble(scores, coords, IMAGE_SIZE, self.cae_config.patch_size)
        )

    @torch.inference_mode()
    def feature_image_score(self, image: torch.Tensor) -> float:
        patches, coords = extract_patches(
            image.cpu(), self.feature_config.patch_size, self.feature_config.stride
        )
        features = self.extractor.extract_patches(patches).to(self.device)
        scores = self.feature_model(features).cpu().numpy()
        return top_fraction_mean(
            assemble(scores, coords, IMAGE_SIZE, self.feature_config.patch_size)
        )


# ---------------------------------------------------------------------------
# Grad-CAM on the frozen backbone
# ---------------------------------------------------------------------------


class _ActivationCapture:
    def __init__(self, module: torch.nn.Module):
        self.activation: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.activation = output

    def close(self) -> None:
        self.handle.remove()


def _backbone_features(
    extractor: PatchFeatureExtractor, patches: torch.Tensor
) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=patches.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=patches.device).view(1, 3, 1, 1)
    return extractor.model((patches - mean) / std)


def gradcam_patches(
    model: Lab4Models,
    patches: torch.Tensor,
    target_layer: str = "layer4",
) -> np.ndarray:
    """Grad-CAM of the feature-autoencoder reconstruction error for each patch.

    Returns an array of shape (n_patches, h, w) normalised per patch to [0, 1].
    The gradient flows from the per-patch reconstruction MSE, through the
    frozen autoencoder, back into the backbone activation map. No backbone
    parameter gradient is accumulated (``autograd.grad`` targets the activation).
    """
    patches = patches.to(model.device).float().requires_grad_(True)
    layer = dict(model.extractor.model.named_modules())[target_layer]
    capture = _ActivationCapture(layer)
    try:
        with torch.enable_grad():
            features = _backbone_features(model.extractor, patches)
            normalised = (features - model.feature_model.feature_mean) / (
                model.feature_model.feature_std
            )
            reconstruction = model.feature_model.autoencoder(normalised)
            errors = ((normalised - reconstruction) ** 2).mean(dim=1)
            activation = capture.activation
            gradients = torch.autograd.grad(errors.sum(), activation)[0]
    finally:
        capture.close()

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))
    cam = torch.nn.functional.interpolate(
        cam.unsqueeze(1), size=(patches.shape[-2], patches.shape[-1]), mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    # Per-image scale, not per-patch: a flat background patch must not be
    # stretched to the same [0, 1] range as a patch that contains the defect.
    return cam.detach().cpu().numpy().astype(np.float32)


def gradcam_image(
    model: Lab4Models, sample: Sample, target_layer: str = "layer4"
) -> tuple[np.ndarray, np.ndarray]:
    """Whole-image Grad-CAM map and the per-patch reconstruction error."""
    return gradcam_map_for_image(model, image_tensor(sample), target_layer)


def gradcam_map_for_image(
    model: Lab4Models, image: torch.Tensor, target_layer: str = "layer4"
) -> tuple[np.ndarray, np.ndarray]:
    patches, coords = extract_patches(
        image, model.feature_config.patch_size, model.feature_config.stride
    )
    cams = _grid_to_patch_size(
        gradcam_patches(model, patches, target_layer), model.feature_config.patch_size
    )
    cam_map = normalise_map(
        assemble(cams, coords, IMAGE_SIZE, model.feature_config.patch_size)
    )
    with torch.inference_mode():
        features = model.extractor.extract_patches(patches).to(model.device)
        errors = model.feature_model(features).cpu().numpy()
    error_map = assemble(errors, coords, IMAGE_SIZE, model.feature_config.patch_size)
    return cam_map, error_map


def cae_map_for_image(model: Lab4Models, image: torch.Tensor) -> np.ndarray:
    patches, coords = extract_patches(
        image, model.cae_config.patch_size, model.cae_config.stride
    )
    with torch.inference_mode():
        scores = model.cae_model.pixel_scores(
            patches.to(model.device)
        ).cpu().numpy()
    return assemble(scores, coords, IMAGE_SIZE, model.cae_config.patch_size)


def feature_map_for_image(model: Lab4Models, image: torch.Tensor) -> np.ndarray:
    patches, coords = extract_patches(
        image, model.feature_config.patch_size, model.feature_config.stride
    )
    with torch.inference_mode():
        features = model.extractor.extract_patches(patches).to(model.device)
        scores = model.feature_model(features).cpu().numpy()
    return assemble(scores, coords, IMAGE_SIZE, model.feature_config.patch_size)


def grid_to_patch_size(cams: np.ndarray, patch_size: int) -> np.ndarray:
    """Public alias used by the notebook for the Grad-CAM layer ablation."""
    return _grid_to_patch_size(cams, patch_size)


def _grid_to_patch_size(cams: np.ndarray, patch_size: int) -> np.ndarray:
    tensor = torch.from_numpy(cams).unsqueeze(1)
    resized = F.interpolate(
        tensor, size=(patch_size, patch_size), mode="bilinear", align_corners=False
    )
    return resized.squeeze(1).numpy()


# ---------------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------------


def integrated_gradients_cae(
    model: ConvAutoEncoder,
    patches: torch.Tensor,
    device: torch.device | str = "cuda",
    baseline: torch.Tensor | None = None,
    steps: int = 32,
    target: str = "top1",
) -> np.ndarray:
    """IG of a differentiable patch score w.r.t. the CAE input.

    ``target`` selects the scalar the attribution explains: ``top1`` (mean of
    the top one percent pixel errors, aligned with the image score), ``mean``
    or ``max``. Returns signed attributions with shape (n_patches, 3, h, w);
    channel-summed maps are produced by :func:`cae_attribution_map`.
    """
    device = torch.device(device)
    patches = patches.to(device).float()
    base = (
        torch.zeros_like(patches)
        if baseline is None
        else baseline.to(device).float().expand_as(patches)
    )
    delta = patches - base
    total = torch.zeros_like(patches)
    model.eval()
    for step in range(steps):
        alpha = (step + 0.5) / steps
        point = (base + alpha * delta).requires_grad_(True)
        reconstruction = model(point)
        error = (point - reconstruction) ** 2
        if target == "top1":
            score = top_fraction_mean_torch(error, 0.01)
        elif target == "mean":
            score = error.mean(dim=(1, 2, 3))
        elif target == "max":
            score = error.flatten(1).max(dim=1).values
        else:
            raise ValueError(f"unknown target: {target}")
        total += torch.autograd.grad(score.sum(), point)[0]
    return (delta * total / steps).detach().cpu().numpy()


def smoothgrad_cae(
    model: ConvAutoEncoder,
    patches: torch.Tensor,
    device: torch.device | str = "cuda",
    steps: int = 24,
    sigma: float = 0.03,
    seed: int = 0,
) -> np.ndarray:
    """SmoothGrad of the top-one-percent pixel error for the CAE input.

    Averaging absolute input gradients over Gaussian noise removes much of the
    high-frequency noise that makes plain IG on a reconstruction model diffuse.
    """
    device = torch.device(device)
    patches = patches.to(device).float()
    generator = torch.Generator(device=device).manual_seed(seed)
    total = torch.zeros_like(patches)
    model.eval()
    for _ in range(steps):
        noisy = (
            patches
            + sigma * torch.randn(patches.shape, generator=generator, device=device)
        ).clamp(0, 1).requires_grad_(True)
        reconstruction = model(noisy)
        error = (noisy - reconstruction) ** 2
        score = top_fraction_mean_torch(error, 0.01)
        total += torch.autograd.grad(score.sum(), noisy)[0].abs()
    return (total / steps).detach().cpu().numpy()


def cae_attribution_map(
    attributions: np.ndarray,
    coords: list[tuple[int, int]],
    patch_size: int,
    aggregate: str = "positive",
) -> np.ndarray:
    values = attributions.sum(axis=1)  # channel-summed signed attribution
    if aggregate == "positive":
        values = np.maximum(values, 0.0)
    elif aggregate == "absolute":
        values = np.abs(values)
    return assemble(values, coords, IMAGE_SIZE, patch_size)


def integrated_gradients_features(
    model: FeatureAnomalyModel,
    features: torch.Tensor,
    device: torch.device | str = "cuda",
    steps: int = 32,
) -> np.ndarray:
    """IG of the reconstruction MSE w.r.t. the standardised feature vector."""
    device = torch.device(device)
    normalised = ((features - model.feature_mean) / model.feature_std).to(device)
    base = torch.zeros_like(normalised)
    delta = normalised - base
    total = torch.zeros_like(normalised)
    model.eval()
    for step in range(steps):
        alpha = (step + 0.5) / steps
        point = (base + alpha * delta).requires_grad_(True)
        reconstruction = model.autoencoder(point)
        loss = ((point - reconstruction) ** 2).mean(dim=1).sum()
        total += torch.autograd.grad(loss, point)[0]
    return (delta * total / steps).detach().cpu().numpy()


def integrated_gradients_pixels(
    model: Lab4Models,
    patches: torch.Tensor,
    steps: int = 16,
    baseline: torch.Tensor | None = None,
) -> np.ndarray:
    """IG of the feature-autoencoder error w.r.t. input pixels (through the backbone)."""
    device = model.device
    patches = patches.to(device).float()
    base = (
        torch.zeros_like(patches)
        if baseline is None
        else baseline.to(device).float().expand_as(patches)
    )
    delta = patches - base
    total = torch.zeros_like(patches)
    for step in range(steps):
        alpha = (step + 0.5) / steps
        point = (base + alpha * delta).requires_grad_(True)
        with torch.enable_grad():
            features = _backbone_features(model.extractor, point)
            normalised = (features - model.feature_model.feature_mean) / (
                model.feature_model.feature_std
            )
            reconstruction = model.feature_model.autoencoder(normalised)
            loss = ((normalised - reconstruction) ** 2).mean(dim=1).sum()
            total += torch.autograd.grad(loss, point)[0]
    return (delta * total / steps).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# attribution quality
# ---------------------------------------------------------------------------


def attribution_vs_mask(
    attribution: np.ndarray,
    mask: np.ndarray,
    top_fraction: float = 0.01,
) -> dict[str, float]:
    """Localisation quality of a heatmap against a binary ground-truth mask."""
    scores = np.asarray(attribution, dtype=np.float64).ravel()
    labels = np.asarray(mask, dtype=np.uint8).ravel()
    positives = int(labels.sum())
    if positives == 0 or positives == labels.size:
        return {}
    order = np.argsort(-scores)
    k = max(1, round(scores.size * top_fraction))
    top = order[:k]
    return {
        "mask_auroc": float(roc_auc_score(labels, scores)),
        "pointing": float(labels[top].mean()),
        "energy": float(labels[top].sum() / max(1, positives)),
        "mean_inside": float(scores[labels == 1].mean()),
        "mean_outside": float(scores[labels == 0].mean()),
    }


def aggregate_attribution_metrics(
    rows: list[dict[str, float]], keys: tuple[str, ...] = ()
) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if values:
            result[key] = float(np.mean(values))
    return result


# ---------------------------------------------------------------------------
# perturbation analysis
# ---------------------------------------------------------------------------


def deletion_insertion_curve(
    image: torch.Tensor,
    attribution: np.ndarray,
    score_fn,
    fractions: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5),
    baseline: torch.Tensor | None = None,
) -> dict[str, list[float]]:
    """Pixel deletion / insertion curves for any image-level score function.

    ``score_fn`` receives a (3, H, W) tensor in [0, 1]. By default the baseline
    is the per-image mean colour. A blurred image can be passed as ``baseline``
    to avoid the hard seams that a constant fill creates for a reconstruction
    model; a constant fill is still the model-agnostic default.
    """
    attribution = np.asarray(attribution, dtype=np.float64)
    order = np.argsort(-attribution.ravel(), kind="stable")
    if baseline is None:
        baseline = image.mean(dim=(1, 2), keepdim=True).expand_as(image).clone()
    else:
        baseline = baseline.clone()
    flat_image = image.reshape(3, -1)
    flat_base = baseline.reshape(3, -1)

    deletion, insertion = [], []
    total = order.size
    for fraction in fractions:
        k = round(total * fraction)
        selected = order[:k]
        kept = flat_image.clone()
        kept[:, selected] = flat_base[:, selected]
        deletion.append(score_fn(kept.reshape(image.shape)))

        inserted = flat_base.clone()
        inserted[:, selected] = flat_image[:, selected]
        insertion.append(score_fn(inserted.reshape(image.shape)))
    return {"fractions": list(fractions), "deletion": deletion, "insertion": insertion}


def random_deletion_curve(
    image: torch.Tensor,
    score_fn,
    fractions: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5),
    repeats: int = 3,
    seed: int = 0,
    baseline: torch.Tensor | None = None,
) -> list[float]:
    if baseline is None:
        baseline = image.mean(dim=(1, 2), keepdim=True).expand_as(image).clone()
    else:
        baseline = baseline.clone()
    flat_image = image.reshape(3, -1)
    flat_base = baseline.reshape(3, -1)
    rng = np.random.default_rng(seed)
    curves = []
    for fraction in fractions:
        k = round(flat_image.shape[1] * fraction)
        values = []
        for _ in range(repeats):
            selected = rng.choice(flat_image.shape[1], size=k, replace=False)
            kept = flat_image.clone()
            kept[:, selected] = flat_base[:, selected]
            values.append(score_fn(kept.reshape(image.shape)))
        curves.append(float(np.mean(values)))
    return curves


def curve_auc(values: list[float], fractions: list[float]) -> float:
    return float(np.trapezoid(values, fractions) / (fractions[-1] - fractions[0]))


def patch_deletion_feature(
    model: FeatureAnomalyModel,
    features: np.ndarray,
    patch_scores: np.ndarray,
    fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
    mode: str = "top",
    seed: int = 0,
) -> list[float]:
    """Remove patches from the feature vector and re-score (no backbone pass)."""
    features = np.asarray(features, dtype=np.float32)
    device = model.feature_mean.device
    mean = model.feature_mean.detach()
    order = (
        np.argsort(-patch_scores)
        if mode == "top"
        else np.random.default_rng(seed).permutation(len(patch_scores))
    )
    curves = []
    tensor = torch.from_numpy(features).to(device)
    with torch.inference_mode():
        for fraction in fractions:
            k = round(len(order) * fraction)
            patched = tensor.clone()
            patched[order[:k]] = mean
            values = model(patched).cpu().numpy()
            curves.append(top_fraction_mean(values))
    return curves


def patch_curves_cae(
    model: ConvAutoEncoder,
    image: torch.Tensor,
    patch_scores: np.ndarray,
    coords: list[tuple[int, int]],
    patch_size: int,
    stride: int,
    fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
    mode: str = "top",
    seed: int = 0,
) -> dict[str, list[float]]:
    """Deletion / insertion at patch level for the CAE.

    A deleted patch is replaced by the model's own reconstruction and the whole
    image is scored again, so this is a real perturbation and not an analytic
    edit of the score map. A patch the model reconstructs well contributes
    almost no error after the replacement, which is the intended "deletion".
    """
    patches, _ = extract_patches(image, patch_size, stride)
    device = next(model.parameters()).device
    with torch.inference_mode():
        reconstruction = model(patches.to(device)).cpu()
        errors = model.pixel_scores(patches.to(device)).cpu()
    order = (
        np.argsort(-patch_scores)
        if mode == "top"
        else np.random.default_rng(seed).permutation(len(patch_scores))
    )
    deletion, insertion = [], []
    for fraction in fractions:
        k = round(len(order) * fraction)
        selected = order[:k]
        if k:
            replaced = patches.clone()
            replaced[selected] = reconstruction[selected]
            with torch.inference_mode():
                new_errors = model.pixel_scores(replaced.to(device)).cpu()
        else:
            new_errors = errors
        deletion.append(
            top_fraction_mean(assemble(new_errors.numpy(), coords, IMAGE_SIZE, patch_size))
        )
        kept = torch.zeros_like(errors)
        kept[selected] = errors[selected]
        insertion.append(
            top_fraction_mean(assemble(kept.numpy(), coords, IMAGE_SIZE, patch_size))
        )
    return {"fractions": list(fractions), "deletion": deletion, "insertion": insertion}


def tile_deletion_insertion(
    image: torch.Tensor,
    attribution: np.ndarray,
    score_fn,
    tile: int = 16,
    fractions: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3),
    mode: str = "top",
    seed: int = 0,
    baseline: torch.Tensor | None = None,
) -> dict[str, list[float]]:
    """Delete / insert 16x16 tiles ranked by an attribution map.

    Tiles avoid the salt-and-pepper seams of single-pixel deletion while still
    testing a finer granularity than the 128 px patches. The fill should be the
    model's own reconstruction (see :func:`reconstruct_image_cae`); a constant
    colour would create seams that a reconstruction model reacts to.
    """
    height = image.shape[-1]
    grid = height // tile
    values = np.asarray(attribution, dtype=np.float64).reshape(grid, tile, grid, tile)
    values = values.mean(axis=(1, 3))
    order = (
        np.argsort(-values.ravel())
        if mode == "top"
        else np.random.default_rng(seed).permutation(values.size)
    )
    if baseline is None:
        baseline = image.mean(dim=(1, 2), keepdim=True).expand_as(image).clone()
    else:
        baseline = baseline.clone()
    deletion, insertion = [], []
    for fraction in fractions:
        k = round(len(order) * fraction)
        mask = np.zeros((grid, grid), dtype=bool)
        for index in order[:k]:
            row, column = divmod(int(index), grid)
            mask[row, column] = True
        pixel_mask = np.repeat(np.repeat(mask, tile, axis=0), tile, axis=1)
        changed = torch.from_numpy(pixel_mask).unsqueeze(0)
        deleted = torch.where(changed, baseline, image)
        inserted = torch.where(changed, image, baseline)
        deletion.append(score_fn(deleted))
        insertion.append(score_fn(inserted))
    return {
        "fractions": list(fractions),
        "deletion": deletion,
        "insertion": insertion,
        "start": score_fn(image),
    }


def reconstruct_image_cae(
    model: ConvAutoEncoder,
    image: torch.Tensor,
    patch_size: int,
    stride: int,
) -> torch.Tensor:
    """Assemble the CAE reconstruction of every patch into a full image."""
    patches, coords = extract_patches(image, patch_size, stride)
    device = next(model.parameters()).device
    with torch.inference_mode():
        reconstruction = model(patches.to(device)).cpu()
    total = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
    count = torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE)
    for index, (y, x) in enumerate(coords):
        total[:, y : y + patch_size, x : x + patch_size] += reconstruction[index]
        count[:, y : y + patch_size, x : x + patch_size] += 1.0
    return (total / count.clamp_min(1.0)).clamp(0, 1)


def feature_patch_scores(
    model: FeatureAnomalyModel, features: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    with torch.inference_mode():
        tensor = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
        return model(tensor).cpu().numpy()


def mean_normal_patch(
    samples: list[Sample], patch_size: int, stride: int, limit: int = 16
) -> torch.Tensor:
    """Average of the first patches of a few normal images, used as an IG baseline."""
    patches = []
    for sample in samples[:limit]:
        image = image_tensor(sample)
        values, _ = extract_patches(image, patch_size, stride)
        patches.append(values.mean(dim=0, keepdim=True))
    return torch.cat(patches).mean(dim=0).clamp(0, 1)


# ---------------------------------------------------------------------------
# stability and robustness
# ---------------------------------------------------------------------------


def transform_image(image: torch.Tensor, kind: str, level: float = 1.0) -> torch.Tensor:
    """Deterministic input transforms used for the stability study."""
    array = image.clamp(0, 1)
    if kind == "noise":
        generator = torch.Generator().manual_seed(0)
        return (array + level * torch.randn(array.shape, generator=generator)).clamp(0, 1)
    if kind == "brightness":
        return (array * level).clamp(0, 1)
    if kind == "gamma":
        return array.clamp_min(1e-6) ** level
    if kind == "contrast":
        mean = array.mean()
        return ((array - mean) * level + mean).clamp(0, 1)
    if kind == "blur":
        pil = _to_pil(array)
        return _from_pil(pil.filter(ImageFilter.GaussianBlur(radius=level)))
    if kind == "jpeg":
        pil = _to_pil(array)
        import io

        buffer = io.BytesIO()
        pil.save(buffer, format="JPEG", quality=int(level))
        buffer.seek(0)
        return _from_pil(Image.open(buffer).convert("RGB"))
    if kind == "rotate":
        angle = level
        border = torch.cat(
            [
                array[:, 0, :].flatten(),
                array[:, -1, :].flatten(),
                array[:, :, 0].flatten(),
                array[:, :, -1].flatten(),
            ]
        ).median()
        value = round(float(border) * 255)
        pil = _to_pil(array).rotate(
            angle,
            resample=Image.BILINEAR,
            expand=False,
            fillcolor=(value, value, value),
        )
        return _from_pil(pil)
    raise ValueError(f"unknown transform: {kind}")


def _to_pil(image: torch.Tensor) -> Image.Image:
    array = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _from_pil(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def overlay_texture(
    image: torch.Tensor, texture: torch.Tensor, size: int = 96, corner: str = "top-left"
) -> torch.Tensor:
    """Paste a texture crop into a corner to imitate a heterogeneous background."""
    out = image.clone()
    texture = F.interpolate(
        texture.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)
    if corner == "top-left":
        y, x = 0, 0
    elif corner == "top-right":
        y, x = 0, IMAGE_SIZE - size
    elif corner == "bottom-left":
        y, x = IMAGE_SIZE - size, 0
    else:
        y, x = IMAGE_SIZE - size, IMAGE_SIZE - size
    out[:, y : y + size, x : x + size] = texture
    return out


def randomise_autoencoder(model: FeatureAnomalyModel, seed: int = 123) -> FeatureAnomalyModel:
    """Re-initialise the trained autoencoder; used as an explanation sanity check."""
    torch.manual_seed(seed)
    clone = copy.deepcopy(model)
    for module in clone.autoencoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.reset_parameters()
    clone.eval()
    return clone


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def time_call(function, repeats: int = 2) -> float:
    function()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))
