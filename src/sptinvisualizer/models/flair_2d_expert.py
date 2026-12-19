"""FLAIR-INC 2D RGB Orthophoto Semantic Segmentation Expert for Universal V1.

Projects a 3D point cloud tile onto a 0.20 m/pixel top-down RGB orthophoto
(highest-Z point per pixel), runs IGNF/FLAIR-INC_rgb_15cl_resnet34-unet on GPU
(or CPU fallback), and back-projects per-point calibrated probabilities into
the Universal V1 SharedEvidenceTable ontology:
  [0: unclassified, 1: ground, 2: vegetation, 3: building, 4: water]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..fusion.universal_evidence import (
    CH_BUILDING,
    CH_GROUND,
    CH_UNCLASSIFIED,
    CH_VEGETATION,
    NUM_EVIDENCE_CHANNELS,
    ExpertOutput,
)

# FLAIR-INC 19-logit class index groups (0-indexed)
# 0: building, 17: greenhouse
FLAIR_BUILDING_IDX = (0, 17)
# 1: pervious, 2: impervious, 3: bare soil, 9: herbaceous, 10: agricultural, 11: plowed, 13: snow
FLAIR_GROUND_IDX = (1, 2, 3, 10, 11, 13)
# 5: coniferous, 6: deciduous, 7: brushwood, 8: vineyard
FLAIR_VEGETATION_IDX = (5, 6, 7, 8, 9)
# 4: water, 12: swimming pool
FLAIR_WATER_IDX = (4, 12)


@dataclass
class Flair2DConfig:
    """Configuration for FLAIR-INC 2D RGB orthophoto inference."""

    weights_path: str | Path | None = None
    pixel_size_m: float = 0.20          # Native FLAIR-INC training GSD (0.20 m/px)
    patch_size: int = 512
    patch_stride: int = 384             # 128 px overlap between sliding patches
    temperature: float = 1.25           # Softmax calibration temperature
    device: str = "auto"                # "auto" | "cuda" | "cpu"
    use_fp16: bool = True
    max_hole_fill_px: int = 4


def find_flair_weights(explicit_path: str | Path | None = None) -> Path | None:
    """Locate FLAIR-INC RGB ResNet34-UNet weights on disk or Google Drive."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.exists():
            return p

    fname = "FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth"
    direct_candidates = [
        Path("/content/drive/MyDrive/SPTinVisualizer_v8/models") / fname,
        Path("/content/drive/MyDrive/SPTinVisualizer_v8") / fname,
        Path("/content/drive/MyDrive/models") / fname,
        Path("/content/drive/MyDrive") / fname,
        Path("/content") / fname,
    ]
    for c in direct_candidates:
        if c.exists():
            return c

    # Shallow search in Drive if mounted (fast, bounded depth)
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        for match in drive_root.rglob(fname):
            return match
    return None


def _rasterize_ortho_rgb(
    xyz: np.ndarray,
    rgb_u8: np.ndarray,
    pixel_size_m: float = 0.20,
    max_hole_fill_px: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize tile (xyz, rgb_u8) to a top-down highest-Z RGB orthophoto.

    Returns (ortho_rgb_u8 [H, W, 3], valid_px [H, W], px_col [N], px_row [N]).
    """
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    xmin, ymin = float(np.min(x)), float(np.min(y))
    xmax, ymax = float(np.max(x)), float(np.max(y))

    w = max(32, int(np.ceil((xmax - xmin) / pixel_size_m)) + 1)
    h = max(32, int(np.ceil((ymax - ymin) / pixel_size_m)) + 1)

    col = np.clip(((x - xmin) / pixel_size_m).astype(np.int32), 0, w - 1)
    # Flip Y so North is up (matches aerial imagery convention)
    row = np.clip(((ymax - y) / pixel_size_m).astype(np.int32), 0, h - 1)

    # Sort ascending by Z so highest point wins when scattering into the raster
    order = np.argsort(z, kind="mergesort")
    ortho = np.zeros((h, w, 3), dtype=np.uint8)
    valid = np.zeros((h, w), dtype=bool)
    r_ord = row[order]
    c_ord = col[order]
    ortho[r_ord, c_ord] = rgb_u8[order]
    valid[r_ord, c_ord] = True

    # Fill tiny sub-pixel gaps via nearest-valid EDT so CNN convolutions see clean surfaces
    if np.any(~valid) and np.any(valid):
        dists, nearest = distance_transform_edt(~valid, return_indices=True)
        fill = (~valid) & (dists <= max_hole_fill_px)
        if np.any(fill):
            ortho[fill] = ortho[nearest[0][fill], nearest[1][fill]]

    return ortho, valid, col, row


def _map_flair_probs_to_evidence(probs_chw: np.ndarray) -> np.ndarray:
    """Aggregate FLAIR-INC 19-class (or 15-class) probabilities to 5 Universal channels."""
    c_dim, h, w = probs_chw.shape
    ev = np.zeros((NUM_EVIDENCE_CHANNELS, h, w), dtype=np.float32)

    for idx in FLAIR_BUILDING_IDX:
        if idx < c_dim:
            ev[CH_BUILDING] += probs_chw[idx]
    for idx in FLAIR_GROUND_IDX:
        if idx < c_dim:
            ev[CH_GROUND] += probs_chw[idx]
    # Match V9.2 proven FLAIR vegetation mapping: woody (5,6,7,8) + 0.45*(herbaceous 9 + agricultural 10)
    for idx in (5, 6, 7, 8):
        if idx < c_dim:
            ev[CH_VEGETATION] += probs_chw[idx]
    for idx in (9, 10):
        if idx < c_dim:
            ev[CH_VEGETATION] += 0.45 * probs_chw[idx]
    assigned = ev[CH_BUILDING] + ev[CH_GROUND] + ev[CH_VEGETATION]
    ev[CH_UNCLASSIFIED] = np.clip(1.0 - assigned, 0.0, 1.0)
    # Normalize cleanly to sum to 1
    tot = np.maximum(np.sum(ev, axis=0, keepdims=True), 1e-6)
    ev /= tot
    return ev


class Flair2DExpert:
    """Lazy-loaded GPU/CPU FLAIR-INC 2D RGB semantic segmentation expert."""

    def __init__(self, config: Flair2DConfig | None = None) -> None:
        self.config = config or Flair2DConfig()
        self._model: Any = None
        self._device: str = "cpu"
        self._num_classes: int = 19
        self._weights_resolved: Path | None = None

    def load(self) -> None:
        """Load ResNet34-UNet and FLAIR-INC weights (auto-downloading from HF if missing)."""
        if self._model is not None:
            return

        import torch
        import segmentation_models_pytorch as smp  # type: ignore

        w_path = find_flair_weights(self.config.weights_path)
        if w_path is None:
            from huggingface_hub import hf_hub_download  # type: ignore

            w_path = Path(
                hf_hub_download(
                    repo_id="IGNF/FLAIR-INC_rgb_15cl_resnet34-unet",
                    filename="FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth",
                )
            )
        self._weights_resolved = w_path

        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device

        raw_sd = torch.load(str(w_path), map_location="cpu")
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]

        # Strip common PyTorch Lightning / DataParallel prefixes cleanly
        cleaned_sd: dict[str, Any] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("model.seg_model.", "seg_model.", "model.", "module."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
            cleaned_sd[nk] = v

        # Auto-detect output logit count (IGNF FLAIR-INC uses 19)
        head_key = "segmentation_head.0.weight"
        self._num_classes = int(cleaned_sd[head_key].shape[0]) if head_key in cleaned_sd else 19

        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=self._num_classes,
        )
        missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
        if len(missing) > 4:
            raise RuntimeError(
                f"FLAIR-INC weight load mismatch: {len(missing)} missing keys (first 5: {missing[:5]})."
            )

        model.eval().to(self._device)
        self._model = model

    def predict_tile(self, xyz: np.ndarray, rgb_u8: np.ndarray) -> ExpertOutput:
        """Project tile to 0.20 m/px RGB orthophoto, run FLAIR-INC, and back-project to points."""
        import torch

        if self._model is None:
            self.load()

        cfg = self.config
        ortho, _valid, col, row = _rasterize_ortho_rgb(
            xyz,
            rgb_u8,
            pixel_size_m=cfg.pixel_size_m,
            max_hole_fill_px=cfg.max_hole_fill_px,
        )
        h, w, _ = ortho.shape

        # FLAIR-INC's own normalisation (model card: per-channel centre-reduce with the train+val
        # statistics on 8-bit RGB). The ImageNet values used before shifted every pixel.
        mean = np.array([105.08, 110.87, 101.82], dtype=np.float32)
        std = np.array([52.17, 45.38, 44.0], dtype=np.float32)
        img_f = (ortho.astype(np.float32) - mean) / std  # (H, W, 3)

        # Pad to at least patch_size and multiple of 32
        ps = cfg.patch_size
        st = cfg.patch_stride
        pad_h = max(0, ps - h) if h < ps else (32 - (h % 32)) % 32
        pad_w = max(0, ps - w) if w < ps else (32 - (w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            img_pad = np.pad(img_f, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        else:
            img_pad = img_f

        hp, wp, _ = img_pad.shape
        acc_probs = np.zeros((self._num_classes, hp, wp), dtype=np.float32)
        acc_cnt = np.zeros((1, hp, wp), dtype=np.float32)

        ys = list(range(0, max(1, hp - ps + 1), st))
        if ys[-1] + ps < hp:
            ys.append(hp - ps)
        xs = list(range(0, max(1, wp - ps + 1), st))
        if xs[-1] + ps < wp:
            xs.append(wp - ps)

        use_amp = cfg.use_fp16 and (self._device == "cuda")
        with torch.no_grad():
            for y0 in ys:
                for x0 in xs:
                    patch = img_pad[y0 : y0 + ps, x0 : x0 + ps]  # (ps, ps, 3)
                    t_in = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(self._device)
                    if use_amp:
                        with torch.amp.autocast("cuda"):
                            logits = self._model(t_in)
                    else:
                        logits = self._model(t_in)
                    probs = torch.softmax(logits.float() / max(cfg.temperature, 0.1), dim=1)[0].cpu().numpy()
                    acc_probs[:, y0 : y0 + ps, x0 : x0 + ps] += probs
                    acc_cnt[:, y0 : y0 + ps, x0 : x0 + ps] += 1.0

        acc_probs /= np.maximum(acc_cnt, 1.0)
        probs_crop = acc_probs[:, :h, :w]
        ev_map = _map_flair_probs_to_evidence(probs_crop)  # (5, H, W)

        # Back-project per-point probabilities
        pt_scores = ev_map[:, row, col].T.astype(np.float32)  # (N, 5)
        n = xyz.shape[0]
        return ExpertOutput(
            class_scores=pt_scores,
            valid_mask=np.ones(n, dtype=bool),
            feature_compatibility={
                "rgb_required": True,
                "gsd_m": cfg.pixel_size_m,
                "device": self._device,
                "weights": str(self._weights_resolved.name) if self._weights_resolved else "unknown",
            },
            expert_name="flair_rgb_2d",
            diagnostics={
                "ortho_shape": [int(h), int(w)],
                "mean_p_building": round(float(np.mean(pt_scores[:, CH_BUILDING])), 4),
                "mean_p_vegetation": round(float(np.mean(pt_scores[:, CH_VEGETATION])), 4),
                "mean_p_ground": round(float(np.mean(pt_scores[:, CH_GROUND])), 4),
            },
        )
