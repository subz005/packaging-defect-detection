"""Gradient-based model explainability for YOLO with a safe visual fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import OUTPUT_DIR
from .detector import get_local_model, read_image, save_image


def _fallback_attention(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    heat = np.zeros(image.shape[:2], dtype=np.float32)
    for det in detections:
        bbox = det.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(max(v, 0)) for v in bbox]
        x2, y2 = min(x2, image.shape[1] - 1), min(y2, image.shape[0] - 1)
        if x2 > x1 and y2 > y1:
            heat[y1:y2, x1:x2] += max(float(det.get("confidence", 0.3)), 0.1)
    if heat.max() > 0:
        heat /= heat.max()
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=25, sigmaY=25)
    coloured = cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.62, coloured, 0.38, 0)


def generate_gradcam(image_path: str | Path, detections: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Create a Grad-CAM-style saliency image.

    A true gradient activation map is attempted first. If a specific Ultralytics
    release changes the forward output, a clearly-labelled detection-attention
    fallback is produced rather than failing the inspection.
    """
    image_path = Path(image_path)
    image = read_image(image_path)
    if image is None:
        raise ValueError("Explainability image could not be read")
    mode = "gradient-cam"
    warning = ""
    overlay = None
    try:
        import torch
        model = get_local_model().model
        model.eval()
        target_layer = model.model[-2]
        holder: dict[str, Any] = {}

        def fwd_hook(_module, _inputs, output):
            out = output[-1] if isinstance(output, (list, tuple)) else output
            holder["activation"] = out
            if hasattr(out, "retain_grad"):
                out.retain_grad()

        handle = target_layer.register_forward_hook(fwd_hook)
        rgb = cv2.cvtColor(cv2.resize(image, (640, 640)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor.requires_grad_(True)
        raw = model(tensor)
        prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        score = prediction[:, 4:, :].max() if prediction.ndim == 3 and prediction.shape[1] > 4 else prediction.max()
        model.zero_grad(set_to_none=True)
        score.backward()
        activation = holder.get("activation")
        if isinstance(activation, (list, tuple)):
            activation = activation[-1]
        grad = activation.grad
        if activation is None or grad is None or activation.ndim != 4:
            raise RuntimeError("Target layer did not expose a 4D gradient activation")
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1).relu()[0]
        cam = cam.detach().cpu().numpy()
        cam -= cam.min(); cam /= (cam.max() + 1e-8)
        cam = cv2.resize(cam, (image.shape[1], image.shape[0]))
        coloured = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.62, coloured, 0.38, 0)
        handle.remove()
    except Exception as exc:
        mode = "detection-attention-fallback"
        warning = str(exc)
        overlay = _fallback_attention(image, detections or [])
    output = OUTPUT_DIR / f"explainability_{image_path.stem}.jpg"
    save_image(output, overlay)
    return {"path": str(output), "relative_path": str(output.relative_to(OUTPUT_DIR.parent)).replace("\\", "/"), "mode": mode, "warning": warning}
