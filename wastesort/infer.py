"""The notebook's two-stage inference pipeline: detect objects, then classify crops."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from .config import CLASSES, COLORS, DET_SIZE, NICE_NAMES
from .models import WasteClassifier, WasteDetector, detections


ROOT = Path(__file__).resolve().parent.parent
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
GRAY = 114


def letterbox(img: np.ndarray, size: int = DET_SIZE):
    """Match training preprocessing: aspect-preserving resize and centered gray pad."""
    h, w = img.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    boxed = np.full((size, size, 3), GRAY, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    boxed[oy:oy + nh, ox:ox + nw] = resized
    return boxed, ratio, ox, oy


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """Convert OpenCV BGR uint8 to normalized RGB CHW, as in wastesort.data."""
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(MEAN)[:, None, None]
    std = torch.tensor(STD)[:, None, None]
    return (x - mean) / std


def square_crop(img: np.ndarray, box, size: int = 128, pad: float = 0.12) -> np.ndarray:
    """Match the notebook's square object crop with replicated image edges."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    side = max(side, 8)
    sx1, sy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sx2, sy2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pl, pt = max(0, -sx1), max(0, -sy1)
    pr, pb = max(0, sx2 - w), max(0, sy2 - h)
    crop = img[max(0, sy1):min(h, sy2), max(0, sx1):min(w, sx2)]
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class WasteSorter:
    """Load the saved detector and canonical classifier checkpoints once."""

    def __init__(self, detector=None, classifier=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        detector_path = Path(detector) if detector else ROOT / "weights" / "detector.pt"
        classifier_path = Path(classifier) if classifier else ROOT / "weights" / "classifier.pt"
        for path in (detector_path, classifier_path):
            if not path.is_file():
                raise FileNotFoundError(f"Model checkpoint is missing: {path}")

        det_ckpt = torch.load(detector_path, map_location="cpu", weights_only=False)
        cls_ckpt = torch.load(classifier_path, map_location="cpu", weights_only=False)
        if list(cls_ckpt.get("classes", [])) != CLASSES:
            raise ValueError("Classifier checkpoint class order does not match wastesort.config.CLASSES.")
        # classifier.pt is the notebook's selected/canonical WasteClassifier checkpoint.
        self.det = WasteDetector()
        self.det.load_state_dict(det_ckpt["model"])
        self.cls = WasteClassifier()
        self.cls.load_state_dict(cls_ckpt["model"])
        self.det.to(self.device).eval()
        self.cls.to(self.device).eval()
        self.det_size = int(det_ckpt.get("size", DET_SIZE))
        self.cls_size = int(cls_ckpt.get("size", 128))
        self.default_conf = float(min(0.6, max(0.25, det_ckpt.get("conf", 0.3))))

    @torch.inference_mode()
    def detect(self, img_bgr: np.ndarray, conf=None) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        boxed, ratio, ox, oy = letterbox(img_bgr, self.det_size)
        out = self.det(to_tensor(boxed)[None].to(self.device))
        det = detections(out, conf=self.default_conf if conf is None else conf)[0].numpy()
        if not len(det):
            return np.zeros((0, 5), dtype=np.float32)
        det[:, [0, 2]] = ((det[:, [0, 2]] - ox) / ratio).clip(0, w)
        det[:, [1, 3]] = ((det[:, [1, 3]] - oy) / ratio).clip(0, h)
        keep = ((det[:, 2] - det[:, 0]) > 4) & ((det[:, 3] - det[:, 1]) > 4)
        return det[keep]

    @torch.inference_mode()
    def classify(self, img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        if not len(boxes):
            return np.zeros((0, len(CLASSES)), dtype=np.float32)
        crops = [to_tensor(square_crop(img_bgr, box[:4], size=self.cls_size)) for box in boxes]
        x = torch.stack(crops).to(self.device)
        logits = self.cls(x)
        for k in (1, 2, 3):
            logits = logits + self.cls(torch.rot90(x, k, dims=(2, 3)))
        return torch.softmax(logits / 4, dim=1).cpu().numpy()

    @torch.inference_mode()
    def predict(self, img_bgr: np.ndarray, conf=None) -> dict:
        boxes = self.detect(img_bgr, conf)
        probs = self.classify(img_bgr, boxes)
        objects = []
        for box, probabilities in zip(boxes, probs):
            class_id = int(probabilities.argmax())
            objects.append({
                "box": [int(round(v)) for v in box[:4]],
                "detector_score": float(box[4]),
                "label": CLASSES[class_id],
                "class_id": class_id,
                "confidence": float(probabilities[class_id]),
            })
        objects.sort(key=lambda obj: (obj["class_id"], obj["box"][0]))
        counts = {name: sum(obj["class_id"] == i for obj in objects) for i, name in enumerate(CLASSES)}
        return {"objects": objects, "counts": counts, "image": draw(img_bgr, objects)}


def draw(img_bgr: np.ndarray, objects: list[dict]) -> np.ndarray:
    """Use the notebook's class colors and label format for annotated output."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, round(max(h, w) / 320))
    font_scale = max(0.45, max(h, w) / 1400)
    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        color = COLORS[obj["class_id"]][::-1]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{NICE_NAMES[obj['class_id']]} {obj['confidence'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness // 2))
        ty = y1 - 6 if y1 - th - 8 > 0 else y1 + th + 8
        cv2.rectangle(out, (x1, ty - th - 5), (x1 + tw + 6, ty + 4), color, -1)
        cv2.putText(out, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), max(1, thickness // 2), cv2.LINE_AA)
    return out
