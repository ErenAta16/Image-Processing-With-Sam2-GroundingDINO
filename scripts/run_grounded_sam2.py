#!/usr/bin/env python
"""
Grounding DINO + SAM 2 demo script.

Given an image path and a text prompt, this script will:
- run Grounding DINO to get bounding boxes for the prompt
- feed those boxes into SAM 2 to predict pixel-accurate masks
- save the annotated bounding boxes and mask overlays.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np
import torch
from torchvision.ops import box_convert

ROOT = Path(__file__).resolve().parents[1]

# Lazily import heavy dependencies after adjusting sys.path if needed
try:
    from groundingdino.util.inference import load_image, load_model, predict
except ModuleNotFoundError:
    sys.path.append(str(ROOT / "GroundingDINO"))
    from groundingdino.util.inference import load_image, load_model, predict

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ModuleNotFoundError:
    sys.path.append(str(ROOT / "sam2"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor


DEFAULT_GD_CONFIG = ROOT / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
DEFAULT_GD_WEIGHTS = ROOT / "GroundingDINO" / "weights" / "groundingdino_swint_ogc.pth"
DEFAULT_SAM2_CONFIG = "configs/sam2/sam2_hiera_l.yaml"
DEFAULT_SAM2_WEIGHTS = ROOT / "sam2" / "checkpoints" / "sam2_hiera_large.pt"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "grounded_sam2"


@dataclass
class PredictionResult:
    boxes: torch.Tensor
    confidences: torch.Tensor
    phrases: List[str]
    masks: np.ndarray
    mask_scores: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grounding DINO + SAM 2 demo")
    parser.add_argument("--image", type=Path, required=True, help="Path to the RGB image file.")
    parser.add_argument("--prompt", type=str, required=True, help='Text prompt, e.g. "cat . person ."')
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Where to store outputs.")
    parser.add_argument("--gd-config", type=Path, default=DEFAULT_GD_CONFIG, help="Grounding DINO config path.")
    parser.add_argument("--gd-weights", type=Path, default=DEFAULT_GD_WEIGHTS, help="Grounding DINO checkpoint path.")
    parser.add_argument("--sam2-config", type=Path, default=DEFAULT_SAM2_CONFIG, help="SAM 2 config path.")
    parser.add_argument("--sam2-weights", type=Path, default=DEFAULT_SAM2_WEIGHTS, help="SAM 2 checkpoint path.")
    parser.add_argument("--box-threshold", type=float, default=0.35, help="Grounding DINO box threshold.")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="Grounding DINO text threshold.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Torch device (default: "cuda" if available else "cpu").',
    )
    parser.add_argument("--multimask", action="store_true", help="Enable SAM 2 multilpe mask output per box.")
    parser.add_argument("--max-boxes", type=int, default=None, help="Optional limit on number of predicted boxes.")
    return parser.parse_args()


def ensure_exists(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found at {path}")


def resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(args: argparse.Namespace, device: torch.device):
    device_str = device.type
    gd_model = load_model(
        model_config_path=str(args.gd_config),
        model_checkpoint_path=str(args.gd_weights),
        device=device_str,
    )
    sam2_model = build_sam2(
        config_file=str(args.sam2_config),
        ckpt_path=str(args.sam2_weights),
        device=device_str,
        mode="eval",
    )
    predictor = SAM2ImagePredictor(sam2_model)
    return gd_model, predictor


def run_grounding_dino(
    model,
    image_path: Path,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
    device: torch.device,
):
    image_source, image_tensor = load_image(str(image_path))
    boxes, confidences, phrases = predict(
        model=model,
        image=image_tensor,
        caption=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        device=device.type,
    )
    return image_source, boxes, confidences, phrases


def run_sam2(
    predictor: SAM2ImagePredictor,
    image_rgb: np.ndarray,
    boxes_cxcywh: torch.Tensor,
    multimask_output: bool,
) -> tuple[np.ndarray, np.ndarray]:
    predictor.set_image(image_rgb)
    height, width, _ = image_rgb.shape
    boxes_xyxy = box_convert(boxes_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")
    scale = torch.tensor([width, height, width, height], device=boxes_xyxy.device)
    boxes_xyxy = boxes_xyxy * scale
    sam_masks, sam_scores, _ = predictor.predict(
        box=boxes_xyxy.cpu().numpy(),
        multimask_output=multimask_output,
    )
    return sam_masks, sam_scores


def blend_masks(
    image_bgr: np.ndarray,
    masks: np.ndarray,
    alpha: float = 0.5,
    palette: Sequence[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    if palette is None:
        palette = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
        ]
    overlay = image_bgr.copy()
    for idx, mask in enumerate(masks):
        color = palette[idx % len(palette)]
        mask_bool = mask > 0
        colored = np.zeros_like(overlay)
        colored[:, :] = color
        overlay = np.where(mask_bool[..., None], (1 - alpha) * overlay + alpha * colored, overlay)
    return overlay


def draw_boxes(
    image_rgb: np.ndarray,
    boxes: torch.Tensor,
    confidences: torch.Tensor,
    phrases: Sequence[str],
) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w, _ = image_rgb.shape
    boxes_xyxy = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
    scale = torch.tensor([w, h, w, h], device=boxes_xyxy.device)
    boxes_xyxy = (boxes_xyxy * scale).cpu().numpy().astype(int)
    confidences_np = confidences.cpu().numpy()
    for idx, (box, score, phrase) in enumerate(zip(boxes_xyxy, confidences_np, phrases)):
        color = tuple(int(c) for c in np.random.default_rng(idx).integers(0, 255, size=3))
        x0, y0, x1, y1 = box
        cv2.rectangle(image_bgr, (x0, y0), (x1, y1), color, 2)
        label = f"{phrase.strip()} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image_bgr, (x0, y0 - th - baseline), (x0 + tw, y0), color, -1)
        cv2.putText(
            image_bgr,
            label,
            (x0, y0 - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            lineType=cv2.LINE_AA,
        )
    return image_bgr


def save_results(
    output_dir: Path,
    image_source: np.ndarray,
    boxes: torch.Tensor,
    confidences: torch.Tensor,
    phrases: List[str],
    masks: np.ndarray,
    mask_scores: np.ndarray,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    annotated = draw_boxes(image_rgb=image_source, boxes=boxes, confidences=confidences, phrases=phrases)
    annotated_path = output_dir / "boxes.jpg"
    cv2.imwrite(str(annotated_path), annotated)

    image_bgr = cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR)
    blended = blend_masks(image_bgr=image_bgr, masks=masks)
    blended_path = output_dir / "masks.jpg"
    cv2.imwrite(str(blended_path), blended)

    mask_paths = []
    for idx, mask in enumerate(masks):
        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        path = output_dir / f"mask_{idx:02d}.png"
        cv2.imwrite(str(path), mask_uint8)
        mask_paths.append(path.name)

    boxes_cpu = boxes.cpu()
    confidences_cpu = confidences.cpu()
    report = {
        "boxes": boxes_cpu.tolist(),
        "confidences": confidences_cpu.tolist(),
        "phrases": phrases,
        "mask_scores": mask_scores.tolist(),
        "mask_files": mask_paths,
        "annotated_image": annotated_path.name,
        "blended_image": blended_path.name,
    }
    with (output_dir / "result.json").open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    return annotated_path, blended_path


def main() -> int:
    args = parse_args()
    ensure_exists(args.image, "Input image")
    ensure_exists(args.gd_config, "Grounding DINO config")
    ensure_exists(args.gd_weights, "Grounding DINO checkpoint")
    # SAM 2 config is a Hydra config name, not a file path, so we skip file existence check
    ensure_exists(args.sam2_weights, "SAM 2 checkpoint")

    device = resolve_device(args.device)
    print(f"[info] Using device: {device}")

    gd_model, sam2_predictor = load_models(args, device)

    image_source, boxes, confidences, phrases = run_grounding_dino(
        gd_model,
        args.image,
        args.prompt,
        args.box_threshold,
        args.text_threshold,
        device,
    )

    if boxes.numel() == 0:
        print("[warn] No boxes detected; try lowering thresholds or different prompt.")
        return 0

    if args.max_boxes is not None and boxes.shape[0] > args.max_boxes:
        boxes = boxes[: args.max_boxes]
        confidences = confidences[: args.max_boxes]
        phrases = phrases[: args.max_boxes]

    # image_source is already in RGB format from load_image
    masks, mask_scores = run_sam2(
        predictor=sam2_predictor,
        image_rgb=image_source,
        boxes_cxcywh=boxes,
        multimask_output=args.multimask,
    )

    save_results(
        output_dir=args.output_dir,
        image_source=image_source,
        boxes=boxes,
        confidences=confidences,
        phrases=phrases,
        masks=masks,
        mask_scores=mask_scores,
    )

    print(f"[done] Results saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

