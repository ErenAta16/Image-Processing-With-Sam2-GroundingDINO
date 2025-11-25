"""
FastAPI Backend for Grounding DINO + SAM 2 Web Interface
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "GroundingDINO"))
sys.path.append(str(ROOT / "sam2"))

from groundingdino.util.inference import load_image, load_model, predict
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from torchvision.ops import box_convert

app = FastAPI(title="Grounding DINO + SAM 2 API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variables
gd_model = None
sam2_predictor = None
device = None

# Default paths
DEFAULT_GD_CONFIG = ROOT / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
DEFAULT_GD_WEIGHTS = ROOT / "GroundingDINO" / "weights" / "groundingdino_swint_ogc.pth"
DEFAULT_SAM2_CONFIG = "configs/sam2/sam2_hiera_l.yaml"
DEFAULT_SAM2_WEIGHTS = ROOT / "sam2" / "checkpoints" / "sam2_hiera_large.pt"


class ProcessRequest(BaseModel):
    prompt: str
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    multimask: bool = False
    max_boxes: Optional[int] = None


def initialize_models():
    """Initialize models on startup."""
    global gd_model, sam2_predictor, device
    
    if gd_model is not None:
        return  # Already initialized
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[backend] Initializing models on device: {device}")
    
    try:
        gd_model = load_model(
            model_config_path=str(DEFAULT_GD_CONFIG),
            model_checkpoint_path=str(DEFAULT_GD_WEIGHTS),
            device=device.type,
        )
        sam2_model = build_sam2(
            config_file=DEFAULT_SAM2_CONFIG,
            ckpt_path=str(DEFAULT_SAM2_WEIGHTS),
            device=device.type,
            mode="eval",
        )
        sam2_predictor = SAM2ImagePredictor(sam2_model)
        print("[backend] Models initialized successfully")
    except Exception as e:
        print(f"[backend] Error initializing models: {e}")
        raise


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    initialize_models()


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "message": "Grounding DINO + SAM 2 API is running",
        "device": str(device) if device else "not initialized",
    }


@app.get("/health")
async def health():
    """Health check with model status."""
    return {
        "status": "ok",
        "models_loaded": gd_model is not None and sam2_predictor is not None,
        "device": str(device) if device else "not initialized",
    }


def numpy_to_base64(image: np.ndarray, format: str = "JPEG") -> str:
    """Convert numpy array to base64 encoded image."""
    # Validate input
    if image is None or image.size == 0:
        raise ValueError("Empty image array")
    
    # Check for NaN or infinity
    if np.any(np.isnan(image)) or np.any(np.isinf(image)):
        image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    
    # Ensure image is uint8 and in correct format
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            # Normalized float [0, 1] -> [0, 255]
            image = (image * 255).astype(np.uint8)
        else:
            # Float with values > 1 -> clip and convert
            image = np.clip(image, 0, 255).astype(np.uint8)
    
    # Handle different image shapes
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            # RGB to BGR for OpenCV
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.shape[2] == 1:
            # Single channel, convert to grayscale
            image_bgr = image[:, :, 0]
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    elif len(image.shape) == 2:
        # Grayscale, keep as is
        image_bgr = image
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    
    # Ensure final image is contiguous and valid
    image_bgr = np.ascontiguousarray(image_bgr)
    
    try:
        _, buffer = cv2.imencode(f".{format.lower()}", image_bgr)
        if buffer is None:
            raise ValueError("Failed to encode image")
        img_base64 = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/{format.lower()};base64,{img_base64}"
    except Exception as e:
        raise ValueError(f"Failed to encode image: {str(e)}")


def draw_boxes_on_image(
    image_rgb: np.ndarray,
    boxes: torch.Tensor,
    confidences: torch.Tensor,
    phrases: list[str],
) -> np.ndarray:
    """Draw bounding boxes on image."""
    # Ensure image is uint8
    if image_rgb.dtype != np.uint8:
        if image_rgb.max() <= 1.0:
            image_rgb = (image_rgb * 255).astype(np.uint8)
        else:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    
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
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def blend_masks_on_image(
    image_rgb: np.ndarray,
    masks: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend masks on image."""
    # Ensure image is uint8
    if image_rgb.dtype != np.uint8:
        if image_rgb.max() <= 1.0:
            image_rgb = (image_rgb * 255).astype(np.uint8)
        else:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    
    # Validate masks
    if masks is None or masks.size == 0:
        return image_rgb
    
    # Handle masks shape - normalize to (num_masks, H, W)
    if len(masks.shape) == 2:
        # Single mask: (H, W) -> (1, H, W)
        masks = masks[np.newaxis, ...]
    elif len(masks.shape) == 4:
        # Shape: (num_boxes, 1, H, W) or (num_boxes, num_masks, H, W)
        # Squeeze middle dimension if it's 1, otherwise take first mask
        if masks.shape[1] == 1:
            masks = masks.squeeze(1)  # (num_boxes, H, W)
        else:
            # Take first mask for each box
            masks = masks[:, 0, :, :]  # (num_boxes, H, W)
    elif len(masks.shape) != 3:
        raise ValueError(f"Unsupported mask shape: {masks.shape}")
    
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]
    
    overlay = image_rgb.copy().astype(np.float32)
    img_h, img_w = image_rgb.shape[:2]
    
    for idx in range(masks.shape[0]):
        mask = masks[idx]
        
        # Ensure mask matches image dimensions
        if mask.shape != (img_h, img_w):
            # Resize mask if needed
            mask = cv2.resize(
                mask.astype(np.float32), 
                (img_w, img_h), 
                interpolation=cv2.INTER_NEAREST
            )
        
        # Normalize mask to [0, 1] if needed
        if mask.max() > 1.0:
            mask = mask / 255.0
        elif mask.max() <= 0:
            continue  # Skip empty masks
        
        # Convert mask to boolean
        mask_bool = (mask > 0.5)
        
        # Get color
        color = np.array(palette[idx % len(palette)], dtype=np.float32)
        
        # Blend mask
        mask_3d = mask_bool[..., np.newaxis]
        overlay = np.where(mask_3d, (1 - alpha) * overlay + alpha * color, overlay)
    
    # Ensure no NaN or invalid values
    overlay = np.nan_to_num(overlay, nan=0.0, posinf=255.0, neginf=0.0)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    
    return overlay


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    box_threshold: float = Form(0.35),
    text_threshold: float = Form(0.25),
    multimask: bool = Form(False),
    max_boxes: Optional[int] = Form(None),
):
    """Process image with Grounding DINO + SAM 2."""
    if gd_model is None or sam2_predictor is None:
        raise HTTPException(status_code=503, detail="Models not initialized")
    
    try:
        # Read and decode image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)
        
        # Ensure image is uint8
        if image_np.dtype != np.uint8:
            image_np = np.clip(image_np, 0, 255).astype(np.uint8)
        
        # Process with Grounding DINO
        image_source, image_tensor = load_image_from_array(image_np)
        
        # Ensure image_source is uint8 (PIL returns uint8, but double-check)
        if image_source.dtype != np.uint8:
            if image_source.max() <= 1.0:
                image_source = (image_source * 255).astype(np.uint8)
            else:
                image_source = np.clip(image_source, 0, 255).astype(np.uint8)
        boxes, confidences, phrases = predict(
            model=gd_model,
            image=image_tensor,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device.type,
        )
        
        if boxes.numel() == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "message": "No objects detected. Try lowering thresholds or using a different prompt.",
                    "detections": 0,
                },
            )
        
        # Limit boxes if requested
        if max_boxes is not None and boxes.shape[0] > max_boxes:
            boxes = boxes[:max_boxes]
            confidences = confidences[:max_boxes]
            phrases = phrases[:max_boxes]
        
        # Process with SAM 2
        sam2_predictor.set_image(image_source)
        height, width, _ = image_source.shape
        boxes_xyxy = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
        scale = torch.tensor([width, height, width, height], device=boxes_xyxy.device)
        boxes_xyxy = boxes_xyxy * scale
        
        sam_masks, sam_scores, _ = sam2_predictor.predict(
            box=boxes_xyxy.cpu().numpy(),
            multimask_output=multimask,
        )
        
        # Handle SAM 2 mask format - ensure consistent shape (num_boxes, H, W)
        # SAM 2 can return various shapes:
        # - (H, W) for single mask
        # - (num_masks, H, W) for multiple masks
        # - (num_boxes, 1, H, W) for multiple boxes with single mask each
        # - (num_boxes, num_masks_per_box, H, W) for multiple boxes with multiple masks
        
        if len(sam_masks.shape) == 2:
            # Single mask: (H, W) -> (1, H, W)
            sam_masks = sam_masks[np.newaxis, ...]
            if len(sam_scores.shape) == 0:
                sam_scores = sam_scores[np.newaxis, ...]
        elif len(sam_masks.shape) == 4:
            # Shape: (num_boxes, num_masks_per_box, H, W) or (num_boxes, 1, H, W)
            num_boxes = sam_masks.shape[0]
            num_masks_per_box = sam_masks.shape[1]
            
            if num_masks_per_box == 1:
                # Simple case: (num_boxes, 1, H, W) -> (num_boxes, H, W)
                sam_masks = sam_masks.squeeze(1)  # Remove the middle dimension
                if len(sam_scores.shape) > 1:
                    sam_scores = sam_scores.squeeze(1)
            else:
                # Multiple masks per box: take the best one for each box
                best_masks = []
                best_scores = []
                for i in range(num_boxes):
                    box_masks = sam_masks[i]  # (num_masks_per_box, H, W)
                    box_scores = sam_scores[i] if len(sam_scores.shape) > 1 else sam_scores
                    best_idx = np.argmax(box_scores)
                    best_masks.append(box_masks[best_idx])
                    if len(sam_scores.shape) > 1:
                        best_scores.append(box_scores[best_idx])
                    else:
                        best_scores.append(sam_scores[best_idx])
                sam_masks = np.array(best_masks)
                sam_scores = np.array(best_scores)
        elif len(sam_masks.shape) == 3:
            # Shape: (num_masks, H, W)
            if not multimask and sam_masks.shape[0] > len(boxes):
                # More masks than boxes - might be multiple masks per box
                num_boxes = len(boxes)
                masks_per_box = sam_masks.shape[0] // num_boxes
                if masks_per_box > 1:
                    # Take best mask for each box
                    best_masks = []
                    best_scores = []
                    for i in range(num_boxes):
                        start_idx = i * masks_per_box
                        end_idx = start_idx + masks_per_box
                        box_masks = sam_masks[start_idx:end_idx]
                        box_scores = sam_scores[start_idx:end_idx] if len(sam_scores.shape) > 0 else sam_scores
                        best_idx = np.argmax(box_scores)
                        best_masks.append(box_masks[best_idx])
                        best_scores.append(box_scores[best_idx])
                    sam_masks = np.array(best_masks)
                    sam_scores = np.array(best_scores)
                else:
                    # Just take first N masks
                    sam_masks = sam_masks[:num_boxes]
                    sam_scores = sam_scores[:num_boxes] if len(sam_scores.shape) > 0 else sam_scores
            # If shape is already (num_boxes, H, W), we're good
        
        # Create visualizations
        boxes_image = draw_boxes_on_image(image_source, boxes, confidences, phrases)
        masks_image = blend_masks_on_image(image_source, sam_masks)
        
        # Convert to base64
        original_base64 = numpy_to_base64(image_source)
        boxes_base64 = numpy_to_base64(boxes_image)
        masks_base64 = numpy_to_base64(masks_image)
        
        # Prepare mask data
        mask_data = []
        # Ensure sam_scores is properly shaped
        if len(sam_scores.shape) == 0:
            # Single score, expand to match masks
            sam_scores = np.array([sam_scores] * len(sam_masks))
        elif len(sam_scores.shape) > 1:
            # Flatten if needed
            sam_scores = sam_scores.flatten()[:len(sam_masks)]
        
        for idx, mask in enumerate(sam_masks):
            # Ensure mask is 2D
            if len(mask.shape) > 2:
                mask = mask.squeeze()
            mask_uint8 = (mask > 0.5).astype(np.uint8) * 255
            mask_base64 = numpy_to_base64(mask_uint8, format="PNG")
            score = sam_scores[idx] if idx < len(sam_scores) else 0.0
            score_val = float(score[0] if isinstance(score, np.ndarray) and len(score.shape) > 0 else score)
            mask_data.append({
                "index": idx,
                "mask": mask_base64,
                "score": score_val,
            })
        
        # Prepare response
        boxes_list = boxes.cpu().tolist()
        confidences_list = confidences.cpu().tolist()
        
        return {
            "success": True,
            "detections": len(boxes_list),
            "original_image": original_base64,
            "boxes_image": boxes_base64,
            "masks_image": masks_base64,
            "results": [
                {
                    "index": idx,
                    "phrase": phrase,
                    "confidence": float(conf),
                    "box": box,
                    "mask_score": float(sam_scores[idx][0] if isinstance(sam_scores[idx], np.ndarray) and len(sam_scores[idx].shape) > 0 else sam_scores[idx]),
                }
                for idx, (phrase, conf, box) in enumerate(zip(phrases, confidences_list, boxes_list))
            ],
            "masks": mask_data,
        }
    
    except Exception as e:
        print(f"[backend] Error processing image: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


def load_image_from_array(image: np.ndarray):
    """Load image from numpy array (similar to load_image but from array)."""
    import groundingdino.datasets.transforms as T
    
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image_pil = Image.fromarray(image)
    image_transformed, _ = transform(image_pil, None)
    return image, image_transformed


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

