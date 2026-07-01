"""Machine Learning operations module for drawing attribution.

Handles field detection using YOLOv9 and text recognition using TrOCR.
Implements lazy initialization (singleton pattern) for ML models to 
ensure they are loaded into memory exactly once, regardless of how many 
files are processed.

Functions:
    Detected_NN: Detects title block fields in a drawing image.
    OCR_NN: Recognizes text within the detected fields.
    clear_preprocessing_cache: Clears the preprocessing cache to free memory.
"""

import os
import logging
import hashlib
import cv2
import numpy as np
from PIL import Image
from typing import Optional, Dict
from datetime import datetime 

import torch
from ultralytics import YOLO
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "assets", "models")

YOLO_WEIGHTS_PATH = os.path.join(MODELS_DIR, "yolo", "YOLO_weight.pt")
TROCR_MODEL_PATH = os.path.join(MODELS_DIR, "trocr", "trocr-drawing-ocr-ru-v3")

# Detection threshold (boxes with lower confidence are ignored)
DETECTION_THRESHOLD = 0.2

# TrOCR generation parameters
TROCR_MAX_LENGTH = 128
TROCR_NUM_BEAMS = 4

# Device selection (CUDA if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Debug mode: if True, saves before/after preprocessing crops to ./debug_folder/
DEBUG_MODE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy-initialized model instances (Singleton pattern)
# ---------------------------------------------------------------------------
_yolo_model: Optional[YOLO] = None
_trocr_processor: Optional[TrOCRProcessor] = None
_trocr_model: Optional[VisionEncoderDecoderModel] = None


def _get_yolo_model() -> YOLO:
    """Get or initialize the YOLOv9 model.
    
    Loads the model from disk on first call and caches it for reuse.
    The model is moved to the configured device (CUDA/CPU).
    
    Returns:
        YOLO: The initialized YOLO model instance.
    """
    global _yolo_model
    if _yolo_model is None:
        logger.info(f"Loading YOLO model from {YOLO_WEIGHTS_PATH} to {DEVICE}")
        _yolo_model = YOLO(YOLO_WEIGHTS_PATH)
        _yolo_model.to(DEVICE)
    return _yolo_model


def _get_trocr_model() -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    """Get or initialize the TrOCR processor and model.
    
    Loads the processor and model from disk on first call and caches them.
    The model is moved to the configured device and set to eval mode.
    
    Returns:
        tuple: (TrOCRProcessor, VisionEncoderDecoderModel)
    """
    global _trocr_processor, _trocr_model
    if _trocr_processor is None or _trocr_model is None:
        logger.info(f"Loading TrOCR model from {TROCR_MODEL_PATH} to {DEVICE}")
        _trocr_processor = TrOCRProcessor.from_pretrained(TROCR_MODEL_PATH)
        _trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_PATH)
        _trocr_model.to(DEVICE)
        _trocr_model.eval()
    return _trocr_processor, _trocr_model


# ---------------------------------------------------------------------------
# Preprocessing cache
# ---------------------------------------------------------------------------
_preprocessing_cache: Dict[str, Image.Image] = {}


def _get_cache_key(crop_bgr: np.ndarray, clip_limit: float) -> str:
    """Generate a cache key for a preprocessed image.
    
    Args:
        crop_bgr: Input image in BGR format.
        clip_limit: CLAHE clip limit.
    
    Returns:
        str: MD5 hash string as cache key.
    """
    img_hash = hashlib.md5(crop_bgr.tobytes()).hexdigest()
    return f"{img_hash}_{clip_limit}"


def clear_preprocessing_cache() -> None:
    """Clear the preprocessing cache to free memory.
    
    Call this function after processing a batch of files to prevent
    memory leaks from cached preprocessed images.
    """
    global _preprocessing_cache
    cache_size = len(_preprocessing_cache)
    _preprocessing_cache.clear()
    logger.debug(f"Preprocessing cache cleared ({cache_size} items removed)")


# ---------------------------------------------------------------------------
# Image preprocessing (original version - proven to work best)
# ---------------------------------------------------------------------------
def _postprocess_crop(
    crop_bgr: np.ndarray,
    clip_limit: float = 2.0,
    use_cache: bool = True,
) -> Image.Image:
    """
    Preprocess a cropped field image for TrOCR inference.
    
    Pipeline (proven to give best results with trained model):
    1. Grayscale conversion
    2. Noise reduction (median blur, kernel=7)
    3. Contrast enhancement (CLAHE, clipLimit=2.0, tileGridSize=5x5)
    4. Binarization (Otsu threshold with base=15)
    5. Conversion to RGB
    6. Resize to 800x250 (default interpolation - CRITICAL for model compatibility)
    
    Results are cached to avoid redundant processing.
    
    Args:
        crop_bgr: Input image in BGR format (from OpenCV).
        clip_limit: CLAHE clip limit for contrast enhancement.
        use_cache: If True, use cached results when available.
    
    Returns:
        Image.Image: Preprocessed image in RGB format, resized to 800x250.
    """
    # Check cache first
    if use_cache:
        cache_key = _get_cache_key(crop_bgr, clip_limit)
        if cache_key in _preprocessing_cache:
            logger.debug("Cache hit for preprocessing")
            return _preprocessing_cache[cache_key]
    
    # 1. Convert to grayscale
    if len(crop_bgr.shape) == 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop_bgr.copy()

    # 2. Noise reduction (median blur)
    gray = cv2.medianBlur(gray, 7)

    # 3. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(5, 5))
    enhanced = clahe.apply(gray)

    # 4. Binarization (Otsu threshold)
    _, binary = cv2.threshold(enhanced, 15, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. Convert to RGB
    rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    
    # 6. Resize to fixed output size (DEFAULT interpolation - model was trained with this)
    img = Image.fromarray(rgb)
    img = img.resize((800, 250))  # ← БЕЗ Image.LANCZOS!
    
    # Cache the result
    if use_cache:
        _preprocessing_cache[cache_key] = img
    
    return img


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def Detected_NN(PathImg: str) -> dict[int, Optional[np.ndarray]]:
    """Detect title block fields in a drawing image using YOLOv9.
    
    Runs YOLOv9 inference on the input image and extracts cropped regions
    for each detected field (drawing number, title, sheet number).
    Only boxes with confidence >= DETECTION_THRESHOLD are kept.
    
    Args:
        PathImg: Path to the JPEG image of the drawing.
    
    Returns:
        dict: Dictionary mapping field IDs to cropped numpy arrays (BGR).
            - 0: Drawing number
            - 1: Drawing title
            - 2: Sheet number
            Values are None if the field was not detected.
    """
    img = cv2.imread(PathImg)
    if img is None:
        logger.error(f"Failed to load image: {PathImg}")
        return {0: None, 1: None, 2: None}
    
    fields: dict[int, Optional[np.ndarray]] = {0: None, 1: None, 2: None}
    model = _get_yolo_model()
    
    # Run inference (verbose=False to suppress YOLO console output)
    results = model.predict(img, conf=DETECTION_THRESHOLD, verbose=False)
    
    for result in results:
        if result.boxes is None:
            continue
        
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            
            # Only process known field classes with sufficient confidence
            if cls not in fields or conf < DETECTION_THRESHOLD:
                continue
            
            # Extract coordinates with small padding to avoid cutting text
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pad = 5
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(img.shape[1], x2 + pad)
            y2 = min(img.shape[0], y2 + pad)
            
            crop = img[y1:y2, x1:x2]
            
            # Debug: save before/after preprocessing
            if DEBUG_MODE:
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                debug_dir = os.path.join(project_root, "debug_folder")
                os.makedirs(debug_dir, exist_ok=True)
                
                Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(
                    f"{debug_dir}/before_process_{cls}_{datetime.now().strftime('%H-%M-%S')}.jpeg"
                )
                _postprocess_crop(crop).save(
                    f"{debug_dir}/after_process_{cls}_{datetime.now().strftime('%H-%M-%S')}.jpeg"
                    )
            
            fields[cls] = crop
            logger.debug(
                f"Detected field {cls} with confidence {conf:.2f} "
                f"at [{x1}, {y1}, {x2}, {y2}]"
            )
    
    return fields


def OCR_NN(fields: dict[int, Optional[np.ndarray]]) -> tuple[str, str, str]:
    """Recognize text in detected fields using TrOCR.
    
    Runs TrOCR inference on each non-None field in the input dictionary.
    Fields are preprocessed before inference to improve accuracy.
    
    Args:
        fields: Dictionary of cropped field images (BGR numpy arrays) 
                from Detected_NN. Keys: 0 (number), 1 (name), 2 (sheet).
    
    Returns:
        tuple: (number, name, sheet) recognized text strings.
            Each value is None if the corresponding field was not provided.
    """
    processor, model = _get_trocr_model()
    
    number: Optional[str] = None
    name: Optional[str] = None
    sheet: Optional[str] = None
    
    for field_id, crop_bgr in fields.items():
        if crop_bgr is None:
            continue
        
        # Preprocess the crop (with caching)
        pil_img = _postprocess_crop(crop_bgr)
        
        # Prepare input tensor
        pixel_values = processor(
            pil_img, return_tensors="pt"
        ).pixel_values.to(DEVICE)
        
        # Inference (no gradient computation needed)
        with torch.no_grad():
            output_ids = model.generate(
                pixel_values,
                max_length=TROCR_MAX_LENGTH,
                num_beams=TROCR_NUM_BEAMS,
                early_stopping=True,
            )
        
        # Decode output tokens to text
        text = processor.batch_decode(
            output_ids, skip_special_tokens=True
        )[0].strip()
        
        # Assign to the correct field
        if field_id == 0:
            number = text
        elif field_id == 1:
            name = text
        elif field_id == 2:
            sheet = text
        
        logger.debug(f"Field {field_id} recognized: '{text}'")
    
    return (number, name, sheet)