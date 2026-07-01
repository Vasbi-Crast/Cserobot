"""Evaluation script for fine-tuned TrOCR model on the test dataset.

Computes Character Error Rate (CER), Word Error Rate (WER), and Exact Match
accuracy on the test split of the OCR dataset. Supports saving detailed
error analysis to a JSON file for debugging.

Usage:
    python tools/ml_pipeline/evaluate.py
    python tools/ml_pipeline/evaluate.py --model-path ./assets/models/trocr/trocr-drawing-ocr-ru-v3
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import jiwer


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# Current file is in tools/ml_pipeline/, so BASE_DIR is two levels up
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "assets" / "models" / "trocr" / "trocr-drawing-ocr-ru-v3"
DEFAULT_TEST_DIR = BASE_DIR / "data" / "ocr_dataset" / "test"
DEFAULT_OUTPUT_FILE = BASE_DIR / "evaluation_results.json"

# Inference parameters (must match training configuration)
MAX_LENGTH = 128
NUM_BEAMS = 4


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: str,
    test_dir: str,
    output_file: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """Evaluate a fine-tuned TrOCR model on the test dataset.
    
    Loads the model and processor from the specified path, runs inference on
    all test samples, and computes CER, WER, and Exact Match accuracy.
    Optionally saves detailed error analysis to a JSON file.
    
    Args:
        model_path: Path to the fine-tuned model directory.
        test_dir: Path to the test dataset directory containing 'images/'
            and 'labels.jsonl'.
        output_file: Optional path to save detailed results as JSON.
        verbose: If True, prints progress bar and error examples.
    
    Returns:
        dict: Dictionary containing computed metrics and error examples.
            Keys: 'cer', 'wer', 'accuracy', 'total_samples', 'total_errors',
            'errors' (list of dicts with 'image', 'ground_truth', 'predicted').
    
    Raises:
        FileNotFoundError: If model_path or test_dir does not exist.
    
    Example:
        >>> results = evaluate_model("./weights/model", "data/test")
        >>> results['cer']
        0.009
    """
    model_path = Path(model_path)
    test_path = Path(test_dir)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test directory does not exist: {test_path}")
    
    # 1. Load model and processor
    logger.info(f"Loading model from {model_path}")
    processor = TrOCRProcessor.from_pretrained(str(model_path))
    model = VisionEncoderDecoderModel.from_pretrained(str(model_path))
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    logger.info(f"Using device: {device}")
    
    # 2. Load test dataset
    labels_file = test_path / "labels.jsonl"
    img_dir = test_path / "images"
    
    samples = []
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    
    logger.info(f"Test samples loaded: {len(samples)}")
    
    # 3. Run inference
    predictions = []
    references = []
    errors = []
    
    iterator = tqdm(samples, desc="Evaluating") if verbose else samples
    
    for sample in iterator:
        img_path = img_dir / sample["image"]
        ground_truth = sample["text"]
        
        try:
            image = Image.open(img_path).convert("RGB")
            
            # Inference with consistent parameters
            pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                output_ids = model.generate(
                    pixel_values,
                    max_length=MAX_LENGTH,
                    num_beams=NUM_BEAMS,
                    early_stopping=True,
                )
            
            predicted_text = processor.batch_decode(
                output_ids, skip_special_tokens=True
            )[0].strip()
            
            predictions.append(predicted_text)
            references.append(ground_truth)
            
            # Track mismatches for error analysis
            if predicted_text != ground_truth:
                errors.append({
                    "image": sample["image"],
                    "ground_truth": ground_truth,
                    "predicted": predicted_text,
                })
        
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            predictions.append("")
            references.append(ground_truth)
    
    # 4. Compute metrics
    cer = jiwer.cer(references, predictions)
    wer = jiwer.wer(references, predictions)
    
    exact_matches = sum(1 for p, r in zip(predictions, references) if p == r)
    accuracy = exact_matches / len(references) if references else 0
    
    # 5. Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"   CER (Character Error Rate): {cer * 100:.2f}%")
    print(f"   WER (Word Error Rate):      {wer * 100:.2f}%")
    print(f"   Exact Match Accuracy:       {accuracy * 100:.2f}%")
    print(f"   Total samples:              {len(references)}")
    print(f"   Errors:                     {len(errors)} ({len(errors)/len(references)*100:.1f}%)")
    print("=" * 60)
    
    # 6. Show error examples
    if errors and verbose:
        print("\nError examples (first 10):")
        for i, err in enumerate(errors[:10], start=1):
            print(f"\n   [{i}] {err['image']}")
            print(f"      Ground truth: '{err['ground_truth']}'")
            print(f"      Predicted:    '{err['predicted']}'")
    
    # 7. Save results
    results = {
        "model_path": str(model_path),
        "test_dir": str(test_dir),
        "metrics": {
            "cer": cer,
            "wer": wer,
            "accuracy": accuracy,
            "total_samples": len(references),
            "total_errors": len(errors),
        },
        "errors": errors,
    }
    
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to: {output_file}")
    
    return results


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    """Entry point for the evaluation CLI."""
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned TrOCR model")
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help=f"Path to the fine-tuned model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--test-dir",
        default=str(DEFAULT_TEST_DIR),
        help=f"Path to the test dataset (default: {DEFAULT_TEST_DIR})",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help=f"Output JSON file for results (default: {DEFAULT_OUTPUT_FILE})",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    print("=" * 60)
    print("TrOCR Model Evaluation")
    print("=" * 60)
    
    evaluate_model(
        model_path=args.model_path,
        test_dir=args.test_dir,
        output_file=args.output_file,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()