"""Fine-tuning script for TrOCR on synthetic drawing attribute dataset.

Trains a VisionEncoderDecoderModel (ViT encoder + RoBERTa decoder) on a JSONL
dataset of synthetic drawing attributes. Supports early stopping, mixed
precision training, and automatic metric-based checkpoint selection.

Model: raxtemur/trocr-base-ru (pre-trained on Cyrillic text)
Dataset: JSONL format (output of tools/gen_ds.py)
Metrics: CER (Character Error Rate), WER (Word Error Rate)

Usage:
    python tools/ml_pipeline/train_trocr.py
    python tools/ml_pipeline/train_trocr.py --epochs 15 --learning-rate 1e-5
"""

import argparse
import json
import logging
import os
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
import jiwer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "ocr_dataset"
DEFAULT_OUTPUT_DIR = BASE_DIR / "weights" / "trocr-drawing-ocr-ru-v3"
DEFAULT_MODEL_NAME = "raxtemur/trocr-base-ru"

# Inference parameters
DEFAULT_MAX_LENGTH = 128
DEFAULT_NUM_BEAMS = 4

# HuggingFace token
HF_TOKEN = os.getenv("HF_TOKEN")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DrawingOCRDataset(Dataset):
    """Dataset for TrOCR loaded from JSONL format.
    
    Each sample is a JSON object with 'image' (filename) and 'text' (label).
    Images are loaded lazily and resized if they exceed max_image_size to
    optimize memory usage during training.
    
    JSONL format:
        {"image": "000001.jpg", "text": "АБВГ.123456.001"}
    
    Attributes:
        img_dir: Directory containing the images.
        processor: TrOCRProcessor for encoding images and text.
        max_length: Maximum text length for padding/truncation.
        max_image_size: Maximum image dimension (longer side) before resizing.
    
    Args:
        img_dir: Path to the directory containing images.
        labels_file: Path to the JSONL file with labels.
        processor: TrOCRProcessor instance.
        max_length: Maximum sequence length for tokenization.
        max_image_size: Maximum image dimension for memory optimization.
    
    Raises:
        ValueError: If the dataset is empty after loading.
    
    Example:
        >>> dataset = DrawingOCRDataset("data/train/images",
        ...                             "data/train/labels.jsonl",
        ...                             processor)
        >>> len(dataset)
        10000
    """
    
    def __init__(
        self,
        img_dir: str,
        labels_file: str,
        processor: TrOCRProcessor,
        max_length: int = DEFAULT_MAX_LENGTH,
        max_image_size: int = 1024,
    ):
        self.img_dir = Path(img_dir)
        self.processor = processor
        self.max_length = max_length
        self.max_image_size = max_image_size
        
        # Load JSONL records
        self.samples = []
        with open(labels_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    self.samples.append(record)
        
        if not self.samples:
            raise ValueError(f"Dataset is empty: {labels_file}")
        
        logger.info(f"Loaded {len(self.samples)} samples from {labels_file}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        record = self.samples[idx]
        
        # Load image
        img_path = self.img_dir / record["image"]
        image = Image.open(img_path).convert("RGB")
        
        # Resize large images to optimize memory
        if max(image.size) > self.max_image_size:
            image.thumbnail(
                (self.max_image_size, self.max_image_size),
                Image.Resampling.LANCZOS,
            )
        
        text = record["text"]
        
        # Encode image
        pixel_values = self.processor(
            image, return_tensors="pt"
        ).pixel_values.squeeze()
        
        # Encode text
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
        ).input_ids
        
        # Replace padding tokens with -100 to exclude them from loss computation
        labels = [
            (label if label != self.processor.tokenizer.pad_token_id else -100)
            for label in labels
        ]
        
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels),
        }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(pred, processor: TrOCRProcessor) -> dict:
    """Compute CER and WER metrics for OCR evaluation.
    
    CER (Character Error Rate) measures character-level edit distance.
    WER (Word Error Rate) measures word-level edit distance.
    CER is the primary metric for OCR tasks.
    
    Args:
        pred: Prediction object from Seq2SeqTrainer containing
            label_ids and predictions arrays.
        processor: TrOCRProcessor for decoding token IDs to text.
    
    Returns:
        dict: Dictionary with 'cer' and 'wer' keys, both float values
            in range [0, 1]. Returns (1.0, 1.0) on computation error.
    
    Example:
        >>> metrics = compute_metrics(pred, processor)
        >>> metrics['cer']
        0.009
    """
    label_ids = pred.label_ids
    pred_ids = pred.predictions
    
    # Decode predictions
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    
    # Restore pad tokens from -100 placeholders for ground truth decoding
    label_ids_cleaned = label_ids.copy()
    label_ids_cleaned[label_ids_cleaned == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(label_ids_cleaned, skip_special_tokens=True)
    
    # Strip whitespace to avoid false mismatches
    pred_str = [s.strip() for s in pred_str]
    label_str = [s.strip() for s in label_str]
    
    # Compute metrics with error handling
    try:
        cer = jiwer.cer(label_str, pred_str)
        wer = jiwer.wer(label_str, pred_str)
    except ValueError as e:
        logger.warning(f"Metric computation failed: {e}")
        cer = 1.0
        wer = 1.0
    
    return {
        "cer": cer,
        "wer": wer,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    data_dir: str = str(DEFAULT_DATA_DIR),
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = 10,
    batch_size: int = 5,
    learning_rate: float = 1e-5,
    max_length: int = DEFAULT_MAX_LENGTH,
    eval_steps: int = 500,
    save_steps: int = 500,
    early_stopping_patience: int = 3,
    fp16: bool = True,
) -> Seq2SeqTrainer:
    """Run fine-tuning of a TrOCR model on the drawing attribute dataset.
    
    Loads the pre-trained model, configures the decoder for the target
    tokenizer, and trains using Seq2SeqTrainer with early stopping based
    on validation CER.
    
    Args:
        data_dir: Root directory of the dataset (must contain train/ and val/).
        output_dir: Directory to save the trained model and checkpoints.
        model_name: HuggingFace Hub model identifier or local path.
        epochs: Number of training epochs.
        batch_size: Per-device batch size for training and evaluation.
        learning_rate: Initial learning rate for the optimizer.
        max_length: Maximum sequence length for tokenization.
        eval_steps: Evaluation frequency in training steps.
        save_steps: Checkpoint saving frequency in training steps.
        early_stopping_patience: Number of evaluations without improvement
            before stopping training.
        fp16: Whether to use mixed precision training (CUDA only).
    
    Returns:
        Seq2SeqTrainer: The trained trainer instance with best model loaded.
    
    Raises:
        FileNotFoundError: If data_dir or its train/val splits do not exist.
    
    Example:
        >>> trainer = train(
        ...     data_dir="data/ocr_dataset",
        ...     output_dir="weights/trocr-drawing-ocr-ru-v3",
        ...     epochs=10,
        ... )
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        logger.warning("GPU not found, training on CPU will be slow")
        fp16 = False
    
    # 1. Load processor and model
    logger.info(f"Loading pre-trained model: {model_name}")
    processor = TrOCRProcessor.from_pretrained(model_name, token=HF_TOKEN)
    model = VisionEncoderDecoderModel.from_pretrained(model_name, token=HF_TOKEN)
    
    # 2. Configure decoder
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.max_length = max_length
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 1.0
    model.generation_config.num_beams = DEFAULT_NUM_BEAMS
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    
    # 3. Load datasets
    logger.info(f"Loading datasets from {data_dir}")
    train_dataset = DrawingOCRDataset(
        img_dir=data_path / "train" / "images",
        labels_file=data_path / "train" / "labels.jsonl",
        processor=processor,
        max_length=max_length,
    )
    val_dataset = DrawingOCRDataset(
        img_dir=data_path / "val" / "images",
        labels_file=data_path / "val" / "labels.jsonl",
        processor=processor,
        max_length=max_length,
    )
    
    logger.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    
    # 4. Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_path / "checkpoints"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        predict_with_generate=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        logging_steps=100,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        fp16=fp16 and device == "cuda",
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        save_total_limit=2,
        warmup_steps=500,
        weight_decay=0.01,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    
    # 5. Create metrics function bound to processor
    def metrics_fn(pred):
        return compute_metrics(pred, processor)
    
    # 6. Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=processor,
        compute_metrics=metrics_fn,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)
        ],
    )
    
    # 7. Train
    logger.info("Starting training...")
    train_result = trainer.train()
    
    # 8. Log final metrics
    metrics = train_result.metrics
    logger.info("Training completed")
    logger.info(f"Final loss: {metrics.get('train_loss', float('nan')):.4f}")
    logger.info(f"Best CER (val): {trainer.state.best_metric:.4f}")
    logger.info(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"   Final loss:        {metrics.get('train_loss', float('nan')):.4f}")
    print(f"   Best CER (val):    {trainer.state.best_metric:.4f}")
    print(f"   Best checkpoint:   {trainer.state.best_model_checkpoint}")
    
    # 9. Save best model
    best_model_path = output_path / "best"
    trainer.save_model(str(best_model_path))
    processor.save_pretrained(str(best_model_path))
    
    # Save training metadata
    training_info = {
        "model_name": model_name,
        "data_dir": data_dir,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "best_cer": float(trainer.state.best_metric),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }
    with open(best_model_path / "training_info.json", "w", encoding="utf-8") as f:
        json.dump(training_info, f, indent=2, ensure_ascii=False)
    
    print(f"\nModel saved: {best_model_path}")
    print(f"Metadata:    {best_model_path / 'training_info.json'}")
    
    return trainer


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    """Entry point for the training CLI."""
    parser = argparse.ArgumentParser(
        description="Fine-tune TrOCR for drawing attribute OCR"
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Dataset root directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory for trained model (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Pre-trained model name or path (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=5, help="Per-device batch size")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-5, help="Initial learning rate"
    )
    parser.add_argument(
        "--max-length", type=int, default=DEFAULT_MAX_LENGTH,
        help=f"Maximum sequence length (default: {DEFAULT_MAX_LENGTH})",
    )
    parser.add_argument(
        "--eval-steps", type=int, default=500, help="Evaluation frequency (steps)"
    )
    parser.add_argument(
        "--save-steps", type=int, default=500, help="Checkpoint save frequency (steps)"
    )
    parser.add_argument(
        "--early-stopping-patience", type=int, default=3,
        help="Early stopping patience (evaluations)",
    )
    parser.add_argument(
        "--no-fp16", action="store_true", help="Disable mixed precision training"
    )
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    print("=" * 60)
    print("TrOCR Fine-tuning for Drawing Attributes")
    print("=" * 60)
    print(f"   Model:       {args.model_name}")
    print(f"   Data:        {args.data_dir}")
    print(f"   Output:      {args.output_dir}")
    print(f"   Epochs:      {args.epochs}")
    print(f"   Batch size:  {args.batch_size}")
    print(f"   LR:          {args.learning_rate}")
    print(f"   Max length:  {args.max_length}")
    
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        early_stopping_patience=args.early_stopping_patience,
        fp16=not args.no_fp16,
    )


if __name__ == "__main__":
    main()