"""Synthetic dataset generator for drawing attribute OCR.

Generates a JSONL-format dataset with synthetic images of drawing attributes
(drawing numbers, titles, sheet numbers) using TRDG for single-line text
and PIL for multi-line text. Labels are saved in JSONL format.

Label format (labels.jsonl):
    {"image": "000001.jpg", "text": "АБВГ.123456.001"}
    {"image": "000002.jpg", "text": "Корпус редуктора"}

Usage:
    python tools/gen_ds.py --num-samples 15000
    python tools/gen_ds.py --num-samples 20000 --pool-size 6000
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from trdg.generators import GeneratorFromStrings


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# Current file is in tools/, so BASE_DIR is one level up (project root)
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FONTS_DIR = BASE_DIR / "data" / "fonts"
DEFAULT_OUTPUT_DIR = BASE_DIR / "data" / "ocr_dataset"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Alphabet configuration
# ---------------------------------------------------------------------------
CYRILLIC = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
CYRILLIC_UPPER = CYRILLIC.upper()
DIGITS = "0123456789"
DIGITS_LIST = list(DIGITS)

# Russian character frequencies (based on linguistic statistics)
RU_FREQ = {
    "о": 0.1098, "е": 0.0845, "а": 0.0801, "и": 0.0735, "н": 0.0670,
    "т": 0.0632, "с": 0.0547, "р": 0.0473, "в": 0.0454, "л": 0.0440,
    "к": 0.0349, "м": 0.0321, "д": 0.0298, "п": 0.0281, "у": 0.0262,
    "я": 0.0201, "ы": 0.0190, "ь": 0.0174, "г": 0.0170, "з": 0.0165,
    "б": 0.0159, "ч": 0.0145, "й": 0.0121, "х": 0.0097, "ж": 0.0094,
    "ш": 0.0073, "ю": 0.0064, "ц": 0.0048, "щ": 0.0036, "э": 0.0032,
    "ф": 0.0026, "ъ": 0.0004, "ё": 0.0004,
}


def _normalize_probs(probs_dict: dict) -> tuple[list, list]:
    """Normalize a frequency dictionary to a list of characters and probabilities.
    
    Args:
        probs_dict: Dictionary mapping characters to their raw frequencies.
    
    Returns:
        tuple: (list of characters, list of normalized probabilities summing to 1.0).
    
    Example:
        >>> chars, probs = _normalize_probs({"а": 0.5, "б": 0.5})
        >>> sum(probs)
        1.0
    """
    chars = list(probs_dict.keys())
    raw_probs = list(probs_dict.values())
    total = sum(raw_probs)
    probs = [p / total for p in raw_probs]
    return chars, probs


CYR_CHARS, CYR_PROBS = _normalize_probs(RU_FREQ)
REQUIRED_ALPHABET = set(CYRILLIC + CYRILLIC_UPPER + DIGITS + " .-")


# ---------------------------------------------------------------------------
# Font utilities
# ---------------------------------------------------------------------------


def get_available_fonts(fonts_dir: Path) -> list[str]:
    """Get a list of all TTF fonts from the specified directory.
    
    Scans the directory for .ttf and .TTF files (case-insensitive).
    
    Args:
        fonts_dir: Path to the directory containing TTF font files.
    
    Returns:
        list[str]: List of absolute paths to available TTF fonts.
    
    Raises:
        FileNotFoundError: If fonts_dir does not exist or contains no TTF files.
    
    Example:
        >>> fonts = get_available_fonts(Path("data/fonts"))
        >>> len(fonts)
        8
    """
    if not fonts_dir.exists():
        raise FileNotFoundError(f"Fonts directory not found: {fonts_dir.absolute()}")

    ttf_files = list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.TTF"))

    if not ttf_files:
        raise FileNotFoundError(f"No TTF files found in {fonts_dir.absolute()}")

    return [str(f) for f in ttf_files]


# ---------------------------------------------------------------------------
# Random text generation
# ---------------------------------------------------------------------------


def generate_random_cyrillic_word(min_len: int = 3, max_len: int = 15) -> str:
    """Generate a random word from Cyrillic characters with realistic frequencies.
    
    Characters are sampled according to Russian language frequency statistics.
    Each character has a 20% chance of being uppercase.
    
    Args:
        min_len: Minimum word length (inclusive).
        max_len: Maximum word length (inclusive).
    
    Returns:
        str: A random Cyrillic word with mixed case.
    
    Example:
        >>> word = generate_random_cyrillic_word(min_len=4, max_len=8)
        >>> len(word) >= 4
        True
    """
    length = int(np.random.randint(min_len, max_len + 1))
    
    chars = np.random.choice(CYR_CHARS, size=length, p=CYR_PROBS)

    upper_mask = np.random.choice([True, False], size=length, p=[0.2, 0.8])
    for i, is_upper in enumerate(upper_mask):
        if is_upper:
            chars[i] = chars[i].upper()
    
    return "".join(chars)


def generate_random_cyrillic_phrase(min_words: int = 1, max_words: int = 3) -> str:
    """Generate a random phrase of Cyrillic words, possibly multi-line.
    
    If the phrase contains 2+ words, it is split across two lines separated
    by a newline character. The split is roughly in the middle.
    
    Args:
        min_words: Minimum number of words in the phrase.
        max_words: Maximum number of words in the phrase.
    
    Returns:
        str: A phrase with words separated by spaces, possibly containing
            a newline if 2+ words were generated.
    
    Example:
        >>> phrase = generate_random_cyrillic_phrase(min_words=2, max_words=4)
        >>> len(phrase.split()) >= 2
        True
    """
    n_words = int(np.random.randint(min_words, max_words + 1))
    n_first_line = n_words // 2
    n_second_line = n_words - n_first_line
    
    if n_words == 1:
        words = [generate_random_cyrillic_word(min_len=4, max_len=8)]
        return " ".join(words)
    
    first_line = " ".join(
        [generate_random_cyrillic_word(min_len=4, max_len=8) for _ in range(n_first_line)]
    )
    second_line = " ".join(
        [generate_random_cyrillic_word(min_len=4, max_len=8) for _ in range(n_second_line)]
    )
    return first_line + "\n" + second_line


def generate_random_drawing_number() -> str:
    """Generate a random drawing number in the format 'PREFIX.NNNN.NN POSTFIX'.
    
    The format mimics real engineering drawing numbers:
    - PREFIX: 3-5 Cyrillic characters (mixed case)
    - NNNN: 3-4 digits
    - NN: 1 digit
    - POSTFIX: 1-2 Cyrillic characters
    
    Returns:
        str: A random drawing number string.
    
    Example:
        >>> num = generate_random_drawing_number()
        >>> '.' in num
        True
    """
    prefix = generate_random_cyrillic_word(min_len=3, max_len=5)
    first_nums = "".join(
        np.random.choice(DIGITS_LIST, size=int(np.random.randint(3, 5)))
    )
    second_nums = "".join(
        np.random.choice(DIGITS_LIST, size=int(np.random.randint(1, 2)))
    )
    postfix = generate_random_cyrillic_word(min_len=1, max_len=2)
    return f"{prefix}.{first_nums}.{second_nums} {postfix}"


def generate_random_sheet_number() -> str:
    """Generate a random sheet number in the format 'Лист N' or 'Лист-N'.
    
    Args:
        None
    
    Returns:
        str: A random sheet number string (e.g., "Лист 5" or "Лист-12").
    
    Example:
        >>> sheet = generate_random_sheet_number()
        >>> sheet.startswith("Лист")
        True
    """
    separator = str(np.random.choice([" ", "-"], p=[0.9, 0.1]))
    number = "".join(
        np.random.choice(DIGITS_LIST, size=int(np.random.randint(1, 3)))
    )
    return f"Лист{separator}{number}"


# ---------------------------------------------------------------------------
# Alphabet coverage
# ---------------------------------------------------------------------------


def ensure_alphabet_coverage(texts: list[str]) -> list[str]:
    """Ensure all required characters are present in the text pool.
    
    Checks if all characters in REQUIRED_ALPHABET appear at least once
    in the combined text. If any are missing, appends synthetic samples
    containing the missing characters.
    
    Args:
        texts: List of text strings to check and augment.
    
    Returns:
        list[str]: The original list with additional strings appended
            to cover any missing characters.
    
    Example:
        >>> texts = ["абв"]
        >>> texts = ensure_alphabet_coverage(texts)
        >>> "г" in "".join(texts)
        True
    """
    all_text = "".join(texts)
    covered = set(all_text)
    missing = REQUIRED_ALPHABET - covered

    if missing:
        logger.warning(f"Missing characters: {missing}")
        if texts:
            bases = np.random.choice(texts, size=len(missing))
        else:
            bases = ["" for _ in range(len(missing))]
        
        for char, base in zip(missing, bases):
            new_text = base + " " + char * int(np.random.randint(2, 5))
            texts.append(new_text.strip())
        logger.info(f"Added {len(missing)} strings for coverage")

    return texts


def print_char_distribution(texts: list[str], top_n: int = 10) -> None:
    """Print the character frequency distribution of the text pool.
    
    Args:
        texts: List of text strings to analyze.
        top_n: Number of most frequent characters to display.
    
    Example:
        >>> print_char_distribution(["ааа", "бб", "в"])
        Всего символов: 6
        ...
    """
    all_chars = "".join(texts)
    counter = Counter(all_chars)
    total = len(all_chars)

    print(f"   Total characters: {total}")
    print(f"   Unique characters: {len(counter)}")

    print(f"   Top-{top_n} most frequent:")
    for char, count in counter.most_common(top_n):
        pct = count / total * 100
        display = repr(char) if char in (" ", ".", "-") else char
        print(f"     '{display}': {count} ({pct:.1f}%)")


# ---------------------------------------------------------------------------
# Text pool generation
# ---------------------------------------------------------------------------


def build_text_pool(pool_size: int = 3000) -> list[str]:
    """Build a pool of unique text strings for dataset generation.
    
    Generates a mix of drawing numbers (50%), Cyrillic phrases (30%),
    and sheet numbers (15%), then ensures all required characters are covered.
    
    Args:
        pool_size: Target number of unique text strings to generate.
    
    Returns:
        list[str]: List of unique text strings, possibly augmented for
            alphabet coverage.
    
    Example:
        >>> pool = build_text_pool(pool_size=100)
        >>> len(pool) >= 100
        True
    """
    texts = set()

    for _ in range(int(pool_size * 0.5)):
        texts.add(generate_random_drawing_number())

    for _ in range(int(pool_size * 0.3)):
        texts.add(generate_random_cyrillic_phrase(1, 5))

    for _ in range(int(pool_size * 0.15)):
        texts.add(generate_random_sheet_number())

    texts_list = list(texts)
    texts_list = ensure_alphabet_coverage(texts_list)

    return texts_list


# ---------------------------------------------------------------------------
# Image generation
# ---------------------------------------------------------------------------


def _postprocess_crop(
    crop_bgr: np.ndarray,
    clip_limit: float = 2.0,
) -> Image.Image:
    """Apply preprocessing pipeline to a crop for OCR training.
    
    Pipeline:
    1. Convert to grayscale
    2. Median blur (kernel=7) for noise reduction
    3. CLAHE contrast enhancement
    4. Otsu binarization
    5. Convert back to RGB
    
    Args:
        crop_bgr: Input image in BGR format (from OpenCV).
        clip_limit: CLAHE clip limit for contrast enhancement.
    
    Returns:
        Image.Image: Preprocessed image in RGB format.
    
    Example:
        >>> img = _postprocess_crop(crop_bgr, clip_limit=2.0)
        >>> img.mode
        'RGB'
    """
    if len(crop_bgr.shape) == 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop_bgr.copy()

    gray = cv2.medianBlur(gray, 7)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(5, 5))
    enhanced = clahe.apply(gray)

    _, binary = cv2.threshold(enhanced, 15, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    
    return Image.fromarray(rgb)


def generate_multiline_image(
    text: str,
    font_path: str,
    font_size: int = 48,
    width: int = 1200,
    bg_color: str = "#ffffff",
    text_color: str = "#000000",
    line_spacing: int = 10,
) -> Image.Image:
    """Generate a multi-line text image using PIL.
    
    Renders text with newline characters as separate lines, centered
    horizontally. Used because TRDG does not support multi-line text.
    
    Args:
        text: Text string containing newline characters (\\n).
        font_path: Path to a TTF font file.
        font_size: Font size in points.
        width: Width of the output image in pixels.
        bg_color: Background color as hex string.
        text_color: Text color as hex string.
        line_spacing: Vertical spacing between lines in pixels.
    
    Returns:
        Image.Image: RGB image with the rendered text.
    
    Example:
        >>> img = generate_multiline_image("Line1\\nLine2", "font.ttf")
        >>> img.size[0]
        1200
    """
    lines = text.split('\n')
    
    font = ImageFont.truetype(font_path, font_size)
    
    # Compute height of each line
    line_heights = [font.getbbox(line)[3] - font.getbbox(line)[1] for line in lines]
    
    # Total height = sum of line heights + spacing + padding
    total_height = sum(line_heights) + line_spacing * (len(lines) - 1) + 20
    
    # Create image
    img = Image.new('RGB', (width, total_height), bg_color)
    draw = ImageDraw.Draw(img)
    
    # Render each line
    y = 10  # Top padding
    for line_idx, line in enumerate(lines):
        # Center text horizontally
        bbox = font.getbbox(line)
        text_width = bbox[2] - bbox[0]
        x = (width - text_width) // 2
        
        draw.text((x, y), line, fill=text_color, font=font)
        y += line_heights[line_idx] + line_spacing
    
    return img


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def generate_dataset(
    output_dir: str,
    fonts_dir: str,
    num_samples: int = 15000,
    pool_size: int = 5000,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
) -> None:
    """Generate a complete OCR dataset with train/val/test splits.
    
    Creates images using TRDG for single-line text and PIL for multi-line text.
    Labels are saved in JSONL format. Multi-line text is rendered with newlines
    but stored as single-line labels (with newlines replaced by spaces) to
    match the model's expected output format.
    
    Args:
        output_dir: Root directory for the dataset.
        fonts_dir: Directory containing TTF font files.
        num_samples: Total number of images to generate.
        pool_size: Number of unique text strings in the text pool.
        train_ratio: Fraction of samples for training (0.0 to 1.0).
        val_ratio: Fraction of samples for validation (0.0 to 1.0).
            Test ratio is implicitly 1.0 - train_ratio - val_ratio.
    
    Raises:
        FileNotFoundError: If fonts_dir does not exist.
    
    Example:
        >>> generate_dataset("data/ocr_dataset", "data/fonts", num_samples=1000)
    """
    output_path = Path(output_dir)
    fonts_path = Path(fonts_dir)

    train_img_dir = output_path / "train" / "images"
    val_img_dir = output_path / "val" / "images"
    test_img_dir = output_path / "test" / "images"

    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir.mkdir(parents=True, exist_ok=True)

    available_fonts = get_available_fonts(fonts_path)
    print(f" Available fonts: {len(available_fonts)}")
    for font in available_fonts:
        print(f"   - {Path(font).name}")

    print("\nBuilding text pool...")
    texts = build_text_pool(pool_size=min(pool_size, num_samples))
    print(f"   Text pool: {len(texts)} unique strings")
    print_char_distribution(texts)

    n_train = int(num_samples * train_ratio)
    n_val = int(num_samples * val_ratio)

    print(f"\nGenerating {num_samples} images...")
    print(f"   Train: {n_train} | Val: {n_val} | Test: {num_samples - n_train - n_val}")

    # Separate multi-line and single-line texts
    multiline_texts = [t for t in texts if '\n' in t]
    single_line_texts = [t for t in texts if '\n' not in t]
    
    num_multiline = len(multiline_texts)
    num_singleline = num_samples - num_multiline
    
    n_train_multiline = int(num_multiline * train_ratio)
    n_val_multiline = int(num_multiline * val_ratio)
    
    n_train_singleline = int(num_singleline * train_ratio)
    n_val_singleline = int(num_singleline * val_ratio)

    # Open JSONL files using context managers
    train_jsonl_path = output_path / "train" / "labels.jsonl"
    val_jsonl_path = output_path / "val" / "labels.jsonl"
    test_jsonl_path = output_path / "test" / "labels.jsonl"
    
    with open(train_jsonl_path, "w", encoding="utf-8") as train_jsonl, \
         open(val_jsonl_path, "w", encoding="utf-8") as val_jsonl, \
         open(test_jsonl_path, "w", encoding="utf-8") as test_jsonl:
        
        # 1. Generate multi-line images via PIL
        print(f"\nGenerating {num_multiline} multi-line images...")
        
        for idx, text in enumerate(multiline_texts):
            font_path = np.random.choice(available_fonts)
            
            # Generate via PIL
            img = generate_multiline_image(
                text=text,
                font_path=font_path,
                font_size=64,
                width=800,
            )
            
            # Replace newlines with spaces for the label
            # (model learns to output single-line text from multi-line images)
            label = text.replace("\n", " ").strip()
            
            img = img.resize((800, 250))
            img = _postprocess_crop(np.array(img))
            
            # Determine split
            if idx <= n_train_multiline:
                img_path = train_img_dir / f"{idx:06d}.jpg"
                train_jsonl.write(
                    json.dumps({"image": img_path.name, "text": label}, ensure_ascii=False) + "\n"
                )
            elif idx <= n_train_multiline + n_val_multiline:
                img_path = val_img_dir / f"{idx:06d}.jpg"
                val_jsonl.write(
                    json.dumps({"image": img_path.name, "text": label}, ensure_ascii=False) + "\n"
                )
            else:
                img_path = test_img_dir / f"{idx:06d}.jpg"
                test_jsonl.write(
                    json.dumps({"image": img_path.name, "text": label}, ensure_ascii=False) + "\n"
                )
            
            img.save(img_path, "JPEG", quality=95)
            
            if idx % 1000 == 0:
                print(f"   Generated: {idx}/{num_multiline} multi-line")

        # 2. Generate single-line images via TRDG
        print(f"\nGenerating {num_singleline} single-line images...")
        
        generator = GeneratorFromStrings(
            strings=[" " + el + " " for el in single_line_texts],
            count=num_singleline,
            language="ru",
            size=64,
            margins=[25, 10, 25, 10],
            fonts=available_fonts,
            background_type=1,
            fit=False,
            text_color="#000000"
        )
        
        for idx, (img, lbl) in enumerate(generator, start=num_multiline):
            if not isinstance(img, Image.Image):
                break
            
            lbl = lbl.replace("\t", " ").strip()
            img = img.resize((800, 250))
            img = _postprocess_crop(np.array(img))
            
            relative_idx = idx - num_multiline
            if relative_idx <= n_train_singleline:
                img_path = train_img_dir / f"{idx:06d}.jpg"
                train_jsonl.write(
                    json.dumps({"image": img_path.name, "text": lbl}, ensure_ascii=False) + "\n"
                )
            elif relative_idx <= n_train_singleline + n_val_singleline:
                img_path = val_img_dir / f"{idx:06d}.jpg"
                val_jsonl.write(
                    json.dumps({"image": img_path.name, "text": lbl}, ensure_ascii=False) + "\n"
                )
            else:
                img_path = test_img_dir / f"{idx:06d}.jpg"
                test_jsonl.write(
                    json.dumps({"image": img_path.name, "text": lbl}, ensure_ascii=False) + "\n"
                )
            
            img.save(img_path, "JPEG", quality=95)
            
            if idx % 2000 == 0:
                print(f"   Generated: {idx}/{num_samples}")

    print(f"\nDataset generated: {output_path.absolute()}\nFormat: JSONL")


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    """Entry point for the dataset generation CLI."""
    parser = argparse.ArgumentParser(description="Generate OCR dataset (JSONL)")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--fonts-dir",
        default=str(DEFAULT_FONTS_DIR),
        help=f"Fonts directory (default: {DEFAULT_FONTS_DIR})",
    )
    parser.add_argument("--num-samples", type=int, default=15000, help="Number of images")
    parser.add_argument("--pool-size", type=int, default=5000, help="Text pool size")
    parser.add_argument("--train-ratio", type=float, default=0.90, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    np.random.seed(args.seed)

    print("=" * 60)
    print("Synthetic OCR Dataset Generation")
    print("=" * 60)

    generate_dataset(
        output_dir=args.output_dir,
        fonts_dir=args.fonts_dir,
        num_samples=args.num_samples,
        pool_size=args.pool_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )


if __name__ == "__main__":
    main()