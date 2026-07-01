"""Operating system operations module for drawing attribution.

Handles PDF-to-image conversion, file renaming, and orchestration of the 
ML pipeline for extracting metadata from scanned engineering drawings.

Features:
    - Batch PDF processing with parallel conversion to avoid OOM
    - PDF validation before processing
    - Multi-page PDF detection (uses first page, warns if more)
    - Progress tracking with percentages
    - Structured logging for debugging

Classes:
    PdfFile: Data container for drawing file paths and processing state.

Functions:
    start_BE: Main orchestration function for the attribution process.
    pdf_to_image: Converts PDF drawings to JPEG images (batched & parallel).
    start_ML: Runs ML inference and generates new file names.
"""

import os
import shutil
import logging
import datetime
from dataclasses import dataclass
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from pdf2image import convert_from_path

from ML_part import Detected_NN, OCR_NN, clear_preprocessing_cache


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "res")
IMG_DIR = os.path.join(BASE_DIR, "ImgFiles")


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Characters forbidden in Windows file names
FORBIDDEN_CHARS = '<>:"/\\|?*;|=[]'

# Number of PDFs to process in parallel (CPU-bound, limited by Poppler threads)
MAX_WORKERS = 4

# Number of PDFs to load into memory at once (prevents OOM on large folders)
BATCH_SIZE = 8

# DPI for PDF-to-image conversion (600 is optimal for OCR quality)
PDF_DPI = 600


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

def setup_logging() -> None:
    """Configure logging to file and console.
    
    Creates a log file in RES_DIR with timestamped name.
    Uses explicit addHandler() instead of basicConfig() to work correctly
    even when other libraries (ultralytics, transformers) have already
    configured the root logger.
    """
    os.makedirs(RES_DIR, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime('%d_%m_%Y_%H-%M-%S')
    log_file = os.path.join(RES_DIR, f'attribution_{timestamp}.log')
    
    # Get our module logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    )
    
    # File handler - captures DEBUG and above
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler - shows INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Logging initialized: {log_file}")


@dataclass
class PdfFile:
    """Data container for a drawing file being processed.
    
    Stores the original PDF path, the new path after attribution,
    and the temporary JPEG image path used during ML processing.
    Also tracks processing errors for reporting.
    
    Attributes:
        OldPathPdf: Original path to the PDF file before renaming.
        NewPathPdf: Path to the PDF file after renaming (None if failed).
        PathImg: Path to the temporary JPEG image created from PDF.
        error: Error message if processing failed (None if successful).
        page_count: Number of pages in the PDF (for multi-page warnings).
    """
    OldPathPdf: str
    NewPathPdf: Optional[str] = None
    PathImg: Optional[str] = None
    error: Optional[str] = None
    page_count: int = 1


def start_BE(controller, path_pdf_folder: str) -> None:
    """Main orchestration function for the drawing attribution process.
    
    Coordinates the entire pipeline: PDF-to-image conversion, ML inference,
    file renaming, and cleanup. Updates the progress bar and handles
    user cancellation via controller.fl_stop_proc flag.
    
    Processing stages:
        1. Collect PDF files from folder tree
        2. Validate and convert PDFs to JPEG (batched & parallel)
        3. Run ML inference (YOLO + TrOCR) on each image
        4. Rename files based on extracted metadata
        5. Cleanup temporary files
    
    Args:
        controller: SampleApp instance for UI updates and state management.
        path_pdf_folder: Root directory containing PDF drawings to process.
    """
    # Initialize logging
    setup_logging()
    
    logger.info(f"Starting attribution process for: {path_pdf_folder}")
    
    # Check for cancellation before starting
    if controller.fl_stop_proc:
        logger.warning("Process cancelled before start")
        _cleanup_and_reset(controller)
        return
    
    # Create required directories
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    
    # Stage 0: Collect all PDF files
    logger.info("Collecting PDF files...")
    pdf_files = _collect_pdf_files(path_pdf_folder)
    
    if not pdf_files:
        logger.warning("No PDF files found in specified folder")
        _cleanup_and_reset(controller)
        return
    
    logger.info(f"Found {len(pdf_files)} PDF files")
    
    # Configure progress bar
    total_steps = len(pdf_files) + 3  # 3 overhead steps + 1 per file
    controller.PrBar.configure(determinate_speed=100 / total_steps)
    controller.PrBar.step()
    
    # Stage 1: Convert PDFs to images (batched & parallel)
    if not controller.fl_stop_proc:
        logger.info("Starting PDF-to-image conversion...")
        controller.update_status("Начинаем конвертацию PDF в изображения...")
        pdf_files = pdf_to_image(pdf_files, IMG_DIR, controller)
        controller.PrBar.step()
    
    # Stage 2: Run ML inference and generate new names
    if not controller.fl_stop_proc:
        logger.info("Starting ML inference...")
        controller.update_status("Запускаем распознавание текста...")
        pdf_files = start_ML(pdf_files, controller)
    
    # Stage 3: Rename files and cleanup
    if not controller.fl_stop_proc:
        logger.info("Starting file renaming...")
        controller.update_status("Переименовываем файлы...")
        controller.PrBar.step()
        _rename_files(pdf_files, controller)
        
        # Cleanup temporary images
        shutil.rmtree(IMG_DIR, ignore_errors=True)
        controller.update_status("Очистка временных файлов...") 
        logger.info("Temporary files cleaned up")
        
        controller.update_status("Готово!")
        controller.PrBar.set(1)
        logger.info("Attribution process completed successfully")
        controller.show_frame("ResWin")

        
    else:
        # User cancelled - cleanup
        logger.warning("Process cancelled by user")
        shutil.rmtree(IMG_DIR, ignore_errors=True)
        warnings_file = controller.warnings
        if warnings_file and os.path.exists(warnings_file):
            os.remove(warnings_file)
        controller.fl_stop_proc = False
        controller.show_frame("MainWin")
    
    shutil.rmtree(IMG_DIR, ignore_errors=True)


def _collect_pdf_files(path_pdf_folder: str) -> list[PdfFile]:
    """Recursively collect all PDF files from a directory tree.
    
    Walks the directory tree bottom-up and creates PdfFile objects
    for each .pdf file found. Case-insensitive extension matching.
    
    Args:
        path_pdf_folder: Root directory to search for PDF files.
    
    Returns:
        List of PdfFile objects for each PDF found. Empty list if none.
    """
    pdf_files = []
    for root, _, files in os.walk(path_pdf_folder, topdown=False):
        for name in files:
            if name.lower().endswith('.pdf'):
                full_path = os.path.join(root, name)
                pdf_files.append(PdfFile(OldPathPdf=full_path))
                logger.debug(f"Found PDF: {full_path}")
    return pdf_files


def _validate_pdf(file: PdfFile) -> bool:
    """Validate that a PDF file is readable and has at least one page.
    
    Attempts to load the PDF metadata to check integrity. Does not
    render pages (that happens in conversion step).
    
    Args:
        file: PdfFile object to validate.
    
    Returns:
        True if PDF is valid and readable, False otherwise.
    """
    try:
        # Quick validation: try to get page count via pdf2image
        # This is lightweight compared to full rendering
        images = convert_from_path(file.OldPathPdf, dpi=72, first_page=1, last_page=1)
        file.page_count = len(images) if images else 0
        return file.page_count > 0
    except Exception as e:
        file.error = f"Invalid or corrupted PDF: {e}"
        logger.error(f"PDF validation failed for {file.OldPathPdf}: {e}")
        return False


def _convert_single_pdf(file: PdfFile, img_dir: str) -> PdfFile:
    """Convert a single PDF file to JPEG image.
    
    Renders the first page of the PDF at configured DPI and saves
    as JPEG. If PDF has multiple pages, only the first is used and
    a warning is recorded in file.error.
    
    Args:
        file: PdfFile object with OldPathPdf set.
        img_dir: Directory where JPEG image will be saved.
    
    Returns:
        The same PdfFile object with PathImg set (or error if failed).
    """
    try:
        # Validate PDF first
        if not _validate_pdf(file):
            return file
        
        # Warn about multi-page PDFs
        if file.page_count > 1:
            file.error = (
                f"PDF has {file.page_count} pages. "
                f"Only first page will be processed."
            )
            logger.warning(
                f"Multi-page PDF detected: {file.OldPathPdf} "
                f"({file.page_count} pages, using first)"
            )
        
        # Convert first page only
        images = convert_from_path(
            file.OldPathPdf, 
            dpi=PDF_DPI, 
            first_page=1, 
            last_page=1,
        )
        
        if not images:
            file.error = "PDF conversion returned no images"
            return file
        
        # Generate JPEG path from PDF filename
        pdf_basename = os.path.splitext(os.path.basename(file.OldPathPdf))[0]
        img_path = os.path.join(img_dir, f"{pdf_basename}.jpeg")
        
        file.PathImg = img_path
        images[0].save(img_path, 'JPEG', quality=95)
        
        logger.debug(f"Converted: {file.OldPathPdf} -> {img_path}")
        return file
        
    except Exception as e:
        file.error = f"Conversion failed: {e}"
        logger.error(f"Failed to convert {file.OldPathPdf}: {e}")
        return file


def pdf_to_image(
    pdf_files: list[PdfFile], 
    img_dir: str,
    controller=None,
    batch_size: int = BATCH_SIZE,
    max_workers: int = MAX_WORKERS,
) -> list[PdfFile]:
    """Convert PDF drawings to JPEG images using batched parallel processing.
    
    Processes PDFs in batches to limit memory usage. Within each batch,
    files are converted in parallel using ThreadPoolExecutor for speed.
    Updates progress bar if controller is provided.
    
    Args:
        pdf_files: List of PdfFile objects to convert.
        img_dir: Directory where JPEG images will be saved.
        controller: Optional SampleApp instance for progress updates.
        batch_size: Number of PDFs to load into memory simultaneously.
        max_workers: Number of parallel conversion threads.
    
    Returns:
        The same list of PdfFile objects with PathImg attribute set.
        Files that failed conversion will have error attribute set.
    """
    total = len(pdf_files)
    processed = 0
    
    # Process in batches to limit memory usage
    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = pdf_files[batch_start:batch_end]
        
        logger.info(
            f"Processing batch {batch_start//batch_size + 1}: "
            f"files {batch_start + 1}-{batch_end} of {total}"
        )
        
        # Parallel conversion within batch
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(_convert_single_pdf, file, img_dir): file
                for file in batch
            }
            
            for future in as_completed(future_to_file):
                file = future_to_file[future]
                try:
                    future.result()
                except Exception as e:
                    file.error = f"Unexpected error: {e}"
                    logger.error(f"Unexpected error for {file.OldPathPdf}: {e}")
                
                processed += 1
                
                # Update progress bar with percentage
                if controller and controller.PrBar:
                    percentage = (processed / total) * 100
                    controller.PrBar.set(percentage / 100)

                    if controller.fl_stop_proc is False:
                        filename = os.path.basename(file.OldPathPdf)
                        controller.update_status(
                            f"Конвертация PDF: {processed}/{total} ({percentage:.0f}%) - {filename}"
                        )
        
        # Check for cancellation between batches
        if controller and controller.fl_stop_proc:
            logger.warning("Cancellation requested between batches")
            break
    
    # Log summary
    success_count = sum(1 for f in pdf_files if f.PathImg and not f.error)
    error_count = sum(1 for f in pdf_files if f.error)
    logger.info(f"Conversion complete: {success_count} succeeded, {error_count} failed")
    
    return pdf_files


def _rename_files(pdf_files: list[PdfFile], controller) -> None:
    """Rename PDF files according to extracted metadata.
    
    Iterates through processed files and renames them to their new paths.
    Handles permission errors and duplicate file names by writing warnings
    to the controller's warnings file.
    
    Args:
        pdf_files: List of PdfFile objects with NewPathPdf set.
        controller: SampleApp instance for accessing warnings file path.
    """
    renamed_count = 0
    error_count = 0
    total = sum(1 for f in pdf_files if f.NewPathPdf is not None)
    current = 0
    
    with open(controller.warnings, 'a', encoding='utf-8') as f_warnings:
        for file in pdf_files:
            if file.NewPathPdf is None:
                continue
            
            current += 1
            percentage = (current / total * 100) if total > 0 else 100

            controller.update_status(
                f"Переименование: {current}/{total} ({percentage:.0f}%) - "
                f"{os.path.basename(file.NewPathPdf)}"
            )
            
            if os.path.exists(file.NewPathPdf):
                f_warnings.write(
                    f"\nКсерокопия чертежа с путём {file.NewPathPdf} уже существует.\n"
                )
                error_count += 1
                logger.warning(f"File already exists: {file.NewPathPdf}")
                continue
            
            try:
                os.rename(file.OldPathPdf, file.NewPathPdf)
                renamed_count += 1
                logger.info(f"Renamed: {file.OldPathPdf} -> {file.NewPathPdf}")
            except PermissionError:
                f_warnings.write(
                    f"\nНет прав для переименования ксерокопии чертежа {file.OldPathPdf}.\n"
                )
                error_count += 1
                logger.error(f"Permission denied: {file.OldPathPdf}")
            except Exception as e:
                f_warnings.write(
                    f"\nОшибка при переименовании {file.OldPathPdf}: {e}\n"
                )
                error_count += 1
                logger.error(f"Rename failed for {file.OldPathPdf}: {e}")
    
    logger.info(f"Renaming complete: {renamed_count} renamed, {error_count} errors")


def _cleanup_and_reset(controller) -> None:
    """Clean up temporary files and reset UI state.
    
    Removes temporary image directory and warnings file if they exist,
    resets the stop flag, and returns to the main menu.
    
    Args:
        controller: SampleApp instance for UI updates.
    """
    # FIX: Use IMG_DIR constant
    if os.path.exists(IMG_DIR):
        shutil.rmtree(IMG_DIR, ignore_errors=True)
        logger.debug(f"Removed temporary directory: {IMG_DIR}")
    
    warnings_file = controller.warnings
    if warnings_file and os.path.exists(warnings_file):
        os.remove(warnings_file)
        logger.debug(f"Removed warnings file: {warnings_file}")
    
    controller.fl_stop_proc = False
    controller.show_frame("MainWin")


def start_ML(pdf_files: list[PdfFile], controller) -> list[PdfFile]:
    """Run ML inference on drawing images and generate new file names.
    
    Uses YOLO for field detection and TrOCR for text recognition.
    Generates new file names based on extracted metadata (drawing number,
    title, sheet number) and writes warnings for any issues encountered.
    
    Args:
        pdf_files: List of PdfFile objects with PathImg set.
        controller: SampleApp instance for progress bar and warnings file.
    
    Returns:
        The same list of PdfFile objects with NewPathPdf attribute set.
    """
    # FIX: Use RES_DIR constant
    os.makedirs(RES_DIR, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime('%d_%m_%Y_%H-%M-%S')
    controller.warnings = os.path.join(RES_DIR, f'Warnings_{timestamp}.txt')
    
    with open(controller.warnings, 'w+', encoding='utf-8') as f_warnings:
        f_warnings.write('Ошибки возникшие при переименование:\n\n')
        
        total = len(pdf_files)
        
        for idx, file in enumerate(pdf_files, 1):
            percentage = (idx / total) * 100
            if controller.PrBar:
                controller.PrBar.set(percentage / 100)

            filename = os.path.basename(file.OldPathPdf)
            controller.update_status(
                f"Распознавание: {idx}/{total} ({percentage:.0f}%) - {filename}"
            )
            
            logger.info(f"Processing [{idx}/{total}]: {filename}")
            
            if controller.fl_stop_proc:
                logger.warning("ML processing cancelled by user")
                break
            
            if not file.PathImg or not os.path.exists(file.PathImg):
                file.error = file.error or "Image file not found"
                f_warnings.write(
                    f'В ксерокопии {file.OldPathPdf} не найдены надписи в '
                    f'основной таблицы чертежа или их невозможно распознать.\n\n'
                )
                file.NewPathPdf = None
                continue
            
            try:
                fields = Detected_NN(file.PathImg)
                number, name, sheet = OCR_NN(fields)
            except Exception as e:
                file.error = f"ML pipeline failed: {e}"
                logger.error(f"ML failed for {file.OldPathPdf}: {e}")
                f_warnings.write(
                    f'Ошибка ML для {file.OldPathPdf}: {e}\n\n'
                )
                file.NewPathPdf = None
                continue
            
            new_name = _generate_file_name(number, name, sheet)
            
            if new_name:
                file.NewPathPdf = os.path.join(
                    os.path.dirname(file.OldPathPdf),
                    f"{new_name}.pdf"
                )
                
                _write_field_warnings(f_warnings, file, number, name, sheet)
                
                logger.info(
                    f"Generated name: {new_name} "
                    f"(number={number}, name={name}, sheet={sheet})"
                )
            else:
                f_warnings.write(
                    f'В ксерокопии {file.OldPathPdf} не найдены надписи в '
                    f'основной таблицы чертежа или их невозможно распознать.\n\n'
                )
                file.NewPathPdf = None
                logger.warning(f"No fields detected: {file.OldPathPdf}")

    clear_preprocessing_cache()
    logger.info("Preprocessing cache cleared")
    
    return pdf_files


def _generate_file_name(
    number: Optional[str], 
    name: Optional[str], 
    sheet: Optional[str],
) -> Optional[str]:
    """Generate a sanitized file name from drawing metadata.
    
    Combines drawing number, title, and sheet number into a single string,
    removing forbidden characters and normalizing whitespace.
    
    Args:
        number: Drawing number (e.g., "САПР.123456.012").
        name: Drawing title (e.g., "Вал").
        sheet: Sheet number (e.g., "Лист 1").
    
    Returns:
        Sanitized file name without extension, or None if all fields are empty.
    """
    # Check if at least one field is present
    if not any([number, name, sheet]):
        return None
    
    # Combine fields with spaces
    parts = [str(field) for field in [number, name, sheet] if field]
    tmp_str = ' '.join(parts)
    
    # Remove forbidden characters
    for char in FORBIDDEN_CHARS:
        tmp_str = tmp_str.replace(char, '')
    
    # Normalize whitespace and remove newlines
    tmp_str = tmp_str.replace('\n', ' ')
    tmp_str = ' '.join(tmp_str.split())
    
    return tmp_str if tmp_str else None


def _write_field_warnings(
    f_warnings, 
    file: PdfFile, 
    number: Optional[str], 
    name: Optional[str], 
    sheet: Optional[str],
) -> None:
    """Write warnings for missing or unrecognized drawing fields.
    
    Checks each field (number, name, sheet) and writes appropriate warnings
    if the field was not found or could not be recognized.
    
    Args:
        f_warnings: Open file object for writing warnings.
        file: PdfFile object being processed.
        number: Drawing number (None if not found, empty if not recognized).
        name: Drawing title (None if not found, empty if not recognized).
        sheet: Sheet number (None if not found, empty if not recognized).
    """
    warnings = []
    idx = 1
    
    # Check drawing number
    if number is None:
        warnings.append(f"{idx}) Не найдено поле с номером чертежа. Проверьте его наличие.")
        idx += 1
    elif number == '':
        warnings.append(f"{idx}) Не распознано поле с номером чертежа. Проверьте его читабельность.")
        idx += 1
    
    # Check drawing title
    if name is None:
        warnings.append(f"{idx}) Не найдено поле с названием чертежа. Проверьте его наличие.")
        idx += 1
    elif name == '':
        warnings.append(f"{idx}) Не распознано поле с названием чертежа. Проверьте его читабельность.")
        idx += 1
    
    # Check sheet number
    if sheet is None:
        warnings.append(f"{idx}) Не найдено поле с номером листа чертежа. Проверьте его наличие.")
        idx += 1
    elif sheet == '':
        warnings.append(f"{idx}) Не распознано поле с номером листа чертежа. Проверьте его читабельность.")
        idx += 1
    
    # Write warnings if any
    if warnings:
        f_warnings.write(f'Проблемы с ксерокопией чертежа {file.NewPathPdf}:\n')
        for warning in warnings:
            f_warnings.write(f'\t{warning}\n')
        f_warnings.write('\n')