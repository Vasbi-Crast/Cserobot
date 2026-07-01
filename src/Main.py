"""Entry point for the drawing attribution application.

Automates the extraction of metadata (drawing number, title, sheet) from 
scanned engineering drawings using YOLOv9 and TrOCR, and renames the files 
for electronic archiving.
"""

import sys
import importlib.util
import logging

# Configure basic logging for fatal errors
logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")

# Third-party dependencies required for the ML & GUI pipeline
REQUIRED_PACKAGES = [
    "ultralytics",
    "torch",
    "transformers",
    "cv2",
    "PIL",
    "customtkinter",
    "numpy",
    "pdf2image",
    "dotenv",
]


def check_dependencies() -> None:
    """Verifies that all required third-party packages are installed.
    
    Prints a helpful error message and exits if any package is missing,
    preventing obscure import errors later during ML model loading.
    
    Raises:
        SystemExit: If any required package is missing.
    """
    missing = [pkg for pkg in REQUIRED_PACKAGES if not importlib.util.find_spec(pkg)]
    
    if missing:
        print(f"Error: Missing required packages: {', '.join(missing)}")
        print("Please install them using: pip install -r requirements.txt")
        sys.exit(1)


# Run dependency check before importing heavy ML/GUI modules
check_dependencies()

from Tkinter_Graphics import __init__

if __name__ == '__main__':
    try:
        __init__()  # Launch GUI
    except Exception as e:
        logging.error(f"Fatal application error: {e}")
        input("Press Enter to exit...")