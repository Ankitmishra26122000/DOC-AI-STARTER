# Doc AI Starter (Step 1: OCR on Images)

This is a minimal starter to get your environment working and run OCR on an image.

## Quick Start (Windows / macOS / Linux)

1) Open a terminal in this folder.
2) Create a virtual environment:
   - Windows PowerShell:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate
     ```
   - macOS/Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3) Upgrade pip and install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4) Run OCR on the sample image:
   ```bash
   python src/ocr_image_basic.py data/samples/sample_invoice_1.png
   ```

Expected: It prints the first ~10 text snippets it reads with confidence scores and a total count.

> Note: The first run will download OCR model weights; it may take a little while.