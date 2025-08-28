import sys, json, argparse
import fitz  # PyMuPDF
import easyocr
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Tuple

# ---------- utils ----------
def sort_reading_order(words: List[Tuple[List[List[float]], str, float]]) -> List:
    """
    EasyOCR returns list of (bbox, text, conf).
    Sort by top-left y then x so text reads roughly top->bottom, left->right.
    bbox format: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    """
    def key(item):
        bbox, text, conf = item
        # use average of top edge y, and average of left x
        top_y = (bbox[0][1] + bbox[1][1]) / 2.0
        left_x = (bbox[0][0] + bbox[3][0]) / 2.0
        return (round(top_y / 10) * 10, left_x)  # bucket y to reduce tiny noise
    return sorted(words, key=key)

def words_to_plain_text(words_block) -> str:
    # naive join; you can improve with line clustering later
    return " ".join([w[1] for w in words_block if w[1].strip()])

# ---------- pdf -> PIL images ----------
def pdf_to_images(pdf_path: str, dpi: int = 200, first: int = 1, last: int = None):
    doc = fitz.open(pdf_path)
    if last is None:
        last = len(doc)
    images = []
    for page_num in range(first-1, min(last, len(doc))):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    return images

# ---------- OCR ----------
def ocr_page(img: Image.Image, reader: easyocr.Reader):
    results = reader.readtext(np.array(img))  # [(bbox, text, conf), ...]
    results_sorted = sort_reading_order(results)
    words = [
        {"text": text, "confidence": float(conf),
         "bbox": [[float(x), float(y)] for x, y in bbox]}
        for bbox, text, conf in results_sorted
    ]
    plain = words_to_plain_text(results_sorted)
    return words, plain

def ocr_pdf(pdf_path: str, langs: List[str], dpi: int, first: int, last: int):
    reader = easyocr.Reader(langs, gpu=False)
    pages = pdf_to_images(pdf_path, dpi=dpi, first=first, last=last)

    all_pages = []
    for i, img in enumerate(pages, start=first):
        words, plain = ocr_page(img, reader)
        all_pages.append({"page": i, "count": len(words), "words": words, "plain_text": plain})

    return {"path": str(pdf_path), "pages": all_pages}

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="OCR a PDF using PyMuPDF + EasyOCR (no Poppler needed).")
    ap.add_argument("pdf_path", help="Path to the PDF")
    ap.add_argument("--langs", nargs="+", default=["en"], help="Language codes (e.g. en hi de).")
    ap.add_argument("--dpi", type=int, default=200, help="Render DPI for PDF pages.")
    ap.add_argument("--first", type=int, default=1, help="First page (1-based).")
    ap.add_argument("--last", type=int, default=None, help="Last page (inclusive).")
    ap.add_argument("--out", type=str, default=None, help="Save full JSON to this path.")
    ap.add_argument("--print-chars", type=int, default=0,
                    help="If >0, print only the first N chars of JSON to console.")
    args = ap.parse_args()

    p = Path(args.pdf_path)
    if not p.exists():
        print(f"❌ File not found: {p}")
        sys.exit(1)

    result = ocr_pdf(str(p), langs=args.langs, dpi=args.dpi, first=args.first, last=args.last)

    # Print to console (avoid flooding)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.print_chars and args.print_chars > 0:
        print(text[:args.print_chars])
        print(f"\n…(truncated, full JSON saved if --out was provided)")
    else:
        print(text)

    # Save to file if requested
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"✅ OCR results saved to {out_path}")

if __name__ == "__main__":
    main()
