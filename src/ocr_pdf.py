import sys, json
from pathlib import Path
from pdf2image import convert_from_path
import easyocr
import numpy as np

def ocr_page(img, reader):
    results = reader.readtext(np.array(img))
    return [
        {"text": text, "confidence": float(conf), "bbox": [[float(x), float(y)] for x, y in bbox]}
        for bbox, text, conf in results
    ]

def ocr_pdf(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    reader = easyocr.Reader(['en'], gpu=False)
    pages = convert_from_path(str(p), dpi=200)

    all_pages = []
    for i, img in enumerate(pages, start=1):
        words = ocr_page(img, reader)
        all_pages.append({"page": i, "words": words, "count": len(words)})

    return {"path": str(p), "pages": all_pages}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ocr_pdf.py <pdf_path>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    result = ocr_pdf(pdf_path)
    # Print first 2000 chars so terminal doesn't explode
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2000])
