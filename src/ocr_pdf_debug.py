import sys, json, argparse
import fitz
import easyocr
import numpy as np
from PIL import Image
from pathlib import Path

def pdf_to_images(pdf_path, dpi=200, first=1, last=None):
    doc = fitz.open(pdf_path)
    if last is None:
        last = len(doc)
    images = []
    for p in range(first-1, min(last, len(doc))):
        page = doc[p]
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    return images, len(doc)

def ocr_page(img, reader):
    results = reader.readtext(np.array(img))
    words = [
        {"text": text, "confidence": float(conf),
         "bbox": [[float(x), float(y)] for x, y in bbox]}
        for bbox, text, conf in results
    ]
    return words

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default="outputs/ocr_debug.json")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--langs", nargs="+", default=["en"])
    args = ap.parse_args()

    p = Path(args.pdf_path)
    if not p.exists():
        print(f"❌ File not found: {p}")
        sys.exit(1)

    print(f"📄 Loading PDF: {p}")
    images, total_pages = pdf_to_images(str(p), dpi=args.dpi, first=args.first, last=args.last)
    print(f"✅ PDF opened. Total pages in file: {total_pages}. Rendering pages {args.first}..{args.last or total_pages} at {args.dpi} DPI.")

    reader = easyocr.Reader(args.langs, gpu=False)
    all_pages = []

    if not images:
        print("⚠️ No pages rendered (check page range).")
    else:
        for idx, img in enumerate(images, start=args.first):
            words = ocr_page(img, reader)
            all_pages.append({"page": idx, "count": len(words), "words": words})
            # Print summary of first 5 detected texts
            sample_texts = [w["text"] for w in words[:5]]
            print(f"   • Page {idx}: {len(words)} items. Sample: {sample_texts}")

    result = {"path": str(p), "pages": all_pages}

    # Always save JSON
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved JSON to: {out_path}")

if __name__ == "__main__":
    main()
