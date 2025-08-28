import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import easyocr

def ocr_image(path: str, lang_list=None, detail_limit=10):
    if lang_list is None:
        lang_list = ['en']
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    img = Image.open(p).convert("RGB")
    reader = easyocr.Reader(lang_list, gpu=False)  # set gpu=True if you have a GPU
    results = reader.readtext(np.array(img))  # each item: [bbox, text, confidence]

    items = []
    for bbox, text, conf in results[:detail_limit]:
        items.append({
            "text": text,
            "confidence": float(conf),
            "bbox": [[float(x), float(y)] for x, y in bbox]
        })

    out = {
        "path": str(p),
        "sampled_results": items,
        "total_detections": len(results)
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ocr_image_basic.py <image_path>")
        sys.exit(1)
    ocr_image(sys.argv[1])