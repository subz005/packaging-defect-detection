import os
from collections import Counter
from pathlib import Path
import cv2

_COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\Public\Tesseract-OCR\tesseract.exe",
]

def _valid_decoded_value(value):
    value = (value or '').strip()
    if not value:
        return False
    # Avoid treating single printed words from labels as barcode/QR values.
    if value.lower() in {'package', 'label', 'product', 'barcode', 'qr'}:
        return False
    return True

def _add_unique(values, value):
    value = (value or '').strip()
    if _valid_decoded_value(value) and value not in values:
        values.append(value)

MAX_SIDE = 1600  # searching larger images takes many seconds and finds no more codes
SCALES = (1.0, 0.5, 2.0, 3.0)


def _variants(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    longest = max(gray.shape)
    if longest > MAX_SIDE:
        shrink = MAX_SIDE / longest
        gray = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        longest = MAX_SIDE
    for scale in SCALES:
        if longest * scale > MAX_SIDE:
            continue
        img = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        yield img
        yield cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        yield cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11)
        yield 255 - img


def _readers():
    """Pairs of a reader and how many variants must agree on a value before it is believed.

    zbar reads the most formats but needs a system library. OpenCV's readers always work, but its
    barcode reader sometimes makes up a number from a damaged code.
    """
    try:
        from pyzbar.pyzbar import decode
        yield lambda img: [code.data.decode('utf-8', errors='ignore') for code in decode(img)], 1
    except Exception:
        pass
    qr = cv2.QRCodeDetector()
    yield lambda img: qr.detectAndDecodeMulti(img)[1], 1
    bars = cv2.barcode.BarcodeDetector()
    yield lambda img: bars.detectAndDecodeWithType(img)[1], 2


def scan_barcode_qr(image):
    """Return the QR and barcode values found by the first reader that succeeds."""
    values = []
    if image is None:
        return values
    variants = list(_variants(image))
    for read, needed in _readers():
        seen = Counter()
        for img in variants:
            try:
                seen.update(set(read(img)))
            except cv2.error:
                continue
            for value, count in seen.items():
                if count >= needed:
                    _add_unique(values, value)
            if values:
                return values
    return values

def _configure_tesseract(pytesseract):
    custom = os.getenv('TESSERACT_CMD', '').strip().strip('"')
    candidates = [custom] if custom else []
    candidates.extend(_COMMON_TESSERACT_PATHS)
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return True, candidate
    return True, ''

def run_ocr(image):
    if image is None:
        return {"text": "", "available": False, "engine": "none"}
    try:
        import pytesseract
        _configure_tesseract(pytesseract)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape)==3 else image
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 7, 75, 75)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(gray, config=config)
        return {"text": " ".join(text.split())[:1000], "available": True, "engine": "tesseract"}
    except Exception:
        return {"text": "", "available": False, "engine": "none"}

def validate_label(image, expected_barcode="", expected_keywords=""):
    barcodes = scan_barcode_qr(image)
    ocr = run_ocr(image)
    ocr_text = ocr.get('text', '')
    issues = []
    if expected_barcode and expected_barcode not in barcodes:
        issues.append("Expected barcode/QR value not found")
    required = [k.strip() for k in (expected_keywords or '').split(',') if k.strip()]
    for kw in required:
        if not ocr_text or kw.lower() not in ocr_text.lower():
            issues.append(f"Required text missing: {kw}")
    return {
        "barcodes": barcodes,
        "ocr_text": ocr_text,
        "ocr_available": bool(ocr.get('available')),
        "ocr_engine": ocr.get('engine', 'none'),
        "issues": issues,
        "status": "PASS" if not issues else "FAIL"
    }
