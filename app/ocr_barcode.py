import os
from pathlib import Path
import cv2
import numpy as np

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

def _variants(image):
    if image is None:
        return []
    variants = []
    base = image.copy()
    variants.append(base)
    for scale in [0.5, 1.5, 2.0, 3.0, 4.0]:
        try:
            resized = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            variants.append(resized)
        except Exception:
            pass
    out = []
    for img in variants:
        out.append(img)
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            out.append(gray)
            out.append(cv2.equalizeHist(gray))
            th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            out.append(th)
            out.append(255 - th)
            ad = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,11)
            out.append(ad)
        except Exception:
            pass
    return out

def scan_barcode_qr(image):
    """Return decoded QR/barcode values using multiple readers and preprocessing variants."""
    values = []
    if image is None:
        return values

    # pyzbar reads many barcode formats when the zbar runtime is installed.
    try:
        from pyzbar.pyzbar import decode
        for img in _variants(image):
            for code in decode(img):
                try:
                    val = code.data.decode('utf-8', errors='ignore')
                except Exception:
                    val = str(code.data)
                _add_unique(values, val)
            if values:
                break
    except Exception:
        pass

    # OpenCV QR detection. detectAndDecodeMulti is helpful for larger package photos.
    try:
        qr = cv2.QRCodeDetector()
        for img in _variants(image):
            try:
                ok, decoded_info, points, _ = qr.detectAndDecodeMulti(img)
                if ok and decoded_info:
                    for val in decoded_info:
                        _add_unique(values, val)
            except Exception:
                pass
            try:
                val, pts, _ = qr.detectAndDecode(img)
                _add_unique(values, val)
            except Exception:
                pass
            if values:
                break
    except Exception:
        pass

    # OpenCV barcode detector can read some barcodes. It is used after QR readers and filtered.
    try:
        bd = cv2.barcode.BarcodeDetector()
        for img in _variants(image):
            ok, decoded_info, decoded_type, points = bd.detectAndDecode(img)
            if ok and decoded_info:
                for val in decoded_info:
                    _add_unique(values, val)
            if values:
                break
    except Exception:
        pass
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
