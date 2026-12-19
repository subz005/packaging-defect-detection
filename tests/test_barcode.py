import time
from pathlib import Path

import cv2
import numpy as np

from app.detector import read_image
from app.ocr_barcode import scan_barcode_qr, validate_label

PHOTO = Path(__file__).resolve().parents[1] / 'Test Images' / 'Carton Box.png'
EAN_13 = '4006381333931'
EAN_13_BARS = '10100011010100111010111101111010001001011001101010100001010000101000010111010010000101100110101'


def photo_with(code):
    photo = cv2.resize(read_image(PHOTO), (440, 440))
    height, width = code.shape
    photo[200:200 + height, 100:100 + width] = code[..., None]
    return photo


def test_reads_a_qr_code():
    code = cv2.copyMakeBorder(cv2.QRCodeEncoder.create().encode('BATCH-42'), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    photo = photo_with(cv2.resize(code, (110, 110), interpolation=cv2.INTER_NEAREST))
    assert scan_barcode_qr(photo) == ['BATCH-42']
    assert validate_label(photo, expected_barcode='BATCH-42')['issues'] == []
    assert validate_label(photo, expected_barcode='BATCH-43')['issues']


def test_reads_a_product_barcode():
    bars = np.array([0 if bar == '1' else 255 for bar in EAN_13_BARS], np.uint8)
    code = cv2.copyMakeBorder(np.tile(bars, (50, 1)), 0, 0, 10, 10, cv2.BORDER_CONSTANT, value=255)
    photo = photo_with(cv2.resize(code, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    assert scan_barcode_qr(photo) == [EAN_13]


def test_an_unreadable_barcode_is_not_made_up():
    """The printed codes in this photo are too worn to read. Single variants of it decode to wrong numbers."""
    for size in ((4000, 3000), (640, 480)):
        assert set(scan_barcode_qr(cv2.resize(read_image(PHOTO), size))) <= {'123456789012'}


def test_a_large_photo_is_searched_quickly():
    started = time.perf_counter()
    scan_barcode_qr(cv2.resize(read_image(PHOTO), (4000, 3000)))
    assert time.perf_counter() - started < 15
