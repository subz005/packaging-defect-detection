from pathlib import Path

import numpy as np

from app import detector
from app.tracker import DuplicateTracker

IMAGE = Path(__file__).resolve().parents[1] / 'Test Images' / 'Carton Box.png'


def test_uncertain_items_are_held_not_failed_or_passed():
    blank = np.zeros((120, 300, 3), np.uint8)
    badges = [detector.annotate(blank, [], status).tobytes() for status in ('PASS', 'REVIEW', 'FAIL')]
    assert len(set(badges)) == 3
    tracker = DuplicateTracker()
    for status in ('PASS', 'REVIEW', 'FAIL'):
        tracker.record_result(status)
    assert (tracker.total_count, tracker.pass_count, tracker.fail_count) == (3, 1, 1)


def test_one_uncertain_item_in_front_of_a_camera_is_queued_once(monkeypatch):
    uncertain = {'engine': 'local', 'defect_class': 'metal_defect', 'confidence': .2, 'bbox': [10, 10, 90, 90], 'status': 'REVIEW'}
    monkeypatch.setattr(detector, '_local_detect', lambda *a, **k: [dict(uncertain)])
    monkeypatch.setattr(detector, 'choose_engine', lambda *a: 'local')
    tracker = DuplicateTracker(ttl=60)
    logged = [detector.process_image(IMAGE, tracker=tracker)['logged_count'] for _ in range(3)]
    assert logged == [1, 0, 0]
