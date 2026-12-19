import time, math

class DuplicateTracker:
    """Simple centroid/cooldown tracker.

    total_count tracks camera inspection cycles/products scanned. defect_count tracks detected
    defect boxes after duplicate suppression. pass_count/fail_count support dashboard-style live QC.
    """
    def __init__(self, ttl=2.5, distance_threshold=85):
        self.ttl = float(ttl)
        self.distance_threshold = float(distance_threshold)
        self.memory = []
        self.total_count = 0
        self.defect_count = 0
        self.pass_count = 0
        self.fail_count = 0

    def reset(self):
        self.memory.clear()
        self.total_count = 0
        self.defect_count = 0
        self.pass_count = 0
        self.fail_count = 0

    def record_result(self, status="PASS", defect_qty=0):
        self.total_count += 1
        if str(status).upper() == "FAIL":
            self.fail_count += 1
            self.defect_count += max(int(defect_qty or 0), 1)
        elif str(status).upper() == "PASS":
            self.pass_count += 1

    def _clean(self):
        now = time.time()
        self.memory = [m for m in self.memory if now - m['ts'] <= self.ttl]

    def is_new(self, label, bbox):
        self._clean(); now = time.time()
        if not bbox:
            for m in self.memory:
                if m['label'] == label and m.get('bbox') is None:
                    m['ts'] = now
                    return False
            self.memory.append({'label': label, 'bbox': None, 'ts': now})
            return True
        x1,y1,x2,y2 = bbox
        cx, cy = (x1+x2)/2, (y1+y2)/2
        for m in self.memory:
            if m['label'] != label or not m.get('bbox'):
                continue
            a,b,c,d = m['bbox']; mcx, mcy = (a+c)/2, (b+d)/2
            if math.hypot(cx-mcx, cy-mcy) < self.distance_threshold:
                m['bbox'] = bbox; m['ts'] = now
                return False
        self.memory.append({'label': label, 'bbox': bbox, 'ts': now})
        return True

LIVE_TRACKER = DuplicateTracker()
