import argparse
import time
from datetime import datetime
from pathlib import Path
import uuid

import cv2
from ultralytics import YOLO

from db import init_db, log_detection
from config import DEFAULT_COSTS, calculate_loss, find_model_path, info_for_class

CAPTURES_DIR = Path("captures")
CAPTURES_DIR.mkdir(exist_ok=True)


def parse_source(source: str):
    try:
        return int(source)
    except (TypeError, ValueError):
        return source


def draw(frame, x1, y1, x2, y2, label, severity):
    color = (0, 0, 255) if severity in {"major", "critical"} else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)


def main():
    parser = argparse.ArgumentParser(description="Live/recorded video packaging QC monitor")
    parser.add_argument("--source", default="0", help="Camera index, video path, or phone/IP camera URL")
    parser.add_argument("--model", default=str(find_model_path()), help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--product", default="Unknown Product", help="Product type hint for legacy classes")
    parser.add_argument("--log-every", type=int, default=20, help="Log detections every N frames to avoid duplicate DB entries")
    args = parser.parse_args()

    init_db()
    model = YOLO(args.model)
    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    prev_t = time.time()
    fps = 0.0
    frame_no = 0
    batch_id = f"LIVE-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_no += 1
        results = model.predict(frame, conf=args.conf, verbose=False)
        r = results[0]
        pass_fail = "PASS"
        rows_for_frame = []

        if r.boxes is not None and len(r.boxes) > 0:
            pass_fail = "FAIL"
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names.get(cls_id, str(cls_id)) if isinstance(model.names, dict) else str(model.names[cls_id])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                info = info_for_class(cls_name, args.product)
                label = f"{info['product_type']} | {info['defect_type']} | {conf:.2f}"
                draw(frame, x1, y1, x2, y2, label, info["severity"])
                rows_for_frame.append((info, cls_name, conf))

        if rows_for_frame and frame_no % max(args.log_every, 1) == 0:
            ts = datetime.now().isoformat(timespec="seconds")
            snapshot_path = str(CAPTURES_DIR / f"live_{ts.replace(':','-')}_{uuid.uuid4().hex[:6]}.jpg")
            cv2.imwrite(snapshot_path, frame)
            for info, cls_name, conf in rows_for_frame:
                loss = calculate_loss(quantity=1, **DEFAULT_COSTS)
                log_detection(
                    ts, info["defect_type"], conf, info["severity"], snapshot_path,
                    product_type=info["product_type"], defect_class=info["class_name"],
                    quantity=1, source_type="live_camera", costs=loss,
                    recommendation=info["recommendation"], batch_id=batch_id,
                )

        now = time.time()
        dt = now - prev_t
        prev_t = now
        fps = 1.0 / dt if dt > 0 else fps
        cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"STATUS: {pass_fail}", (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if pass_fail == "FAIL" else (0, 200, 0), 2)
        cv2.imshow("Packaging QC Live Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
