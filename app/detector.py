import base64, time, uuid
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from .config import (find_model_path, info_for_class, calculate_loss, OUTPUT_DIR, CAPTURE_DIR, PROJECT_ROOT,
                     ROBOFLOW_API_KEY, ROBOFLOW_MODEL_ID, ROBOFLOW_API_URL, choose_engine,
                     threshold_for_class, class_confidence_thresholds, UNKNOWN_CONFIDENCE_FLOOR)
from .db import log_detection, generate_batch_id
from .ocr_barcode import validate_label
from .advanced_features import add_review_item, record_conveyor_decision, audit
from .alerts import send_critical_alert
from .llm_agent import generate_executive_summary

_LOCAL_MODEL = None
_ROBOFLOW_CLIENT = None

def _timestamp_name(prefix="scan", suffix=".jpg"):
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:6]}{suffix}"

def get_local_model():
    """Load and cache the production model with a clear, recoverable error."""
    global _LOCAL_MODEL
    if _LOCAL_MODEL is None:
        model_path = Path(find_model_path())
        if not model_path.exists():
            raise RuntimeError(
                f"Packaging model is missing at {model_path}. Restore models/best.pt or set PACKAGING_QC_MODEL."
            )
        try:
            from ultralytics import YOLO
            _LOCAL_MODEL = YOLO(str(model_path))
        except Exception as exc:
            raise RuntimeError(f"Packaging model could not be loaded: {exc}") from exc
    return _LOCAL_MODEL

def reset_local_model():
    global _LOCAL_MODEL
    _LOCAL_MODEL = None

def model_health(load_model=False):
    model_path = Path(find_model_path())
    payload = {
        "status": "ok" if model_path.exists() else "degraded",
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
        "model_loaded": _LOCAL_MODEL is not None,
        "thresholds": class_confidence_thresholds(),
    }
    if load_model and model_path.exists():
        try:
            model = get_local_model()
            payload["model_loaded"] = True
            payload["classes"] = getattr(model, "names", {})
        except Exception as exc:
            payload["status"] = "error"
            payload["error"] = str(exc)
    return payload

def get_roboflow_client():
    """Optional SDK client. The application does not depend on inference_sdk.
    If the SDK is not installed, the REST fallback inside _roboflow_detect is used.
    """
    global _ROBOFLOW_CLIENT
    if not ROBOFLOW_API_KEY:
        return None
    if _ROBOFLOW_CLIENT is None:
        try:
            from inference_sdk import InferenceHTTPClient
            _ROBOFLOW_CLIENT = InferenceHTTPClient(api_url=ROBOFLOW_API_URL, api_key=ROBOFLOW_API_KEY)
        except Exception:
            _ROBOFLOW_CLIENT = None
    return _ROBOFLOW_CLIENT


def read_image(path):
    """Read an image safely on Windows paths, including paths with spaces or Unicode."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.imread(str(path))
    return img

def save_image(path, image):
    """Save an image safely on Windows paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else '.jpg'
    ok, buf = cv2.imencode(suffix, image)
    if ok:
        buf.tofile(str(path))
    else:
        cv2.imwrite(str(path), image)
    return str(path)

def image_to_data_url(image):
    ok, buffer = cv2.imencode('.jpg', image)
    if not ok:
        return ''
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('utf-8')

def data_url_to_image(data_url):
    if not data_url:
        return None
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    try:
        arr = np.frombuffer(base64.b64decode(data_url), np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None

def _draw_label(img, text, x, y, color):
    text = str(text)[:80]
    cv2.rectangle(img, (x, max(0, y-25)), (x + min(680, 9*len(text)+22), y), color, -1)
    cv2.putText(img, text, (x+6, max(18, y-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)

def annotate(image, detections, status="PASS"):
    out = image.copy()
    badge, badge_color = {"PASS": ("PASS", (28,150,76)), "REVIEW": ("HOLD", (0,140,230))}.get(status, ("FAIL", (58,58,210)))
    cv2.rectangle(out, (18,18), (230,76), badge_color, -1)
    cv2.putText(out, badge, (36,59), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255,255,255), 3, cv2.LINE_AA)
    for d in detections or []:
        bbox = d.get('bbox')
        if not bbox:
            continue
        h, w = out.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1 = max(0, min(w-1, x1)); x2 = max(0, min(w-1, x2))
        y1 = max(0, min(h-1, y1)); y2 = max(0, min(h-1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        color = (42,45,225) if d.get('status','FAIL') == 'FAIL' else ((0,190,255) if d.get('status') == 'REVIEW' else (30,170,80))
        cv2.rectangle(out, (x1,y1), (x2,y2), color, 3)
        label = f"{d.get('defect_type','Defect')} {float(d.get('confidence',0))*100:.1f}%"
        _draw_label(out, label, x1, max(25, y1), color)
    return out

def _parse_local_result(result, model, conf=0.35, product_hint="Unknown Product"):
    names = result.names if hasattr(result, 'names') else getattr(model, 'names', {})
    detections = []
    if getattr(result, 'boxes', None) is None:
        return detections
    for box in result.boxes:
        cls_id = int(box.cls[0])
        class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        confidence = float(box.conf[0])
        threshold = threshold_for_class(class_name, conf)
        if confidence < UNKNOWN_CONFIDENCE_FLOOR:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        info = info_for_class(class_name, product_hint)
        needs_review = confidence < threshold
        detections.append({
            "engine": "local", "class_name": class_name, "defect_class": class_name,
            "suggested_class": class_name,
            "defect_type": "Unknown / uncertain defect" if needs_review else info["defect_type"],
            "product_type": info.get("product_type", product_hint),
            "severity": "minor" if needs_review else info["severity"],
            "recommendation": "Hold item for human review and active-learning feedback." if needs_review else info["recommendation"],
            "confidence": round(confidence, 4), "threshold": round(threshold, 4),
            "bbox": [x1,y1,x2,y2], "status": "REVIEW" if needs_review else "FAIL"
        })
    return detections

def _local_detect(image_path, conf=0.35, product_hint="Unknown Product"):
    model = get_local_model()
    inference_conf = min(float(conf), min(class_confidence_thresholds().values()), UNKNOWN_CONFIDENCE_FLOOR)
    result = model(str(image_path), conf=max(inference_conf, 0.01), imgsz=640, verbose=False)[0]
    return _parse_local_result(result, model, conf, product_hint)




def _local_detect_frame(image, conf=0.35, product_hint="Unknown Product", track=False):
    """Run local YOLO with optional ByteTrack persistent IDs for video."""
    model = get_local_model()
    inference_conf = min(float(conf), min(class_confidence_thresholds().values()), UNKNOWN_CONFIDENCE_FLOOR)
    if track:
        result = model.track(image, conf=max(inference_conf, 0.01), imgsz=640, verbose=False, persist=True, tracker="bytetrack.yaml")[0]
    else:
        result = model(image, conf=max(inference_conf, 0.01), imgsz=640, verbose=False)[0]
    detections = _parse_local_result(result, model, conf, product_hint)
    if getattr(result, 'boxes', None) is not None and getattr(result.boxes, 'id', None) is not None:
        ids = result.boxes.id.int().cpu().tolist()
        for det, track_id in zip(detections, ids):
            det['track_id'] = int(track_id)
    return detections


def _roboflow_rest_infer(image_path):
    """Roboflow Serverless REST fallback. Avoids 'No module named inference_sdk'."""
    import requests
    url = f"{ROBOFLOW_API_URL.rstrip('/')}/{ROBOFLOW_MODEL_ID.strip()}"
    with open(image_path, 'rb') as f:
        response = requests.post(url, params={'api_key': ROBOFLOW_API_KEY}, files={'file': f}, timeout=35)
    response.raise_for_status()
    return response.json()

def _parse_roboflow_predictions(result, conf=0.35, product_hint="Unknown Product"):
    predictions = result.get('predictions', []) if isinstance(result, dict) else []
    detections = []
    for p in predictions:
        cls = str(p.get('class', p.get('class_name', 'defected')))
        score = float(p.get('confidence', 0))
        if score < float(conf):
            continue
        x = float(p.get('x', 0)); y = float(p.get('y', 0)); w = float(p.get('width', 0)); h = float(p.get('height', 0))
        bbox = [x-w/2, y-h/2, x+w/2, y+h/2] if w and h else None
        lower = cls.lower().replace('-', '_').replace(' ', '_')
        status = "PASS" if any(ok in lower for ok in ['non_defected','nondefected','normal','ok','good','no_defect']) else "FAIL"
        info = info_for_class(cls, product_hint)
        if status == "PASS":
            info["defect_type"] = "No Defect"
            info["severity"] = "minor"
        detections.append({
            "engine": "external", "class_name": cls, "defect_class": cls,
            "defect_type": info["defect_type"], "product_type": product_hint or info.get("product_type", "Unknown Product"),
            "severity": info["severity"], "recommendation": info["recommendation"],
            "confidence": round(score, 4), "bbox": bbox, "status": status
        })
    return detections

def _roboflow_detect(image_path, conf=0.35, product_hint="Unknown Product"):
    if not ROBOFLOW_API_KEY:
        return [], "External model key not set"
    result = None
    sdk_error = None
    client = get_roboflow_client()
    if client is not None:
        try:
            result = client.infer(str(image_path), model_id=ROBOFLOW_MODEL_ID)
        except Exception as e:
            sdk_error = str(e)
            result = None
    if result is None:
        try:
            result = _roboflow_rest_infer(image_path)
        except Exception as e:
            msg = str(e)
            if sdk_error:
                msg = f"{sdk_error}; {msg}"
            return [], "External model unavailable"
    return _parse_roboflow_predictions(result, conf, product_hint), ""

def process_image(image_path, engine="auto", conf=0.35, product_hint="Unknown Product", batch_id="", source_type="image",
                  expected_barcode="", expected_keywords="", log=True, tracker=None, save_snapshot=True):
    image_path = Path(image_path)
    image = read_image(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    requested_engine = (engine or 'auto').lower()
    engine = choose_engine(product_hint, source_type) if requested_engine == 'auto' else requested_engine
    batch_id = batch_id or generate_batch_id(product_hint or 'Unknown Product')
    errors, detections = [], []
    successful_engines = 0
    start = time.time()
    if engine in ['local', 'hybrid']:
        try:
            detections.extend(_local_detect(image_path, conf, product_hint))
            successful_engines += 1
        except Exception as exc:
            errors.append(str(exc))
    if engine in ['roboflow', 'external', 'hybrid']:
        rf, err = _roboflow_detect(image_path, conf, product_hint)
        detections.extend(rf)
        if not err:
            successful_engines += 1
        if err:
            errors.append(err)
    if engine in ['roboflow', 'external'] and not detections:
        try:
            detections.extend(_local_detect(image_path, conf, product_hint))
            successful_engines += 1
            errors.append('Local backup model used')
        except Exception as exc:
            errors.append(str(exc))

    label_result = validate_label(image, expected_barcode, expected_keywords)
    if label_result['issues']:
        detections.append({
            "engine": "ocr_barcode", "class_name": "label_validation_failed", "defect_class": "label_validation_failed",
            "defect_type": "; ".join(label_result['issues']), "product_type": product_hint,
            "severity": "critical", "recommendation": "Verify printed batch/expiry/barcode and recalibrate printer or label applicator.",
            "confidence": 1.0, "bbox": None, "status": "FAIL"
        })

    if successful_engines == 0:
        raise RuntimeError("Inspection could not run because no detection engine was available. " + " | ".join(errors))

    fail_detections = [d for d in detections if d.get('status') == 'FAIL']
    review_detections = [d for d in detections if d.get('status') == 'REVIEW']
    pass_detections = [d for d in detections if d.get('status') == 'PASS']
    status = "FAIL" if fail_detections else ("REVIEW" if review_detections else "PASS")
    display_detections = fail_detections or review_detections or pass_detections
    annotated = annotate(image, display_detections, status)
    out_path = OUTPUT_DIR / _timestamp_name('annotated', '.jpg')
    save_image(out_path, annotated)
    snapshot_path = str(out_path.relative_to(PROJECT_ROOT)) if save_snapshot else ''
    input_relative = str(image_path.relative_to(PROJECT_ROOT)) if image_path.is_relative_to(PROJECT_ROOT) else str(image_path)
    logged = 0

    if log:
        for d in fail_detections:
            bbox = d.get('bbox')
            is_new = True if tracker is None else tracker.is_new(d.get('defect_class') or d.get('defect_type'), bbox)
            d['counted'] = is_new
            if not is_new:
                continue
            costs = calculate_loss(quantity=1, severity=d.get('severity','major'), product_type=d.get('product_type', product_hint))
            detection_id = log_detection(
                product_type=d.get('product_type', product_hint), defect_type=d.get('defect_type','Package Defect'),
                defect_class=d.get('defect_class',''), confidence=d.get('confidence',0), severity=d.get('severity','major'),
                quantity=1, source_type=source_type, engine=d.get('engine', engine), status="FAIL", snapshot_path=snapshot_path,
                costs=costs, recommendation=d.get('recommendation',''), batch_id=batch_id,
                barcode_value=", ".join(label_result['barcodes']), ocr_text=label_result['ocr_text'])
            audit('inspection_failed', 'detection', detection_id, {'batch_id': batch_id, 'class': d.get('defect_class'), 'confidence': d.get('confidence')})
            if str(d.get('severity','')).lower() == 'critical':
                alert_result = send_critical_alert(d, batch_id)
                d['alert'] = alert_result
                audit('critical_alert_attempted', 'detection', detection_id, alert_result)
            logged += 1

        for d in review_detections:
            if tracker is not None and not tracker.is_new(f"review:{d.get('defect_class')}", d.get('bbox')):
                continue
            review_id = add_review_item(
                input_relative, d.get('suggested_class') or d.get('defect_class','unknown'),
                d.get('confidence',0), d.get('bbox'), d.get('product_type', product_hint),
                f"Threshold {d.get('threshold', conf):.2f}; auto-routed from {source_type}."
            )
            d['review_id'] = review_id
            log_detection(
                product_type=d.get('product_type', product_hint), defect_type=d.get('defect_type','Unknown / uncertain defect'),
                defect_class=d.get('defect_class','unknown'), confidence=d.get('confidence',0), severity='minor', quantity=1,
                source_type=source_type, engine=d.get('engine', engine), status="REVIEW", snapshot_path=snapshot_path,
                costs={'transport_cost':0,'petrol_cost':0,'manpower_waste':0,'time_waste_cost':0,'returned_product_loss':0,'product_loss':0,'total_loss':0},
                recommendation=d.get('recommendation','Human review required.'), batch_id=batch_id,
                barcode_value=", ".join(label_result['barcodes']), ocr_text=label_result['ocr_text'])
            logged += 1

        if not fail_detections and not review_detections:
            pass_conf = max([float(d.get('confidence', 0) or 0) for d in detections] or [1.0])
            detection_id = log_detection(
                product_type=product_hint or 'Unknown Product', defect_type='No Defect', defect_class='no_defect',
                confidence=pass_conf, severity='minor', quantity=1, source_type=source_type, engine=engine, status="PASS",
                snapshot_path=snapshot_path, costs={'transport_cost':0,'petrol_cost':0,'manpower_waste':0,'time_waste_cost':0,
                'returned_product_loss':0,'product_loss':0,'total_loss':0}, recommendation='Package passed inspection.',
                batch_id=batch_id, barcode_value=", ".join(label_result['barcodes']), ocr_text=label_result['ocr_text'])
            audit('inspection_passed', 'detection', detection_id, {'batch_id': batch_id})
            logged += 1

    elapsed_ms = round((time.time()-start)*1000, 1)
    result = {
        "status": status, "engine": engine, "batch_id": batch_id, "product_type": product_hint,
        "detections": display_detections, "all_predictions": detections,
        "defect_count": len(fail_detections), "review_count": len(review_detections), "logged_count": logged,
        "barcode_values": label_result['barcodes'], "ocr_text": label_result['ocr_text'],
        "label_issues": label_result['issues'],
        "errors": [e for e in errors if e and not e.lower().startswith("no module")],
        "inference_ms": elapsed_ms, "fps": round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0,
        "annotated_path": str(out_path.relative_to(PROJECT_ROOT)),
        "annotated_data_url": image_to_data_url(annotated)
    }
    try:
        result['conveyor'] = record_conveyor_decision(result)
    except Exception as exc:
        result.setdefault('errors', []).append(f"Conveyor simulation: {exc}")
    result['ai_summary'] = generate_executive_summary({
        'status': status, 'batch_id': batch_id, 'product_type': product_hint,
        'detections': display_detections, 'inference_ms': elapsed_ms
    })
    if tracker is not None:
        try:
            tracker.record_result(status, len(fail_detections))
        except Exception:
            pass
    return result

def process_frame_data_url(data_url, **kwargs):
    image = data_url_to_image(data_url)
    if image is None:
        raise ValueError("Invalid camera frame")
    frame_path = CAPTURE_DIR / _timestamp_name('live_frame', '.jpg')
    save_image(frame_path, image)
    return process_image(frame_path, **kwargs)

def process_video(video_path, engine="auto", conf=0.35, product_hint="Unknown Product", batch_id="", every_n_frames=30, max_frames=80):
    """Fast recorded-video inspection.

    The earlier version wrote the complete uploaded video and called the full image pipeline
    on each sampled frame. Long videos could therefore look like they were loading forever,
    especially if online inference/OCR was selected. This version creates a short browser-
    playable annotated clip from sampled frames only and uses local YOLO for video speed.
    """
    video_path = Path(video_path)
    engine = choose_engine(product_hint, 'video') if (engine or 'auto').lower() == 'auto' else (engine or 'local').lower()
    batch_id = batch_id or generate_batch_id(product_hint or 'Unknown Product')
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video")

    input_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24)
    if input_fps <= 1 or input_fps > 90:
        input_fps = 24.0
    total_frames_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    every_n_frames = max(1, int(every_n_frames or 30))
    # Safety cap: video scans should finish during a viva/demo, not run for half an hour.
    max_frames = max(1, min(int(max_frames or 80), 120))

    # Keep output small and browser friendly.
    out_w = 960 if width >= 960 else width
    out_h = int(height * (out_w / max(width, 1)))
    if out_h % 2:
        out_h += 1
    out_file = OUTPUT_DIR / _timestamp_name('annotated_video', '.mp4')

    analysed = 0
    frame_no = 0
    total_defects = 0
    pass_frames = 0
    errors = []
    start = time.time()
    output_frames = []

    try:
        # Preload local model once before the loop. Online models are intentionally not used
        # for recorded video because API-per-frame processing is too slow for FYP demos.
        get_local_model()
    except Exception as e:
        cap.release()
        raise ValueError(f"Local YOLO model could not be loaded: {e}")

    try:
        while analysed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no % every_n_frames != 0:
                continue

            try:
                detections = _local_detect_frame(frame, conf=conf, product_hint=product_hint, track=True)
                fail_items = [d for d in detections if d.get('status') == 'FAIL']
                review_items = [d for d in detections if d.get('status') == 'REVIEW']
                status = "FAIL" if fail_items else ("REVIEW" if review_items else "PASS")
                annotated = annotate(frame, detections, status)
                if fail_items or review_items:
                    total_defects += len(fail_items)
                    # Log one record per analysed defective frame. This keeps reporting useful
                    # without filling the database with thousands of duplicate frame records.
                    snap_path = OUTPUT_DIR / _timestamp_name('video_defect_frame', '.jpg')
                    save_image(snap_path, annotated)
                    for d in fail_items[:5]:
                        costs = calculate_loss(quantity=1, severity=d.get('severity','major'), product_type=d.get('product_type', product_hint))
                        log_detection(product_type=d.get('product_type', product_hint),
                                      defect_type=d.get('defect_type','Package Defect'),
                                      defect_class=d.get('defect_class',''), confidence=d.get('confidence',0),
                                      severity=d.get('severity','major'), quantity=1, source_type='video',
                                      engine='local', status='FAIL',
                                      snapshot_path=str(snap_path.relative_to(Path(__file__).resolve().parents[1])),
                                      costs=costs, recommendation=d.get('recommendation',''), batch_id=batch_id)
                    for d in review_items[:5]:
                        try:
                            add_review_item(str(video_path.relative_to(PROJECT_ROOT)) if video_path.is_relative_to(PROJECT_ROOT) else str(video_path),
                                            d.get('suggested_class') or d.get('defect_class','unknown'), d.get('confidence',0),
                                            d.get('bbox'), d.get('product_type', product_hint),
                                            f"Video frame {frame_no}; ByteTrack ID {d.get('track_id','n/a')}")
                        except Exception:
                            pass
                else:
                    # Add a clean PASS badge for sampled normal frames and log it so batch-wise
                    # quantity tracking can show total scanned, passed and failed counts.
                    annotated = annotate(frame, [], "PASS")
                    pass_frames += 1
                    try:
                        log_detection(product_type=product_hint or 'Unknown Product', defect_type='No Defect',
                                      defect_class='no_defect', confidence=1.0, severity='minor', quantity=1,
                                      source_type='video', engine=engine, status='PASS', snapshot_path=None,
                                      costs={'transport_cost':0,'petrol_cost':0,'manpower_waste':0,'time_waste_cost':0,
                                             'returned_product_loss':0,'product_loss':0,'total_loss':0},
                                      recommendation='Sampled video frame passed inspection.', batch_id=batch_id)
                    except Exception:
                        pass
                cv2.putText(annotated, f"Frame {frame_no} | Analysed {analysed+1}/{max_frames}",
                            (24, max(110, int(annotated.shape[0]*0.08))), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255,255,255), 2, cv2.LINE_AA)
                annotated = cv2.resize(annotated, (out_w, out_h))
                output_frames.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            except Exception as e:
                errors.append(str(e))
            analysed += 1
    finally:
        cap.release()

    if not output_frames:
        raise ValueError("No frames could be analysed. Try a lower 'Every N Frames' value or upload a standard MP4 video.")

    # Create a short annotated MP4 using OpenCV first.
    # This avoids the imageio/ffmpeg backend error on Windows and keeps video processing offline.
    wrote_video = False
    attempted = []
    for codec in ['mp4v', 'avc1', 'H264']:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(out_file), fourcc, 6, (out_w, out_h))
            if writer.isOpened():
                for rgb in output_frames:
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writer.release()
                if out_file.exists() and out_file.stat().st_size > 1024:
                    wrote_video = True
                    break
            else:
                attempted.append(codec)
        except Exception as e:
            attempted.append(f"{codec}: {e}")
        finally:
            try:
                writer.release()
            except Exception:
                pass

    # Last fallback: AVI file, still downloadable if browser MP4 encoding is unavailable.
    if not wrote_video:
        avi_file = out_file.with_suffix('.avi')
        try:
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            writer = cv2.VideoWriter(str(avi_file), fourcc, 6, (out_w, out_h))
            if writer.isOpened():
                for rgb in output_frames:
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writer.release()
                if avi_file.exists() and avi_file.stat().st_size > 1024:
                    out_file = avi_file
                    wrote_video = True
            else:
                attempted.append('MJPG AVI')
        except Exception as e:
            attempted.append(f"MJPG AVI: {e}")
        finally:
            try:
                writer.release()
            except Exception:
                pass

    if not wrote_video:
        raise ValueError("Output video could not be created by OpenCV. Install FFmpeg or try a shorter MP4 file.")

    # If the uploaded video has no sampled defects, still save one PASS inspection record.
    if total_defects == 0 and pass_frames == 0:
        try:
            log_detection(product_type=product_hint or 'Unknown Product', defect_type='No Defect',
                          defect_class='no_defect', confidence=1.0, severity='minor', quantity=1,
                          source_type='video', engine='local', status='PASS',
                          snapshot_path=str(out_file.relative_to(Path(__file__).resolve().parents[1])),
                          costs={'transport_cost':0,'petrol_cost':0,'manpower_waste':0,'time_waste_cost':0,
                                 'returned_product_loss':0,'product_loss':0,'total_loss':0},
                          recommendation='Recorded video sample passed inspection.', batch_id=batch_id)
        except Exception:
            pass

    elapsed = round(time.time() - start, 2)
    return {
        "video_output": str(out_file.relative_to(Path(__file__).resolve().parents[1])),
        "video_filename": out_file.name,
        "frames": total_frames_reported or frame_no,
        "frames_seen": frame_no,
        "processed_frames": analysed,
        "total_defects": total_defects,
        "pass_frames": pass_frames,
        "errors": errors[:5],
        "elapsed_seconds": elapsed,
        "mode_note": "Automatic sampled-frame video inspection",
        "batch_id": batch_id
    }
