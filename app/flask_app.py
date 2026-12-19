from __future__ import annotations

import hmac, os, secrets, uuid
from functools import wraps
from pathlib import Path
from datetime import datetime
from flask import (Flask, render_template, request, redirect, url_for, flash, jsonify,
                   send_file, send_from_directory, session)
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')

from .config import (PROJECT_ROOT, UPLOAD_DIR, OUTPUT_DIR, CAPTURE_DIR, PRODUCT_OPTIONS, selected_class_names, class_confidence_thresholds,
                     find_model_path, ROBOFLOW_MODEL_ID, ROBOFLOW_API_KEY, LOSS_FORMULA_TEXT, cost_profile_for_product)
from .db import (init_db, stats, update_improvement_status, filtered_detections,
                 dashboard_options, dashboard_stats as dashboard_summary, generate_batch_id,
                 trend_analysis, recommendation_analysis)
from .detector import (process_image, process_video, process_frame_data_url,
                       model_health, reset_local_model)
from .tracker import LIVE_TRACKER
from .exports import export_csv, export_excel, export_pdf
from .model_metrics import (load_model_metrics, load_dataset_distribution, imbalance_summary,
                            class_rows_with_distribution)
from .advanced_features import (init_advanced_db, authenticate_user, ensure_users, audit, audit_rows,
                                review_items, resolve_review_item, conveyor_events,
                                cost_trend, forecast_failure_rate, spc_report, roi_report,
                                drift_report, model_versions, promote_model, save_cost_profile,
                                save_class_thresholds)
from .explainability import generate_gradcam

app = Flask(__name__, template_folder=str(PROJECT_ROOT / 'templates'), static_folder=str(PROJECT_ROOT / 'static'))
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
# Anyone who knows the key can forge an admin session, so a published example value is never used.
_configured_key = os.getenv('FLASK_SECRET_KEY', '').strip()
app.secret_key = _configured_key if _configured_key not in {'', 'change-me'} else secrets.token_hex(32)
app.config.update(SESSION_COOKIE_SAMESITE='Lax', MAX_CONTENT_LENGTH=500 * 1024 * 1024)
init_db(); init_advanced_db()

NAV_ITEMS = [
    ('dashboard', 'Dashboard', '📊'), ('inspection', 'Inspection', '🔍'),
    ('model_performance', 'Model Evaluation', '🎯'), ('advanced_dashboard', 'Advanced QC', '🧠'),
    ('review_queue_page', 'Review Queue', '✅'), ('mlops_page', 'MLOps', '🔄'),
    ('reports', 'Reports / Export', '📤'), ('settings', 'Settings', '⚙️'),
]
AUTH_ENABLED = os.getenv('AUTH_ENABLED', 'false').lower() in {'1','true','yes'}
if AUTH_ENABLED:
    for _username, _password in ensure_users().items():
        print(f'No password is set in .env for "{_username}". Generated one, shown only now: {_password}', flush=True)

IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
VIDEO_TYPES = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}


def _save_upload(file_storage, allowed=IMAGE_TYPES, folder=UPLOAD_DIR):
    """Uploads are served back to browsers, so a web page must never be accepted as one."""
    folder.mkdir(parents=True, exist_ok=True)
    suffix = Path(Path(file_storage.filename or 'upload').name).suffix.lower() or '.jpg'
    if suffix not in allowed:
        raise ValueError(f"Files of type {suffix} are not supported. Use one of: {', '.join(sorted(allowed))}")
    path = folder / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{suffix}"
    file_storage.save(path); return path


def _relative(path):
    try: return str(Path(path).relative_to(PROJECT_ROOT)).replace('\\','/')
    except Exception: return str(path).replace('\\','/')


def current_user():
    return session.get('user') or {'username':'local-user','role':'admin'}


def require_roles(*roles):
    def decorator(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not AUTH_ENABLED: return fn(*args, **kwargs)
            user=session.get('user')
            if not user: return redirect(url_for('login', next=request.path))
            if roles and user.get('role') not in roles:
                return jsonify({'error':'Forbidden'}),403
            return fn(*args, **kwargs)
        return wrapped
    return decorator


@app.before_request
def enforce_login():
    if not AUTH_ENABLED: return None
    if request.endpoint in {'login','static','api_health'}:
        return None
    if request.path.startswith('/api/v1/'):
        return None if session.get('user') or _has_api_key() else (jsonify({'error':'Invalid API key'}),401)
    if not session.get('user'):
        return redirect(url_for('login', next=request.path))


@app.after_request
def camera_security_headers(response):
    # Allow the same origin to request a browser camera on both Inspection and Advanced QC.
    response.headers['Permissions-Policy'] = 'camera=(self)'
    if request.path in {'/inspection', '/advanced', '/phone-camera', '/live-camera'} or request.path.endswith('/unified_camera.js'):
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    return response


@app.context_processor
def inject_globals():
    return {'nav_items':NAV_ITEMS, 'stats':stats(), 'product_options':PRODUCT_OPTIONS,
            'model_path':_relative(find_model_path()), 'roboflow_model_id':ROBOFLOW_MODEL_ID,
            'roboflow_ready':bool(os.getenv('ROBOFLOW_API_KEY', ROBOFLOW_API_KEY)), 'now':datetime.now(),
            'loss_formula_text':LOSS_FORMULA_TEXT, 'current_user':current_user(), 'auth_enabled':AUTH_ENABLED}


@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        user=authenticate_user(request.form.get('username',''), request.form.get('password',''))
        if user:
            session['user']=user; audit('login','user',user['id'],actor=user['username'])
            target=request.args.get('next','')
            is_local=target.startswith('/') and not target.startswith(('//','/\\'))
            return redirect(target if is_local else url_for('dashboard'))
        flash('Invalid username or password.','danger')
    return render_template('login.html',page_title='Sign In')


@app.route('/logout')
def logout():
    user=current_user(); audit('logout','user',user.get('username',''),actor=user.get('username','system'))
    session.clear(); return redirect(url_for('login'))


@app.route('/')
def home():
    return redirect(url_for('dashboard'))


def _request_filters():
    return {k:request.args.get(k,'').strip() for k in ['date_from','date_to','time_from','time_to','product_type','defect_type','severity','status','batch_id','source_type']}


@app.route('/dashboard')
def dashboard():
    filters=_request_filters(); records=filtered_detections(filters,limit=500); summary=dashboard_summary(filters)
    return render_template('dashboard.html',page_title='Universal QC Dashboard',records=records,summary=summary,
                           filter_options=dashboard_options(),filters=filters,trend_insights=trend_analysis(filters),
                           recommendations=recommendation_analysis(filters),model_metrics=load_model_metrics(),
                           drift=drift_report(),review_pending=len(review_items('Pending',1000)))


@app.route('/inspection',methods=['GET','POST'])
def inspection():
    image_result=video_result=None; active_scan=request.form.get('scan_type',request.args.get('scan_type','live'))
    if request.method=='POST':
        if active_scan=='video':
            f=request.files.get('video')
            if not f or not f.filename: flash('Please upload a recorded video first.','warning'); return redirect(url_for('inspection',scan_type='video'))
            try:
                video_result=process_video(_save_upload(f, VIDEO_TYPES),engine='auto',conf=float(request.form.get('conf',.35)),
                    product_hint=request.form.get('product_type','Unknown Product'),batch_id=request.form.get('batch_id',''),
                    every_n_frames=int(request.form.get('every_n_frames',30)),max_frames=int(request.form.get('max_frames',80)))
                flash(f"Video inspection complete. Frames analysed: {video_result['processed_frames']} | defects: {video_result['total_defects']}",'success')
            except Exception as exc: flash(str(exc),'danger')
        else:
            active_scan='image'; f=request.files.get('image')
            if not f or not f.filename: flash('Please upload an image first.','warning'); return redirect(url_for('inspection',scan_type='image'))
            try:
                path=_save_upload(f); image_result=process_image(path,engine='auto',conf=float(request.form.get('conf',.35)),
                    product_hint=request.form.get('product_type','Unknown Product'),batch_id=request.form.get('batch_id',''),source_type='image',
                    expected_barcode=request.form.get('expected_barcode',''),expected_keywords=request.form.get('expected_keywords',''),log=True)
                if request.form.get('explainability')=='1': image_result['explainability']=generate_gradcam(path,image_result.get('detections',[]))
                flash(f"Image inspection complete: {image_result['status']} | defects: {image_result['defect_count']} | review: {image_result.get('review_count',0)}",'success' if image_result['status']=='PASS' else 'warning')
            except Exception as exc: flash(str(exc),'danger')
    return render_template('inspection.html',page_title='Inspection',active_scan=active_scan,image_result=image_result,video_result=video_result)


@app.route('/image-scan',methods=['GET','POST'])
def image_scan(): return redirect(url_for('inspection',scan_type='image'))
@app.route('/video-scan',methods=['GET','POST'])
def video_scan(): return redirect(url_for('inspection',scan_type='video'))
@app.route('/live-camera')
def live_camera():
    return redirect(url_for('inspection', scan_type='live'))

@app.route('/phone-camera')
def phone_camera():
    # Backwards-compatible URL: there is no separate mobile page anymore.
    return redirect(url_for('inspection', scan_type='live'))



def _live_result(data):
    result=process_frame_data_url(
        data.get('image',''), engine='auto', conf=float(data.get('conf',.35)),
        product_hint=data.get('product_type','Unknown Product'), batch_id=data.get('batch_id',''),
        source_type=data.get('source_type','browser_camera'), expected_barcode=data.get('expected_barcode',''),
        expected_keywords=data.get('expected_keywords',''), log=True, tracker=LIVE_TRACKER,
        save_snapshot=True
    )
    result.update({
        'live_total_count': LIVE_TRACKER.total_count,
        'live_pass_count': getattr(LIVE_TRACKER,'pass_count',0),
        'live_fail_count': getattr(LIVE_TRACKER,'fail_count',0),
        'live_defect_count': LIVE_TRACKER.defect_count
    })
    return result


@app.route('/api/detect-frame',methods=['POST'])
def api_detect_frame():
    try: return jsonify(_live_result(request.get_json(force=True)))
    except Exception as exc: return jsonify({'status':'ERROR','error':str(exc)}),400


@app.route('/api/reset-live-counter',methods=['POST'])
def api_reset_live_counter():
    LIVE_TRACKER.reset(); return jsonify({'ok':True,'live_total_count':0,'live_pass_count':0,'live_fail_count':0,'live_defect_count':0})


@app.route('/reports')
def reports():
    filters=_request_filters(); records=filtered_detections(filters,limit=2000)
    return render_template('reports.html',page_title='Filtered Reports & Export',records=records,summary=dashboard_summary(filters),filter_options=dashboard_options(),filters=filters)


@app.route('/exports/<kind>')
def exports(kind):
    records=filtered_detections(_request_filters(),limit=10000)
    funcs={'xlsx':export_excel,'pdf':export_pdf,'csv':export_csv}
    if kind not in funcs: return 'Unknown export type',404
    return send_file(funcs[kind](records),as_attachment=True)


@app.route('/model-performance')
def model_performance():
    metrics=load_model_metrics()
    return render_template('model_performance.html',page_title='Verified Model Evaluation',metrics=metrics,
                           class_rows=class_rows_with_distribution(),imbalance=imbalance_summary('train'))


@app.route('/dataset')
def dataset():
    return render_template('dataset.html',page_title='Dataset Quality',distribution=load_dataset_distribution(),imbalance=imbalance_summary('train'))


@app.route('/training')
def training():
    return render_template('training.html',page_title='Training & Evaluation',metrics=load_model_metrics())


@app.route('/advanced')
def advanced_dashboard():
    return render_template('advanced.html',page_title='Advanced QC & Business Intelligence',cost_rows=cost_trend(30),
                           forecast=forecast_failure_rate(7),spc=spc_report(),roi=roi_report(),drift=drift_report(),
                           conveyor=conveyor_events(30))


@app.route('/review-queue',methods=['GET','POST'])
def review_queue_page():
    if request.method=='POST':
        try:
            note=resolve_review_item(int(request.form['item_id']),request.form.get('status','Pending'),current_user()['username'],request.form.get('corrected_class',''),request.form.get('notes',''))
            flash('Review decision saved. '+note,'success')
        except Exception as exc: flash(str(exc),'danger')
    return render_template('review_queue.html',page_title='Human Review & Active Learning',items=review_items(),classes=selected_class_names())


@app.route('/mlops')
def mlops_page():
    return render_template('mlops.html',page_title='MLOps & Model Registry',versions=model_versions(),health=model_health(False),metrics=load_model_metrics())


@app.route('/models/<version>/promote',methods=['POST'])
@require_roles('admin')
def promote_model_route(version):
    try: flash('Production model updated: '+promote_model(version,current_user()['username']),'success'); reset_local_model()
    except Exception as exc: flash(str(exc),'danger')
    return redirect(url_for('mlops_page'))


@app.route('/audit')
@require_roles('admin','quality_manager')
def audit_page(): return render_template('audit.html',page_title='Immutable Audit Trail',rows=audit_rows())


@app.route('/settings',methods=['GET','POST'])
@require_roles('admin')
def settings():
    if request.method=='POST':
        action=request.form.get('action','env')
        try:
            if action=='thresholds':
                save_class_thresholds({c:request.form.get(c,.35) for c in selected_class_names()},current_user()['username'])
            elif action=='cost_profile':
                save_cost_profile(request.form.get('product_type','Unknown Product'),request.form,current_user()['username'])
            else:
                raise ValueError('Unsupported settings action.')
            flash('Settings saved.','success')
        except Exception as exc: flash(str(exc),'danger')
    profiles={p:cost_profile_for_product(p) for p in PRODUCT_OPTIONS}
    return render_template('settings.html',page_title='Settings',thresholds=class_confidence_thresholds(),classes=selected_class_names(),profiles=profiles)


@app.route('/api/next-batch')
def api_next_batch():
    p=request.args.get('product_type','Unknown Product').strip() or 'Unknown Product'; return jsonify({'batch_id':generate_batch_id(p),'product_type':p})


@app.route('/api/cost-profile')
def api_cost_profile():
    p=request.args.get('product_type','Unknown Product').strip() or 'Unknown Product'; return jsonify({'product_type':p,'cost_profile':cost_profile_for_product(p),'formula':LOSS_FORMULA_TEXT})


@app.route('/api/health')
def api_health():
    payload=model_health(request.args.get('load')=='1'); code=200 if payload['status']=='ok' else 503; return jsonify(payload),code


@app.route('/api/v1/metrics')
def api_v1_metrics(): return jsonify(load_model_metrics())


def _has_api_key():
    expected=os.getenv('QC_API_KEY','').strip(); supplied=request.headers.get('X-API-Key','').strip()
    return bool(expected) and hmac.compare_digest(supplied.encode(),expected.encode())


def _api_authorized():
    return _has_api_key() or bool(session.get('user')) or not (AUTH_ENABLED or os.getenv('QC_API_KEY','').strip())


@app.route('/api/v1/inspect',methods=['POST'])
def api_v1_inspect():
    if not _api_authorized(): return jsonify({'error':'Invalid API key'}),401
    f=request.files.get('image')
    if not f: return jsonify({'error':'multipart image is required'}),400
    try:
        result=process_image(_save_upload(f),engine='auto',conf=float(request.form.get('conf',.35)),product_hint=request.form.get('product_type','Unknown Product'),batch_id=request.form.get('batch_id',''),source_type='rest_api',log=True)
        return jsonify({k:v for k,v in result.items() if k!='annotated_data_url'})
    except Exception as exc: return jsonify({'error':str(exc)}),400


@app.route('/api/explain',methods=['POST'])
def api_explain():
    f=request.files.get('image')
    if not f: return jsonify({'error':'image required'}),400
    try:
        path=_save_upload(f)
        result=process_image(path,log=False,product_hint=request.form.get('product_type','Unknown Product'))
        return jsonify(generate_gradcam(path,result.get('detections',[])))
    except Exception as exc: return jsonify({'error':str(exc)}),400


@app.route('/artifacts/<path:filename>')
def artifact_file(filename): return send_from_directory(PROJECT_ROOT/'artifacts',filename)
@app.route('/outputs/<path:filename>')
def output_file(filename): return send_from_directory(OUTPUT_DIR,filename)
@app.route('/uploads/<path:filename>')
def upload_file(filename): return send_from_directory(UPLOAD_DIR,filename)
@app.route('/captures/<path:filename>')
def capture_file(filename):
    if Path(filename).suffix.lower() not in IMAGE_TYPES: return 'Not found',404  # the database is kept here too
    return send_from_directory(CAPTURE_DIR,filename)

# Backwards-compatible routes retained for the original navigation/bookmarks.
@app.route('/detections')
def detections(): return redirect(url_for('dashboard'))
@app.route('/analytics')
def analytics(): return redirect(url_for('advanced_dashboard'))
@app.route('/loss-calculator',methods=['GET','POST'])
def loss_calculator(): return redirect(url_for('advanced_dashboard'))
@app.route('/ai-agent',methods=['GET','POST'])
def ai_agent(): return redirect(url_for('advanced_dashboard'))
@app.route('/barcode-ocr',methods=['GET','POST'])
def barcode_ocr(): return redirect(url_for('inspection'))
@app.route('/improvements',methods=['GET','POST'])
def improvements_page(): return redirect(url_for('advanced_dashboard'))
@app.route('/improvements/<int:action_id>/status',methods=['POST'])
def improvement_status(action_id): update_improvement_status(action_id,request.form.get('status','Open')); return redirect(url_for('advanced_dashboard'))
@app.route('/system-architecture')
def system_architecture(): return redirect(url_for('mlops_page'))
@app.route('/about')
def about(): return redirect(url_for('dashboard'))
@app.route('/contact')
def contact(): return redirect(url_for('dashboard'))
@app.route('/help')
def help_page(): return redirect(url_for('training'))

if __name__=='__main__': app.run(host='0.0.0.0',port=5000,debug=False,use_reloader=False,threaded=True)
