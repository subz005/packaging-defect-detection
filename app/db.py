from pathlib import Path
import sqlite3
import re
from datetime import datetime
from .config import CAPTURE_DIR, product_prefix

DB_PATH = CAPTURE_DIR / "qc.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            product_type TEXT DEFAULT 'Unknown Product',
            defect_type TEXT NOT NULL,
            defect_class TEXT DEFAULT '',
            confidence REAL NOT NULL,
            severity TEXT NOT NULL,
            quantity INTEGER DEFAULT 1,
            source_type TEXT DEFAULT 'image',
            engine TEXT DEFAULT 'local',
            status TEXT DEFAULT 'FAIL',
            batch_id TEXT DEFAULT '',
            barcode_value TEXT DEFAULT '',
            ocr_text TEXT DEFAULT '',
            snapshot_path TEXT,
            transport_cost REAL DEFAULT 0,
            petrol_cost REAL DEFAULT 0,
            manpower_waste REAL DEFAULT 0,
            time_waste_cost REAL DEFAULT 0,
            returned_product_loss REAL DEFAULT 0,
            product_loss REAL DEFAULT 0,
            total_loss REAL DEFAULT 0,
            recommendation TEXT DEFAULT '',
            notes TEXT DEFAULT ''
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS improvement_actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            product_type TEXT NOT NULL,
            defect_type TEXT NOT NULL,
            action_taken TEXT NOT NULL,
            before_defects INTEGER DEFAULT 0,
            after_defects INTEGER DEFAULT 0,
            before_loss REAL DEFAULT 0,
            after_loss REAL DEFAULT 0,
            status TEXT DEFAULT 'Open',
            owner TEXT DEFAULT '',
            due_date TEXT DEFAULT '',
            improvement_percent REAL DEFAULT 0,
            notes TEXT DEFAULT ''
        )
        """)
        def ensure_columns(table, columns):
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for name, ddl in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        ensure_columns("detections", {
            "product_type": "TEXT DEFAULT 'Unknown Product'",
            "defect_class": "TEXT DEFAULT ''",
            "quantity": "INTEGER DEFAULT 1",
            "source_type": "TEXT DEFAULT 'image'",
            "engine": "TEXT DEFAULT 'local'",
            "status": "TEXT DEFAULT 'FAIL'",
            "batch_id": "TEXT DEFAULT ''",
            "barcode_value": "TEXT DEFAULT ''",
            "ocr_text": "TEXT DEFAULT ''",
            "snapshot_path": "TEXT",
            "transport_cost": "REAL DEFAULT 0",
            "petrol_cost": "REAL DEFAULT 0",
            "manpower_waste": "REAL DEFAULT 0",
            "time_waste_cost": "REAL DEFAULT 0",
            "returned_product_loss": "REAL DEFAULT 0",
            "product_loss": "REAL DEFAULT 0",
            "total_loss": "REAL DEFAULT 0",
            "recommendation": "TEXT DEFAULT ''",
            "notes": "TEXT DEFAULT ''"
        })
        ensure_columns("improvement_actions", {
            "status": "TEXT DEFAULT 'Open'",
            "owner": "TEXT DEFAULT ''",
            "due_date": "TEXT DEFAULT ''",
            "notes": "TEXT DEFAULT ''"
        })
        conn.commit()

def generate_batch_id(product_type="Unknown Product"):
    init_db()
    prefix = product_prefix(product_type)
    pattern = f"{prefix}-%"
    max_no = 0
    with get_conn() as conn:
        rows = conn.execute("SELECT batch_id FROM detections WHERE batch_id LIKE ?", (pattern,)).fetchall()
    for row in rows:
        match = re.search(r"-(\d+)$", row["batch_id"] or "")
        if match:
            max_no = max(max_no, int(match.group(1)))
    return f"{prefix}-{max_no + 1:03d}"

def log_detection(ts=None, product_type="Unknown Product", defect_type="Package Defect", defect_class="", confidence=0.0,
                  severity="major", quantity=1, source_type="image", engine="local", status="FAIL", snapshot_path=None,
                  costs=None, recommendation="", batch_id="", barcode_value="", ocr_text="", notes=""):
    init_db(); costs = costs or {}; ts = ts or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if not batch_id:
        batch_id = generate_batch_id(product_type)
    with get_conn() as conn:
        cur = conn.execute("""
        INSERT INTO detections(ts, product_type, defect_type, defect_class, confidence, severity, quantity, source_type,
        engine, status, batch_id, barcode_value, ocr_text, snapshot_path, transport_cost, petrol_cost, manpower_waste,
        time_waste_cost, returned_product_loss, product_loss, total_loss, recommendation, notes)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (ts, product_type, defect_type, defect_class, float(confidence or 0), severity, int(quantity or 1), source_type,
              engine, status, batch_id, barcode_value, ocr_text, snapshot_path, float(costs.get('transport_cost',0)),
              float(costs.get('petrol_cost',0)), float(costs.get('manpower_waste',0)), float(costs.get('time_waste_cost',0)),
              float(costs.get('returned_product_loss',0)), float(costs.get('product_loss',0)), float(costs.get('total_loss',0)),
              recommendation, notes))
        conn.commit()
        return cur.lastrowid

def log_improvement(product_type, defect_type, action_taken, before_defects=0, after_defects=0, before_loss=0, after_loss=0,
                    status="Open", owner="", due_date="", notes=""):
    init_db(); before_defects=int(before_defects or 0); after_defects=int(after_defects or 0)
    before_loss=float(before_loss or 0); after_loss=float(after_loss or 0)
    if before_defects > 0:
        improvement_percent = ((before_defects-after_defects)/before_defects)*100
    elif before_loss > 0:
        improvement_percent = ((before_loss-after_loss)/before_loss)*100
    else:
        improvement_percent = 0
    with get_conn() as conn:
        conn.execute("""
        INSERT INTO improvement_actions(ts, product_type, defect_type, action_taken, before_defects, after_defects, before_loss, after_loss, status, owner, due_date, improvement_percent, notes)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), product_type, defect_type, action_taken, before_defects, after_defects, before_loss, after_loss, status, owner, due_date, round(improvement_percent,2), notes))
        conn.commit()

def update_improvement_status(action_id, status):
    init_db()
    with get_conn() as conn:
        conn.execute("UPDATE improvement_actions SET status=? WHERE id=?", (status, action_id))
        conn.commit()

def query(sql, params=()):
    init_db()
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]

def query_one(sql, params=()):
    init_db()
    with get_conn() as conn:
        r = conn.execute(sql, params).fetchone()
        return dict(r) if r else None

def recent_detections(limit=100):
    return query("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (int(limit),))

def all_detections():
    return query("SELECT * FROM detections ORDER BY id DESC")

def improvements():
    return query("SELECT * FROM improvement_actions ORDER BY id DESC")

def _failure_rate_expr(total_alias='total', fail_alias='failed'):
    return f"CASE WHEN {total_alias}=0 THEN 0 ELSE ROUND(({fail_alias}*100.0)/{total_alias}, 2) END"

def stats():
    init_db()
    total = query_one("SELECT COUNT(*) AS c, COALESCE(SUM(total_loss),0) AS loss, COALESCE(AVG(confidence),0) AS avg_conf FROM detections")
    critical = query_one("SELECT COUNT(*) AS c FROM detections WHERE lower(severity)='critical'")
    today = query_one("SELECT COUNT(*) AS c FROM detections WHERE date(ts)=date('now','localtime')")
    pass_count = query_one("SELECT COUNT(*) AS c FROM detections WHERE upper(status)='PASS'")
    fail_count = query_one("SELECT COUNT(*) AS c FROM detections WHERE upper(status)='FAIL'")
    top_defects = query("SELECT defect_type, COUNT(*) AS c FROM detections WHERE upper(status)='FAIL' GROUP BY defect_type ORDER BY c DESC LIMIT 6")
    top_products = query("SELECT product_type, COUNT(*) AS c FROM detections GROUP BY product_type ORDER BY c DESC LIMIT 6")
    daily = query("SELECT date(ts) AS d, COUNT(*) AS c, COALESCE(SUM(total_loss),0) AS loss FROM detections GROUP BY date(ts) ORDER BY d DESC LIMIT 10")
    total_c = (total or {}).get('c', 0) or 0
    fail_c = (fail_count or {}).get('c', 0) or 0
    failure_rate = round((fail_c * 100.0 / total_c), 2) if total_c else 0
    return {"total": total or {"c":0,"loss":0,"avg_conf":0}, "critical": critical or {"c":0}, "today": today or {"c":0}, "pass_count": pass_count or {"c":0}, "fail_count": fail_count or {"c":0}, "failure_rate": failure_rate, "top_defects": top_defects, "top_products": top_products, "daily": list(reversed(daily))}

def _filter_where(filters=None):
    filters = filters or {}
    clauses = []
    params = []
    date_from = (filters.get('date_from') or '').strip()
    date_to = (filters.get('date_to') or '').strip()
    time_from = (filters.get('time_from') or '').strip()
    time_to = (filters.get('time_to') or '').strip()
    product_type = (filters.get('product_type') or '').strip()
    defect_type = (filters.get('defect_type') or '').strip()
    severity = (filters.get('severity') or '').strip()
    status = (filters.get('status') or '').strip()
    batch_id = (filters.get('batch_id') or '').strip()
    source_type = (filters.get('source_type') or '').strip()
    if date_from:
        clauses.append("date(ts) >= date(?)"); params.append(date_from)
    if date_to:
        clauses.append("date(ts) <= date(?)"); params.append(date_to)
    if time_from:
        clauses.append("strftime('%H:%M', ts) >= ?"); params.append(time_from)
    if time_to:
        clauses.append("strftime('%H:%M', ts) <= ?"); params.append(time_to)
    if product_type:
        clauses.append("product_type = ?"); params.append(product_type)
    if defect_type:
        clauses.append("defect_type = ?"); params.append(defect_type)
    if severity:
        clauses.append("lower(severity) = lower(?)"); params.append(severity)
    if status:
        clauses.append("upper(status) = upper(?)"); params.append(status)
    if batch_id:
        clauses.append("batch_id LIKE ?"); params.append(f"%{batch_id}%")
    if source_type:
        clauses.append("source_type = ?"); params.append(source_type)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return where, params

def filtered_detections(filters=None, limit=500):
    where, params = _filter_where(filters)
    sql = f"SELECT * FROM detections{where} ORDER BY id DESC LIMIT ?"
    return query(sql, params + [int(limit)])

def distinct_values(column):
    allowed = {'defect_type', 'severity', 'status', 'batch_id', 'source_type', 'product_type'}
    if column not in allowed:
        return []
    rows = query(f"SELECT DISTINCT {column} AS value FROM detections WHERE {column} IS NOT NULL AND TRIM({column}) <> '' ORDER BY {column}")
    return [r['value'] for r in rows if r.get('value')]

def dashboard_options():
    return {
        'product_types': distinct_values('product_type'),
        'defect_types': distinct_values('defect_type'),
        'severities': distinct_values('severity'),
        'statuses': distinct_values('status'),
        'source_types': distinct_values('source_type'),
        'batch_ids': distinct_values('batch_id'),
    }

def dashboard_stats(filters=None):
    init_db()
    where, params = _filter_where(filters)
    and_prefix = where + (' AND ' if where else ' WHERE ')
    total = query_one(f"SELECT COUNT(*) AS c, COALESCE(SUM(total_loss),0) AS loss, COALESCE(AVG(confidence),0) AS avg_conf FROM detections{where}", params)
    pass_count = query_one(f"SELECT COUNT(*) AS c FROM detections{and_prefix}upper(status)='PASS'", params)
    fail_count = query_one(f"SELECT COUNT(*) AS c FROM detections{and_prefix}upper(status)='FAIL'", params)
    critical = query_one(f"SELECT COUNT(*) AS c FROM detections{and_prefix}lower(severity)='critical'", params)
    top_defects = query(f"SELECT defect_type, COUNT(*) AS c FROM detections{and_prefix}upper(status)='FAIL' GROUP BY defect_type ORDER BY c DESC LIMIT 8", params)
    top_products = query(f"SELECT product_type, COUNT(*) AS c FROM detections{where} GROUP BY product_type ORDER BY c DESC LIMIT 8", params)
    by_severity = query(f"SELECT severity, COUNT(*) AS c FROM detections{where} GROUP BY severity ORDER BY c DESC", params)
    by_status = query(f"SELECT status, COUNT(*) AS c FROM detections{where} GROUP BY status ORDER BY c DESC", params)
    by_source = query(f"SELECT source_type, COUNT(*) AS c FROM detections{where} GROUP BY source_type ORDER BY c DESC", params)
    by_batch = query(f"""
        SELECT COALESCE(NULLIF(batch_id,''),'No Batch') AS batch_id,
               COUNT(*) AS total,
               SUM(CASE WHEN upper(status)='PASS' THEN 1 ELSE 0 END) AS passed,
               SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END) AS failed,
               ROUND(CASE WHEN COUNT(*)=0 THEN 0 ELSE SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END)*100.0/COUNT(*) END, 2) AS failure_percentage,
               COALESCE(SUM(total_loss),0) AS loss
        FROM detections{where}
        GROUP BY COALESCE(NULLIF(batch_id,''),'No Batch') ORDER BY total DESC LIMIT 10
    """, params)
    daily = query(f"SELECT date(ts) AS d, COUNT(*) AS c, SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END) AS failed, COALESCE(SUM(total_loss),0) AS loss FROM detections{where} GROUP BY date(ts) ORDER BY d DESC LIMIT 14", params)
    total_c = (total or {}).get('c', 0) or 0
    fail_c = (fail_count or {}).get('c', 0) or 0
    failure_rate = round((fail_c * 100.0 / total_c), 2) if total_c else 0
    return {
        'total': total or {'c':0,'loss':0,'avg_conf':0},
        'pass_count': pass_count or {'c':0},
        'fail_count': fail_count or {'c':0},
        'failure_rate': failure_rate,
        'critical': critical or {'c':0},
        'top_defects': top_defects,
        'top_products': top_products,
        'by_severity': by_severity,
        'by_status': by_status,
        'by_source': by_source,
        'by_batch': by_batch,
        'daily': list(reversed(daily)),
    }

def trend_analysis(filters=None):
    filters = dict(filters or {})
    product_clause = ""
    params = []
    if filters.get('product_type'):
        product_clause = " AND product_type=?"
        params.append(filters['product_type'])
    today = query(f"SELECT product_type, defect_type, COUNT(*) AS c FROM detections WHERE date(ts)=date('now','localtime') AND upper(status)='FAIL'{product_clause} GROUP BY product_type, defect_type ORDER BY c DESC", params)
    prev = query(f"SELECT product_type, defect_type, COUNT(*) AS c FROM detections WHERE date(ts)=date('now','localtime','-1 day') AND upper(status)='FAIL'{product_clause} GROUP BY product_type, defect_type", params)
    prev_map = {(r['product_type'], r['defect_type']): r['c'] for r in prev}
    insights = []
    for r in today[:6]:
        key = (r['product_type'], r['defect_type'])
        before = prev_map.get(key, 0)
        diff = r['c'] - before
        if before == 0 and r['c'] > 0:
            insights.append(f"{r['product_type']} has {r['c']} {r['defect_type']} failure(s) today; no same defect was recorded yesterday.")
        elif diff > 0:
            insights.append(f"{r['product_type']} {r['defect_type']} failures increased from {before} to {r['c']} since yesterday.")
        elif diff < 0:
            insights.append(f"{r['product_type']} {r['defect_type']} failures reduced from {before} to {r['c']} since yesterday.")
    if not insights:
        insights.append("No strong day-to-day failure change detected yet. Scan more batches to build trend evidence.")
    return insights

def recommendation_analysis(filters=None):
    where, params = _filter_where(filters)
    and_prefix = where + (' AND ' if where else ' WHERE ')
    rows = query(f"SELECT defect_type, product_type, COUNT(*) AS c FROM detections{and_prefix}upper(status)='FAIL' GROUP BY defect_type, product_type ORDER BY c DESC LIMIT 8", params)
    recs = []
    for r in rows:
        defect = (r.get('defect_type') or '').lower()
        product = r.get('product_type') or 'product'
        count = r.get('c', 0)
        if 'label' in defect or 'barcode' in defect or 'qr' in defect or 'keyword' in defect:
            recs.append(f"{product}: {count} label/QR issue(s). Check label roll alignment, printer darkness, barcode placement and scanner readability before the next batch.")
        elif 'carton' in defect or 'cardboard' in defect or 'paper' in defect:
            recs.append(f"{product}: {count} carton/cardboard issue(s). Review stacking pressure, carton GSM, moisture exposure and pallet handling.")
        elif 'packet' in defect or 'seal' in defect:
            recs.append(f"{product}: {count} packet/seal issue(s). Check sealing temperature, conveyor pressure and packet cushioning.")
        elif 'metal' in defect or 'steel' in defect:
            recs.append(f"{product}: {count} surface issue(s). Review supplier surface quality, rust/moisture control and separator padding.")
        elif 'plastic' in defect:
            recs.append(f"{product}: {count} plastic issue(s). Check moulding consistency, compression load and protective wrapping.")
        else:
            recs.append(f"{product}: {count} {r.get('defect_type')} issue(s). Inspect the upstream machine setting and collect more camera samples for retraining.")
    if not recs:
        recs.append("No failed pattern found in the selected filters. Continue automatic camera inspection to build reliable recommendations.")
    return recs
