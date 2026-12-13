from collections import Counter
from datetime import datetime
from .config import LOSS_FORMULA_TEXT

def _sum(records, key):
    return sum(float(r.get(key) or 0) for r in records)

def _avg(records, key):
    vals = [float(r.get(key) or 0) for r in records]
    return sum(vals)/len(vals) if vals else 0

def _top(records, key):
    vals = [str(r.get(key) or 'Unknown') for r in records]
    if not vals: return 'No data'
    item, count = Counter(vals).most_common(1)[0]
    return f"{item} ({count} cases)"

def _prevention_for(defect, product, count):
    d = str(defect or '').lower()
    if 'label' in d or 'barcode' in d or 'qr' in d:
        return f"{product}: {count} label/QR issue(s). Check label alignment, printer darkness, barcode position and scanner readability."
    if 'carton' in d or 'cardboard' in d or 'paper' in d:
        return f"{product}: {count} carton/cardboard issue(s). Reduce stacking pressure, check carton GSM and review pallet handling."
    if 'packet' in d or 'seal' in d:
        return f"{product}: {count} packet/seal issue(s). Check sealing temperature, conveyor pressure and cushioning."
    if 'metal' in d or 'steel' in d:
        return f"{product}: {count} surface issue(s). Improve moisture control, supplier checks and separator padding."
    if 'plastic' in d:
        return f"{product}: {count} plastic issue(s). Check moulding settings, compression load and protective wrapping."
    return f"{product}: {count} {defect} issue(s). Inspect upstream machine settings and collect more real camera images."

def build_report(records, title="Packaging QC AI Report"):
    total = len(records)
    passed = sum(1 for r in records if str(r.get('status','')).upper() == 'PASS')
    failed = sum(1 for r in records if str(r.get('status','')).upper() == 'FAIL')
    failure_rate = (failed * 100.0 / total) if total else 0
    loss = _sum(records, 'total_loss')
    avg_conf = _avg(records, 'confidence')
    sev = Counter(str(r.get('severity') or 'minor').lower() for r in records)
    failed_records = [r for r in records if str(r.get('status','')).upper() == 'FAIL']
    pattern = Counter((r.get('product_type','Unknown'), r.get('defect_type','Unknown')) for r in failed_records)
    lines = [
        f"# {title}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Executive Summary",
        f"- Total inspected products: {total}",
        f"- Passed quantity: {passed}",
        f"- Failed quantity: {failed}",
        f"- Failure percentage: {failure_rate:.2f}%",
        f"- Estimated total loss: {loss:,.2f}",
        f"- Most affected product: {_top(failed_records, 'product_type')}",
        f"- Most frequent failure reason: {_top(failed_records, 'defect_type')}",
        f"- Average confidence: {avg_conf:.2%}",
        f"- Critical cases: {sev.get('critical', 0)} | Major cases: {sev.get('major', 0)} | Minor cases: {sev.get('minor', 0)}",
        "",
        "## Batch Quantity Summary",
    ]
    batch_counter = {}
    for r in records:
        b = r.get('batch_id') or 'No Batch'
        batch_counter.setdefault(b, {'total':0,'pass':0,'fail':0,'loss':0.0})
        batch_counter[b]['total'] += 1
        if str(r.get('status','')).upper() == 'PASS': batch_counter[b]['pass'] += 1
        if str(r.get('status','')).upper() == 'FAIL': batch_counter[b]['fail'] += 1
        batch_counter[b]['loss'] += float(r.get('total_loss') or 0)
    if batch_counter:
        for b, data in list(batch_counter.items())[:12]:
            fr = (data['fail']*100.0/data['total']) if data['total'] else 0
            lines.append(f"- {b}: {data['total']} inspected, {data['pass']} passed, {data['fail']} failed, {fr:.2f}% failure, {data['loss']:.2f} loss")
    else:
        lines.append("- No batch data available.")
    lines.extend(["", "## AI Recommendations and Prevention Suggestions"])
    if pattern:
        for (product, defect), count in pattern.most_common(10):
            lines.append(f"- {_prevention_for(defect, product, count)}")
    else:
        lines.append("- No failed pattern found. Continue automatic live camera inspection to build evidence.")
    lines.extend(["", "## Explainable Loss Formula", f"- {LOSS_FORMULA_TEXT}", "", "## Action Plan", "- Use live camera inspection as the main workflow, not one-by-one manual uploading.", "- Prioritise the highest failure percentage batch first.", "- Compare today's failures with previous records before changing machine settings.", "- Retrain the model with real production-line camera images after collecting enough samples."])
    return "\n".join(lines)

def answer_command(records, command):
    text = (command or '').lower()
    report = build_report(records)
    if 'loss' in text or 'cost' in text:
        answer = f"Current total estimated loss is {_sum(records, 'total_loss'):,.2f}. It is calculated from product scrap, return/rework, transport, petrol and manpower time waste."
    elif 'product' in text:
        answer = f"Most affected product is {_top([r for r in records if str(r.get('status','')).upper()=='FAIL'], 'product_type')}. Use product filters for deeper review."
    elif 'defect' in text or 'frequent' in text:
        answer = f"Most frequent failure reason is {_top([r for r in records if str(r.get('status','')).upper()=='FAIL'], 'defect_type')}."
    elif 'recommend' in text or 'improve' in text:
        answer = "Recommendations are generated from defect patterns, such as label alignment checks, stacking pressure review, printer calibration and safer handling."
    else:
        answer = "QC summary generated. You can ask about loss analysis, most frequent defect, product analysis, or recommendations."
    return answer, report
