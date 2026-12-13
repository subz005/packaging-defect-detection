from pathlib import Path
import csv
from datetime import datetime
from openpyxl import Workbook
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from .config import EXPORT_DIR
from .agent import build_report

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPORT_FIELDS = ['id','ts','source_type','product_type','batch_id','status','defect_type','severity','confidence','quantity','product_loss','returned_product_loss','transport_cost','petrol_cost','manpower_waste','total_loss','recommendation','snapshot_path']

def _fields(records):
    if not records:
        return EXPORT_FIELDS
    keys = list(records[0].keys())
    ordered = [k for k in EXPORT_FIELDS if k in keys]
    ordered += [k for k in keys if k not in ordered]
    return ordered

def export_csv(records):
    path = EXPORT_DIR / f"qc_filtered_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    fields = _fields(records)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    return path

def export_excel(records):
    path = EXPORT_DIR / f"qc_filtered_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    wb = Workbook(); ws = wb.active; ws.title = 'Filtered QC Report'
    fields = _fields(records)
    ws.append(fields)
    for r in records: ws.append([r.get(k, '') for k in fields])
    for cell in ws[1]: cell.font = cell.font.copy(bold=True)
    ws.freeze_panes = 'A2'
    for col in ws.columns:
        max_len = max(len(str(c.value or '')) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(12, max_len+2), 48)
    # Batch summary sheet
    ws2 = wb.create_sheet('Batch Summary')
    ws2.append(['Batch ID','Total Inspected','Passed','Failed','Failure %','Loss'])
    batches = {}
    for r in records:
        b = r.get('batch_id') or 'No Batch'
        batches.setdefault(b, {'total':0,'pass':0,'fail':0,'loss':0.0})
        batches[b]['total'] += 1
        if str(r.get('status','')).upper() == 'PASS': batches[b]['pass'] += 1
        if str(r.get('status','')).upper() == 'FAIL': batches[b]['fail'] += 1
        batches[b]['loss'] += float(r.get('total_loss') or 0)
    for b, data in batches.items():
        failure_pct = (data['fail']*100/data['total']) if data['total'] else 0
        ws2.append([b, data['total'], data['pass'], data['fail'], round(failure_pct,2), round(data['loss'],2)])
    for cell in ws2[1]: cell.font = cell.font.copy(bold=True)
    wb.save(path); return path

def export_pdf(records):
    path = EXPORT_DIR / f"qc_filtered_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    styles = getSampleStyleSheet(); story = []
    for line in build_report(records).split('\n'):
        if line.startswith('# '): story.append(Paragraph(line[2:], styles['Title'])); story.append(Spacer(1, 10))
        elif line.startswith('## '): story.append(Paragraph(line[3:], styles['Heading2'])); story.append(Spacer(1, 5))
        elif line.startswith('- '): story.append(Paragraph('• ' + line[2:], styles['BodyText'])); story.append(Spacer(1, 2))
        elif line.strip(): story.append(Paragraph(line, styles['BodyText'])); story.append(Spacer(1, 2))
        else: story.append(Spacer(1, 4))
    rows = [['Time', 'Product', 'Batch', 'Status', 'Failure Reason', 'Severity', 'Loss']]
    for r in records[:35]: rows.append([r.get('ts',''), r.get('product_type',''), r.get('batch_id',''), r.get('status',''), r.get('defect_type',''), r.get('severity',''), str(r.get('total_loss',0))])
    if len(rows) > 1:
        table = Table(rows, repeatRows=1)
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#111827')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),0.25,colors.grey),('FONTSIZE',(0,0),(-1,-1),7),('VALIGN',(0,0),(-1,-1),'TOP')]))
        story.append(Spacer(1, 12)); story.append(table)
    doc.build(story); return path
