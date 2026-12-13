"""Optional critical-defect e-mail alerting with safe local fallback."""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Any


def send_critical_alert(detection: dict[str, Any], batch_id: str = "") -> dict[str, Any]:
    host = os.getenv("SMTP_HOST", "").strip()
    recipient = os.getenv("ALERT_EMAIL_TO", "").strip()
    sender = os.getenv("SMTP_FROM", os.getenv("SMTP_USERNAME", "")).strip()
    if not host or not recipient or not sender:
        return {"sent": False, "reason": "SMTP alert settings are not configured."}
    msg = EmailMessage()
    msg["Subject"] = f"CRITICAL Packaging QC Alert — {detection.get('defect_type','Defect')}"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(
        "A critical packaging defect was detected automatically.\n\n"
        f"Batch: {batch_id or 'N/A'}\n"
        f"Product: {detection.get('product_type','Unknown Product')}\n"
        f"Defect: {detection.get('defect_type','Unknown')}\n"
        f"Class: {detection.get('defect_class','')}\n"
        f"Confidence: {float(detection.get('confidence',0))*100:.1f}%\n"
        f"Recommendation: {detection.get('recommendation','Review the item immediately.')}\n"
    )
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        use_ssl = os.getenv("SMTP_SSL", "false").lower() in {"1", "true", "yes"}
        smtp_cls = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
        with smtp_cls(host, port, timeout=15) as smtp:
            if not use_ssl and os.getenv("SMTP_STARTTLS", "true").lower() in {"1", "true", "yes"}:
                smtp.starttls()
            username = os.getenv("SMTP_USERNAME", "").strip()
            password = os.getenv("SMTP_PASSWORD", "")
            if username:
                smtp.login(username, password)
            smtp.send_message(msg)
        return {"sent": True, "reason": "Critical alert sent."}
    except Exception as exc:
        return {"sent": False, "reason": f"Alert delivery failed: {exc}"}
