"""
Alert System — Slack webhook and SMTP email notifications.
Both helpers return (success: bool, error: str) so callers can show UI feedback.
"""

import json
import smtplib
import base64
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from io import BytesIO
from typing import Optional, Tuple
import urllib.request
import urllib.error
from PIL import Image


def _thumb_b64(image: Image.Image, size: int = 320) -> str:
    img = image.copy()
    img.thumbnail((size, size))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def send_slack_alert(
    webhook_url: str,
    query: str,
    timestamp_str: str,
    clip_score: float,
    vlm_confidence: float,
    reasoning: str,
    frame_image: Optional[Image.Image] = None,
) -> Tuple[bool, str]:
    if not webhook_url.strip():
        return False, "Slack webhook URL is empty"

    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": "🚨 VisionGuard: Safety Violation"}},
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Query:*\n{query}"},
                {"type": "mrkdwn", "text": f"*Timestamp:*\n{timestamp_str}"},
                {"type": "mrkdwn", "text": f"*CLIP Score:*\n{clip_score:.1%}"},
                {"type": "mrkdwn", "text": f"*VLM Confidence:*\n{vlm_confidence:.1%}"},
            ],
        },
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Judge:* _{reasoning}_"}},
    ]

    payload = json.dumps({"blocks": blocks}).encode()
    req = urllib.request.Request(
        webhook_url.strip(),
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            return resp.status == 200, ""
    except urllib.error.URLError as e:
        return False, str(e)


def send_email_alert(
    smtp_server: str,
    smtp_port: int,
    sender: str,
    password: str,
    recipient: str,
    query: str,
    timestamp_str: str,
    clip_score: float,
    vlm_confidence: float,
    reasoning: str,
    frame_image: Optional[Image.Image] = None,
) -> Tuple[bool, str]:
    try:
        msg = MIMEMultipart()
        msg["Subject"] = f"[VisionGuard] Violation Detected — {query}"
        msg["From"] = sender
        msg["To"] = recipient

        body = f"""
<h2>🚨 Safety Violation Detected</h2>
<table cellpadding="6" border="1">
  <tr><td><b>Query</b></td><td>{query}</td></tr>
  <tr><td><b>Timestamp</b></td><td>{timestamp_str}</td></tr>
  <tr><td><b>CLIP Score</b></td><td>{clip_score:.1%}</td></tr>
  <tr><td><b>VLM Confidence</b></td><td>{vlm_confidence:.1%}</td></tr>
  <tr><td><b>Judge Says</b></td><td>{reasoning}</td></tr>
</table>
"""
        msg.attach(MIMEText(body, "html"))

        if frame_image is not None:
            buf = BytesIO()
            frame_image.save(buf, format="JPEG", quality=85)
            buf.seek(0)
            att = MIMEBase("image", "jpeg")
            att.set_payload(buf.read())
            encoders.encode_base64(att)
            att.add_header("Content-Disposition", "attachment", filename="violation.jpg")
            msg.attach(att)

        with smtplib.SMTP(smtp_server, smtp_port, timeout=10) as s:
            s.ehlo()
            s.starttls()
            s.login(sender, password)
            s.sendmail(sender, recipient, msg.as_string())
        return True, ""
    except Exception as e:
        return False, str(e)
