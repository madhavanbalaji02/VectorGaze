"""
Report Generator — CSV and PDF export of session violation data.
PDF uses reportlab; CSV is stdlib only.
"""

import csv
import io
import base64
from typing import List, Dict, Any
from datetime import datetime


def export_csv(violations: List[Dict[str, Any]], query: str) -> bytes:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow([
        "timestamp_sec", "timestamp_fmt", "query",
        "clip_score", "vlm_confidence", "reasoning", "video_id",
    ])
    for v in violations:
        ts = v.get("timestamp", 0)
        m, s = divmod(int(ts), 60)
        w.writerow([
            ts, f"{m:02d}:{s:02d}", query,
            f"{v.get('clip_score', v.get('score', 0)):.4f}",
            f"{v.get('confidence', 0):.4f}",
            v.get("reasoning", ""),
            v.get("video_id", ""),
        ])
    return out.getvalue().encode()


def export_pdf(
    violations: List[Dict[str, Any]],
    query: str,
    total_frames: int,
    session_start: str,
) -> bytes:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
        )
        from PIL import Image as PILImage
    except ImportError:
        raise RuntimeError("reportlab is required for PDF export: pip install reportlab")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "VGTitle", fontSize=22, spaceAfter=14,
        textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold",
    )
    story.append(Paragraph("VisionGuard — Safety Audit Report", title_style))
    story.append(Spacer(1, 0.15 * inch))

    summary = [
        ["Session Start", session_start],
        ["Safety Query", query],
        ["Frames Analyzed", str(total_frames)],
        ["Violations Found", str(len(violations))],
        ["Detection Rate", f"{(len(violations) / max(total_frames, 1)) * 100:.1f}%"],
    ]
    t = Table(summary, colWidths=[2.2 * inch, 4 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#16213e")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (1, 0), (-1, -1), [colors.HexColor("#f5f5f5"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.25 * inch))

    story.append(Paragraph("Detected Violations", styles["Heading2"]))
    story.append(Spacer(1, 0.1 * inch))

    for idx, v in enumerate(violations):
        ts = v.get("timestamp", 0)
        m, s = divmod(int(ts), 60)
        vdata = [
            [f"Violation #{idx + 1}", f"Time: {m:02d}:{s:02d}"],
            ["CLIP Score", f"{v.get('clip_score', v.get('score', 0)):.1%}"],
            ["VLM Confidence", f"{v.get('confidence', 0):.1%}"],
            ["Reasoning", v.get("reasoning", "N/A")],
        ]
        vt = Table(vdata, colWidths=[2.2 * inch, 4 * inch])
        vt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#cc0044")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(vt)

        if "frame_base64" in v:
            try:
                raw = base64.b64decode(v["frame_base64"])
                pil = PILImage.open(io.BytesIO(raw))
                pil.thumbnail((320, 220))
                ibuf = io.BytesIO()
                pil.save(ibuf, format="JPEG")
                ibuf.seek(0)
                story.append(Spacer(1, 0.08 * inch))
                story.append(RLImage(ibuf, width=3.2 * inch, height=2.2 * inch))
            except Exception:
                pass

        story.append(Spacer(1, 0.2 * inch))

    doc.build(story)
    return buf.getvalue()
