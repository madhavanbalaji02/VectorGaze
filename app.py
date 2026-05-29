"""
VisionGuard — Command Center
Production-grade edge-AI safety compliance dashboard.
Powered by CLIP + Moondream2 + YOLOv8 + LanceDB + Streamlit.
"""

import streamlit as st
import sys
import time
import base64
import numpy as np
import cv2
from pathlib import Path
from io import BytesIO
from PIL import Image
from datetime import datetime

sys.path.append(str(Path(__file__).parent / "src"))

from ingest import VideoProcessor
from db import VectorMemory
from reasoning import SafetyJudge, verify_violation, base64_to_pil
from device_utils import get_device, device_label
from live_feed import LiveFeedCapture, validate_rtsp
from detection import PersonDetector, TemporalDeduplicator
from alerts import send_slack_alert, send_email_alert
from reports import export_csv, export_pdf
from analytics import (
    init_db, start_session, end_session,
    get_recent_sessions, get_violations_over_time, get_violations_by_query,
)
from video_player import render_video_player

# ─────────────────────────── PAGE CONFIG ────────────────────────────
st.set_page_config(
    page_title="VisionGuard — Edge AI Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── CSS ────────────────────────────────────
st.markdown("""
<style>
  .stApp { background: linear-gradient(135deg,#0a0a0a 0%,#1a1a2e 100%); color:#00ff9f; }
  h1 { color:#00ff9f; text-shadow:0 0 20px #00ff9f; font-family:'Courier New',monospace;
       border-bottom:2px solid #00ff9f; padding-bottom:8px; }
  h2,h3 { color:#00d9ff; font-family:'Courier New',monospace; }
  [data-testid="stSidebar"] {
    background:linear-gradient(180deg,#16213e 0%,#0f3460 100%);
    border-right:2px solid #00ff9f; }
  .stButton>button {
    background:linear-gradient(90deg,#00ff9f 0%,#00d9ff 100%);
    color:#0a0a0a; font-weight:bold; border:none; border-radius:8px;
    padding:10px 24px; transition:all .3s; }
  .stButton>button:hover { box-shadow:0 0 20px #00ff9f; transform:scale(1.04); }
  .stProgress > div > div { background:linear-gradient(90deg,#00ff9f 0%,#00d9ff 100%); }
  .violation-card { background:rgba(255,255,255,.05); border:2px solid #ff0055;
    border-radius:12px; padding:20px; margin:10px 0;
    box-shadow:0 0 30px rgba(255,0,85,.3); }
  .safe-card { background:rgba(255,255,255,.05); border:2px solid #00ff9f;
    border-radius:12px; padding:20px; margin:10px 0;
    box-shadow:0 0 30px rgba(0,255,159,.3); }
  .stTextInput>div>div>input {
    background:rgba(255,255,255,.05); color:#00ff9f; border:1px solid #00ff9f; }
  /* Live badge */
  @keyframes livepulse {
    0%,100% { box-shadow:0 0 6px #ff0055; }
    50%      { box-shadow:0 0 22px #ff0055,0 0 40px #ff0055; }
  }
  .live-badge {
    background:#ff0055; color:#fff; font-weight:bold; font-size:.85rem;
    padding:3px 14px; border-radius:4px; display:inline-block;
    animation:livepulse 1.4s infinite; letter-spacing:.1em; }
  /* Confidence gauge */
  .score-bar-wrap { background:rgba(255,255,255,.07); border-radius:6px;
    height:8px; margin:4px 0; overflow:hidden; }
  .score-bar { height:8px; border-radius:6px; transition:width .3s; }
  /* Query badge colours */
  .badge-q0 { background:#ff0055; color:#fff; padding:2px 10px;
    border-radius:12px; font-size:.75rem; font-weight:bold; }
  .badge-q1 { background:#ff8800; color:#000; padding:2px 10px;
    border-radius:12px; font-size:.75rem; font-weight:bold; }
  .badge-q2 { background:#ffe600; color:#000; padding:2px 10px;
    border-radius:12px; font-size:.75rem; font-weight:bold; }
  .badge-q3 { background:#00ff9f; color:#000; padding:2px 10px;
    border-radius:12px; font-size:.75rem; font-weight:bold; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── CONSTANTS ──────────────────────────────
BADGE_COLORS = ["#ff0055", "#ff8800", "#ffe600", "#00ff9f"]
BADGE_CSS    = ["badge-q0", "badge-q1", "badge-q2", "badge-q3"]

PRESET_QUERIES = {
    "PPE Compliance": [
        "worker with bare head (no hard hat)",
        "person without safety vest",
    ],
    "Forklift Safety": [
        "person standing in forklift path",
        "forklift operating near pedestrians",
    ],
    "Emergency Exit": [
        "blocked emergency exit door",
        "fire exit obstructed by boxes",
    ],
    "Fire Hazard": [
        "open flame near flammable material",
        "smoke visible inside building",
    ],
}

# ─────────────────────────── SESSION STATE ──────────────────────────
_DEFAULTS = dict(
    queries=["worker with bare head"],
    processed_video=False,
    results_by_query={},
    session_id=None,
    source_mode="Upload Video",
    live_capture=None,
    live_running=False,
    loop_count=0,
    slack_webhook="",
    email_cfg={},
    alert_mode="every",   # "every" | "once"
    alerted_this_session=False,
    sensitivity=0.05,
    top_k=5,
    cooldown=10.0,
    enable_yolo=True,
    enable_vlm=True,
)
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ─────────────────────────── MODEL LOADING ──────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    prog = st.progress(0, text="⚙️ Initialising VisionGuard…")
    prog.progress(10, text="🧠 Loading CLIP (ViT-B/32)…")
    processor = VideoProcessor()
    prog.progress(40, text="🗄️  Connecting to LanceDB…")
    db = VectorMemory()
    prog.progress(70, text="🤖 Warming up Moondream2 VLM…")
    judge = SafetyJudge()
    prog.progress(90, text="🔍 Loading YOLOv8n…")
    detector = PersonDetector()
    prog.progress(100, text="✅ All models ready")
    time.sleep(0.4)
    prog.empty()
    return processor, db, judge, detector


# ─────────────────────────── HELPERS ────────────────────────────────
def fmt_ts(secs: float) -> str:
    m, s = divmod(int(secs), 60)
    return f"{m:02d}:{s:02d}"


def score_bar_html(score: float, color: str = "#00ff9f") -> str:
    pct = int(score * 100)
    return (
        f'<div class="score-bar-wrap">'
        f'<div class="score-bar" style="width:{pct}%;background:{color};"></div>'
        f'</div><small style="color:{color}">{pct}%</small>'
    )


def _frame_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _safe_query(q: str, safe_table: dict) -> str:
    q_l = q.lower()
    for key, val in [
        (("bare head", "without"), "construction worker wearing hard hat helmet"),
        (("no helmet", "not wearing"), "worker with hard hat and safety helmet"),
        (("no vest", "no safety vest"), "worker wearing safety vest and PPE"),
        (("forklift", "vehicle"), "safe pedestrian-free zone"),
        (("exit", "door"), "clear unobstructed emergency exit"),
        (("fire", "smoke"), "safe area no fire or smoke"),
    ]:
        if any(k in q_l for k in key):
            return val
    return q.replace("without", "with").replace("no ", "") + " with full safety equipment"


def _run_contrastive_search(db, processor, query: str, safe_query: str,
                             video_id: str, top_k: int, sensitivity: float):
    v_emb = processor.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    s_emb = processor.model.encode([safe_query], normalize_embeddings=True, show_progress_bar=False)[0]
    candidates = db.search_similar(v_emb, top_k=top_k * 2, video_id=video_id)

    passed = []
    gaps = []
    for c in candidates:
        fv = c.get("_vector")
        if fv is None:
            if c["score"] > 0.35:
                c["gap"] = 0.0
                passed.append(c)
            gaps.append(0.0)
            continue
        fv = np.array(fv)
        vscore = float(np.dot(fv, v_emb))
        sscore = float(np.dot(fv, s_emb))
        gap = vscore - sscore
        gaps.append(gap)
        if gap > sensitivity:
            c["score"] = vscore
            c["safe_score"] = sscore
            c["gap"] = gap
            passed.append(c)

    return passed, gaps, candidates


def _dispatch_alerts(violation: dict, query: str, query_idx: int) -> None:
    """Fire Slack and/or email alerts if configured and mode allows."""
    if st.session_state.alert_mode == "once" and st.session_state.alerted_this_session:
        return

    ts_str = fmt_ts(violation.get("timestamp", 0))
    clip   = violation.get("clip_score", violation.get("score", 0))
    vlm    = violation.get("confidence", 0)
    reason = violation.get("reasoning", "")

    frame_img = None
    if "frame_base64" in violation:
        try:
            frame_img = base64_to_pil(violation["frame_base64"])
        except Exception:
            pass

    if st.session_state.slack_webhook:
        ok, err = send_slack_alert(
            st.session_state.slack_webhook, query, ts_str, clip, vlm, reason, frame_img
        )
        if not ok:
            st.toast(f"Slack alert failed: {err}", icon="⚠️")

    cfg = st.session_state.email_cfg
    if cfg.get("enabled") and cfg.get("recipient"):
        ok, err = send_email_alert(
            cfg.get("smtp_server", "smtp.gmail.com"),
            int(cfg.get("smtp_port", 587)),
            cfg.get("sender", ""),
            cfg.get("password", ""),
            cfg.get("recipient", ""),
            query, ts_str, clip, vlm, reason, frame_img,
        )
        if not ok:
            st.toast(f"Email alert failed: {err}", icon="⚠️")

    st.session_state.alerted_this_session = True


def _display_violation_card(v: dict, query: str, qi: int, detector: PersonDetector) -> None:
    st.markdown('<div class="violation-card">', unsafe_allow_html=True)
    badge_css = BADGE_CSS[qi % 4]
    st.markdown(f'<span class="{badge_css}">{query[:40]}</span>', unsafe_allow_html=True)

    frame_img = base64_to_pil(v["frame_base64"])

    # YOLO overlay
    person_count = 0
    if st.session_state.enable_yolo and detector.available and frame_img is not None:
        arr = np.array(frame_img)
        dets = detector.detect(arr)
        person_count = len(dets)
        if dets:
            arr = detector.draw_boxes(arr, dets)
            frame_img = Image.fromarray(arr)

    if frame_img:
        st.image(frame_img, use_container_width=True)

    st.markdown(f"**⏱️ Timestamp:** {fmt_ts(v['timestamp'])}")
    if person_count:
        st.markdown(f"**👤 Persons detected:** {person_count}")

    clip_s  = v.get("clip_score", v.get("score", 0))
    vlm_s   = v.get("confidence", 0)
    gap_s   = v.get("gap", 0)

    st.markdown("**CLIP similarity:**")
    st.markdown(score_bar_html(clip_s, "#00d9ff"), unsafe_allow_html=True)
    st.markdown("**VLM confidence:**")
    st.markdown(score_bar_html(vlm_s, "#ff0055"), unsafe_allow_html=True)
    if gap_s:
        st.markdown(f"**Contrastive gap:** `{gap_s:.3f}`")

    st.info(f"🤖 **Judge:** {v.get('reasoning','—')}")
    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────── SIDEBAR ────────────────────────────────
def render_sidebar(processor, db, detector):
    with st.sidebar:
        st.markdown("## 🛡️ VisionGuard")

        device = get_device()
        st.markdown(
            f"<small>⚡ **Device:** {device_label(device)}</small>"
            + (" &nbsp; 🔍 YOLO ready" if detector.available else " &nbsp; ⚠️ YOLO N/A"),
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # ── Source selector
        st.markdown("### 📹 Video Source")
        source_options = ["Upload Video", "Loop Video", "Webcam", "RTSP Stream"]
        st.session_state.source_mode = st.selectbox(
            "Source", source_options,
            index=source_options.index(st.session_state.source_mode),
            key="source_selector",
        )

        # Dynamic inputs per source
        if st.session_state.source_mode in ("Upload Video", "Loop Video"):
            uploaded = st.file_uploader(
                "Upload Video", type=["mp4", "avi", "mov"],
                help="Factory safety footage",
            )
            st.session_state.uploaded_file = uploaded

        if st.session_state.source_mode == "Loop Video":
            st.session_state.loop_speed = st.slider(
                "Loop speed", 0.5, 4.0, 1.0, 0.1, key="speed_sl"
            )

        if st.session_state.source_mode == "Webcam":
            st.session_state.webcam_index = st.number_input(
                "Webcam index", 0, 10, 0, key="cam_idx"
            )

        if st.session_state.source_mode == "RTSP Stream":
            st.session_state.rtsp_url = st.text_input(
                "RTSP URL", "rtsp://", key="rtsp_url_input"
            )
            if st.button("🔗 Validate Stream", use_container_width=True):
                ok, err = validate_rtsp(st.session_state.rtsp_url)
                if ok:
                    st.success("Stream OK")
                else:
                    st.error(err)

        st.markdown("---")

        # ── Multi-query panel
        st.markdown("### 🔍 Safety Queries")

        new_queries = []
        for qi, q in enumerate(st.session_state.queries):
            col_q, col_rm = st.columns([5, 1])
            with col_q:
                val = st.text_input(
                    f"Query {qi+1}", q,
                    key=f"query_{qi}",
                    label_visibility="collapsed",
                )
                new_queries.append(val)
            with col_rm:
                if st.button("✕", key=f"rm_{qi}", help="Remove") and len(st.session_state.queries) > 1:
                    st.session_state.queries.pop(qi)
                    st.rerun()

        st.session_state.queries = new_queries

        if len(st.session_state.queries) < 4:
            if st.button("➕ Add Query", use_container_width=True):
                st.session_state.queries.append("")
                st.rerun()

        # Preset templates
        with st.expander("📋 Preset Templates"):
            for name, qs in PRESET_QUERIES.items():
                if st.button(name, key=f"preset_{name}", use_container_width=True):
                    st.session_state.queries = list(qs[:4])
                    st.rerun()

        with st.expander("💡 Query Tips"):
            st.markdown("""
**Describe what IS visible, not what's missing.**

✅ `"worker with bare head"` — CLIP understands this
✅ `"person in casual clothes"` — concrete visual
❌ ~~`"no hard hat"`~~ — negation confuses CLIP
            """)

        st.markdown("---")

        # ── Detection settings
        st.markdown("### ⚙️ Detection Settings")
        st.session_state.top_k = st.slider("Candidate frames", 3, 15, st.session_state.top_k, key="topk_sl")
        st.session_state.sensitivity = st.slider(
            "Contrastive gap threshold", -0.20, 0.20, st.session_state.sensitivity, 0.01, key="sens_sl",
            help="Higher = stricter. Lower = more detections.",
        )
        st.session_state.cooldown = st.slider(
            "Dedup cooldown (s)", 1.0, 60.0, st.session_state.cooldown, 1.0, key="cool_sl",
        )
        st.session_state.enable_yolo = st.toggle("YOLOv8 bounding boxes", st.session_state.enable_yolo)
        st.session_state.enable_vlm  = st.toggle("Moondream2 VLM verify",  st.session_state.enable_vlm)

        st.markdown("---")

        # ── DB stats
        st.markdown("### 📊 Database")
        stats = db.get_stats()
        c1, c2 = st.columns(2)
        c1.metric("Frames", stats.get("total_frames", 0))
        c2.metric("Videos", stats.get("num_videos", 0))

        if st.button("🗑️ Clear DB", use_container_width=True):
            db.clear_table()
            st.session_state.processed_video = False
            st.session_state.results_by_query = {}
            st.rerun()

        # Quick demo
        st.markdown("---")
        if st.button("🚀 Quick Demo", use_container_width=True):
            st.session_state.queries = ["worker with bare head", "person without safety vest"]
            st.info("Queries set! Upload a construction site video and click Process.")


# ─────────────────────────── TAB: LIVE MONITOR ──────────────────────
def tab_monitor(processor, db, judge, detector):
    mode = st.session_state.source_mode

    if mode in ("Upload Video", "Loop Video"):
        _handle_upload_flow(processor, db, judge, detector, loop=(mode == "Loop Video"))
    elif mode == "Webcam":
        _handle_live_flow(processor, detector, source=st.session_state.get("webcam_index", 0))
    elif mode == "RTSP Stream":
        _handle_live_flow(processor, detector, source=st.session_state.get("rtsp_url", ""))


# ── Upload / Loop flow (the existing pipeline, enhanced) ─────────────
def _handle_upload_flow(processor, db, judge, detector, loop=False):
    uploaded = st.session_state.get("uploaded_file")

    if uploaded is None:
        _render_landing()
        return

    # Save temp file
    Path("./data").mkdir(exist_ok=True)
    video_path = f"./data/temp_{uploaded.name}"
    with open(video_path, "wb") as f:
        f.write(uploaded.getbuffer())

    if loop:
        st.markdown('<span class="live-badge">● LOOP</span>', unsafe_allow_html=True)
        speed = st.session_state.get("loop_speed", 1.0)
        st.caption(f"Loop speed: {speed}x — file replays at {speed}x normal rate")

    # ── Step 1: Process video ────────────────────────────────────────
    if not st.session_state.processed_video:
        col_proc, _ = st.columns([1, 2])
        with col_proc:
            if st.button("▶️  Process Video & Extract Features", use_container_width=True):
                t0 = time.time()
                progress = st.progress(0, text="Extracting frames…")
                try:
                    if loop:
                        vid_id = f"loop_{uploaded.name}"
                        frames = processor.extract_frames(
                            video_path, video_id=vid_id, loop_offset=0
                        )
                    else:
                        vid_id = uploaded.name
                        frames = processor.extract_frames(video_path, video_id=vid_id)

                    progress.progress(60, text="Embedding & indexing…")
                    db.insert_frames(frames)
                    progress.progress(100)
                    elapsed = time.time() - t0
                    st.success(f"✅ {len(frames)} frames indexed in {elapsed:.1f}s")
                    st.session_state.processed_video = True
                    st.session_state.alerted_this_session = False
                    time.sleep(0.5)
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ {e}")
        return

    st.success("✅ Video indexed — ready to search")
    vid_id = (f"loop_{uploaded.name}" if loop else uploaded.name)

    # ── Step 2: Multi-query search ────────────────────────────────────
    if st.button("🎯 Search All Queries", type="primary", use_container_width=True):
        dedup = TemporalDeduplicator(st.session_state.cooldown)
        results_map = {}

        for qi, query in enumerate(st.session_state.queries):
            if not query.strip():
                continue
            safe_q = _safe_query(query, {})
            st.markdown(
                f'<span class="{BADGE_CSS[qi % 4]}">Query {qi+1}: {query[:50]}</span>',
                unsafe_allow_html=True,
            )

            with st.spinner(f"Searching: {query[:40]}…"):
                t_s = time.time()
                candidates, gaps, all_cands = _run_contrastive_search(
                    db, processor, query, safe_q, vid_id,
                    st.session_state.top_k, st.session_state.sensitivity
                )
                search_ms = int((time.time() - t_s) * 1000)

            # Preview gap scores
            if all_cands:
                prev_cols = st.columns(min(5, len(all_cands)))
                for ci, (cand, gap) in enumerate(zip(all_cands, gaps)):
                    with prev_cols[ci % 5]:
                        st.metric(
                            f"F{ci+1}",
                            f"{gap:.3f}",
                            delta="pass" if gap > st.session_state.sensitivity else "skip",
                        )

            # Dedup filter
            deduped = [
                c for c in candidates
                if dedup.should_alert(vid_id, query, c.get("timestamp", 0))
            ]

            # VLM verification
            violations, safe_frames = [], []
            if st.session_state.enable_vlm and deduped:
                vp = st.progress(0, text="VLM verifying…")
                t_v = time.time()
                for ii, c in enumerate(deduped):
                    try:
                        img = base64_to_pil(c["frame_base64"])
                        is_viol, reason = verify_violation(img, query)
                        c["is_violation"] = is_viol
                        c["confidence"] = 0.9 if is_viol else 0.1
                        c["reasoning"] = reason
                        c["clip_score"] = c["score"]
                        c["query"] = query
                    except Exception as ex:
                        c["is_violation"] = c["score"] > 0.35
                        c["confidence"] = c["score"]
                        c["reasoning"] = f"VLM unavailable ({ex})"
                        c["clip_score"] = c["score"]
                        c["query"] = query

                    (violations if c["is_violation"] else safe_frames).append(c)
                    vp.progress((ii + 1) / len(deduped))
                vlm_ms = int((time.time() - t_v) * 1000)
                vp.empty()
            else:
                # Skip VLM — treat all CLIP-passed frames as violations
                for c in deduped:
                    c["is_violation"] = True
                    c["confidence"] = c["score"]
                    c["reasoning"] = "VLM skipped (disabled)"
                    c["clip_score"] = c["score"]
                    c["query"] = query
                    violations.append(c)
                vlm_ms = 0

            results_map[query] = {"violations": violations, "safe": safe_frames}
            st.caption(
                f"🕒 Search {search_ms}ms · VLM {vlm_ms}ms — "
                f"{len(violations)} violation(s) | {len(safe_frames)} safe"
            )

        st.session_state.results_by_query = results_map

        # Persist to analytics DB
        all_viols = [v for r in results_map.values() for v in r["violations"]]
        if all_viols:
            queries_str = " | ".join(q for q in results_map if results_map[q]["violations"])
            sid = start_session(vid_id, queries_str)
            total = db.get_stats().get("total_frames", 0)
            end_session(sid, total, all_viols)

    # ── Step 3: Results ───────────────────────────────────────────────
    if st.session_state.results_by_query:
        _render_results(st.session_state.results_by_query, detector, vid_id)


def _render_results(results_by_query: dict, detector: PersonDetector, vid_id: str):
    all_violations = [v for r in results_by_query.values() for v in r["violations"]]
    all_safe       = [s for r in results_by_query.values() for s in r["safe"]]

    if all_violations:
        st.markdown(f"## ⚠️ {len(all_violations)} Violation(s) Detected")
        cols = st.columns(min(3, len(all_violations)))
        for idx, v in enumerate(all_violations):
            with cols[idx % 3]:
                qi = list(results_by_query.keys()).index(v.get("query", ""))
                _display_violation_card(v, v.get("query", "?"), qi, detector)
            # Fire alerts
            _dispatch_alerts(v, v.get("query", "?"), 0)
    else:
        st.success("✅ No violations found in top candidates")

    if all_safe:
        with st.expander(f"✅ {len(all_safe)} Safe Frames"):
            sc = st.columns(3)
            for ii, s in enumerate(all_safe):
                with sc[ii % 3]:
                    st.markdown('<div class="safe-card">', unsafe_allow_html=True)
                    img = base64_to_pil(s["frame_base64"])
                    if img:
                        st.image(img, use_container_width=True)
                    st.markdown(f"**⏱️ {fmt_ts(s['timestamp'])}**")
                    st.markdown("</div>", unsafe_allow_html=True)

    # Export row
    st.markdown("---")
    ec1, ec2, _ = st.columns([1, 1, 3])
    with ec1:
        q_label = list(results_by_query.keys())[0] if results_by_query else "multi"
        csv_bytes = export_csv(all_violations, q_label)
        st.download_button(
            "📥 Export CSV", csv_bytes,
            file_name=f"visionguard_{vid_id[:20]}_{datetime.now():%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )
    with ec2:
        if st.button("📄 Export PDF"):
            try:
                total = sum(len(r["violations"]) + len(r["safe"]) for r in results_by_query.values())
                pdf_bytes = export_pdf(all_violations, q_label, total, datetime.now().strftime("%Y-%m-%d %H:%M"))
                st.download_button(
                    "💾 Download PDF", pdf_bytes,
                    file_name=f"visionguard_{vid_id[:20]}_{datetime.now():%Y%m%d_%H%M}.pdf",
                    mime="application/pdf",
                )
            except RuntimeError as e:
                st.warning(str(e))


# ── Live / Webcam / RTSP flow ─────────────────────────────────────────
def _handle_live_flow(processor, detector, source):
    cap: LiveFeedCapture = st.session_state.live_capture

    # Status row
    live_col, fps_col, buf_col = st.columns([2, 1, 1])

    if not st.session_state.live_running:
        with live_col:
            if st.button("▶️  Start Live Feed", use_container_width=True):
                if cap is None or not cap.is_running():
                    cap = LiveFeedCapture()
                    ok = cap.start(source, loop=False, speed=1.0)
                    if not ok:
                        st.error(f"Cannot open source: {source}")
                        return
                    st.session_state.live_capture = cap
                st.session_state.live_running = True
                st.rerun()
        _render_camera_grid()
        return

    # Running
    with live_col:
        st.markdown('<span class="live-badge">● LIVE</span>', unsafe_allow_html=True)
    stop = st.button("⏹ Stop Feed")
    if stop:
        if cap:
            cap.stop()
        st.session_state.live_running = False
        st.session_state.live_capture = None
        st.rerun()

    frame_holder = st.empty()
    alert_holder = st.empty()

    frame = cap.get_frame(timeout=0.2) if cap else None
    if frame is not None:
        rgb = _frame_to_rgb(frame)

        # Annotate with YOLO
        person_count = 0
        if st.session_state.enable_yolo and detector.available:
            dets = detector.detect(rgb)
            person_count = len(dets)
            if dets:
                rgb = detector.draw_boxes(rgb, dets)

        frame_holder.image(rgb, channels="RGB", use_container_width=True)
        fps_col.metric("Capture FPS", f"{cap.live_fps:.1f}" if cap else "—")
        buf_col.metric("Queue", cap.queue_size() if cap else 0)

        if person_count:
            alert_holder.caption(f"👤 {person_count} person(s) detected in frame")

    time.sleep(0.08)  # ~12 fps display
    st.rerun()


def _render_camera_grid():
    """2×2 placeholder grid for future multi-camera support."""
    st.markdown("### 📷 Camera Grid (Preview Mode)")
    r1 = st.columns(2)
    r2 = st.columns(2)
    for idx, col in enumerate(r1 + r2):
        with col:
            st.markdown(
                f"""<div style="background:rgba(255,255,255,.04);border:1px solid #00ff9f33;
                border-radius:8px;padding:40px;text-align:center;color:#00ff9f44">
                📷 Camera {idx+1}<br/><small>Stream not connected</small></div>""",
                unsafe_allow_html=True,
            )


def _render_landing():
    st.info("👈 Upload a video from the sidebar to begin")
    st.markdown("## 🚀 How It Works")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("### 1️⃣ Ingest\nExtract frames @ 0.5 fps and embed with CLIP")
    c2.markdown("### 2️⃣ Search\nContrastive vector search filters candidates")
    c3.markdown("### 3️⃣ Verify\nMoondream2 VLM confirms real violations")
    c4.markdown("### 4️⃣ Alert\nSlack / email notify with frame thumbnails")

    st.markdown("---")
    st.markdown("## 🎯 Example Queries")
    st.code(
        "worker with bare head\n"
        "person without safety vest\n"
        "forklift near pedestrian zone\n"
        "blocked emergency exit\n"
        "open flame near machinery"
    )


# ─────────────────────────── TAB: ANALYTICS ─────────────────────────
def tab_analytics():
    st.markdown("## 📊 Analytics Dashboard")
    init_db()

    # KPI row
    sessions = get_recent_sessions(limit=100)
    total_sessions   = len(sessions)
    total_violations = sum(s.get("violation_count", 0) for s in sessions)
    avg_conf         = (
        sum(s.get("avg_vlm_conf", 0) for s in sessions) / max(total_sessions, 1)
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Total Sessions", total_sessions)
    k2.metric("Total Violations", total_violations)
    k3.metric("Avg VLM Confidence", f"{avg_conf:.1%}")

    st.markdown("---")

    # Violations over time
    chart_data = get_violations_over_time(days=30)
    if chart_data:
        import pandas as pd
        df = pd.DataFrame(chart_data).set_index("day")
        st.markdown("### 📈 Violations Over Time (last 30 days)")
        st.line_chart(df["count"])
    else:
        st.info("No violation history yet. Run a search to populate analytics.")

    # Violations by query
    by_query = get_violations_by_query()
    if by_query:
        import pandas as pd
        st.markdown("### 🔍 Violations by Query")
        df_q = pd.DataFrame(by_query).set_index("query")
        st.bar_chart(df_q["count"])

    # Recent sessions table
    st.markdown("### 🕓 Recent Sessions")
    recent = get_recent_sessions(limit=10)
    if recent:
        import pandas as pd
        df_s = pd.DataFrame(recent)[[
            "started_at", "video_id", "query",
            "total_frames", "violation_count", "avg_clip_score", "avg_vlm_conf",
        ]]
        df_s.columns = ["Started", "Video", "Query", "Frames", "Violations", "Avg CLIP", "Avg VLM"]
        st.dataframe(df_s, use_container_width=True)
    else:
        st.info("No sessions recorded yet.")


# ─────────────────────────── TAB: SETTINGS ──────────────────────────
def tab_settings():
    st.markdown("## ⚙️ Settings & Notifications")

    st.markdown("### 🔔 Slack Alerts")
    sc1, sc2 = st.columns([3, 1])
    with sc1:
        wh = st.text_input(
            "Slack Webhook URL",
            st.session_state.slack_webhook,
            type="password",
            key="slack_wh_input",
        )
        st.session_state.slack_webhook = wh
    with sc2:
        if st.button("Test Slack", use_container_width=True):
            ok, err = send_slack_alert(wh, "Test Query", "00:01", 0.75, 0.9, "Test from VisionGuard")
            st.success("Sent!") if ok else st.error(err)

    st.markdown("---")
    st.markdown("### 📧 Email Alerts (Gmail App Password)")
    with st.expander("Configure email"):
        cfg = st.session_state.email_cfg
        cfg["enabled"]     = st.toggle("Enable email alerts", cfg.get("enabled", False))
        cfg["sender"]      = st.text_input("Sender Gmail", cfg.get("sender", ""))
        cfg["password"]    = st.text_input("App password", cfg.get("password", ""), type="password")
        cfg["recipient"]   = st.text_input("Recipient", cfg.get("recipient", ""))
        cfg["smtp_server"] = st.text_input("SMTP server", cfg.get("smtp_server", "smtp.gmail.com"))
        cfg["smtp_port"]   = st.number_input("SMTP port", 1, 65535, int(cfg.get("smtp_port", 587)))
        st.session_state.email_cfg = cfg

    st.markdown("---")
    st.markdown("### 🔔 Alert Frequency")
    st.session_state.alert_mode = st.radio(
        "When to alert",
        ["every", "once"],
        format_func=lambda x: "Every violation" if x == "every" else "Once per session",
        index=0 if st.session_state.alert_mode == "every" else 1,
    )

    st.markdown("---")
    st.markdown("### 🐳 Docker Quickstart")
    st.code(
        "docker compose up\n"
        "# Then open http://localhost:8501",
        language="bash",
    )

    st.markdown("### 🔧 Setup Verification")
    if st.button("Run check_setup.py"):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "check_setup.py"],
            capture_output=True, text=True, cwd=str(Path(__file__).parent),
        )
        st.code(result.stdout + result.stderr)


# ─────────────────────────── MAIN ────────────────────────────────────
def main():
    # Header
    st.markdown("# 🛡️ VisionGuard")
    st.markdown(
        "**Zero-Shot Edge AI Safety Compliance** — "
        "CLIP + Moondream2 + YOLOv8 + LanceDB"
    )
    st.markdown("---")

    processor, db, judge, detector = load_models()

    # Sidebar
    render_sidebar(processor, db, detector)

    # Tabs
    t_monitor, t_player, t_analytics, t_settings = st.tabs([
        "🎥 Live Monitor", "🎬 Video Player", "📊 Analytics", "⚙️ Settings",
    ])

    with t_monitor:
        tab_monitor(processor, db, judge, detector)

    with t_player:
        render_video_player(processor, db, judge, detector)

    with t_analytics:
        tab_analytics()

    with t_settings:
        tab_settings()


if __name__ == "__main__":
    main()
