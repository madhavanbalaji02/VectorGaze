"""
Video Player — Interactive frame browser, per-frame analysis, and full-video pipeline.
Entry point: render_video_player(processor, db, judge, detector)
Called from the "🎬 Video Player" tab in app.py.
"""

import streamlit as st
import cv2
import numpy as np
import base64
import time
import urllib.request
from pathlib import Path
from PIL import Image
from io import BytesIO
from typing import Optional, List, Dict, Any


# ─────────────────────── Constants ──────────────────────────────────
_SAMPLE_DIR = Path("data/sample_videos")
_FRAMES_DIR = Path("data/frames")

_PRESET_QUERIES = [
    ("🪖 No hard hat",      "worker with bare head no hard hat"),
    ("🦺 No safety vest",   "person not wearing safety vest"),
    ("🚜 Forklift in zone", "forklift operating near pedestrian zone"),
    ("🚪 Blocked exit",     "blocked emergency exit door obstructed"),
]

_SAMPLE_URLS = [
    ("https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4",
     "fire_hazard_demo.mp4"),
    ("https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/SubaruOutbackOnStreetAndDirt.mp4",
     "outdoor_demo.mp4"),
]

# ─────────────────────── Session state ──────────────────────────────
_VP_DEFAULTS: Dict[str, Any] = dict(
    vp_video_path=None,
    vp_metadata=None,
    vp_query="person not wearing hard hat",
    vp_clip_thresh=0.25,
    vp_vlm_thresh=0.50,
    vp_cooldown=10.0,
    vp_analysis_results=[],
    vp_full_done=False,
    vp_run_full=False,
    vp_jump_frame=None,
    vp_source="Sample Video",
    vp_sample_banner=False,
)


def _init_state() -> None:
    for k, v in _VP_DEFAULTS.items():
        st.session_state.setdefault(k, v)


# ─────────────────────── Video utilities ────────────────────────────
def _get_metadata(video_path: str) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "fps": fps,
        "total_frames": max(total, 1),
        "duration": total / fps,
        "width": width,
        "height": height,
        "filename": Path(video_path).name,
    }


def _read_frame(video_path: str, frame_idx: int) -> Optional[np.ndarray]:
    """Extract one frame by index; returns RGB array or None."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None


def _ensure_sample() -> Optional[str]:
    """Return path to an existing sample video, or download/generate one."""
    _SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [p for p in (
            list(_SAMPLE_DIR.glob("*.mp4"))
            + list(_SAMPLE_DIR.glob("*.avi"))
            + list(_SAMPLE_DIR.glob("*.mov"))
        ) if p.stat().st_size > 10_000],
        key=lambda p: p.stat().st_size, reverse=True,
    )
    if existing:
        return str(existing[0])

    # Try downloading with SSL verification disabled (public sample files only)
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    for url, fname in _SAMPLE_URLS:
        dest = _SAMPLE_DIR / fname
        try:
            with urllib.request.urlopen(url, context=ctx, timeout=15) as resp:
                dest.write_bytes(resp.read())
            if dest.stat().st_size > 10_000:
                return str(dest)
        except Exception:
            continue

    # Last resort: generate a synthetic demo video
    return _generate_demo_video()


def _generate_demo_video() -> Optional[str]:
    """Create a synthetic construction-site demo video using OpenCV."""
    dest = _SAMPLE_DIR / "construction_site_demo.mp4"
    W, H, FPS, SECS = 640, 480, 25, 40
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(dest), fourcc, FPS, (W, H))
    if not vw.isOpened():
        return None

    rng = np.random.default_rng(42)
    for fi in range(FPS * SECS):
        t = fi / FPS
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = (18, 18, 36)
        cv2.rectangle(img, (0, 360), (W, H), (30, 28, 22), -1)
        for x in range(0, W, 80):
            cv2.rectangle(img, (x, 0), (x + 2, 360), (45, 45, 60), -1)
        cv2.rectangle(img, (480, 180), (620, 360), (70, 70, 80), -1)

        if 20 <= t < 25:
            fx = int(40 + (t - 20) * 80)
            cv2.rectangle(img, (fx, 300), (fx + 80, 360), (180, 120, 0), -1)
            cv2.putText(img, "FORKLIFT", (fx, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)

        w1x = int(100 + 30 * np.sin(t * 0.4))
        cv2.rectangle(img, (w1x, 280), (w1x + 30, 350), (80, 120, 200), -1)
        cv2.circle(img, (w1x + 15, 265), 15, (220, 180, 140), -1)
        if (t < 15) or (t >= 30):
            cv2.rectangle(img, (w1x + 2, 248), (w1x + 28, 260), (255, 200, 0), -1)
        if t >= 8:
            w2x = int(280 + 20 * np.cos(t * 0.3))
            cv2.rectangle(img, (w2x, 290), (w2x + 28, 355), (60, 160, 90), -1)
            cv2.circle(img, (w2x + 14, 276), 13, (200, 165, 120), -1)
            if t < 18:
                cv2.rectangle(img, (w2x + 2, 258), (w2x + 26, 269), (255, 200, 0), -1)

        cv2.rectangle(img, (0, 0), (W, 22), (10, 10, 20), -1)
        cv2.putText(
            img,
            f"{int(t//60):02d}:{int(t%60):02d}  Frame {fi:04d}  |  VisionGuard Demo",
            (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 160), 1,
        )
        vw.write(img)

    vw.release()
    return str(dest) if dest.exists() and dest.stat().st_size > 1000 else None


# ─────────────────────── HTML components ────────────────────────────
def _heatmap_html(results: List[Dict], duration: float) -> str:
    """Colored bar: red = violation, green = safe, dark = unanalyzed."""
    if not results or duration <= 0:
        return (
            '<div style="height:14px;background:#0d0d1a;border-radius:4px;'
            'border:1px solid #00ff9f22;width:100%;"></div>'
        )
    inner = ""
    for r in results:
        ts  = r.get("timestamp", 0)
        pct = min(ts / duration * 100, 99.0)
        seg_w = max(1.2, 100.0 / len(results))
        col = "#FF4444" if r.get("is_violation") else "#00FF88"
        inner += (
            f'<div style="position:absolute;left:{pct:.2f}%;width:{seg_w:.2f}%;'
            f'height:100%;background:{col};opacity:.88;border-radius:1px;"></div>'
        )
    return (
        '<div style="position:relative;height:14px;background:#0d0d1a;'
        'border-radius:4px;width:100%;overflow:hidden;'
        'border:1px solid #00ff9f33;">'
        f"{inner}</div>"
    )


def _timeline_html(violations: List[Dict], duration: float) -> str:
    """Horizontal timeline with red marker pins at violation timestamps."""
    if not violations or duration <= 0:
        return ""
    markers = ""
    for v in violations:
        ts  = v.get("timestamp", 0)
        pct = min(ts / duration * 100, 99.0)
        m, s = divmod(int(ts), 60)
        label = f"{m:02d}:{s:02d}"
        markers += (
            f'<div style="position:absolute;left:{pct:.2f}%;'
            f'transform:translateX(-50%);text-align:center;top:0;">'
            f'<div style="width:3px;height:20px;background:#FF4444;margin:0 auto;'
            f'box-shadow:0 0 8px #FF4444;border-radius:2px;"></div>'
            f'<div style="font-size:9px;color:#FF4444;font-family:monospace;'
            f'white-space:nowrap;margin-top:2px;">{label}</div></div>'
        )
    track = (
        '<div style="position:absolute;top:10px;left:0;right:0;height:2px;'
        'background:linear-gradient(90deg,#00ff9f44,#00d9ff44);"></div>'
    )
    return (
        '<div style="position:relative;height:54px;'
        'background:linear-gradient(90deg,#0d0d1a,#16213e);'
        'border-radius:6px;border:1px solid #00ff9f22;overflow:visible;'
        'padding:0 4px;">'
        f"{track}{markers}</div>"
    )


def _score_bar(score: float, color: str, label: str) -> str:
    pct = int(score * 100)
    return (
        f'<div style="margin:6px 0;">'
        f'<small style="color:#aaa;font-family:monospace;">{label}</small>'
        f'<div style="background:rgba(255,255,255,.06);border-radius:4px;'
        f'height:8px;overflow:hidden;">'
        f'<div style="width:{pct}%;height:100%;background:{color};'
        f'border-radius:4px;transition:width .3s;"></div></div>'
        f'<small style="color:{color};font-family:monospace;">{pct}%</small></div>'
    )


def _metadata_badge(meta: Dict) -> str:
    dur = meta["duration"]
    m, s = divmod(int(dur), 60)
    return (
        f'<div style="font-family:monospace;font-size:.78rem;color:#00d9ff;'
        f'background:rgba(0,0,0,.35);padding:7px 12px;border-radius:6px;'
        f'border:1px solid #00d9ff22;line-height:1.9;">'
        f'📁 {meta["filename"]} &nbsp;|&nbsp; '
        f'⏱ {m:02d}:{s:02d} &nbsp;|&nbsp; '
        f'🎞 {meta["total_frames"]:,} frames &nbsp;|&nbsp; '
        f'📐 {meta["width"]}×{meta["height"]} &nbsp;|&nbsp; '
        f'⚡ {meta["fps"]:.1f} fps'
        f'</div>'
    )


# ─────────────────────── Analysis logic ─────────────────────────────
def _analyze_frame(pil_img: Image.Image, query: str, processor, detector) -> Dict[str, Any]:
    """CLIP similarity + YOLO bounding boxes on a single PIL Image."""
    t0 = time.time()
    img_emb   = processor.model.encode([pil_img],  normalize_embeddings=True, show_progress_bar=False)[0]
    query_emb = processor.model.encode([query],    normalize_embeddings=True, show_progress_bar=False)[0]
    clip_score = float(np.dot(img_emb, query_emb))
    clip_ms = int((time.time() - t0) * 1000)

    arr, dets, annotated = np.array(pil_img), [], np.array(pil_img)
    if detector.available:
        t1 = time.time()
        dets = detector.detect(arr)
        if dets:
            annotated = detector.draw_boxes(arr, dets)
        yolo_ms = int((time.time() - t1) * 1000)
    else:
        yolo_ms = 0

    return {
        "clip_score": clip_score,
        "clip_ms":    clip_ms,
        "yolo_ms":    yolo_ms,
        "detections": dets,
        "annotated_rgb": annotated,
        "person_count": len(dets),
    }


def _run_vlm(pil_img: Image.Image, query: str) -> Dict[str, Any]:
    from reasoning import verify_violation
    t0 = time.time()
    is_viol, reason = verify_violation(pil_img, query)
    return {
        "is_violation": is_viol,
        "reasoning":    reason,
        "confidence":   0.9 if is_viol else 0.1,
        "vlm_ms":       int((time.time() - t0) * 1000),
    }


def _safe_query_vp(q: str) -> str:
    ql = q.lower()
    table = [
        (("bare head", "without", "no hard hat"),        "construction worker wearing hard hat helmet"),
        (("no helmet", "not wearing"),                    "worker with hard hat and safety helmet"),
        (("no vest", "no safety vest", "not wearing vest"), "worker wearing safety vest and PPE"),
        (("forklift", "vehicle"),                         "safe pedestrian-free zone"),
        (("exit", "door"),                                "clear unobstructed emergency exit"),
        (("fire", "smoke"),                               "safe area no fire or smoke"),
    ]
    for keys, safe in table:
        if any(k in ql for k in keys):
            return safe
    return q.replace("without", "with").replace("no ", "") + " with full safety equipment"


def _run_full_analysis(video_path: str, query: str, processor, db, judge, detector, meta: Dict):
    """
    Full VectorGaze pipeline with live streaming progress.
    Stores results in st.session_state.vp_analysis_results.
    """
    from detection import TemporalDeduplicator
    from reasoning import verify_violation, base64_to_pil

    st.session_state.vp_analysis_results = []
    st.session_state.vp_full_done = False

    vid_id = f"vp_{Path(video_path).stem}"
    prog   = st.progress(0, text="🎞 Extracting frames at 0.5 fps…")
    status = st.empty()

    # ── Stage 1: extract + embed
    try:
        frames = processor.extract_frames(video_path, video_id=vid_id)
    except Exception as e:
        prog.empty()
        st.error(f"Frame extraction failed: {e}")
        return

    prog.progress(40, text=f"✅ {len(frames)} frames extracted — indexing into LanceDB…")

    # ── Stage 2: index
    try:
        db.insert_frames(frames)
    except Exception as e:
        prog.empty()
        st.error(f"Indexing failed: {e}")
        return

    prog.progress(56, text="🔍 Running contrastive search…")

    # ── Stage 3: contrastive search
    safe_q = _safe_query_vp(query)
    sensitivity = float(st.session_state.vp_clip_thresh) - 0.10

    v_emb = processor.model.encode([query],  normalize_embeddings=True, show_progress_bar=False)[0]
    s_emb = processor.model.encode([safe_q], normalize_embeddings=True, show_progress_bar=False)[0]

    candidates_raw = db.search_similar(v_emb, top_k=max(len(frames), 20), video_id=vid_id)
    candidates = []
    for c in candidates_raw:
        fv = c.get("_vector")
        if fv is None:
            if c["score"] > 0.30:
                c["gap"] = 0.0
                candidates.append(c)
            continue
        fv = np.array(fv)
        gap = float(np.dot(fv, v_emb)) - float(np.dot(fv, s_emb))
        if gap > sensitivity:
            c["gap"] = gap
            candidates.append(c)

    prog.progress(68, text=f"🤖 VLM verifying {len(candidates)} candidates…")

    # ── Stage 4: VLM with live streaming display
    dedup   = TemporalDeduplicator(float(st.session_state.vp_cooldown))
    results = []
    heat_ph = st.empty()

    for ii, c in enumerate(candidates):
        pct = 68 + int(32 * (ii + 1) / max(len(candidates), 1))
        prog.progress(pct, text=f"🤖 Frame {ii+1}/{len(candidates)}…")

        ts = c.get("timestamp", 0)
        if not dedup.should_alert(vid_id, query, ts):
            continue

        try:
            pil_img  = base64_to_pil(c["frame_base64"])
            is_viol, reason = verify_violation(pil_img, query)
        except Exception as ex:
            is_viol  = c["score"] > 0.35
            reason   = f"VLM error: {ex}"

        m_t, s_t = divmod(int(ts), 60)
        status.markdown(
            f'<span style="font-family:monospace;color:{"#FF4444" if is_viol else "#00FF88"};">'
            f'{"🚨" if is_viol else "✅"} {m_t:02d}:{s_t:02d} — {reason[:70]}</span>',
            unsafe_allow_html=True,
        )

        result = {
            "timestamp":   ts,
            "clip_score":  float(c.get("score", 0)),
            "is_violation": is_viol,
            "reasoning":   reason,
            "confidence":  0.9 if is_viol else 0.1,
            "frame_b64":   c.get("frame_base64", ""),
        }
        results.append(result)

        # Refresh heatmap live
        if meta and results:
            heat_ph.markdown(
                _heatmap_html(results, meta["duration"]),
                unsafe_allow_html=True,
            )

    prog.progress(100, text="✅ Analysis complete!")
    time.sleep(0.4)
    prog.empty()
    status.empty()
    heat_ph.empty()

    st.session_state.vp_analysis_results = results
    st.session_state.vp_full_done = True

    viols = [r for r in results if r.get("is_violation")]
    if viols:
        st.error(f"🚨 **{len(viols)} violation(s)** found across {len(results)} analyzed frames")
    else:
        st.success(f"✅ No violations detected in {len(results)} analyzed frames")

    st.rerun()


# ─────────────────────── Sidebar section ────────────────────────────
def _render_vp_sidebar() -> tuple[Optional[str], Optional[Any]]:
    """
    Append video-player controls to the sidebar.
    Returns (video_path, uploaded_file_or_None).
    """
    st.markdown("---")
    st.markdown("### 🎬 Video Player")

    src_opts = ["Sample Video", "Upload Your Own"]
    src = st.radio(
        "Source", src_opts, horizontal=True,
        index=src_opts.index(st.session_state.vp_source),
        key="vp_src_radio",
    )
    st.session_state.vp_source = src

    uploaded = None
    video_path = None

    if src == "Sample Video":
        with st.spinner("Locating sample video…"):
            p = _ensure_sample()
        if p:
            st.success(f"📁 {Path(p).name}", icon=None)
            video_path = p
            st.session_state.vp_sample_banner = True
        else:
            st.warning("Download failed — please upload a video.")
    else:
        uploaded = st.file_uploader(
            "Upload video", type=["mp4", "avi", "mov"],
            key="vp_file_upload",
        )
        if uploaded:
            _SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
            dest = _SAMPLE_DIR / uploaded.name
            dest.write_bytes(uploaded.getbuffer())
            video_path = str(dest)
            st.session_state.vp_sample_banner = False

    st.markdown("---")
    st.markdown("### 🔍 Query (Video Player)")

    for label, q in _PRESET_QUERIES:
        if st.button(label, key=f"vp_preset_{label}", use_container_width=True):
            st.session_state.vp_query = q
            st.rerun()

    st.session_state.vp_query = st.text_input(
        "Custom query", st.session_state.vp_query, key="vp_query_input",
    )

    st.markdown("---")
    st.markdown("### ⚙️ VP Settings")
    st.session_state.vp_clip_thresh = st.slider(
        "CLIP threshold", 0.0, 1.0, float(st.session_state.vp_clip_thresh), 0.01, key="vp_cl_sl",
    )
    st.session_state.vp_vlm_thresh = st.slider(
        "VLM confidence", 0.0, 1.0, float(st.session_state.vp_vlm_thresh), 0.01, key="vp_vm_sl",
    )
    st.session_state.vp_cooldown = st.slider(
        "Cooldown (s)", 1.0, 30.0, float(st.session_state.vp_cooldown), 0.5, key="vp_cd_sl",
    )

    return video_path, uploaded


# ─────────────────────── Main entry point ───────────────────────────
def render_video_player(processor, db, judge, detector):
    """Called from app.py inside the Video Player tab."""
    _init_state()

    # Sidebar controls
    with st.sidebar:
        active_path, _ = _render_vp_sidebar()

    # Auto-load video when path changes
    if active_path and st.session_state.vp_video_path != active_path:
        if Path(active_path).exists():
            st.session_state.vp_video_path   = active_path
            st.session_state.vp_metadata     = _get_metadata(active_path)
            st.session_state.vp_analysis_results = []
            st.session_state.vp_full_done    = False
            # Reset slider to 0 when a new video is loaded
            st.session_state["vp_frame_sl"]  = 0

    video_path = st.session_state.vp_video_path
    meta       = st.session_state.vp_metadata

    if not video_path or not Path(video_path).exists():
        st.info("👈 Select **Sample Video** in the sidebar or upload your own to begin.")
        _render_instructions()
        return

    # Auto-load sample banner
    if st.session_state.vp_sample_banner and not st.session_state.vp_full_done:
        st.info(
            "📹 **Sample video loaded** — use the frame scrubber to browse, "
            "or click **🚀 Analyze Full Video** to detect safety violations"
        )

    # ── Top KPI metrics ─────────────────────────────────────────────
    results    = st.session_state.vp_analysis_results
    violations = [r for r in results if r.get("is_violation")]
    total_ms   = sum(r.get("clip_ms", 0) + r.get("vlm_ms", 0) for r in results)
    avg_conf   = (
        sum(r.get("confidence", 0) for r in violations) / max(len(violations), 1)
        if violations else 0.0
    )

    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Total Frames",    f"{meta['total_frames']:,}")
    km2.metric("Violations Found", len(violations))
    km3.metric("Analysis Time",   f"{total_ms/1000:.1f}s" if total_ms else "—")
    km4.metric("Avg Confidence",  f"{avg_conf:.0%}" if violations else "—")

    # ── Heatmap bar ─────────────────────────────────────────────────
    if results:
        st.markdown(
            "<small style='color:#aaa'>Violation heatmap — "
            "<span style='color:#FF4444'>■</span> violation &nbsp;"
            "<span style='color:#00FF88'>■</span> safe</small>",
            unsafe_allow_html=True,
        )
        st.markdown(_heatmap_html(results, meta["duration"]), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── Two-column layout ────────────────────────────────────────────
    col_vid, col_ana = st.columns([3, 2], gap="medium")

    # ===== LEFT: Video player + scrubber =====
    with col_vid:
        st.markdown(
            '<div style="color:#00d9ff;font-family:monospace;font-size:1rem;'
            'font-weight:bold;margin-bottom:6px;">📺 Video Player</div>',
            unsafe_allow_html=True,
        )

        # Native video element
        try:
            with open(video_path, "rb") as vf:
                st.video(vf.read())
        except Exception:
            st.warning("Cannot render video preview.")

        # Metadata badge
        st.markdown(_metadata_badge(meta), unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        # Frame scrubber
        st.markdown(
            '<div style="color:#00d9ff;font-family:monospace;font-size:.9rem;'
            'font-weight:bold;">🎚 Frame Scrubber</div>',
            unsafe_allow_html=True,
        )

        total_f = meta["total_frames"]
        fps_v   = meta["fps"]

        # Handle jump-to-frame from timeline buttons
        if st.session_state.vp_jump_frame is not None:
            st.session_state["vp_frame_sl"] = int(
                min(st.session_state.vp_jump_frame, total_f - 1)
            )
            st.session_state.vp_jump_frame = None

        frame_idx = st.slider(
            "Scrub to frame",
            0, max(total_f - 1, 1),
            key="vp_frame_sl",
            label_visibility="collapsed",
        )

        ts_secs = frame_idx / fps_v if fps_v > 0 else 0
        m_f, s_f = divmod(int(ts_secs), 60)
        st.caption(
            f"⏱ {m_f:02d}:{s_f:02d}  —  Frame {frame_idx:,} / {total_f:,}"
        )

        # Show the selected frame
        frame_rgb = _read_frame(video_path, frame_idx)
        if frame_rgb is not None:
            st.image(frame_rgb, caption=f"Frame {frame_idx}", use_container_width=True)

        # Extract frame button
        _FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        if st.button("💾 Extract Frame", key="vp_extract"):
            if frame_rgb is not None:
                out = _FRAMES_DIR / f"frame_{frame_idx:05d}.jpg"
                Image.fromarray(frame_rgb).save(str(out), quality=92)
                st.success(f"Saved → {out}")

    # ===== RIGHT: Analysis panel =====
    with col_ana:
        st.markdown(
            '<div style="color:#00d9ff;font-family:monospace;font-size:1rem;'
            'font-weight:bold;margin-bottom:6px;">🔬 Live Analysis</div>',
            unsafe_allow_html=True,
        )

        query = st.session_state.vp_query

        # ── Analyze This Frame ──────────────────────────────────────
        if st.button("🎯 Analyze This Frame", key="vp_btn_frame", use_container_width=True):
            frame_rgb2 = _read_frame(video_path, frame_idx)
            if frame_rgb2 is not None:
                pil_img = Image.fromarray(frame_rgb2)

                with st.spinner("Running CLIP + YOLO…"):
                    clip_res = _analyze_frame(pil_img, query, processor, detector)

                clip_s = clip_res["clip_score"]
                clip_col = "#FF4444" if clip_s >= st.session_state.vp_clip_thresh else "#00FF88"
                st.markdown(
                    _score_bar(clip_s, clip_col, "CLIP similarity"),
                    unsafe_allow_html=True,
                )

                if clip_res["person_count"] > 0:
                    st.markdown(
                        f'<div style="color:#00FF88;font-family:monospace;font-size:.8rem;">'
                        f'👤 {clip_res["person_count"]} person(s) — YOLOv8n</div>',
                        unsafe_allow_html=True,
                    )
                    st.image(clip_res["annotated_rgb"], use_container_width=True)

                st.caption(
                    f"⚡ CLIP {clip_res['clip_ms']}ms  ·  YOLO {clip_res['yolo_ms']}ms"
                )

                # VLM if CLIP passes
                if clip_s >= st.session_state.vp_clip_thresh:
                    with st.spinner("Moondream2 VLM…"):
                        vlm_res = _run_vlm(pil_img, query)

                    is_v   = vlm_res["is_violation"]
                    v_col  = "#FF4444" if is_v else "#00FF88"
                    v_icon = "🚨 VIOLATION" if is_v else "✅ SAFE"
                    st.markdown(
                        f'<div style="background:rgba(0,0,0,.3);border:2px solid {v_col};'
                        f'border-radius:8px;padding:12px;text-align:center;margin:8px 0;">'
                        f'<div style="color:{v_col};font-size:1.1rem;font-weight:bold;'
                        f'font-family:monospace;">{v_icon}</div>'
                        f'<div style="color:#ccc;font-size:.8rem;margin-top:6px;">'
                        f'{vlm_res["reasoning"]}</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        _score_bar(vlm_res["confidence"], v_col, "VLM confidence"),
                        unsafe_allow_html=True,
                    )
                    st.caption(f"⚡ VLM {vlm_res['vlm_ms']}ms")
                else:
                    st.markdown(
                        '<div style="background:rgba(0,255,136,.05);border:1px solid #00FF8844;'
                        'border-radius:8px;padding:10px;text-align:center;color:#00FF88;'
                        'font-size:.82rem;">CLIP below threshold — VLM skipped</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown(
            '<div style="height:1px;background:#00ff9f22;margin:12px 0;"></div>',
            unsafe_allow_html=True,
        )

        # ── Analyze Full Video ──────────────────────────────────────
        st.markdown(
            '<div style="color:#aaa;font-size:.8rem;margin-bottom:6px;">'
            'Runs CLIP + contrastive search + VLM on every frame</div>',
            unsafe_allow_html=True,
        )
        if st.button(
            "🚀 Analyze Full Video",
            key="vp_btn_full",
            use_container_width=True,
            type="primary",
        ):
            st.session_state.vp_run_full = True

    # Full analysis runs below both columns (full width)
    if st.session_state.vp_run_full:
        st.session_state.vp_run_full = False
        st.markdown("---")
        st.markdown(
            '<div style="color:#00d9ff;font-family:monospace;font-size:.95rem;'
            'font-weight:bold;">⚙️ Running Full Analysis Pipeline…</div>',
            unsafe_allow_html=True,
        )
        _run_full_analysis(video_path, query, processor, db, judge, detector, meta)
        return  # rerun is called inside; won't reach here

    # ── Results Timeline ─────────────────────────────────────────────
    if results:
        st.markdown("---")
        st.markdown(
            '<div style="color:#00d9ff;font-family:monospace;font-size:1rem;'
            'font-weight:bold;">📊 Results Timeline</div>',
            unsafe_allow_html=True,
        )

        # Summary row
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Violations",   len(violations))
        s2.metric("Safe Frames",  len(results) - len(violations))
        s3.metric(
            "Avg CLIP",
            f"{sum(r.get('clip_score',0) for r in results)/len(results):.0%}",
        )
        s4.metric("Top Violation", _most_common(violations) or "—")

        # Timeline bar
        st.markdown(
            _timeline_html(violations, meta["duration"]),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Violation cards with jump buttons
        if violations:
            st.markdown(
                '<div style="color:#FF4444;font-family:monospace;font-size:.9rem;'
                'font-weight:bold;margin:10px 0 6px;">🚨 Violations</div>',
                unsafe_allow_html=True,
            )
            for vi, v in enumerate(violations):
                ts = v.get("timestamp", 0)
                m_t, s_t = divmod(int(ts), 60)
                jf = int(ts * (meta["fps"] or 30))

                vc1, vc2, vc3 = st.columns([1, 4, 1])
                with vc1:
                    if st.button(f"▶ {m_t:02d}:{s_t:02d}", key=f"vp_jmp_{vi}"):
                        st.session_state.vp_jump_frame = jf
                        st.rerun()
                with vc2:
                    cs = v.get("clip_score", 0)
                    cf = v.get("confidence", 0)
                    reason_short = v.get("reasoning", "")[:75]
                    st.markdown(
                        f'<small style="font-family:monospace;color:#FF4444;">'
                        f'CLIP {cs:.0%} · VLM {cf:.0%}</small><br>'
                        f'<small style="color:#aaa;">{reason_short}</small>',
                        unsafe_allow_html=True,
                    )
                with vc3:
                    fb64 = v.get("frame_b64", "")
                    if fb64:
                        try:
                            raw = base64.b64decode(fb64)
                            st.image(raw, width=72)
                        except Exception:
                            pass

        # Export buttons
        st.markdown("---")
        ex1, ex2, _ = st.columns([1, 1, 3])
        with ex1:
            from reports import export_csv
            csv_b = export_csv(violations, query)
            st.download_button(
                "📥 CSV",
                csv_b,
                file_name=f"vp_{Path(video_path).stem}.csv",
                mime="text/csv",
                key="vp_dl_csv",
            )
        with ex2:
            if st.button("📄 PDF", key="vp_pdf_btn"):
                try:
                    from reports import export_pdf
                    pdf_b = export_pdf(
                        violations, query,
                        meta["total_frames"],
                        time.strftime("%Y-%m-%d %H:%M"),
                    )
                    st.download_button(
                        "💾 Download PDF",
                        pdf_b,
                        file_name=f"vp_{Path(video_path).stem}.pdf",
                        mime="application/pdf",
                        key="vp_dl_pdf",
                    )
                except RuntimeError as e:
                    st.warning(str(e))


def _most_common(violations: List[Dict]) -> str:
    if not violations:
        return ""
    kw_counts: Dict[str, int] = {}
    for v in violations:
        r = v.get("reasoning", "").lower()
        for kw in ("hard hat", "helmet", "vest", "forklift", "exit", "fire", "smoke"):
            if kw in r:
                kw_counts[kw] = kw_counts.get(kw, 0) + 1
    return max(kw_counts, key=kw_counts.get).title() if kw_counts else "Unclassified"


def _render_instructions():
    st.markdown("## 🎬 Video Player")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 1️⃣ Load\nSelect sample video or upload your own footage")
    c2.markdown("### 2️⃣ Browse\nScrub through frames, analyze individual moments")
    c3.markdown("### 3️⃣ Analyze\nRun the full AI pipeline and explore the violation timeline")
