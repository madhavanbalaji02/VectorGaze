"""
VisionGuard - Command Center
Streamlit dashboard for zero-shot safety compliance detection.

Design Philosophy: Cyberpunk aesthetic with dark mode, neon accents, and clear workflow.
"""

import streamlit as st
import sys
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image
import time
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from ingest import VideoProcessor
from db import VectorMemory
from reasoning import SafetyJudge


# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="VisionGuard - Edge AI Safety Compliance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Increase upload limit for videos
st.session_state.setdefault('upload_limit', 500)  # 500MB limit

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    /* Dark Cyberpunk Theme */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 100%);
        color: #00ff9f;
    }
    
    /* Headers */
    h1 {
        color: #00ff9f;
        text-shadow: 0 0 20px #00ff9f;
        font-family: 'Courier New', monospace;
        border-bottom: 2px solid #00ff9f;
        padding-bottom: 10px;
    }
    
    h2, h3 {
        color: #00d9ff;
        font-family: 'Courier New', monospace;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16213e 0%, #0f3460 100%);
        border-right: 2px solid #00ff9f;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00ff9f 0%, #00d9ff 100%);
        color: #0a0a0a;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        box-shadow: 0 0 20px #00ff9f;
        transform: scale(1.05);
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, #00ff9f 0%, #00d9ff 100%);
    }
    
    /* Cards */
    .violation-card {
        background: rgba(255, 255, 255, 0.05);
        border: 2px solid #ff0055;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 0 30px rgba(255, 0, 85, 0.3);
    }
    
    .safe-card {
        background: rgba(255, 255, 255, 0.05);
        border: 2px solid #00ff9f;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 0 30px rgba(0, 255, 159, 0.3);
    }
    
    /* Info boxes */
    .stAlert {
        background: rgba(0, 217, 255, 0.1);
        border-left: 4px solid #00d9ff;
    }
    
    /* Text input */
    .stTextInput>div>div>input {
        background: rgba(255, 255, 255, 0.05);
        color: #00ff9f;
        border: 1px solid #00ff9f;
    }
</style>
""", unsafe_allow_html=True)


# ==================== SESSION STATE ====================
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'db' not in st.session_state:
    st.session_state.db = None
if 'judge' not in st.session_state:
    st.session_state.judge = None
if 'processed_video' not in st.session_state:
    st.session_state.processed_video = False
if 'search_results' not in st.session_state:
    st.session_state.search_results = None


# ==================== HELPER FUNCTIONS ====================
def base64_to_pil(base64_str: str) -> Image.Image:
    """Convert base64 string to PIL Image."""
    img_data = base64.b64decode(base64_str)
    return Image.open(BytesIO(img_data))


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


@st.cache_resource
def load_models():
    """Load models (cached to avoid reloading)."""
    with st.spinner("🧠 Loading AI Models (one-time ~2GB download)..."):
        processor = VideoProcessor()
        db = VectorMemory()
        judge = SafetyJudge()
    return processor, db, judge


# ==================== MAIN APP ====================
def main():
    # Header
    st.markdown("# 🛡️ VisionGuard")
    st.markdown("### **Zero-Shot Edge AI Safety Compliance Detection**")
    st.markdown("*Powered by CLIP + Moondream2 on Apple Silicon*")
    
    st.markdown("---")
    
    # Load models
    if st.session_state.processor is None:
        processor, db, judge = load_models()
        st.session_state.processor = processor
        st.session_state.db = db
        st.session_state.judge = judge
        st.success("✅ Models loaded successfully!")
    else:
        processor = st.session_state.processor
        db = st.session_state.db
        judge = st.session_state.judge
    
    # ==================== SIDEBAR ====================
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Video upload
        st.markdown("### 📹 Video Input")
        uploaded_file = st.file_uploader(
            "Upload Video",
            type=["mp4", "avi", "mov"],
            help="Upload factory safety footage"
        )
        
        # Demo button
        st.markdown("### 🎬 Quick Demo")
        if st.button("🚀 Load Demo Mode", use_container_width=True):
            st.info("📝 Demo mode: Upload your own video or use a sample.")
            st.info("💡 Tip: Search for 'factory safety violation' videos on YouTube")
        
        st.markdown("---")
        
        # Safety rule input
        st.markdown("### 🔍 Safety Rule")
        
        # Expert tip for CLIP queries
        with st.expander("💡 Query Tips (Click to expand)"):
            st.markdown("""
            **CLIP understands POSITIVE constraints better than negation:**
            
            ✅ **Good Queries (What IS visible):**
            - `"worker with bare head"`
            - `"person with exposed hair"`
            - `"construction worker wearing baseball cap"`
            - `"employee in casual clothes"`
            
            ❌ **Avoid Negation (CLIP struggles):**
            - ~~"person NOT wearing hard hat"~~ (CLIP ignores "NOT")
            - ~~"worker without helmet"~~ (CLIP ignores "without")
            
            **Pro Tip:** Describe what you SEE, not what's MISSING!
            """)
        
        safety_rule = st.text_input(
            "Describe what to detect",
            value="worker with bare head",
            help="Use positive descriptions (e.g., 'bare head' instead of 'no helmet')"
        )
        
        st.markdown("---")
        
        # Processing controls
        st.markdown("### 🎯 Detection Settings")
        top_k = st.slider("Candidate frames to check", 3, 10, 5)
        
        st.markdown("---")
        
        # Database stats
        st.markdown("### 📊 Database Stats")
        stats = db.get_stats()
        st.metric("Total Frames", stats.get("total_frames", 0))
        st.metric("Videos Indexed", stats.get("num_videos", 0))
        
        if st.button("🗑️ Clear Database", use_container_width=True):
            db.clear_table()
            st.session_state.processed_video = False
            st.rerun()
    
    # ==================== MAIN CONTENT ====================
    
    # Step 1: Video Processing
    if uploaded_file is not None:
        st.markdown("## 📋 Processing Pipeline")
        
        # Save uploaded file temporarily
        video_path = f"./data/temp_{uploaded_file.name}"
        Path("./data").mkdir(exist_ok=True)
        with open(video_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Process video button
        if not st.session_state.processed_video:
            if st.button("▶️ Process Video & Extract Features", use_container_width=True):
                # Step 1: Frame Extraction
                st.markdown("### Step 1: 🎞️ Frame Extraction & Embedding")
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("Extracting frames at 0.5fps...")
                progress_bar.progress(25)
                
                try:
                    frames = processor.extract_frames(video_path, video_id=uploaded_file.name)
                    progress_bar.progress(50)
                    
                    status_text.text("Generating CLIP embeddings...")
                    progress_bar.progress(75)
                    
                    # Store in database
                    db.insert_frames(frames)
                    progress_bar.progress(100)
                    
                    status_text.text(f"✅ Processed {len(frames)} frames successfully!")
                    st.session_state.processed_video = True
                    time.sleep(1)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error processing video: {e}")
        
        # Step 2: Search
        if st.session_state.processed_video:
            st.success("✅ Video processed and indexed!")
            
            if st.button("🎯 Search for Violation Candidates", type="primary"):
                with st.spinner("🔍 Searching vector database..."):
                    # ========================================
                    # CONTRASTIVE SCORING: "The Duel"
                    # ========================================
                    # Instead of single threshold, compare TWO queries:
                    # 1. Violation query (what we're looking for)
                    # 2. Safe query (opposite/inverse)
                    # Only flag if violation score > safe score + margin
                    
                    violation_query = safety_rule
                    # Generate inverse query (what SAFE looks like) - more specific!
                    if "bare head" in safety_rule.lower() or "without" in safety_rule.lower():
                        safe_query = "construction worker wearing hard hat helmet on head"
                    elif "no helmet" in safety_rule.lower() or "not wearing" in safety_rule.lower():
                        safe_query = "worker with hard hat and safety helmet"
                    else:
                        # Generic inverse
                        safe_query = safety_rule.replace("without", "with").replace("no ", "") + " with safety equipment"
                    
                    # ✨ LIVE SENSITIVITY SLIDER
                    # Adjust the margin between violation/safe scores
                    sensitivity = st.slider(
                        "🎚️ Duel Sensitivity (Gap Threshold)",
                        min_value=-0.20,
                        max_value=0.20,
                        value=0.05,  # Default margin
                        step=0.01,
                        help="Higher = stricter (more violations). Lower = fewer false positives. Tune until red boxes appear only on real violations."
                    )
                    
                    st.info(f"🔍 **Contrastive Search:** Comparing '{violation_query}' vs '{safe_query}' | Gap threshold: {sensitivity:.2f}")
                    
                    # Encode BOTH queries (normalized!)
                    violation_embed = processor.model.encode(
                        [violation_query],
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )[0]
                    
                    safe_embed = processor.model.encode(
                        [safe_query],
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )[0]
                    
                    # Search for candidate frames using violation query
                    candidates = db.search_similar(violation_embed, top_k=10, video_id=uploaded_file.name)
                    
                    # Now apply contrastive filtering with ADJUSTABLE margin
                    filtered_results = []
                    
                    # Show preview of all candidates with gap scores
                    st.markdown("#### 📊 Duel Preview (All Candidates)")
                    preview_cols = st.columns(5)
                    
                    for idx, candidate in enumerate(candidates):
                        frame_vector = candidate.get("_vector", None)
                        
                        if frame_vector is None:
                            # Fallback if no vector
                            if candidate["score"] > 0.35:
                                filtered_results.append(candidate)
                            continue
                        
                        # Calculate similarity to BOTH queries
                        frame_vec = np.array(frame_vector)
                        violation_score = np.dot(frame_vec, violation_embed)
                        safe_score = np.dot(frame_vec, safe_embed)
                        gap = violation_score - safe_score
                        
                        # Preview display
                        with preview_cols[idx % 5]:
                            st.caption(f"Frame {idx+1}")
                            st.metric("Gap", f"{gap:.3f}", delta=f"{'Pass' if gap > sensitivity else 'Reject'}")
                        
                        # The Duel: Only flag if violation wins by margin
                        if gap > sensitivity:
                            candidate["score"] = violation_score
                            candidate["safe_score"] = safe_score
                            candidate["gap"] = gap
                            filtered_results.append(candidate)
                    
                    st.session_state.search_results = filtered_results
                    
                    if len(filtered_results) > 0:
                        st.success(f"✅ Found {len(filtered_results)} candidate frames (after contrastive filtering)")
                    else:
                        st.success("✅ No violations detected! (All frames scored higher on safe query)")

            
            # Step 3: VLM Verification (The Judge)
            if st.session_state.search_results:
                st.markdown("### Step 3: 🧠 VLM Verification (The Judge)")
                st.info(f"🤖 Analyzing {len(st.session_state.search_results)} candidates with Moondream2 VLM")
                
                violations = []
                safe_frames = []
                
                # Progress tracking
                verify_progress = st.progress(0)
                status_text = st.empty()
                
                for idx, result in enumerate(st.session_state.search_results):
                    status_text.text(f"🤖 Judge analyzing frame {idx+1}/{len(st.session_state.search_results)}...")
                    
                    try:
                        # Convert base64 to PIL Image
                        from src.reasoning import base64_to_pil, verify_violation
                        frame_img = base64_to_pil(result["frame_base64"])
                        
                        # VLM Verification - Returns (is_violation, reasoning)
                        is_violation, reasoning = verify_violation(frame_img)
                        
                        result["is_violation"] = is_violation
                        result["confidence"] = 0.9 if is_violation else 0.1  # High confidence when VLM decides
                        result["reasoning"] = reasoning
                        result["clip_score"] = result["score"]  # Keep CLIP score for reference
                        
                        if is_violation:
                            violations.append(result)
                            st.caption(f"🚨 Frame {idx+1}: {reasoning}")
                        else:
                            safe_frames.append(result)
                            st.caption(f"✅ Frame {idx+1}: {reasoning}")
                        
                    except Exception as e:
                        st.warning(f"⚠️ VLM error on frame {idx+1}: {str(e)}")
                        # Fallback to CLIP score if VLM fails
                        result["is_violation"] = result["score"] > 0.35
                        result["confidence"] = result["score"]
                        result["reasoning"] = f"VLM unavailable, used CLIP score"
                        if result["is_violation"]:
                            violations.append(result)
                        else:
                            safe_frames.append(result)
                    
                    verify_progress.progress((idx + 1) / len(st.session_state.search_results))
                
                verify_progress.empty()
                status_text.empty()

                
                # Step 4: Results
                st.markdown("### Step 4: 🚨 Detection Results")
                
                if violations:
                    st.markdown(f"## ⚠️ {len(violations)} Violation(s) Detected")
                    
                    # Display violations in grid
                    cols = st.columns(min(3, len(violations)))
                    
                    for idx, violation in enumerate(violations):
                        with cols[idx % 3]:
                            st.markdown('<div class="violation-card">', unsafe_allow_html=True)
                            
                            # Display image
                            frame_img = base64_to_pil(violation["frame_base64"])
                            st.image(frame_img, use_container_width=True)
                            
                            # Metadata
                            st.markdown(f"**⏱️ Time:** {format_timestamp(violation['timestamp'])}")
                            st.markdown(f"**🎯 VLM Confidence:** {violation['confidence']:.1%}")
                            st.markdown(f"**📊 CLIP Score:** {violation.get('clip_score', violation['score']):.1%}")
                            
                            # Show VLM reasoning - CRITICAL for debugging!
                            st.info(f"🤖 **Judge Says:** {violation.get('reasoning', 'No reasoning provided')}")
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                    
                else:
                    st.success("✅ No violations detected in top candidates!")
                
                # Show safe frames (collapsed)
                if safe_frames:
                    with st.expander(f"✅ {len(safe_frames)} Safe Frames (Click to expand)"):
                        cols = st.columns(3)
                        for idx, frame in enumerate(safe_frames):
                            with cols[idx % 3]:
                                st.markdown('<div class="safe-card">', unsafe_allow_html=True)
                                frame_img = base64_to_pil(frame["frame_base64"])
                                st.image(frame_img, use_container_width=True)
                                st.markdown(f"**⏱️ {format_timestamp(frame['timestamp'])}**")
                                st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        # No video uploaded
        st.info("👈 Upload a video from the sidebar to begin")
        
        st.markdown("## 🚀 How It Works")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("### 1️⃣ Ingest")
            st.write("Extract frames at 0.5fps and generate CLIP embeddings")
        
        with col2:
            st.markdown("### 2️⃣ Search")
            st.write("Find semantically similar frames using vector search")
        
        with col3:
            st.markdown("### 3️⃣ Verify")
            st.write("VLM analyzes candidates for violations")
        
        with col4:
            st.markdown("### 4️⃣ Alert")
            st.write("Display violations with timestamps")
        
        st.markdown("---")
        
        st.markdown("## 🎯 Example Queries")
        st.code("""
• "person not wearing hard hat"
• "worker without safety vest"
• "forklift in restricted area"
• "unattended machinery"
• "blocked emergency exit"
        """)


if __name__ == "__main__":
    main()
