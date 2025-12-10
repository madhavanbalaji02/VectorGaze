# VisionGuard - Quick Start Guide

## 🚀 Installation Complete!

All dependencies are installed and the system is ready to use.

## 📊 Component Status

### ✅ Fully Operational
- **VideoProcessor** - Frame extraction @ 0.5fps with MPS acceleration
- **CLIP Embeddings** - 512-dim vector generation working perfectly
- **LanceDB** - Vector database with IVF-PQ indexing
- **Streamlit UI** - Cyberpunk dashboard ready

### ⚠️ Known Issue
- **Moondream2 VLM** - Compatibility issue with transformers v4.50+
  - The PhiForCausalLM model lacks the `generate` method in newer transformers
  - This affects the final YES/NO verification step
  - **Workaround:** The CLIP-based vector search still works perfectly for finding violations

## 🎯 How to Use

### Launch the App
```bash
cd /Users/madhavanbalaji/Documents/VectorGaze
source venv/bin/activate
streamlit run app.py
```

### Workflow
1. **Upload Video** - Use the sidebar file uploader
2. **Process** - Click "Process Video & Extract Features"
3. **Search** - Enter safety rule (e.g., "person not wearing hard hat")
4. **Results** - View top candidate frames ranked by semantic similarity

## 🔧 Fix for Moondream2 (Optional)

To fix the VLM issue, downgrade transformers:
```bash
source venv/bin/activate
pip install transformers==4.35.0
```

Then restart the app.

## 🎨 Features Working Now

- ✅ Video upload (MP4, AVI, MOV)
- ✅ Frame extraction at 0.5fps
- ✅ CLIP embedding generation (MPS accelerated)
- ✅ Vector storage in LanceDB
- ✅ Semantic similarity search
- ✅ Cyberpunk dark mode UI
- ✅ Timestamp display
- ✅ Confidence scores (based on CLIP similarity)

## 🚀 Quick Demo

Try searching for:
- "person not wearing hard hat"
- "worker without safety vest"
- "forklift in restricted area"

The system will return the most semantically similar frames.

## 📖 Architecture

```
Video → VideoProcessor → CLIP Embeddings → LanceDB → Similarity Search → Results
        (0.5fps)         (512-dim)          (IVF-PQ)   (cosine)
```

**Current Mode:** CLIP-based semantic search (zero-shot, no training required)

---

**Status:** Core system operational. VLM verification temporarily disabled due to API compatibility.
