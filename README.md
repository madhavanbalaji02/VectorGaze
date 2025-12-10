# 🛡️ VisionGuard - Edge AI Video Compliance Agent

**Zero-Shot Safety Violation Detection using CLIP + Moondream2**

A production-grade AI system that detects safety violations in video footage using natural language queries—no training required. Optimized for Apple Silicon with MPS acceleration.

---

## 🎯 Overview

VisionGuard enables safety managers to find violations by simply describing them in plain English:
- *"person not wearing hard hat"*
- *"worker without safety vest"*
- *"forklift in restricted area"*

**Key Features:**
- ✅ **Zero-Shot Detection** - No training data needed
- ✅ **Natural Language Queries** - Describe violations in plain English
- ✅ **Edge Optimized** - Runs locally on Mac (Apple Silicon)
- ✅ **Fast Search** - Sub-50ms vector search on 10+ hours of footage
- ✅ **Cyberpunk UI** - Beautiful Streamlit dashboard

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    VIDEO INPUT                          │
│                  (MP4, AVI, MOV)                        │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 1: Visual Cortex (src/ingest.py)                │
│  • Extract frames @ 0.5fps (downsample 60x)             │
│  • Resize to 224x224                                    │
│  • CLIP embedding generation (512-dim vectors)          │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 2: Memory (src/db.py)                           │
│  • LanceDB vector storage                               │
│  • IVF-PQ index for fast ANN search                    │
│  • Schema: vector + timestamp + base64 frame            │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 3: Judge (src/reasoning.py)                     │
│  • Moondream2 VLM verification                          │
│  • Strict YES/NO prompt engineering                     │
│  • Confidence scoring                                   │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│  PHASE 4: Command Center (app.py)                      │
│  • Streamlit dashboard (dark mode)                      │
│  • 4-step workflow: Ingest → Search → Verify → Alert   │
│  • Violation display with timestamps                    │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- macOS with Apple Silicon (M1/M2/M3)
- Python 3.9+
- 5GB free disk space (for models)

### Installation

```bash
# Clone the repository
cd VectorGaze

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

---

## 📖 Usage

### Step 1: Upload Video
- Click the sidebar **"Upload Video"** button
- Select a factory safety video (MP4, AVI, or MOV)

### Step 2: Process Video
- Click **"▶️ Process Video & Extract Features"**
- Wait for frame extraction (0.5fps) and embedding generation

### Step 3: Search for Violations
- Enter a safety rule (e.g., "person not wearing hard hat")
- Click **"🎯 Search for Violation Candidates"**

### Step 4: Review Results
- View detected violations with:
  - ⏱️ Timestamp
  - 🎯 VLM Confidence Score
  - 📊 Semantic Similarity Score

---

## 🧠 How It Works

### Why 0.5fps Frame Extraction?
Safety violations are **sustained actions** (e.g., not wearing PPE for 10+ seconds), not split-second events. Downsampling to 0.5fps reduces compute by 60x while maintaining detection accuracy.

### Why CLIP?
CLIP is trained on 400M image-text pairs, enabling **zero-shot classification**. Text queries and images share the same embedding space, allowing semantic search without training.

### Why Moondream2?
Moondream2 is a small (1.6B param) vision-language model that runs efficiently on laptops. It provides **reasoning capabilities** to verify whether frames truly contain violations.

### Why LanceDB?
- **Embedded** (no server required)
- **Multi-modal** (stores vectors + images natively)
- **Fast** (IVF-PQ index for sub-50ms search)
- **Disk-based** (scales beyond memory)

---

## 🎨 Tech Stack

| Component       | Technology              | Purpose                          |
|----------------|-------------------------|----------------------------------|
| **Frontend**   | Streamlit               | Web dashboard                    |
| **Vision AI**  | CLIP ViT-B-32           | Image embeddings                 |
| **Reasoning**  | Moondream2              | Visual language model            |
| **Database**   | LanceDB                 | Vector storage + search          |
| **Acceleration** | MPS (Metal)           | GPU acceleration on Mac          |
| **CV Library** | OpenCV                  | Video processing                 |

---

## 📁 Project Structure

```
VectorGaze/
├── app.py                  # Streamlit dashboard
├── src/
│   ├── ingest.py          # VideoProcessor (frame extraction + CLIP)
│   ├── db.py              # VectorMemory (LanceDB wrapper)
│   └── reasoning.py       # SafetyJudge (Moondream2 VLM)
├── data/
│   ├── lancedb/           # Vector database storage
│   └── temp_*.mp4         # Temporary video files
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

---

## ⚙️ Configuration

### Adjust Frame Rate
Edit `src/ingest.py`:
```python
self.fps_target = 0.5  # Change to 1.0 for 1fps, etc.
```

### Change Models
Edit model IDs in respective files:
- **CLIP**: `src/ingest.py` → `model_name="clip-ViT-B-32"`
- **VLM**: `src/reasoning.py` → `model_id="vikhyatk/moondream2"`

### Database Location
Edit `src/db.py`:
```python
VectorMemory(db_path="./data/lancedb")
```

---

## 🧪 Testing

### Test Individual Components

```bash
# Test VideoProcessor
python src/ingest.py

# Test VectorMemory
python src/db.py

# Test SafetyJudge
python src/reasoning.py
```

### Sample Queries

```
✅ "person not wearing hard hat"
✅ "worker without safety vest"
✅ "forklift in restricted area"
✅ "unattended machinery"
✅ "blocked emergency exit"
✅ "improper lifting technique"
```

---

## 🎯 Performance Benchmarks

**Hardware:** M1 Max, 32GB RAM

| Task                  | Time per Frame | Total (5-min video) |
|-----------------------|----------------|---------------------|
| Frame Extraction      | ~0.07s         | ~10s                |
| CLIP Embedding        | ~0.1s (batch)  | ~15s                |
| Vector Search         | <50ms          | <1s                 |
| VLM Verification      | ~1.0s          | ~5s (top-5)         |
| **End-to-End**        | —              | **~30-40s**         |

---

## 🚨 Troubleshooting

### MPS Not Available
If you see `⚠ MPS unavailable, using CPU`:
- Ensure you're on macOS with Apple Silicon
- Update to latest PyTorch: `pip install --upgrade torch`

### Model Download Fails
```bash
# Pre-download models manually
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('clip-ViT-B-32')"
python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('vikhyatk/moondream2', revision='2024-08-26', trust_remote_code=True)"
```

### LanceDB Index Error
If `⚠ Table too small for IVF-PQ index`:
- This is normal for <256 frames
- System automatically falls back to brute-force search (still fast for small datasets)

---

## 🎓 Use Cases

- **Manufacturing Safety** - Detect PPE violations in factory footage
- **Construction Sites** - Monitor hard hat and vest compliance
- **Warehouse Operations** - Identify unsafe forklift operations
- **Compliance Audits** - Automated review of safety footage
- **Incident Investigation** - Quickly find specific scenarios in hours of footage

---

## 📝 License

This project is created for educational and portfolio purposes.

---

## 🙏 Acknowledgments

- **OpenAI CLIP** - Zero-shot image classification
- **Moondream2** (vikhyatk) - Efficient vision-language model
- **LanceDB** - Modern vector database
- **Streamlit** - Rapid dashboard development

---

## 👨‍💻 Author

**Madhavan Balaji**  
Staff Computer Vision Engineer @ Amazon Robotics  
*Building the future of edge AI safety systems*

---

**Built with ❤️ for safer workplaces**
