<!-- VisionGuard README -->
<div align="center">

# 🛡️ VisionGuard

**Zero-Shot Edge AI Safety Compliance Detection**

![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Mac%20%7C%20Linux%20%7C%20Windows-lightgrey?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-CUDA%20%7C%20Apple%20MPS%20%7C%20CPU-orange?style=flat-square)

Detect PPE violations, forklift hazards, and safety breaches in video footage using  
**CLIP embeddings** → **contrastive filtering** → **Moondream2 VLM verification** — no labelled training data required.

</div>

---

## Architecture

```
Video / Webcam / RTSP
         │
         ▼  0.5 fps extraction
  ┌─────────────┐
  │  CLIP       │  512-dim embeddings (ViT-B/32)
  │  Embeddings │
  └──────┬──────┘
         │ cosine search
         ▼
  ┌─────────────┐
  │  LanceDB    │  Embedded vector DB (no server)
  │  (IVF-PQ)   │
  └──────┬──────┘
         │ top-K candidates
         ▼
  ┌──────────────────────┐
  │  Contrastive Scoring │  "The Duel" — violation vs. safe query gap
  │  (CLIP dual-embed)   │
  └──────┬───────────────┘
         │ passed frames
         ▼
  ┌──────────────────────┐
  │  YOLOv8n             │  Person bounding boxes (optional)
  │  Person Detection    │
  └──────┬───────────────┘
         │
         ▼
  ┌──────────────────────┐
  │  Moondream2 VLM      │  Final yes/no violation verdict + reasoning
  │  (dynamic question)  │
  └──────┬───────────────┘
         │
         ▼
  Alert (Slack / Email) + Report (PDF / CSV) + Analytics (SQLite)
```

---

## Quickstart

### Mac (Apple Silicon)
```bash
git clone https://github.com/your-username/VectorGaze.git
cd VectorGaze
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python check_setup.py        # verify everything is ready
streamlit run app.py
```

### Linux (NVIDIA GPU)
```bash
# Same as above — torch auto-detects CUDA, no code changes needed
pip install -r requirements.txt
streamlit run app.py
```

### Windows
```powershell
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Docker
```bash
docker compose up
# Open http://localhost:8501
```

---

## Features

| Feature | Description |
|---|---|
| **Zero-shot detection** | Describe any safety rule in plain English — no labelling needed |
| **Contrastive scoring** | Dual-query "duel" eliminates false positives |
| **Moondream2 VLM** | Final verification with natural-language reasoning |
| **YOLOv8n bounding boxes** | Person detection overlaid on violation frames |
| **Multi-query** | Run up to 4 safety rules simultaneously, colour-coded |
| **Live feeds** | Webcam, RTSP streams, or looped video simulation |
| **Temporal deduplication** | Configurable cooldown suppresses repeat alerts |
| **Slack / Email alerts** | Webhook + SMTP notifications with frame thumbnail |
| **PDF + CSV export** | Full audit report with screenshots and scores |
| **Analytics dashboard** | Violation trends, query breakdown, session history |
| **Cross-platform GPU** | CUDA → MPS → CPU auto-selection |

---

## Example Queries

```
# PPE Compliance
worker with bare head (no hard hat)
person without safety vest

# Forklift Safety
person standing in forklift path
forklift operating near pedestrians

# Emergency Preparedness
blocked emergency exit door
fire exit obstructed by boxes

# Fire Hazard
open flame near flammable material
smoke visible inside building
```

> **Tip:** Describe what IS visible, not what's missing. CLIP understands
> `"worker with bare head"` better than `"worker without helmet"`.

---

## Configuration Reference

| Setting | Default | Description |
|---|---|---|
| Contrastive gap threshold | `0.05` | Higher = stricter filter |
| Candidate frames | `5` | CLIP top-K before VLM |
| Dedup cooldown | `10 s` | Suppress duplicate alerts |
| Loop speed | `1.0×` | 0.5×–4× playback for loop mode |
| YOLOv8 boxes | On | Person bounding box overlay |
| Moondream2 VLM | On | Final VLM verification gate |

---

## Development

```bash
pip install -r requirements-dev.txt

# Run fast tests (no model download)
pytest tests/test_db.py tests/test_reasoning.py -v

# Lint
ruff check src/ tests/ app.py

# Full test suite (downloads CLIP ~1.7 GB first time)
pytest tests/ -v
```

---

## Project Structure

```
VisionGuard/
├── app.py                   # Streamlit orchestration layer
├── src/
│   ├── ingest.py            # VideoProcessor (CLIP frame extraction)
│   ├── db.py                # VectorMemory (LanceDB)
│   ├── reasoning.py         # SafetyJudge (Moondream2 VLM)
│   ├── device_utils.py      # Cross-platform GPU detection
│   ├── live_feed.py         # Threaded webcam/RTSP/loop capture
│   ├── detection.py         # YOLOv8n + temporal deduplication
│   ├── alerts.py            # Slack webhook + email (SMTP)
│   ├── reports.py           # PDF (reportlab) + CSV export
│   └── analytics.py         # SQLite session/violation history
├── tests/                   # pytest test suite
├── check_setup.py           # Pre-launch verification script
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

---

## Contributing

1. Fork the repo and create a branch
2. Add tests for new features (`tests/`)
3. Run `ruff check` and `pytest` before opening a PR
4. PRs welcome for: new VLM backends, additional alert channels, camera integrations

---

## 👨‍💻 Author

**Madhavan Balaji**  
Student @ Indiana University  
*Building the future of edge AI safety systems*

---

## License

MIT
