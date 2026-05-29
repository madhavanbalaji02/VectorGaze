#!/usr/bin/env python3
"""
VisionGuard setup verification script.
Run before launching the app to confirm all dependencies and hardware are ready.
Usage: python check_setup.py
"""

import sys
import importlib

CHECKS = []

def check(label):
    def decorator(fn):
        CHECKS.append((label, fn))
        return fn
    return decorator


@check("Python >= 3.10")
def _python():
    ok = sys.version_info >= (3, 10)
    return ok, f"{sys.version.split()[0]}"


@check("torch")
def _torch():
    import torch
    return True, f"{torch.__version__}"


@check("GPU acceleration")
def _gpu():
    import torch
    if torch.cuda.is_available():
        return True, f"CUDA ({torch.cuda.get_device_name(0)})"
    elif torch.backends.mps.is_available():
        return True, "Apple MPS"
    return False, "CPU only (no GPU detected)"


@check("sentence-transformers (CLIP)")
def _st():
    import sentence_transformers as st
    return True, st.__version__


@check("CLIP model loadable")
def _clip():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("clip-ViT-B-32")
    e = m.encode(["test"], normalize_embeddings=True)
    return e.shape == (1, 512), f"embedding shape {e.shape}"


@check("transformers (Moondream2)")
def _transformers():
    import transformers
    return True, transformers.__version__


@check("lancedb")
def _lancedb():
    import lancedb
    db = lancedb.connect("./data/lancedb_check")
    import shutil, os
    try:
        shutil.rmtree("./data/lancedb_check")
    except Exception:
        pass
    return True, getattr(lancedb, "__version__", "ok")


@check("OpenCV")
def _cv():
    import cv2
    return True, cv2.__version__


@check("Pillow")
def _pil():
    from PIL import Image
    return True, Image.__version__


@check("ultralytics (YOLOv8) — optional")
def _yolo():
    try:
        import ultralytics
        return True, ultralytics.__version__
    except ImportError:
        return False, "not installed — bounding boxes disabled"


@check("reportlab (PDF export) — optional")
def _reportlab():
    try:
        import reportlab
        return True, reportlab.Version
    except ImportError:
        return False, "not installed — PDF export disabled"


@check("data/ directory writable")
def _data_dir():
    from pathlib import Path
    p = Path("./data")
    p.mkdir(exist_ok=True)
    test_f = p / "_check_write.tmp"
    test_f.write_text("ok")
    test_f.unlink()
    return True, str(p.resolve())


def main():
    print("\n┌─────────────────────────────────────────────┐")
    print("│     VisionGuard — Setup Check               │")
    print("└─────────────────────────────────────────────┘\n")

    errors = 0
    for label, fn in CHECKS:
        try:
            ok, detail = fn()
            status = "✅" if ok else "⚠️ "
            if not ok:
                errors += 1
        except Exception as e:
            ok, detail, status = False, str(e), "❌"
            errors += 1
        print(f"  {status}  {label:40s}  {detail}")

    print()
    if errors == 0:
        print("All checks passed — run: streamlit run app.py\n")
    else:
        print(f"{errors} check(s) failed. See output above.\n")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
