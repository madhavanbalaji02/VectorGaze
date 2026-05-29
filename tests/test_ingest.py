"""Unit tests for VideoProcessor frame extraction and embedding."""

import sys
import os
import tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="module")
def processor():
    from ingest import VideoProcessor
    return VideoProcessor()


def _make_dummy_video(path: str, n_frames: int = 10, fps: int = 5) -> None:
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (224, 224))
    for i in range(n_frames):
        frame = np.full((224, 224, 3), i * 25, dtype=np.uint8)
        out.write(frame)
    out.release()


class TestVideoProcessor:
    def test_device_detection(self, processor):
        assert processor.device in ("cuda", "mps", "cpu")

    def test_text_encoding_shape(self, processor):
        emb = processor.encode_text_query("worker without helmet")
        assert emb.shape == (512,)

    def test_text_encoding_normalized(self, processor):
        emb = processor.model.encode(
            ["worker with hard hat"], normalize_embeddings=True
        )[0]
        norm = np.linalg.norm(emb)
        assert abs(norm - 1.0) < 0.01, f"Norm should be 1.0, got {norm}"

    def test_extract_frames_basic(self, processor):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            tmp = f.name
        try:
            _make_dummy_video(tmp, n_frames=15, fps=5)
            frames = processor.extract_frames(tmp, video_id="test_vid")
            # At 0.5 fps target, 15 frames @ 5fps = 3 seconds → ~1-2 frames
            assert len(frames) >= 1
            assert frames[0].video_id == "test_vid"
            assert frames[0].embedding.shape == (512,)
        finally:
            os.unlink(tmp)

    def test_loop_offset(self, processor):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            tmp = f.name
        try:
            _make_dummy_video(tmp, n_frames=15, fps=5)
            frames = processor.extract_frames(tmp, video_id="loop_vid", loop_offset=100.0)
            # All timestamps should be offset by 100
            assert all(f.timestamp >= 100.0 for f in frames)
        finally:
            os.unlink(tmp)

    def test_frame_base64_nonempty(self, processor):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            tmp = f.name
        try:
            _make_dummy_video(tmp, n_frames=10, fps=5)
            frames = processor.extract_frames(tmp, video_id="b64_test")
            for frame in frames:
                assert len(frame.frame_base64) > 100
        finally:
            os.unlink(tmp)
