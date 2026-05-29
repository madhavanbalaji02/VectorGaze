"""Unit tests for VectorMemory store/search."""

import sys
import os
import tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture
def db(tmp_path):
    from db import VectorMemory
    return VectorMemory(db_path=str(tmp_path / "lancedb"))


def _fake_frame(ts: float, vid: str = "test"):
    from ingest import VideoFrame
    return VideoFrame(
        timestamp=ts,
        frame_base64="AAAA",
        embedding=np.random.randn(512).astype(np.float32),
        video_id=vid,
    )


class TestVectorMemory:
    def test_insert_and_stats(self, db):
        frames = [_fake_frame(float(i)) for i in range(5)]
        db.insert_frames(frames)
        stats = db.get_stats()
        assert stats["total_frames"] == 5

    def test_empty_stats(self, db):
        stats = db.get_stats()
        assert stats["total_frames"] == 0

    def test_search_returns_results(self, db):
        frames = [_fake_frame(float(i)) for i in range(10)]
        db.insert_frames(frames)
        query = np.random.randn(512).astype(np.float32)
        results = db.search_similar(query, top_k=3)
        assert len(results) == 3

    def test_search_score_range(self, db):
        frames = [_fake_frame(float(i)) for i in range(10)]
        db.insert_frames(frames)
        query = np.random.randn(512).astype(np.float32)
        results = db.search_similar(query, top_k=5)
        for r in results:
            assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"

    def test_video_id_filter(self, db):
        frames_a = [_fake_frame(float(i), "video_a") for i in range(5)]
        frames_b = [_fake_frame(float(i + 10), "video_b") for i in range(5)]
        db.insert_frames(frames_a + frames_b)
        query = np.random.randn(512).astype(np.float32)
        results = db.search_similar(query, top_k=10, video_id="video_a")
        for r in results:
            assert r["video_id"] == "video_a"

    def test_clear_table(self, db):
        db.insert_frames([_fake_frame(0.0)])
        db.clear_table()
        stats = db.get_stats()
        assert stats["total_frames"] == 0
