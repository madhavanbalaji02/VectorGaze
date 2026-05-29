"""Unit tests for SafetyJudge prompt formatting and question building."""

import sys
import os
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def _blank_image():
    return Image.new("RGB", (224, 224), color=(128, 128, 128))


class TestQuestionBuilder:
    def test_hardhat_query(self):
        from reasoning import _build_question
        q, kw = _build_question("worker with bare head")
        assert "hard hat" in q.lower() or "helmet" in q.lower()
        assert kw == "yes"

    def test_vest_query(self):
        from reasoning import _build_question
        q, kw = _build_question("person without safety vest")
        assert "vest" in q.lower() or "high-visibility" in q.lower()
        assert kw == "yes"

    def test_forklift_query(self):
        from reasoning import _build_question
        q, kw = _build_question("forklift in pedestrian zone")
        assert "forklift" in q.lower()
        assert kw == "no"

    def test_exit_query(self):
        from reasoning import _build_question
        q, kw = _build_question("blocked emergency exit")
        assert "exit" in q.lower() or "door" in q.lower()
        assert kw == "no"

    def test_generic_fallback(self):
        from reasoning import _build_question
        q, kw = _build_question("unusual activity at workstation")
        assert len(q) > 10


class TestVerifyViolation:
    def test_returns_tuple(self):
        """verify_violation must return (bool, str) without actually loading VLM."""
        with patch("reasoning.load_vlm") as mock_load:
            mock_model = MagicMock()
            mock_tok = MagicMock()
            mock_model.encode_image.return_value = MagicMock()
            mock_model.answer_question.return_value = "yes"
            mock_load.return_value = (mock_model, mock_tok)

            from reasoning import verify_violation
            img = _blank_image()
            result = verify_violation(img, "worker with bare head")
            assert isinstance(result, tuple) and len(result) == 2
            is_viol, reason = result
            assert isinstance(is_viol, bool)
            assert isinstance(reason, str)

    def test_safe_answer(self):
        with patch("reasoning.load_vlm") as mock_load:
            mock_model = MagicMock()
            mock_tok = MagicMock()
            mock_model.encode_image.return_value = MagicMock()
            mock_model.answer_question.return_value = "Yes, the person is wearing a hard hat"
            mock_load.return_value = (mock_model, mock_tok)

            from reasoning import verify_violation
            is_viol, reason = verify_violation(_blank_image(), "worker with bare head")
            assert is_viol is False


class TestSafetyJudge:
    def test_verify_incident_delegates(self):
        with patch("reasoning.load_vlm") as mock_load:
            mock_model = MagicMock()
            mock_tok = MagicMock()
            mock_model.encode_image.return_value = MagicMock()
            mock_model.answer_question.return_value = "no"
            mock_load.return_value = (mock_model, mock_tok)

            from reasoning import SafetyJudge
            judge = SafetyJudge()
            result = judge.verify_incident(_blank_image(), "worker with bare head")
            assert isinstance(result, tuple) and len(result) == 2
