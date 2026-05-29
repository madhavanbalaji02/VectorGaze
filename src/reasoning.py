import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import base64
import io

# --- HELPER FUNCTION (Must be here) ---
def base64_to_pil(base64_string):
    """Converts base64 string to PIL Image."""
    try:
        if "base64," in base64_string:
            base64_string = base64_string.split("base64,")[1]
        image_data = base64.b64decode(base64_string)
        return Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        print(f"❌ Error converting image: {e}")
        return None

# --- VLM LOADING ---
MODEL_ID = "vikhyatk/moondream2"
_model = None
_tokenizer = None

def load_vlm():
    global _model, _tokenizer
    if _model is None:
        print("⏳ Loading Moondream VLM...")
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16
        ).to(device)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        print(f"✓ Moondream loaded on {device}")
    return _model, _tokenizer

# --- THE JUDGE ---
def _build_question(safety_rule: str) -> tuple[str, str]:
    """Return (question_for_vlm, safe_keyword) based on the safety rule."""
    rule = safety_rule.lower()
    if any(k in rule for k in ("hard hat", "helmet", "bare head")):
        return "Is the person wearing a hard hat or helmet?", "yes"
    if any(k in rule for k in ("safety vest", "high visibility", "hi-vis", "hivis")):
        return "Is the person wearing a safety vest or high-visibility jacket?", "yes"
    if any(k in rule for k in ("forklift", "vehicle", "machinery")):
        return "Is there a forklift or heavy machinery visible in the scene?", "no"
    if any(k in rule for k in ("exit", "door", "blocked")):
        return "Is the emergency exit or doorway blocked or obstructed?", "no"
    if any(k in rule for k in ("fire", "smoke", "hazard")):
        return "Is there fire, smoke, or a fire hazard visible?", "no"
    # Generic fallback
    return f"Describe what is visible in this image regarding: {safety_rule}", "safe"


def verify_violation(frame_input, safety_rule: str = "construction worker wearing a hard hat"):
    """
    Returns: (is_violation: bool, reasoning: str)

    Args:
        frame_input: PIL Image or base64 string
        safety_rule: The natural-language rule being checked (used to build VLM question)
    """
    try:
        image = base64_to_pil(frame_input) if isinstance(frame_input, str) else frame_input
        if image is None:
            return True, "Error: image load failed"

        model, tokenizer = load_vlm()
        question, safe_keyword = _build_question(safety_rule)

        enc_image = model.encode_image(image)
        answer = model.answer_question(enc_image, question, tokenizer)

        print(f"🤖 Judge [{safety_rule}]: '{answer}'")

        answer_lower = answer.lower()
        is_safe = safe_keyword in answer_lower or "yes" in answer_lower
        if safe_keyword == "no":
            is_safe = "no" in answer_lower

        if is_safe and safe_keyword == "yes":
            return False, f"Safe: {answer}"
        if is_safe and safe_keyword == "no":
            return True, f"Violation detected: {answer}"
        return True, f"Violation: {answer}"

    except Exception as e:
        print(f"⚠️ VLM Error: {e}")
        return True, f"Error: {e}"


class SafetyJudge:
    def __init__(self):
        pass

    def verify_incident(self, frame_image, safety_rule: str = "", return_reasoning: bool = False):
        return verify_violation(frame_image, safety_rule or "construction worker wearing a hard hat")
