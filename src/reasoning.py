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
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16
        ).to(device)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        print("✓ Moondream loaded successfully")
    return _model, _tokenizer

# --- THE JUDGE ---
def verify_violation(frame_input):
    """
    Returns: (is_violation: bool, reasoning: str)
    """
    try:
        # Handle input types
        if isinstance(frame_input, str):
            image = base64_to_pil(frame_input)
        else:
            image = frame_input

        if image is None:
            return True, "Error: Image load failed"

        model, tokenizer = load_vlm()
        question = "Is the construction worker wearing a hard hat? Answer yes or no."
        
        # Inference
        enc_image = model.encode_image(image)
        answer = model.answer_question(enc_image, question, tokenizer)
        
        print(f"🤖 Judge: '{answer}'")
        
        # Logic
        answer_lower = answer.lower()
        if "yes" in answer_lower or "wearing" in answer_lower:
            return False, f"Safe: {answer}"  # SAFE
        
        return True, f"Violation: {answer}"  # VIOLATION
        
    except Exception as e:
        print(f"⚠️ VLM Error: {e}")
        return True, f"Error: {e}"


# Backward compatibility
class SafetyJudge:
    def __init__(self):
        pass
    
    def verify_incident(self, frame_image, safety_rule, return_reasoning=False):
        return verify_violation(frame_image)
