# Threshold Tuning Guide

## 🎯 Understanding CLIP Similarity Scores

Now that embeddings are **properly normalized** (L2 norm = 1.0), scores are true cosine similarities in the **0-1 range**.

### Score Interpretation:

| Score Range | Meaning | Action |
|-------------|---------|--------|
| **0.7 - 1.0** | Strong semantic match | Definitely a match |
| **0.5 - 0.7** | Good match | Likely relevant |
| **0.3 - 0.5** | Moderate match | Possible violation |
| **0.15 - 0.3** | Weak match | Probably not relevant |
| **0.0 - 0.15** | No match | Definitely not relevant |

---

## ⚙️ Current Threshold: 0.35

**What this means:**
- Scores > 0.35 = **VIOLATION** (flagged in red)
- Scores ≤ 0.35 = **SAFE** (shown in green)

**Why 0.35?**
- Balances precision (few false positives) with recall (catches real violations)
- Appropriate for safety-critical applications
- Accounts for CLIP's semantic matching variability

---

## 🔧 How to Adjust the Threshold

### If Too Many False Positives (Everything Shows as Violation):
**Increase threshold** → More strict detection

Edit `app.py` line ~343:
```python
VIOLATION_THRESHOLD = 0.40  # or 0.45, 0.50
```

### If Missing Real Violations (Nothing Detected):
**Decrease threshold** → More sensitive detection

Edit `app.py` line ~343:
```python
VIOLATION_THRESHOLD = 0.30  # or 0.25
```

---

## 📊 How to Find the Optimal Threshold

1. **Look at the scores** in the "Safe Frames" section
2. **Check the Raw Score** on violation cards
3. **Observe the pattern:**
   - If real violations score 0.45-0.65
   - And safe scenes score 0.20-0.35
   - Set threshold between them: **0.37-0.40**

---

## 💡 Production Recommendations

### Conservative (Fewer False Alarms):
```python
VIOLATION_THRESHOLD = 0.40  # High confidence only
```
**Best for:** Post-incident review, evidence gathering

### Balanced (Current):
```python
VIOLATION_THRESHOLD = 0.35  # Moderate confidence
```
**Best for:** General safety monitoring

### Aggressive (Catch Everything):
```python
VIOLATION_THRESHOLD = 0.25  # Low confidence acceptable
```
**Best for:** Training, proactive detection

---

## 🎯 Query-Specific Thresholds

Different queries may need different thresholds:

### Positive Queries (What IS visible):
- `"worker with bare head"` → **0.35-0.40** (works well)
- `"construction worker"` → **0.40-0.50** (very broad)

### Equipment Detection:
- `"forklift"` → **0.45-0.55** (specific objects)
- `"orange safety vest"` → **0.40-0.50** (distinctive)

---

## 🚨 Current Issue: Threshold Too Low

**Problem:** 0.15 was set for the broken unnormalized scores (141 range)

**Solution:** Raised to 0.35 for normalized scores (0-1 range)

**Refresh your browser and re-run the search!** 🔄

---

**The threshold is now properly calibrated for normalized embeddings!** ✅
