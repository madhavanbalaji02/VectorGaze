# Debugging Guide: Why Isn't VisionGuard Detecting Violations?

## 🔍 Current Issue

**Problem:** Workers clearly NOT wearing helmets, but system shows "No violations detected"

**Possible Causes:**
1. CLIP scores are below threshold
2. Need to re-run search after threshold change
3. Query phrasing doesn't match CLIP's training
4. Workers wearing OTHER headgear (hats, caps) that CLIP confuses with hard hats

---

## 🛠️ Debugging Steps

### Step 1: Check Actual Scores

**In your browser, expand the "✅ 5 Safe frames (Click to expand)" section**

Look for scores like:
- `0.10-0.14` → Scores too low, try different query
- `0.15-0.19` → Just need lower threshold (now at 0.15)
- `0.20-0.24` → Threshold at 0.20 should work
- `0.25+` → Should already be detected

### Step 2: Re-Run Search

**IMPORTANT: Threshold changes don't auto-apply to old results!**

1. Scroll to **Step 2: Vector Search**
2. Click **"🎯 Search for Violation Candidates"** again
3. Wait for Step 3 & 4 to reappear with new threshold

### Step 3: Check Debug Output

After re-running, you should now see:
- `🔍 Debug Info: Checking scores against threshold 0.15`
- `📊 Score range: 0.XXX - 0.XXX | Threshold: 0.15`

This tells you exactly what scores CLIP is returning!

---

## 🎯 Try Alternative Queries

CLIP might respond better to different phrasing:

**Explicit Queries:**
```
"worker without helmet"
"construction worker no hard hat"  
"person with uncovered head"
"unprotected worker head"
"bare head construction worker"
```

**Positive Contrast:**
```
"person NOT wearing hard hat"
"worker missing safety helmet"
"employee without PPE headgear"
```

---

## 📉 If Scores Are Very Low (<0.15)

This means CLIP doesn't strongly associate your frames with the query. Try:

### Option A: Describe What You SEE
Instead of what's MISSING, describe what's PRESENT:
```
"worker wearing orange vest"  → Should get HIGH score
"construction site with wheelbarrow" → High score
"person in work clothes" → Medium-high score
```

Then try the inverse to compare:
```
"worker wearing hard hat and orange vest" → Compare score
```

If the "wearing orange vest" scores 0.60 but "wearing hard hat AND orange vest" scores 0.30, that's a violation indicator!

### Option B: Very Aggressive Threshold
```python
# Edit app.py line 315
VIOLATION_THRESHOLD = 0.10  # Catches almost everything
```

### Option C: Check If It's Headgear Confusion
Workers might be wearing caps/hats that aren't "hard hats." Try:
```
"worker wearing baseball cap"
"person with soft hat"
```

---

## 🚨 Immediate Action

**Right now, do this:**

1. **Refresh your browser** (to load new threshold of 0.15)
2. **Scroll to Step 2**
3. **Click "🎯 Search for Violation Candidates"**
4. **Look for the debug output:** `📊 Score range: X.XXX - X.XXX`
5. **Report back the score range to me**

This will tell us exactly what's happening!

---

## 💡 Understanding CLIP Limitations

**CLIP Is Good At:**
- Objects: "hard hat", "safety vest", "forklift"
- Actions: "person walking", "worker lifting"
- Scenes: "construction site", "warehouse"

**CLIP Struggles With:**
- Negation: "NOT wearing"
- Absence: "missing", "without"
- Fine details: Differentiating soft hat vs hard hat

**Solution:**
- Use positive queries and compare scores
- Lower threshold for safety-critical applications
- Accept some false positives (better safe than sorry!)

---

**Next:** Please re-run the search and tell me what the debug output shows! 🔍
