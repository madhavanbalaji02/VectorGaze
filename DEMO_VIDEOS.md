# Quick Video Download Commands

Since automated downloads are tricky with Pexels, here's how to get test videos manually:

## 🎬 Option 1: Use Your Existing Video (EASIEST)

You already have: `temp_4291725-uhd_3840_2160_25fps.mp4` (37MB)

**Just try DIFFERENT queries:**

Instead of: `"person not wearing hard hat"` (negative query)

Try these **POSITIVE queries** to see what's IN your video:
```bash
"construction worker"
"person wearing hard hat"
"warehouse worker"
"person in safety equipment"
"forklift operator"
```

This will show HIGH scores for what's actually present!

---

## 🎬 Option 2: Manual Download (2 minutes)

### Best Source: Pixabay (No Login Required)

1. **Go to:** https://pixabay.com/videos/search/construction%20site/

2. **Download any of these:**
   - Construction workers WITHOUT helmets
   - Workers near heavy machinery
   - Warehouse operations

3. **Save to:**
   ```bash
   /Users/madhavanbalaji/Documents/VectorGaze/data/
   ```

4. **Upload in VisionGuard sidebar**

---

## 🎬 Option 3: YouTube Download

```bash
# Install yt-dlp if you haven't
brew install yt-dlp

# Download a 30-second construction clip
cd /Users/madhavanbalaji/Documents/VectorGaze/data
yt-dlp -f "best[height<=720]" --download-sections "*0-30" -o "construction.mp4" "https://www.youtube.com/watch?v=CONSTRUCTION_VIDEO_ID"
```

**Search YouTube for:**
- "construction site safety violation"
- "warehouse accident"
- "worker without ppe"

---

## 💡 BEST APPROACH: Use What You Have

Your existing video `temp_4291725...mp4` is perfect!

**Just change your search strategy:**

### ❌ What You Did:
- Query: `"person not wearing hard hat"`
- Your video: Has workers WITH hats
- Result: Low scores (correct - no violations!)

### ✅ What To Do Instead:

**Step 1 - Clear Database:**
- Click "🗑️ Clear Database" in sidebar

**Step 2 - Re-upload & Process:**
- Upload your 37MB video again
- Process it

**Step 3 - Smart Queries:**

**A. Show Detection Works (Positive Match):**
```
Query: "person wearing hard hat"
Expected: HIGH scores (0.6-0.9) ✅
Message: "PPE compliance detected!"
```

**B. Show Absence Detection (Negative Match):**
```
Query: "person not wearing safety vest"
Expected: Medium/varied scores
Message: "Checking for missing PPE..."
```

**C. Show Object Detection:**
```
Query: "forklift"
Expected: HIGH scores if forklifts present
Message: "Equipment tracking active!"
```

---

## 🎯 The "Red Alert" Demo

If you REALLY want violations, try these **creative queries**:

```
"worker too close to machinery"
"person in dangerous area"
"unsafe work practice"
"improper equipment use"
```

These might match frames where workers are near equipment (even if technically safe).

---

## 📝 Quick Test Right Now:

```bash
# In the Streamlit app:

1. Upload: temp_4291725-uhd_3840_2160_25fps.mp4
2. Process: Click "Process Video & Extract Features"
3. Query 1: "construction worker" → Should get HIGH scores
4. Query 2: "person wearing hard hat" → High scores if PPE present
5. Query 3: "forklift" → High if equipment visible
```

**This proves the intelligence WITHOUT needing violation footage!**

---

**Bottom line:** Your existing video is perfect for demonstrating CLIP's semantic search. Just adjust what you're searching FOR! 🎯
