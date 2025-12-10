# VisionGuard Demo Guide

## 🎬 Quick Demo Instructions

### Step 1: Get a Test Video

I've attempted to download a construction video for you. If it didn't work, here are quick alternatives:

**Option A - Download from Pexels:**
```bash
cd /Users/madhavanbalaji/Documents/VectorGaze/data
curl -o construction.mp4 "https://videos.pexels.com/video-files/3196116/3196116-sd_640_360_25fps.mp4"
```

**Option B - Use your own video:**
Any MP4/AVI/MOV file from your system works!

---

### Step 2: Upload to VisionGuard

1. Open http://localhost:8501 in your browser
2. Look at the **left sidebar** → "📹 Video Input"
3. Click **"Browse files"** or drag & drop your video
4. Supported formats: MP4, AVI, MOV

---

### Step 3: Process the Video

1. Click the big button: **"▶️ Process Video & Extract Features"**
2. Watch the progress bar:
   - Extracting frames at 0.5fps...
   - Generating CLIP embeddings...
3. Wait ~30-60 seconds (for a 1-minute video)

---

### Step 4: Search for Violations

1. Leave the default safety rule: `"person not wearing hard hat"`
   - Or try: `"worker without safety vest"`
   - Or try: `"forklift in warehouse"`

2. Click: **"🎯 Search for Violation Candidates"**

3. Results appear instantly! ⚡

---

### Step 5: Review Results

You'll see:
- **🚨 Violation frames** (red border) - High similarity scores
- **⏱️ Timestamps** - Exact time in video
- **🎯 Confidence** - CLIP similarity score
- **✅ Safe frames** - Collapsed section below

---

## 🎯 Example Test Queries

Try these after processing your video:

```
"person wearing hard hat"
"construction worker"
"safety equipment"
"forklift"
"warehouse worker"
"person on ladder"
```

---

## 💡 Tips for Best Results

- **Video length:** 30-60 seconds ideal
- **Clear footage:** Good lighting, stable camera
- **Specific queries:** "person not wearing X" works better than "unsafe"
- **Adjust threshold:** Check `src/app.py` line ~298 to change 0.25 threshold

---

## 🐛 Troubleshooting

**Video won't upload?**
- Check file size (limit: 200MB default)
- Try converting to MP4: `ffmpeg -i input.avi output.mp4`

**No results found?**
- Try different queries
- Lower the similarity threshold in code
- Check that frames were extracted (Database Stats in sidebar)

**App crashed?**
- Refresh the browser
- Clear database (🗑️ button in sidebar)
- Restart: `streamlit run app.py`

---

## 📊 Understanding Results

**Similarity Score Meaning:**
- `0.4-1.0` = Very high match (likely violation)
- `0.25-0.4` = Medium match (possible violation)
- `0.0-0.25` = Low match (likely safe)

The app currently uses **0.25 as the threshold** for flagging violations.

---

**Ready to test!** 🚀

Your VisionGuard app is running at: http://localhost:8501
