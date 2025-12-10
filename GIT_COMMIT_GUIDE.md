# Git Commit Commands for VisionGuard

## 📋 Current Status
Run these commands to commit your latest changes:

## 🚀 Commit Latest Changes

### Step 1: Check what's changed
```bash
cd /Users/madhavanbalaji/Documents/VectorGaze
git status
```

### Step 2: Add all changes
```bash
git add .
```

### Step 3: Commit with descriptive message
```bash
git commit -m "Add VLM verification layer and contrastive scoring

- Integrated Moondream2 VLM for final violation verification
- Added contrastive scoring (The Duel) to reduce false positives
- Implemented live sensitivity slider for threshold tuning
- Fixed normalize_embeddings bug (L2 norm = 1.0)
- Added comprehensive documentation and guides
- Created .gitignore for proper GitHub uploads"
```

### Step 4: Push to GitHub
```bash
git push origin main
```

---

## ✅ Quick One-Liner
```bash
cd /Users/madhavanbalaji/Documents/VectorGaze && git add . && git commit -m "Add VLM verification and contrastive scoring features" && git push origin main
```

---

## 🔧 If You Get Errors

### "Permission denied"
You need to authenticate with GitHub. Use:
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### "Remote origin already exists"
```bash
git remote set-url origin https://github.com/madhavanbalaji02/VectorGaze.git
```

### "Authentication failed"
Use Personal Access Token instead of password:
1. Go to GitHub → Settings → Developer Settings → Personal Access Tokens
2. Generate new token
3. Use token as password when pushing

---

**After pushing, check:** https://github.com/madhavanbalaji02/VectorGaze

Your changes should appear! 🎉
