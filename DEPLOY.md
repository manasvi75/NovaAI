# 🚀 Deploy Nova AI to Streamlit Cloud

## Step 1 — Push to GitHub

```bash
# In your project folder:
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/nova-ai.git
git push -u origin main
```

> ⚠️ secrets.toml is in .gitignore — it will NOT be pushed. Good.

---

## Step 2 — Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io
2. Click **New app**
3. Connect your GitHub account
4. Select your repo → branch: `main` → main file: `app.py`
5. Click **Advanced settings** → paste your secrets (see below)
6. Click **Deploy!**

---

## Step 3 — Add Secrets in Streamlit Cloud

In **Advanced settings → Secrets**, paste this (replace values):

```toml
[database]
url = "postgresql://postgres:manasvi@7567@db.euvhhnhqwpkidjtkklxm.supabase.co:5432/postgres"

[gemini]
api_key = "YOUR_GEMINI_API_KEY"
```

---

## Step 4 — Add Gemini API Key in app

After deploying, open the app → Settings tab → paste your Gemini API key.

Or add it directly in the secrets above under `[gemini] api_key`.

---

## ✅ Done!

Your app will be live at:
`https://YOUR_USERNAME-nova-ai-app-XXXX.streamlit.app`
