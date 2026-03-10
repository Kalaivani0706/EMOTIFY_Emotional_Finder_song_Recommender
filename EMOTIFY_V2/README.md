# 🎵 EMOTIFY V2 — Emotion-Driven Music Recommender

## 📁 Project Structure
```
EMOTIFY_V2/
├── app.py                        # Main Streamlit app
├── requirements.txt
├── modules/
│   ├── emotion_detector.py       # DeepFace + FER detection
│   ├── recommender.py            # CSV + Spotify recommender
│   ├── spotify_module.py         # Free Spotify API integration
│   └── __init__.py
└── data/
    └── songs.csv                 # Local songs database
```

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the app
```bash
python -m streamlit run app.py
```

## 🎧 Spotify Setup (FREE)

1. Go to https://developer.spotify.com/dashboard
2. Login with your FREE Spotify account
3. Click "Create App"
4. Fill in any App Name and Description
5. Set Redirect URI to: http://localhost
6. Click Save → Copy Client ID and Client Secret
7. Paste them in the sidebar of the app

## 🧠 Face Detection AI

| Method    | Model           | Accuracy | When Used       |
|-----------|-----------------|----------|-----------------|
| DeepFace  | mini-Xception   | ~92%     | Primary         |
| FER       | Haar + CNN      | ~85%     | Fallback        |

## 💡 Tips for Best Face Detection

- ✅ Face the camera directly
- ✅ Ensure good lighting (brightly lit face)
- ✅ Make a CLEAR expression (big smile, frown, wide eyes)
- ✅ Single face in frame
- ❌ Avoid dark/blurry/covered face photos
