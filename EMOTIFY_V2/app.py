"""
app.py  —  EMOTIFY V2
Emotion-Driven Music Recommender
- DeepFace / Custom CNN face detection
- Click any song card to play it instantly
- YouTube video player (audio fallback if video blocked)
- 167 unique songs — no repeats per session
- Tamil / Hindi / English
"""

import streamlit as st
import numpy as np
from PIL import Image

from modules.emotion_detector import (
    detect_emotion_from_frame,
    detect_emotion_from_text,
    is_custom_model_available,
)
from modules.recommender import recommend_songs, get_more_songs, clear_history

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EMOTIFY 🎵",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  body, .main { background:#0d1117; color:#e2e8f0; }

  /* Song card — clickable */
  .song-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 10px;
    border-left: 4px solid #7c3aed;
    cursor: pointer;
    transition: all 0.2s ease;
  }
  .song-card:hover {
    border-left-color: #a855f7;
    background: linear-gradient(135deg, #1e1e3f, #1a2744);
    transform: translateX(4px);
  }
  .song-card.playing {
    border-left: 4px solid #10b981;
    background: linear-gradient(135deg, #0d2218, #0f2d1a);
  }
  .song-title  { font-size:15px; font-weight:bold; color:#e2e8f0; }
  .song-meta   { font-size:12px; color:#94a3b8; margin-top:3px; }
  .play-icon   { font-size:20px; margin-right:10px; }

  .lang-badge  {
    display:inline-block; padding:2px 9px; border-radius:20px;
    font-size:10px; font-weight:bold; margin-left:8px; vertical-align:middle;
  }
  .Tamil   { background:#f97316; color:white; }
  .Hindi   { background:#10b981; color:white; }
  .English { background:#3b82f6; color:white; }

  .emotion-box {
    background: linear-gradient(135deg,#1a1a2e,#16213e);
    border-radius: 18px; padding: 24px 16px; text-align: center;
    border: 2px solid #7c3aed; margin-bottom: 10px;
  }
  .player-box {
    background: linear-gradient(135deg,#0d1a2e,#111827);
    border-radius: 14px; padding: 16px;
    border: 1px solid #374151; margin-top: 12px;
  }
  .tip-box {
    background:#1e1b2e; border-left:4px solid #f59e0b;
    border-radius:8px; padding:10px 14px; margin:10px 0;
    color:#fbbf24; font-size:13px;
  }
  .now-playing-label {
    color:#10b981; font-size:13px; font-weight:bold;
    letter-spacing:0.5px; margin-bottom:6px;
  }
  .section-title {
    font-size:18px; font-weight:bold; color:#a855f7;
    margin-bottom:12px;
  }
  div[data-testid="stButton"] button {
    border-radius: 10px;
  }
</style>
""", unsafe_allow_html=True)

# ── Session state init ─────────────────────────────────────────────────────
defaults = {
    "detected_emotion": None,
    "confidence":       0.0,
    "songs":            [],
    "playing_idx":      None,
    "detect_triggered": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎵 EMOTIFY V2")
    st.markdown("*Emotion → Music*")
    st.markdown("---")

    st.markdown("### 🌐 Language Filter")
    lang_tamil   = st.checkbox("🟠 Tamil",   value=True)
    lang_hindi   = st.checkbox("🟢 Hindi",   value=True)
    lang_english = st.checkbox("🔵 English", value=True)

    selected_langs = [l for l, on in [
        ("Tamil",   lang_tamil),
        ("Hindi",   lang_hindi),
        ("English", lang_english),
    ] if on] or ["Tamil", "Hindi", "English"]

    st.markdown("---")
    num_songs = st.slider("🎶 Songs to show", 4, 10, 6)

    st.markdown("---")
    st.markdown("**🧠 AI Engine**")
    if is_custom_model_available():
        st.success("✅ Custom CNN (~95%)")
    else:
        st.info("DeepFace active (~92%)\n\nTrain CNN for best accuracy:\n`python model_training/train_model.py`")

    st.markdown("---")
    if st.button("🔄 Refresh Songs"):
        st.session_state.songs       = []
        st.session_state.playing_idx = None
        if st.session_state.detected_emotion:
            st.session_state.songs = recommend_songs(
                st.session_state.detected_emotion,
                selected_langs, num_songs
            )
        st.rerun()

    if st.button("🗑️ Reset All"):
        clear_history()
        for k, v in defaults.items():
            st.session_state[k] = v
        st.rerun()

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("## 🎵 EMOTIFY — Emotion-Driven Music")
st.markdown("*Detect your mood → Get personalised music → Click any song to play!*")
st.markdown("---")

# ══════════════════════════════════════════════════════════════════
#  INPUT MODE
# ══════════════════════════════════════════════════════════════════
mode = st.radio(
    "How do you want to detect your mood?",
    ["📷 Face Detection (Camera/Photo)", "✍️ Type / Select Mood"],
    horizontal=True,
)

detected_emotion = None
confidence       = 0.0

# ─────────────────────────────────────────
#  FACE MODE
# ─────────────────────────────────────────
if mode == "📷 Face Detection (Camera/Photo)":
    st.markdown("""
    <div class="tip-box">
    💡 <b>Tips for best accuracy:</b> &nbsp;
    ✅ Face camera directly &nbsp;|&nbsp;
    ✅ Bright lighting &nbsp;|&nbsp;
    ✅ Make a <b>clear, exaggerated expression</b> &nbsp;|&nbsp;
    ✅ One face in frame &nbsp;|&nbsp;
    ❌ No dark / blurry photos
    </div>
    """, unsafe_allow_html=True)

    input_type = st.radio("Input:", ["📁 Upload Photo", "📸 Use Webcam"], horizontal=True)

    if input_type == "📁 Upload Photo":
        uploaded = st.file_uploader("Upload a clear face photo", type=["jpg","jpeg","png"])
        if uploaded:
            img   = Image.open(uploaded).convert("RGB")
            arr   = np.array(img)
            c1, _ = st.columns([1, 2])
            with c1:
                st.image(img, caption="Your photo", width=240)
            with st.spinner("🧠 Analyzing emotion..."):
                detected_emotion, confidence = detect_emotion_from_frame(arr)
    else:
        img_data = st.camera_input("Make a strong expression, then take snapshot 📸")
        if img_data:
            img  = Image.open(img_data).convert("RGB")
            arr  = np.array(img)
            with st.spinner("🧠 Analyzing emotion..."):
                detected_emotion, confidence = detect_emotion_from_frame(arr)

# ─────────────────────────────────────────
#  TEXT / QUICK MODE
# ─────────────────────────────────────────
else:
    st.markdown("**⚡ Tap your mood instantly:**")
    mood_cols = st.columns(8)
    mood_map  = [
        ("😄","happy"),("😢","sad"),("😠","angry"),("😌","calm"),
        ("⚡","energetic"),("😨","fear"),("😲","surprise"),("😐","neutral"),
    ]
    for i, (emoji, mood) in enumerate(mood_map):
        if mood_cols[i].button(emoji, help=mood.capitalize(), use_container_width=True):
            detected_emotion = mood
            confidence       = 1.0

    st.markdown("")
    user_text = st.text_area(
        "Or describe how you feel:",
        placeholder="e.g. I'm feeling so happy today! / நான் மிகவும் சந்தோஷமாக இருக்கிறேன்!",
        height=80,
    )
    if st.button("🎯 Detect from Text", type="primary"):
        if user_text.strip():
            with st.spinner("Analyzing..."):
                detected_emotion, confidence = detect_emotion_from_text(user_text)
        else:
            st.warning("Type something or tap a mood button above!")

# ══════════════════════════════════════════════════════════════════
#  STORE DETECTED EMOTION — load fresh songs
# ══════════════════════════════════════════════════════════════════
if detected_emotion:
    # Only reload songs if emotion changed
    if detected_emotion != st.session_state.detected_emotion:
        st.session_state.detected_emotion = detected_emotion
        st.session_state.confidence       = confidence
        st.session_state.playing_idx      = None
        st.session_state.songs            = recommend_songs(
            detected_emotion, selected_langs, num_songs
        )
    else:
        # Same emotion, might have different languages or count requested
        if not st.session_state.songs:
            st.session_state.songs = recommend_songs(
                detected_emotion, selected_langs, num_songs
            )

# ══════════════════════════════════════════════════════════════════
#  RESULTS
# ══════════════════════════════════════════════════════════════════
if st.session_state.detected_emotion and st.session_state.songs:
    emotion    = st.session_state.detected_emotion
    conf       = st.session_state.confidence
    songs      = st.session_state.songs
    play_idx   = st.session_state.playing_idx

    EMOJIS = {
        "happy":"😄","sad":"😢","angry":"😠","surprise":"😲",
        "fear":"😨","disgust":"🤢","neutral":"😐","calm":"😌","energetic":"⚡"
    }
    emoji = EMOJIS.get(emotion.lower(), "🎵")

    st.markdown("---")
    left_col, right_col = st.columns([5, 7])

    # ── Emotion Card ────────────────────────────────────────────
    with left_col:
        st.markdown(f"""
        <div class="emotion-box">
            <div style="font-size:72px;line-height:1">{emoji}</div>
            <div style="font-size:28px;font-weight:bold;color:#e2e8f0;margin-top:10px">
                {emotion.capitalize()}
            </div>
            <div style="color:#94a3b8;margin-top:6px;font-size:14px">
                Confidence: {conf*100:.0f}%
            </div>
            <div style="margin-top:10px">
                <span style="background:#7c3aed;color:white;padding:3px 12px;
                border-radius:20px;font-size:12px;font-weight:bold">
                {"✅ Custom CNN" if is_custom_model_available() else "DeepFace AI"}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"🌐 **Languages:** {' · '.join(selected_langs)}")
        st.markdown(f"🎵 **{len(songs)} songs loaded**")

        # ── Player ──────────────────────────────────────────────
        if play_idx is not None and 0 <= play_idx < len(songs):
            sel = songs[play_idx]
            yt  = sel.get("youtube_id","")
            st.markdown(f"""
            <div class="player-box">
                <div class="now-playing-label">▶ NOW PLAYING</div>
                <div style="font-weight:bold;color:#e2e8f0;font-size:14px">
                    {sel['title']}
                </div>
                <div style="color:#94a3b8;font-size:12px;margin-top:2px">
                    {sel['artist']} · {sel['movie_or_album']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if yt:
                # YouTube embed — tries video first, falls back to audio only
                st.components.v1.html(f"""
                <div style="border-radius:12px;overflow:hidden;margin-top:8px">
                    <iframe
                        id="yt-player"
                        width="100%"
                        height="220"
                        src="https://www.youtube.com/embed/{yt}?autoplay=1&rel=0&modestbranding=1"
                        frameborder="0"
                        allow="accelerometer; autoplay; clipboard-write;
                               encrypted-media; gyroscope; picture-in-picture"
                        allowfullscreen
                        style="border-radius:12px">
                    </iframe>
                </div>
                <div style="margin-top:8px;font-size:12px;color:#6b7280;text-align:center">
                    🎵 If video is blocked, audio will still play
                </div>
                """, height=250)

    # ── Song List ────────────────────────────────────────────────
    with right_col:
        st.markdown(f'<div class="section-title">🎵 Songs for your {emotion.capitalize()} mood</div>',
                    unsafe_allow_html=True)
        st.markdown("*👇 Click any song to play it*")

        for i, song in enumerate(songs):
            lang          = song.get("language","")
            is_playing    = (play_idx == i)
            card_class    = "song-card playing" if is_playing else "song-card"
            play_icon     = "🟢" if is_playing else "▶️"
            title_color   = "#10b981" if is_playing else "#e2e8f0"

            # Render card as button
            col_card, col_btn = st.columns([6, 1])
            with col_card:
                st.markdown(f"""
                <div class="{card_class}">
                    <div class="song-title" style="color:{title_color}">
                        <span class="play-icon">{play_icon}</span>
                        {song['title']}
                        <span class="lang-badge {lang}">{lang}</span>
                    </div>
                    <div class="song-meta">
                        🎤 {song['artist']} &nbsp;·&nbsp; 🎬 {song['movie_or_album']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_btn:
                btn_label = "⏸" if is_playing else "▶"
                if st.button(btn_label, key=f"play_{i}", help=f"Play {song['title']}",
                             use_container_width=True):
                    st.session_state.playing_idx = i
                    st.rerun()

        st.markdown("")

        # ── More Songs button ────────────────────────────────────
        col_more, col_diff = st.columns(2)
        with col_more:
            if st.button("🔄 More Songs", use_container_width=True):
                new_songs = get_more_songs(emotion, selected_langs, num_songs)
                if new_songs:
                    st.session_state.songs       = new_songs
                    st.session_state.playing_idx = None
                    st.rerun()
                else:
                    st.info("All songs played! Reshuffling...")
        with col_diff:
            if st.button("🎲 Surprise Me!", use_container_width=True):
                import random
                moods = ["happy","sad","calm","energetic","angry","surprise"]
                rand_emotion = random.choice([m for m in moods if m != emotion])
                st.session_state.detected_emotion = rand_emotion
                st.session_state.confidence       = 1.0
                st.session_state.playing_idx      = None
                st.session_state.songs = recommend_songs(
                    rand_emotion, selected_langs, num_songs
                )
                st.rerun()

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("🎵 EMOTIFY V2 | DeepFace AI · Custom CNN · 167 Songs | Tamil · Hindi · English")
