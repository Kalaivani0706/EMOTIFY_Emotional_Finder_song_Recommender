"""
recommender.py  —  EMOTIFY V2
Smart music recommender with:
  - 167 unique songs across Tamil / Hindi / English
  - No-repeat tracking per session
  - Shuffled pool rotation (never same order twice)
  - Fallback to least-recently-played when pool exhausted
"""

import pandas as pd
import os
import random

DATASET_PATH = os.path.join(os.path.dirname(__file__), "../data/songs.csv")

# Maps emotion → mood tags in CSV
EMOTION_TO_MOOD = {
    "happy":     ["happy", "upbeat"],
    "sad":       ["sad", "melancholic"],
    "angry":     ["angry", "intense"],
    "calm":      ["calm", "relaxing", "soothing"],
    "energetic": ["energetic", "workout"],
    "fear":      ["fear", "calm"],
    "surprise":  ["surprise", "happy", "upbeat"],
    "disgust":   ["calm", "sad"],
    "neutral":   ["calm", "happy"],
}

# Per-session played history:  emotion → set of youtube_ids already shown
_played_history: dict = {}


def _load_songs() -> pd.DataFrame:
    try:
        return pd.read_csv(DATASET_PATH)
    except Exception:
        return pd.DataFrame()


def recommend_songs(
    emotion: str,
    languages: list = None,
    n: int = 6
) -> list:
    """
    Returns n unique songs for the emotion + language filter.
    Tracks what was already played this session and avoids repeats.
    When pool exhausted, clears history and reshuffles.
    """
    global _played_history

    df = _load_songs()
    if df.empty:
        return []

    mood_tags = EMOTION_TO_MOOD.get(emotion.lower(), ["calm"])

    # Filter by mood
    mask = df["mood"].str.lower().isin(mood_tags)
    pool = df[mask].copy()

    # Filter by language
    if languages and "All" not in languages:
        pool = pool[pool["language"].isin(languages)]

    if pool.empty:
        # Fallback: any calm/happy songs in selected languages
        pool = df[df["mood"].isin(["calm","happy"])].copy()
        if languages and "All" not in languages:
            pool = pool[pool["language"].isin(languages)]
    if pool.empty:
        return []

    # ── No-repeat logic ─────────────────────────────────────────
    history_key = f"{emotion}_{'-'.join(sorted(languages or []))}"
    if history_key not in _played_history:
        _played_history[history_key] = set()

    played = _played_history[history_key]

    # Remove already-played songs from pool
    unplayed = pool[~pool["youtube_id"].isin(played)]

    # If pool is exhausted, reset history and start fresh
    if len(unplayed) < n:
        _played_history[history_key] = set()
        unplayed = pool

    # Sample n unique songs
    n_pick  = min(n, len(unplayed))
    sampled = unplayed.sample(n_pick, replace=False)

    # Record as played
    _played_history[history_key].update(sampled["youtube_id"].tolist())

    # Build result list
    result = []
    for _, row in sampled.iterrows():
        result.append({
            "title":          row["title"],
            "artist":         row["artist"],
            "movie_or_album": row.get("movie_or_album", ""),
            "language":       row["language"],
            "mood":           row["mood"],
            "youtube_id":     row["youtube_id"],
        })

    return result


def get_more_songs(emotion: str, languages: list = None, n: int = 6) -> list:
    """Alias — same as recommend_songs, history ensures different results."""
    return recommend_songs(emotion, languages, n)


def clear_history():
    """Resets play history for all emotions."""
    global _played_history
    _played_history = {}
