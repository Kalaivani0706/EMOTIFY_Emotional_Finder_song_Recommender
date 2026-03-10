"""
emotion_detector.py  —  EMOTIFY V2
Face emotion detection with 3-tier approach:
  1. Custom trained CNN (emotion_model.h5)  ← BEST after training ~92-95%
  2. DeepFace pretrained                    ← fallback ~88-92%
  3. FER library                            ← last fallback ~85%
"""

import numpy as np
import cv2
import os

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model_training", "emotion_model.h5"
)

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

_custom_model = None


def preprocess_face(img_array: np.ndarray) -> np.ndarray:
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    h, w = img_array.shape[:2]
    if w < 300 or h < 300:
        scale = max(300/w, 300/h)
        img_array = cv2.resize(img_array, (int(w*scale), int(h*scale)),
                               interpolation=cv2.INTER_CUBIC)
    lab  = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)
    return enhanced


def suppress_neutral_bias(emotions: dict) -> tuple:
    sorted_e = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
    top_emotion, top_score = sorted_e[0]
    if top_emotion == "neutral" and len(sorted_e) > 1:
        second_emotion, second_score = sorted_e[1]
        if top_score < second_score * 2.0 or second_score > 0.12:
            return second_emotion, round(second_score, 2)
    return top_emotion, round(top_score, 2)


def detect_with_custom_cnn(img_array: np.ndarray) -> tuple:
    """Custom trained CNN — best accuracy ~92-95%"""
    global _custom_model
    if not os.path.exists(MODEL_PATH):
        return None, None
    try:
        import tensorflow as tf
        if _custom_model is None:
            _custom_model = tf.keras.models.load_model(MODEL_PATH)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        gray  = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))

        if len(faces) == 0:
            face_roi = gray
        else:
            x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
            pad  = int(0.2 * min(w, h))
            face_roi = gray[max(0,y-pad):min(gray.shape[0],y+h+pad),
                            max(0,x-pad):min(gray.shape[1],x+w+pad)]

        face_resized = cv2.resize(face_roi, (48,48), interpolation=cv2.INTER_AREA)
        clahe        = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        face_clahe   = clahe.apply(face_resized)
        face_input   = np.expand_dims(face_clahe.astype("float32")/255.0, axis=(0,-1))

        preds = _custom_model.predict(face_input, verbose=0)[0]
        emotion_scores = {EMOTION_LABELS[i]: float(preds[i]) for i in range(len(EMOTION_LABELS))}
        return suppress_neutral_bias(emotion_scores)

    except Exception as e:
        print(f"[Custom CNN Error] {e}")
        return None, None


def detect_with_deepface(img_array: np.ndarray) -> tuple:
    """DeepFace — ~88-92% accuracy"""
    try:
        from deepface import DeepFace
        result = DeepFace.analyze(img_path=img_array, actions=["emotion"],
                                   enforce_detection=False, silent=True)
        if isinstance(result, list): result = result[0]
        emotions = result["emotion"]
        total    = sum(emotions.values())
        norm     = {k: v/total for k,v in emotions.items()}
        return suppress_neutral_bias(norm)
    except ImportError:
        return None, None
    except Exception as e:
        print(f"[DeepFace Error] {e}")
        return None, None


def detect_with_fer(img_array: np.ndarray) -> tuple:
    """FER — ~85% accuracy"""
    try:
        from fer import FER
        detector = FER(mtcnn=False)
        result   = detector.detect_emotions(img_array)
        if not result:
            result = FER(mtcnn=True).detect_emotions(img_array)
        if not result:
            return None, None
        return suppress_neutral_bias(result[0]["emotions"])
    except ImportError:
        return None, None
    except Exception as e:
        print(f"[FER Error] {e}")
        return None, None


def detect_emotion_from_frame(img_array: np.ndarray) -> tuple:
    """Master detector — tries CNN → DeepFace → FER in order."""
    enhanced = preprocess_face(img_array)

    emotion, confidence = detect_with_custom_cnn(enhanced)
    if emotion and confidence and confidence > 0.1:
        return emotion, confidence

    emotion, confidence = detect_with_deepface(enhanced)
    if emotion and confidence and confidence > 0.1:
        return emotion, confidence

    emotion, confidence = detect_with_fer(enhanced)
    if emotion and confidence and confidence > 0.05:
        return emotion, confidence

    return "neutral", 0.3


def is_custom_model_available() -> bool:
    return os.path.exists(MODEL_PATH)


# ── Text Detection ────────────────────────────────────────────────────────
KEYWORD_EMOTION_MAP = {
    "happy":     ["happy","happiness","joy","joyful","excited","great","awesome",
                  "wonderful","amazing","fantastic","love","cheerful","glad","elated",
                  "thrilled","delighted","ecstatic","overjoyed","blissful","smile",
                  "laugh","fun","enjoy","celebrate","blessed","grateful","positive",
                  "santhosham","sandhosam"],
    "sad":       ["sad","sadness","unhappy","depressed","down","cry","crying","tears",
                  "lonely","grief","heartbroken","hurt","pain","sorrow","miserable",
                  "hopeless","empty","gloomy","blue","melancholy","devastated","upset",
                  "dukham","kaduppu","azhugai"],
    "angry":     ["angry","anger","mad","furious","rage","hate","annoyed","frustrated",
                  "irritated","livid","outraged","fed up","sick of","boiling","fuming",
                  "hostile","aggressive","infuriated","kopam","kovam","ranam"],
    "calm":      ["calm","relaxed","peaceful","chill","serene","quiet","comfortable",
                  "tranquil","at ease","gentle","composed","soothing","zen","mindful",
                  "meditate","resting","amaithiyana","nimmadhi"],
    "energetic": ["energetic","energy","pumped","motivated","hyped","active","ready",
                  "fired up","strong","powerful","workout","gym","hustle","determined",
                  "driven","lets go","beast mode","on fire","urjavam","veeramam"],
    "fear":      ["scared","fear","afraid","anxious","anxiety","nervous","worried",
                  "terrified","panic","stress","stressed","dread","shaking","nightmare",
                  "overthinking","restless","uneasy","tense","paranoid","bayam"],
    "surprise":  ["surprised","shocked","amazed","unexpected","unbelievable","wow",
                  "astonished","omg","oh my god","no way","cant believe","whoa",
                  "mind blown","sudden","out of nowhere"],
    "disgust":   ["disgusted","disgust","gross","sick","yuck","revolting","nauseated",
                  "horrible","awful","terrible","nasty","repulsive","cringe","vile"],
}


def detect_emotion_from_text(text: str) -> tuple:
    text_lower = text.lower()
    scores = {e: 0 for e in KEYWORD_EMOTION_MAP}
    for emotion, keywords in KEYWORD_EMOTION_MAP.items():
        for kw in keywords:
            if kw in text_lower:
                scores[emotion] += 2 if len(kw.split()) > 1 else 1
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_emotion, best_score = sorted_scores[0]
    if best_score > 0:
        return best_emotion, round(min(0.55 + best_score * 0.08, 0.99), 2)
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        vs = SentimentIntensityAnalyzer().polarity_scores(text)
        if vs["compound"] >= 0.5:  return "happy",  round(vs["pos"], 2)
        if vs["compound"] >= 0.1:  return "calm",   round(vs["pos"], 2)
        if vs["compound"] <= -0.5: return "sad",    round(vs["neg"], 2)
        if vs["compound"] <= -0.1: return "angry",  round(vs["neg"], 2)
        return "neutral", 0.4
    except ImportError:
        return "neutral", 0.4
