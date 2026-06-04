import numpy as np
import pandas as pd
import re
import json
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import scipy.sparse as sp

# ─── 1. FILLER WORD DICTIONARY ────────────────────────────────────────────

FILLER_WORDS = {
    "hesitation":  ["um", "uh", "er", "ah", "uhh", "umm", "ehh"],
    "discourse":   ["like", "you know", "i mean", "right", "okay", "so",
                    "basically", "literally", "actually", "honestly"],
    "repetition":  ["and and", "but but", "so so", "the the", "i i"],
    "throat":      ["hmm", "mm", "mhm", "erm"],
    "filler_phrase": ["kind of", "sort of", "you see", "if you will",
                      "in a sense", "at the end of the day",
                      "to be honest", "i guess", "i suppose"],
}

ALL_FILLERS = [w for words in FILLER_WORDS.values() for w in words]

# ─── 2. GENERATE SYNTHETIC SPEECH DATA ───────────────────────────────────

CONFIDENT_TEMPLATES = [
    "The main advantage of this approach is its scalability and performance.",
    "I have three years of experience working with machine learning pipelines.",
    "My solution reduced latency by forty percent through caching strategies.",
    "I led a team of five engineers to deliver the project ahead of schedule.",
    "The architecture consists of a microservices backend with a React frontend.",
    "I implemented gradient boosting which improved accuracy by twelve percent.",
    "During my internship I built a real time data pipeline using Apache Kafka.",
    "The model achieved ninety four percent accuracy on the validation dataset.",
    "I enjoy solving complex problems and collaborating with cross functional teams.",
    "My approach to debugging is systematic isolation of each component.",
    "I used transfer learning to fine tune a BERT model for sentiment analysis.",
    "The key insight was to normalize features before applying the ensemble.",
    "I presented the findings to stakeholders and received positive feedback.",
    "We deployed the application using Docker containers on AWS ECS.",
    "I optimized the database queries which reduced response time significantly.",
]

NEUTRAL_TEMPLATES = [
    "So I worked on a project that involved some machine learning components.",
    "I think I have experience with Python and like data science tools.",
    "We basically used a neural network and it worked pretty well I guess.",
    "I mean the results were okay and the team was happy with the outcome.",
    "You know I enjoy working with data and kind of building models.",
    "I suppose my biggest strength is problem solving in a sense.",
    "Right so the main challenge was dealing with missing data basically.",
    "I actually built a dashboard and honestly it helped the team a lot.",
    "So at the end of the day we delivered the project on time I think.",
    "I kind of led the backend development and sort of managed the API.",
]

LOW_CONFIDENCE_TEMPLATES = [
    "Um so uh I worked on um like a project and it was uh kind of interesting.",
    "I uh mean I have um some experience with uh machine learning you know.",
    "So um basically uh we built um like a model and uh it was um okay.",
    "Uh I think um like I am uh you know sort of good at uh problem solving.",
    "Um uh so uh the challenge was uh like um dealing with uh the data.",
    "I uh guess um my strength is uh like um analytical thinking you know.",
    "So um uh we uh kind of uh deployed um the application uh to the cloud.",
    "Uh I mean um like the results were uh sort of um good I think uh.",
    "Um so uh basically uh I uh built um a uh dashboard and uh it helped.",
    "Uh you know um I uh like um worked on uh like several projects uh.",
]


def augment_text(text, level=0):
    """Add noise and variation to templates."""
    words = text.split()
    if level == 2 and np.random.random() < 0.3:
        # Occasionally add one filler to confident speech
        pos = np.random.randint(1, max(2, len(words)))
        filler = np.random.choice(["actually", "so", "right"])
        words.insert(pos, filler)
    elif level == 1 and np.random.random() < 0.5:
        # Add moderate fillers
        for _ in range(np.random.randint(1, 3)):
            pos = np.random.randint(0, len(words))
            filler = np.random.choice(["um", "like", "you know", "basically", "uh"])
            words.insert(pos, filler)
    elif level == 0:
        # Add heavy fillers
        for _ in range(np.random.randint(3, 7)):
            pos = np.random.randint(0, len(words))
            filler = np.random.choice(ALL_FILLERS)
            words.insert(pos, filler)
    return " ".join(words).lower()


def generate_speech_data(n_samples=8000):
    np.random.seed(42)
    data = []

    templates = {
        2: CONFIDENT_TEMPLATES,
        1: NEUTRAL_TEMPLATES,
        0: LOW_CONFIDENCE_TEMPLATES,
    }

    for _ in range(n_samples):
        level = np.random.choice([0, 1, 2], p=[0.33, 0.34, 0.33])
        base  = np.random.choice(templates[level])
        text  = augment_text(base, level)
        data.append({"text": text, "confidence_level": level})

    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} speech samples | "
          f"Class dist: {df['confidence_level'].value_counts().to_dict()}")
    return df


# ─── 3. FEATURE EXTRACTION ────────────────────────────────────────────────

class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract linguistic and filler-word features from raw text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._extract(text) for text in X])

    def _extract(self, text):
        text_lower = text.lower()
        words      = text_lower.split()
        n_words    = max(len(words), 1)
        sentences  = re.split(r"[.!?]+", text_lower)
        n_sent     = max(len([s for s in sentences if s.strip()]), 1)

        # Filler counts per category
        hesitation_count = sum(text_lower.count(f" {w} ") for w in FILLER_WORDS["hesitation"])
        discourse_count  = sum(text_lower.count(f" {w} ") for w in FILLER_WORDS["discourse"])
        filler_phrase_count = sum(text_lower.count(w)     for w in FILLER_WORDS["filler_phrase"])
        total_fillers    = sum(text_lower.count(f" {w} ") for w in ALL_FILLERS)

        # Rates
        filler_rate      = total_fillers / n_words
        hesitation_rate  = hesitation_count / n_words
        discourse_rate   = discourse_count / n_words

        # Lexical richness
        unique_words     = len(set(words))
        type_token_ratio = unique_words / n_words

        # Sentence features
        avg_sent_len     = n_words / n_sent
        word_lengths     = [len(w) for w in words]
        avg_word_len     = np.mean(word_lengths) if word_lengths else 0
        long_word_ratio  = sum(1 for w in words if len(w) > 6) / n_words

        # Repetition
        bigrams          = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
        repeated_bigrams = len(bigrams) - len(set(bigrams))
        repetition_rate  = repeated_bigrams / max(len(bigrams), 1)

        # Punctuation / confidence markers
        question_marks   = text.count("?") / n_sent
        exclamations     = text.count("!") / n_sent
        hedge_words      = sum(text_lower.count(w) for w in
                               ["maybe", "perhaps", "might", "could", "possibly",
                                "i think", "i guess", "i suppose", "not sure"])
        hedge_rate       = hedge_words / n_words

        return [
            filler_rate, hesitation_rate, discourse_rate,
            filler_phrase_count / n_words,
            type_token_ratio, avg_sent_len, avg_word_len,
            long_word_ratio, repetition_rate,
            question_marks, exclamations, hedge_rate,
            total_fillers, n_words, unique_words,
        ]


HANDCRAFTED_FEATURE_NAMES = [
    "filler_rate", "hesitation_rate", "discourse_rate", "filler_phrase_rate",
    "type_token_ratio", "avg_sent_len", "avg_word_len", "long_word_ratio",
    "repetition_rate", "question_marks", "exclamations", "hedge_rate",
    "total_fillers", "n_words", "unique_words",
]


# ─── 4. BUILD ENSEMBLE ────────────────────────────────────────────────────

def build_ensemble():
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12,
        min_samples_split=4, random_state=42, n_jobs=-1
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1
    )
    lgbm = LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1
    )
    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=5,
        learning_rate=0.05, subsample=0.8, random_state=42
    )
    return VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgbm", lgbm), ("gbm", gbm)],
        voting="soft",
        weights=[2, 3, 3, 2],
    )


# ─── 5. TRAIN ─────────────────────────────────────────────────────────────

def train_model():
    print("\n🚀 SpeakSharp — Filler Word NLP Model Training\n" + "="*50)

    df    = generate_speech_data(n_samples=8000)
    texts = df["text"].values
    y     = df["confidence_level"].values

    X_train_t, X_test_t, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF features
    tfidf = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=500,
        sublinear_tf=True,
        min_df=2,
    )

    # Handcrafted features
    hc = HandcraftedFeatureExtractor()

    # Combine
    X_train_tfidf = tfidf.fit_transform(X_train_t)
    X_test_tfidf  = tfidf.transform(X_test_t)
    X_train_hc    = hc.fit_transform(X_train_t)
    X_test_hc     = hc.transform(X_test_t)

    scaler        = StandardScaler()
    X_train_hc_sc = scaler.fit_transform(X_train_hc)
    X_test_hc_sc  = scaler.transform(X_test_hc)

    X_train_final = sp.hstack([X_train_tfidf, sp.csr_matrix(X_train_hc_sc)])
    X_test_final  = sp.hstack([X_test_tfidf,  sp.csr_matrix(X_test_hc_sc)])

    print("\n🤖 Training ensemble (RF + XGBoost + LightGBM + GBM)...")
    model = build_ensemble()
    model.fit(X_train_final, y_train)

    y_pred    = model.predict(X_test_final)
    acc       = accuracy_score(y_test, y_pred)

    print(f"\n✅ Test Accuracy:     {acc:.4f}")
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Low", "Medium", "High"]))
    print(f"📊 Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs("ml/models", exist_ok=True)
    joblib.dump(model,  "ml/models/filler_model.pkl")
    joblib.dump(tfidf,  "ml/models/filler_tfidf.pkl")
    joblib.dump(scaler, "ml/models/filler_scaler.pkl")
    joblib.dump(hc,     "ml/models/filler_hc_extractor.pkl")

    metadata = {
        "accuracy":    round(acc, 4),
        "n_features":  X_train_final.shape[1],
        "model_type":  "VotingClassifier(RF+XGB+LGBM+GBM) + TF-IDF + Handcrafted",
        "filler_categories": list(FILLER_WORDS.keys()),
        "n_train":     len(X_train_t),
    }
    with open("ml/models/filler_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n💾 Saved: ml/models/filler_model.pkl")
    print(f"💾 Saved: ml/models/filler_metadata.json")
    return model, tfidf, scaler, hc


# ─── 6. PREDICT (used by FastAPI) ─────────────────────────────────────────

def predict_filler(text: str) -> dict:
    model  = joblib.load("ml/models/filler_model.pkl")
    tfidf  = joblib.load("ml/models/filler_tfidf.pkl")
    scaler = joblib.load("ml/models/filler_scaler.pkl")
    hc     = joblib.load("ml/models/filler_hc_extractor.pkl")

    tfidf_feat = tfidf.transform([text])
    hc_feat    = scaler.transform(hc.transform([text]))
    X_final    = sp.hstack([tfidf_feat, sp.csr_matrix(hc_feat)])

    pred       = model.predict(X_final)[0]
    proba      = model.predict_proba(X_final)[0]

    # Detected fillers
    text_lower     = text.lower()
    detected       = {cat: [w for w in words if f" {w} " in f" {text_lower} "]
                      for cat, words in FILLER_WORDS.items()}
    total_fillers  = sum(len(v) for v in detected.values())
    word_count     = max(len(text.split()), 1)

    label_map = {0: "Low", 1: "Medium", 2: "High"}
    return {
        "confidence_level":  label_map[pred],
        "confidence_score":  round(float(proba[pred]) * 100, 1),
        "probabilities": {
            "low":    round(float(proba[0]) * 100, 1),
            "medium": round(float(proba[1]) * 100, 1),
            "high":   round(float(proba[2]) * 100, 1),
        },
        "filler_analysis": {
            "total_fillers":  total_fillers,
            "filler_rate":    round(total_fillers / word_count, 3),
            "word_count":     word_count,
            "detected":       {k: v for k, v in detected.items() if v},
        }
    }


if __name__ == "__main__":
    train_model()