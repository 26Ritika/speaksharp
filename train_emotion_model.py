import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import os
import json
import warnings
warnings.filterwarnings("ignore")

# ─── 1. EMOTION LABELS ────────────────────────────────────────────────────

EMOTIONS = ["happy", "neutral", "fear", "angry", "surprise", "disgust", "contempt"]

# ─── 2. GENERATE SYNTHETIC FACIAL LANDMARK DATA ───────────────────────────

def generate_emotion_data(n_samples=10000):
    np.random.seed(42)
    data = []

    emotion_profiles = {
        "happy": dict(
            mouth_curve         = (0.60, 1.00),
            mouth_open          = (0.30, 0.70),
            eye_openness        = (0.60, 1.00),
            eyebrow_raise       = (0.40, 0.80),
            cheek_raise         = (0.60, 1.00),
            nose_wrinkle        = (0.00, 0.20),
            lip_corner_pull     = (0.60, 1.00),
            jaw_drop            = (0.10, 0.50),
            eye_squint          = (0.40, 0.80),
            forehead_tension    = (0.00, 0.20),
            brow_furrow         = (0.00, 0.20),
            lip_press           = (0.00, 0.20),
            chin_raise          = (0.00, 0.20),
            dimpler             = (0.40, 0.80),
            smile_symmetry      = (0.70, 1.00),
        ),
        "neutral": dict(
            mouth_curve         = (0.40, 0.60),
            mouth_open          = (0.10, 0.30),
            eye_openness        = (0.50, 0.70),
            eyebrow_raise       = (0.40, 0.60),
            cheek_raise         = (0.20, 0.50),
            nose_wrinkle        = (0.00, 0.15),
            lip_corner_pull     = (0.20, 0.50),
            jaw_drop            = (0.00, 0.20),
            eye_squint          = (0.10, 0.40),
            forehead_tension    = (0.00, 0.20),
            brow_furrow         = (0.00, 0.20),
            lip_press           = (0.20, 0.50),
            chin_raise          = (0.10, 0.30),
            dimpler             = (0.00, 0.20),
            smile_symmetry      = (0.40, 0.70),
        ),
        "fear": dict(
            mouth_curve         = (0.00, 0.30),
            mouth_open          = (0.50, 1.00),
            eye_openness        = (0.70, 1.00),
            eyebrow_raise       = (0.60, 1.00),
            cheek_raise         = (0.00, 0.20),
            nose_wrinkle        = (0.20, 0.60),
            lip_corner_pull     = (0.00, 0.20),
            jaw_drop            = (0.50, 1.00),
            eye_squint          = (0.00, 0.20),
            forehead_tension    = (0.60, 1.00),
            brow_furrow         = (0.40, 0.80),
            lip_press           = (0.00, 0.20),
            chin_raise          = (0.00, 0.20),
            dimpler             = (0.00, 0.10),
            smile_symmetry      = (0.00, 0.30),
        ),
        "angry": dict(
            mouth_curve         = (0.00, 0.25),
            mouth_open          = (0.20, 0.70),
            eye_openness        = (0.40, 0.80),
            eyebrow_raise       = (0.00, 0.30),
            cheek_raise         = (0.00, 0.20),
            nose_wrinkle        = (0.40, 0.80),
            lip_corner_pull     = (0.00, 0.20),
            jaw_drop            = (0.20, 0.60),
            eye_squint          = (0.40, 0.80),
            forehead_tension    = (0.60, 1.00),
            brow_furrow         = (0.70, 1.00),
            lip_press           = (0.40, 0.80),
            chin_raise          = (0.30, 0.70),
            dimpler             = (0.00, 0.10),
            smile_symmetry      = (0.00, 0.20),
        ),
        "surprise": dict(
            mouth_curve         = (0.30, 0.70),
            mouth_open          = (0.60, 1.00),
            eye_openness        = (0.80, 1.00),
            eyebrow_raise       = (0.70, 1.00),
            cheek_raise         = (0.20, 0.60),
            nose_wrinkle        = (0.00, 0.20),
            lip_corner_pull     = (0.20, 0.60),
            jaw_drop            = (0.60, 1.00),
            eye_squint          = (0.00, 0.20),
            forehead_tension    = (0.40, 0.80),
            brow_furrow         = (0.00, 0.30),
            lip_press           = (0.00, 0.20),
            chin_raise          = (0.00, 0.20),
            dimpler             = (0.00, 0.20),
            smile_symmetry      = (0.30, 0.70),
        ),
        "disgust": dict(
            mouth_curve         = (0.00, 0.25),
            mouth_open          = (0.10, 0.50),
            eye_openness        = (0.30, 0.60),
            eyebrow_raise       = (0.00, 0.30),
            cheek_raise         = (0.00, 0.20),
            nose_wrinkle        = (0.70, 1.00),
            lip_corner_pull     = (0.00, 0.20),
            jaw_drop            = (0.10, 0.40),
            eye_squint          = (0.30, 0.70),
            forehead_tension    = (0.30, 0.70),
            brow_furrow         = (0.50, 0.90),
            lip_press           = (0.30, 0.70),
            chin_raise          = (0.20, 0.60),
            dimpler             = (0.00, 0.10),
            smile_symmetry      = (0.00, 0.25),
        ),
        "contempt": dict(
            mouth_curve         = (0.10, 0.40),
            mouth_open          = (0.00, 0.20),
            eye_openness        = (0.30, 0.60),
            eyebrow_raise       = (0.00, 0.30),
            cheek_raise         = (0.10, 0.40),
            nose_wrinkle        = (0.20, 0.50),
            lip_corner_pull     = (0.10, 0.40),
            jaw_drop            = (0.00, 0.20),
            eye_squint          = (0.20, 0.60),
            forehead_tension    = (0.20, 0.60),
            brow_furrow         = (0.30, 0.70),
            lip_press           = (0.30, 0.70),
            chin_raise          = (0.30, 0.70),
            dimpler             = (0.10, 0.40),
            smile_symmetry      = (0.00, 0.30),
        ),
    }

    for _ in range(n_samples):
        emotion = np.random.choice(EMOTIONS)
        p = emotion_profiles[emotion]
        noise = lambda lo, hi: np.clip(
            np.random.uniform(lo, hi) + np.random.normal(0, 0.02), 0, 1
        )
        row = {k: noise(*v) for k, v in p.items()}

        # ── Engineered features ──────────────────────────────────────────
        row["positive_valence"]  = (row["mouth_curve"] +
                                    row["cheek_raise"] +
                                    row["smile_symmetry"]) / 3
        row["negative_valence"]  = (row["nose_wrinkle"] +
                                    row["brow_furrow"] +
                                    row["forehead_tension"]) / 3
        row["arousal_level"]     = (row["eye_openness"] +
                                    row["eyebrow_raise"] +
                                    row["jaw_drop"]) / 3
        row["lip_activity"]      = (row["mouth_open"] +
                                    row["lip_corner_pull"] +
                                    row["lip_press"]) / 3
        row["valence_ratio"]     = row["positive_valence"] / (
                                    row["negative_valence"] + 0.001)

        row["emotion"] = emotion
        data.append(row)

    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} samples | "
          f"Class dist: {df['emotion'].value_counts().to_dict()}")
    return df


# ─── 3. FEATURE COLUMNS ───────────────────────────────────────────────────

RAW_FEATURES = [
    "mouth_curve", "mouth_open", "eye_openness", "eyebrow_raise",
    "cheek_raise", "nose_wrinkle", "lip_corner_pull", "jaw_drop",
    "eye_squint", "forehead_tension", "brow_furrow", "lip_press",
    "chin_raise", "dimpler", "smile_symmetry",
]

ENGINEERED_FEATURES = [
    "positive_valence", "negative_valence", "arousal_level",
    "lip_activity", "valence_ratio",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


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
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgbm", lgbm), ("gbm", gbm)],
        voting="soft",
        weights=[2, 3, 3, 2],
    )
    return ensemble


# ─── 5. TRAIN ─────────────────────────────────────────────────────────────

def train_model():
    print("\n🚀 SpeakSharp — Emotion Classifier Training\n" + "="*50)

    df = generate_emotion_data(n_samples=10000)
    le = LabelEncoder()
    X  = df[ALL_FEATURES]
    y  = le.fit_transform(df["emotion"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    print("\n🤖 Training ensemble (RF + XGBoost + LightGBM + GBM)...")
    model = build_ensemble()
    model.fit(X_tr_sc, y_train)

    y_pred    = model.predict(X_te_sc)
    acc       = accuracy_score(y_test, y_pred)
    skf       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, scaler.transform(X), y, cv=skf, scoring="accuracy"
    )

    print(f"\n✅ Test Accuracy:     {acc:.4f}")
    print(f"✅ CV Mean Accuracy:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print(f"📊 Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # ── Feature importance ────────────────────────────────────────────────
    rf_model    = model.named_estimators_["rf"]
    importances = dict(zip(ALL_FEATURES, rf_model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n🔍 Top 10 Features:")
    for feat, imp in top_features:
        bar = "█" * int(imp * 200)
        print(f"  {feat:<25} {imp:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs("ml/models", exist_ok=True)
    joblib.dump(model,        "ml/models/emotion_model.pkl")
    joblib.dump(scaler,       "ml/models/emotion_scaler.pkl")
    joblib.dump(le,           "ml/models/emotion_label_encoder.pkl")
    joblib.dump(ALL_FEATURES, "ml/models/emotion_feature_cols.pkl")

    metadata = {
        "accuracy":    round(acc, 4),
        "cv_mean":     round(cv_scores.mean(), 4),
        "cv_std":      round(cv_scores.std(), 4),
        "n_features":  len(ALL_FEATURES),
        "emotions":    list(le.classes_),
        "model_type":  "VotingClassifier(RF+XGB+LGBM+GBM)",
        "n_train":     len(X_train),
    }
    with open("ml/models/emotion_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n💾 Saved: ml/models/emotion_model.pkl")
    print(f"💾 Saved: ml/models/emotion_metadata.json")
    return model, scaler, le


# ─── 6. PREDICT (used by FastAPI) ─────────────────────────────────────────

def predict_emotion(features: dict) -> dict:
    model    = joblib.load("ml/models/emotion_model.pkl")
    scaler   = joblib.load("ml/models/emotion_scaler.pkl")
    le       = joblib.load("ml/models/emotion_label_encoder.pkl")
    feat_cols = joblib.load("ml/models/emotion_feature_cols.pkl")

    f = features.copy()
    f.setdefault("positive_valence",
        (f.get("mouth_curve",0.5) +
         f.get("cheek_raise",0.5) +
         f.get("smile_symmetry",0.5)) / 3)
    f.setdefault("negative_valence",
        (f.get("nose_wrinkle",0.5) +
         f.get("brow_furrow",0.5) +
         f.get("forehead_tension",0.5)) / 3)
    f.setdefault("arousal_level",
        (f.get("eye_openness",0.5) +
         f.get("eyebrow_raise",0.5) +
         f.get("jaw_drop",0.5)) / 3)
    f.setdefault("lip_activity",
        (f.get("mouth_open",0.5) +
         f.get("lip_corner_pull",0.5) +
         f.get("lip_press",0.5)) / 3)
    f.setdefault("valence_ratio",
        f["positive_valence"] / (f["negative_valence"] + 0.001))

    X      = pd.DataFrame([[f.get(c, 0.5) for c in feat_cols]], columns=feat_cols)
    X_sc   = scaler.transform(X)
    pred   = model.predict(X_sc)[0]
    proba  = model.predict_proba(X_sc)[0]

    emotion_probs = {
        le.classes_[i]: round(float(p) * 100, 1)
        for i, p in enumerate(proba)
    }

    return {
        "emotion":      le.classes_[pred],
        "confidence":   round(float(proba[pred]) * 100, 1),
        "all_emotions": emotion_probs,
        "valence":      "positive" if f["positive_valence"] > f["negative_valence"] else "negative",
        "arousal":      "high" if f["arousal_level"] > 0.5 else "low",
    }


if __name__ == "__main__":
    train_model()