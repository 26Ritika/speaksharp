import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import os
import json
import warnings
warnings.filterwarnings("ignore")

# ─── 1. ADVANCED SYNTHETIC DATA GENERATION ────────────────────────────────

def generate_training_data(n_samples=10000):
    np.random.seed(42)
    data = []

    for _ in range(n_samples):
        confidence_level = np.random.choice([0, 1, 2], p=[0.30, 0.40, 0.30])

        profiles = {
            2: dict(  # High confidence
                shoulder_symmetry  = (0.75, 1.00),
                spine_alignment    = (0.75, 1.00),
                head_angle         = (0.70, 1.00),
                eye_contact        = (0.75, 1.00),
                smile_intensity    = (0.50, 1.00),
                emotion_happy      = (0.40, 1.00),
                emotion_neutral    = (0.20, 0.60),
                emotion_fear       = (0.00, 0.15),
                emotion_angry      = (0.00, 0.10),
                emotion_surprise   = (0.00, 0.20),
                emotion_disgust    = (0.00, 0.08),
                emotion_contempt   = (0.00, 0.08),
                filler_word_rate   = (0.00, 0.10),
                speech_pace        = (0.60, 1.00),
                speech_volume      = (0.60, 1.00),
                gesture_openness   = (0.65, 1.00),
                nod_frequency      = (0.40, 0.80),
                jaw_tension        = (0.00, 0.20),
                arm_crossed        = (0.00, 0.15),
                micro_smile_rate   = (0.50, 1.00),
                blink_rate         = (0.40, 0.70),
                gaze_stability     = (0.70, 1.00),
                voice_pitch_var    = (0.20, 0.50),
                pause_frequency    = (0.00, 0.20),
            ),
            1: dict(  # Medium confidence
                shoulder_symmetry  = (0.50, 0.80),
                spine_alignment    = (0.50, 0.80),
                head_angle         = (0.45, 0.75),
                eye_contact        = (0.45, 0.75),
                smile_intensity    = (0.25, 0.60),
                emotion_happy      = (0.20, 0.55),
                emotion_neutral    = (0.30, 0.65),
                emotion_fear       = (0.10, 0.30),
                emotion_angry      = (0.05, 0.25),
                emotion_surprise   = (0.05, 0.25),
                emotion_disgust    = (0.05, 0.20),
                emotion_contempt   = (0.05, 0.20),
                filler_word_rate   = (0.10, 0.25),
                speech_pace        = (0.40, 0.70),
                speech_volume      = (0.40, 0.70),
                gesture_openness   = (0.35, 0.65),
                nod_frequency      = (0.20, 0.55),
                jaw_tension        = (0.15, 0.40),
                arm_crossed        = (0.10, 0.40),
                micro_smile_rate   = (0.25, 0.60),
                blink_rate         = (0.30, 0.60),
                gaze_stability     = (0.40, 0.70),
                voice_pitch_var    = (0.35, 0.65),
                pause_frequency    = (0.15, 0.40),
            ),
            0: dict(  # Low confidence
                shoulder_symmetry  = (0.00, 0.50),
                spine_alignment    = (0.00, 0.50),
                head_angle         = (0.00, 0.45),
                eye_contact        = (0.00, 0.45),
                smile_intensity    = (0.00, 0.25),
                emotion_happy      = (0.00, 0.25),
                emotion_neutral    = (0.10, 0.40),
                emotion_fear       = (0.30, 0.80),
                emotion_angry      = (0.20, 0.60),
                emotion_surprise   = (0.20, 0.60),
                emotion_disgust    = (0.15, 0.50),
                emotion_contempt   = (0.15, 0.50),
                filler_word_rate   = (0.25, 0.60),
                speech_pace        = (0.10, 0.45),
                speech_volume      = (0.10, 0.45),
                gesture_openness   = (0.00, 0.35),
                nod_frequency      = (0.00, 0.25),
                jaw_tension        = (0.40, 0.90),
                arm_crossed        = (0.40, 0.90),
                micro_smile_rate   = (0.00, 0.25),
                blink_rate         = (0.60, 1.00),
                gaze_stability     = (0.00, 0.40),
                voice_pitch_var    = (0.55, 1.00),
                pause_frequency    = (0.40, 0.90),
            ),
        }

        p = profiles[confidence_level]
        noise = lambda lo, hi: np.clip(
            np.random.uniform(lo, hi) + np.random.normal(0, 0.02), 0, 1
        )

        row = {k: noise(*v) for k, v in p.items()}

        # ── Engineered features ──────────────────────────────────────────
        row["posture_score"]     = (row["shoulder_symmetry"] +
                                    row["spine_alignment"] +
                                    row["head_angle"]) / 3
        row["positive_emotion"]  = (row["emotion_happy"] +
                                    row["micro_smile_rate"]) / 2
        row["negative_emotion"]  = (row["emotion_fear"] +
                                    row["emotion_angry"] +
                                    row["emotion_disgust"]) / 3
        row["speech_quality"]    = (row["speech_pace"] +
                                    row["speech_volume"] -
                                    row["filler_word_rate"] -
                                    row["pause_frequency"]) / 4
        row["body_language"]     = (row["gesture_openness"] +
                                    row["nod_frequency"] -
                                    row["arm_crossed"] -
                                    row["jaw_tension"]) / 4
        row["gaze_quality"]      = (row["eye_contact"] +
                                    row["gaze_stability"]) / 2
        row["overall_composite"] = (
            row["posture_score"] * 0.25 +
            row["positive_emotion"] * 0.20 +
            row["speech_quality"] * 0.25 +
            row["body_language"] * 0.15 +
            row["gaze_quality"] * 0.15
        )

        row["confidence_level"]  = confidence_level
        data.append(row)

    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} samples | "
          f"Class dist: {df['confidence_level'].value_counts().to_dict()}")
    return df


# ─── 2. FEATURE COLUMNS ───────────────────────────────────────────────────

RAW_FEATURES = [
    "shoulder_symmetry", "spine_alignment", "head_angle",
    "eye_contact", "smile_intensity",
    "emotion_happy", "emotion_neutral", "emotion_fear",
    "emotion_angry", "emotion_surprise", "emotion_disgust", "emotion_contempt",
    "filler_word_rate", "speech_pace", "speech_volume",
    "gesture_openness", "nod_frequency", "jaw_tension",
    "arm_crossed", "micro_smile_rate", "blink_rate",
    "gaze_stability", "voice_pitch_var", "pause_frequency",
]

ENGINEERED_FEATURES = [
    "posture_score", "positive_emotion", "negative_emotion",
    "speech_quality", "body_language", "gaze_quality", "overall_composite",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


# ─── 3. ENSEMBLE MODEL ────────────────────────────────────────────────────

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
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgbm", lgbm), ("gbm", gbm)],
        voting="soft",
        weights=[2, 3, 3, 2],
    )
    return ensemble


# ─── 4. TRAIN ─────────────────────────────────────────────────────────────

def train_model():
    print("\n🚀 SpeakSharp — Confidence Model Training\n" + "="*50)

    df    = generate_training_data(n_samples=10000)
    X, y  = df[ALL_FEATURES], df["confidence_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_te_sc  = scaler.transform(X_test)

    print("\n🤖 Training ensemble (RF + XGBoost + LightGBM + GBM)...")
    model = build_ensemble()
    model.fit(X_tr_sc, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────
    y_pred   = model.predict(X_te_sc)
    acc      = accuracy_score(y_test, y_pred)
    skf      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, scaler.transform(X), y, cv=skf, scoring="accuracy"
    )

    print(f"\n✅ Test Accuracy:     {acc:.4f}")
    print(f"✅ CV Mean Accuracy:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Low", "Medium", "High"]))
    print(f"📊 Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # ── Feature importance (RF only) ──────────────────────────────────────
    rf_model   = model.named_estimators_["rf"]
    importances = dict(zip(ALL_FEATURES, rf_model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n🔍 Top 10 Features:")
    for feat, imp in top_features:
        bar = "█" * int(imp * 200)
        print(f"  {feat:<25} {imp:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs("ml/models", exist_ok=True)
    joblib.dump(model,        "ml/models/confidence_model.pkl")
    joblib.dump(scaler,       "ml/models/confidence_scaler.pkl")
    joblib.dump(ALL_FEATURES, "ml/models/feature_cols.pkl")

    metadata = {
        "accuracy":      round(acc, 4),
        "cv_mean":       round(cv_scores.mean(), 4),
        "cv_std":        round(cv_scores.std(), 4),
        "n_features":    len(ALL_FEATURES),
        "top_features":  top_features[:5],
        "model_type":    "VotingClassifier(RF+XGB+LGBM+GBM)",
        "n_train":       len(X_train),
    }
    with open("ml/models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n💾 Saved: ml/models/confidence_model.pkl")
    print(f"💾 Saved: ml/models/confidence_scaler.pkl")
    print(f"💾 Saved: ml/models/model_metadata.json")
    return model, scaler, ALL_FEATURES


# ─── 5. PREDICT (used by FastAPI) ─────────────────────────────────────────

def predict_confidence(features: dict) -> dict:
    model     = joblib.load("ml/models/confidence_model.pkl")
    scaler    = joblib.load("ml/models/confidence_scaler.pkl")
    feat_cols = joblib.load("ml/models/feature_cols.pkl")

    # Fill missing engineered features
    f = features.copy()
    f.setdefault("posture_score",
        (f.get("shoulder_symmetry",0.5) +
         f.get("spine_alignment",0.5) +
         f.get("head_angle",0.5)) / 3)
    f.setdefault("positive_emotion",
        (f.get("emotion_happy",0.5) + f.get("micro_smile_rate",0.5)) / 2)
    f.setdefault("negative_emotion",
        (f.get("emotion_fear",0.5) +
         f.get("emotion_angry",0.5) +
         f.get("emotion_disgust",0.5)) / 3)
    f.setdefault("speech_quality",
        (f.get("speech_pace",0.5) + f.get("speech_volume",0.5) -
         f.get("filler_word_rate",0.5) - f.get("pause_frequency",0.5)) / 4)
    f.setdefault("body_language",
        (f.get("gesture_openness",0.5) + f.get("nod_frequency",0.5) -
         f.get("arm_crossed",0.5) - f.get("jaw_tension",0.5)) / 4)
    f.setdefault("gaze_quality",
        (f.get("eye_contact",0.5) + f.get("gaze_stability",0.5)) / 2)
    f.setdefault("overall_composite",
        f["posture_score"]*0.25 + f["positive_emotion"]*0.20 +
        f["speech_quality"]*0.25 + f["body_language"]*0.15 +
        f["gaze_quality"]*0.15)

    X       = pd.DataFrame([[f.get(c, 0.5) for c in feat_cols]], columns=feat_cols)
    X_sc    = scaler.transform(X)
    pred    = model.predict(X_sc)[0]
    proba   = model.predict_proba(X_sc)[0]

    label_map = {0: "Low", 1: "Medium", 2: "High"}
    return {
        "confidence_level": label_map[pred],
        "confidence_score": round(float(proba[pred]) * 100, 1),
        "probabilities": {
            "low":    round(float(proba[0]) * 100, 1),
            "medium": round(float(proba[1]) * 100, 1),
            "high":   round(float(proba[2]) * 100, 1),
        },
        "engineered_features": {
            "posture_score":    round(f["posture_score"], 3),
            "speech_quality":   round(f["speech_quality"], 3),
            "body_language":    round(f["body_language"], 3),
            "gaze_quality":     round(f["gaze_quality"], 3),
            "overall_composite":round(f["overall_composite"], 3),
        }
    }


if __name__ == "__main__":
    train_model()