from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from collections import Counter
from database import get_db
import models
import schemas
from auth_utils import get_current_user
from datetime import datetime, timedelta

router = APIRouter()

@router.get("/", response_model=schemas.AnalyticsOut)
def get_analytics(
    db:   Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    sessions = (
        db.query(models.Session)
        .filter(models.Session.user_id == user.id)
        .order_by(models.Session.created_at)
        .all()
    )

    if not sessions:
        return schemas.AnalyticsOut(
            total_sessions=0, avg_confidence=0, avg_posture=0,
            avg_clarity=0, avg_body_lang=0, best_score=0,
            total_time_secs=0, improvement_rate=0, streak_days=0,
            trend=[], emotion_breakdown={}, top_gestures=[],
        )

    scores      = [s.confidence for s in sessions]
    postures    = [s.posture for s in sessions]
    clarities   = [s.speech_clarity for s in sessions]
    body_langs  = [s.body_lang_score for s in sessions]

    # Improvement rate
    improvement = 0.0
    if len(scores) >= 4:
        half = len(scores) // 2
        first  = sum(scores[:half]) / half
        second = sum(scores[half:]) / len(scores[half:])
        improvement = round(second - first, 1)

    # Streak days
    streak = 0
    if sessions:
        today = datetime.utcnow().date()
        dates = sorted(set(s.created_at.date() for s in sessions), reverse=True)
        for i, d in enumerate(dates):
            if (today - d).days == i:
                streak += 1
            else:
                break

    # Trend (last 30 sessions)
    trend = [
        {
            "date":       s.created_at.isoformat(),
            "confidence": s.confidence,
            "posture":    s.posture,
            "body_lang":  s.body_lang_score,
            "clarity":    s.speech_clarity,
        }
        for s in sessions[-30:]
    ]

    # Emotion breakdown
    emotion_counts = Counter(s.dominant_emotion for s in sessions)
    emotion_breakdown = dict(emotion_counts)

    # Top positive gestures
    all_gestures = []
    for s in sessions:
        all_gestures.extend(s.active_gestures or [])
    top_gestures = [g for g, _ in Counter(all_gestures).most_common(5)]

    return schemas.AnalyticsOut(
        total_sessions    = len(sessions),
        avg_confidence    = round(sum(scores) / len(scores), 1),
        avg_posture       = round(sum(postures) / len(postures), 1),
        avg_clarity       = round(sum(clarities) / len(clarities), 1),
        avg_body_lang     = round(sum(body_langs) / len(body_langs), 1),
        best_score        = max(scores),
        total_time_secs   = sum(s.duration_secs for s in sessions),
        improvement_rate  = improvement,
        streak_days       = streak,
        trend             = trend,
        emotion_breakdown = emotion_breakdown,
        top_gestures      = top_gestures,
    )