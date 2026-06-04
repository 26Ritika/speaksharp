from pydantic import BaseModel, EmailStr
from datetime import datetime
from typing import Optional, List, Any

# ── Auth ──────────────────────────────────────
class UserCreate(BaseModel):
    email: EmailStr
    name: str
    password: str

class UserUpdate(BaseModel):
    name:       Optional[str] = None
    goal:       Optional[str] = None
    target_wpm: Optional[int] = None
    avatar_url: Optional[str] = None

class UserOut(BaseModel):
    id:         int
    email:      str
    name:       str
    goal:       str
    target_wpm: int
    avatar_url: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type:   str
    user:         UserOut

# ── Sessions ──────────────────────────────────
class SessionCreate(BaseModel):
    confidence:       float
    posture:          float
    speech_clarity:   float
    eye_contact:      float
    vocal_energy:     float
    emotion_score:    float  = 0
    body_lang_score:  float  = 0
    nod_score:        float  = 0
    hand_score:       float  = 0
    openness_score:   float  = 0
    micro_expr_score: float  = 0
    active_gestures:  List[str] = []
    wpm:              int    = 0
    filler_count:     int    = 0
    sentence_count:   int    = 0
    transcript:       str    = ""
    dominant_emotion: str    = "neutral"
    duration_secs:    int    = 0
    alert_log:        List[Any] = []
    ai_feedback:      str    = ""

class SessionOut(BaseModel):
    id:               int
    confidence:       float
    posture:          float
    speech_clarity:   float
    eye_contact:      float
    vocal_energy:     float
    emotion_score:    float
    body_lang_score:  float
    nod_score:        float
    hand_score:       float
    openness_score:   float
    micro_expr_score: float
    active_gestures:  List[str]
    wpm:              int
    filler_count:     int
    sentence_count:   int
    transcript:       str
    dominant_emotion: str
    duration_secs:    int
    grade:            str
    alert_log:        List[Any]
    ai_feedback:      str
    created_at:       datetime

    class Config:
        from_attributes = True

# ── Analytics ─────────────────────────────────
class AnalyticsOut(BaseModel):
    total_sessions:    int
    avg_confidence:    float
    avg_posture:       float
    avg_clarity:       float
    avg_body_lang:     float
    best_score:        float
    total_time_secs:   int
    improvement_rate:  float
    streak_days:       int
    trend:             List[dict]
    emotion_breakdown: dict
    top_gestures:      List[str]

# ── WebSocket ─────────────────────────────────
class RealtimeMetrics(BaseModel):
    posture:    float
    speech:     float
    eye:        float
    vocal:      float
    emotion:    float
    body_lang:  float