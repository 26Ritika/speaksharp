import pytest
from fastapi.testclient import TestClient
from main import app
from database import Base, engine

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

def get_token():
    r = client.post("/api/auth/register", json={
        "email": "sess@test.com", "name": "User", "password": "pass123"
    })
    return {"Authorization": f"Bearer {r.json()['access_token']}"}

SESSION = {
    "confidence": 82.5, "posture": 85.0,
    "speech_clarity": 78.0, "eye_contact": 75.0,
    "vocal_energy": 80.0, "emotion_score": 90.0,
    "body_lang_score": 72.0, "nod_score": 65.0,
    "hand_score": 70.0, "openness_score": 80.0,
    "micro_expr_score": 75.0, "active_gestures": ["nodding","openHands"],
    "wpm": 128, "filler_count": 3, "sentence_count": 12,
    "transcript": "Hello this is a test transcript",
    "dominant_emotion": "happy", "duration_secs": 120,
    "alert_log": [], "ai_feedback": "Great job!"
}

def test_create_session():
    r = client.post("/api/sessions/", json=SESSION, headers=get_token())
    assert r.status_code == 200
    data = r.json()
    assert data["confidence"] == 82.5
    assert data["grade"] == "A"
    assert data["dominant_emotion"] == "happy"

def test_list_sessions():
    h = get_token()
    client.post("/api/sessions/", json=SESSION, headers=h)
    client.post("/api/sessions/", json=SESSION, headers=h)
    r = client.get("/api/sessions/", headers=h)
    assert r.status_code == 200
    assert len(r.json()) == 2

def test_get_session():
    h = get_token()
    created = client.post("/api/sessions/", json=SESSION, headers=h).json()
    r = client.get(f"/api/sessions/{created['id']}", headers=h)
    assert r.status_code == 200
    assert r.json()["id"] == created["id"]

def test_delete_session():
    h = get_token()
    created = client.post("/api/sessions/", json=SESSION, headers=h).json()
    r = client.delete(f"/api/sessions/{created['id']}", headers=h)
    assert r.status_code == 200
    assert r.json()["deleted"] == True

def test_analytics():
    h = get_token()
    client.post("/api/sessions/", json=SESSION, headers=h)
    client.post("/api/sessions/", json=SESSION, headers=h)
    r = client.get("/api/analytics/", headers=h)
    assert r.status_code == 200
    data = r.json()
    assert data["total_sessions"] == 2
    assert data["avg_confidence"] == 82.5
    assert "happy" in data["emotion_breakdown"]