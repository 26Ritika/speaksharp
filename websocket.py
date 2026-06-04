from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict, List
import json

router = APIRouter()

# Store active connections
connections: Dict[str, List[WebSocket]] = {}

@router.websocket("/session/{user_id}")
async def session_websocket(websocket: WebSocket, user_id: str):
    await websocket.accept()

    # Register connection
    if user_id not in connections:
        connections[user_id] = []
    connections[user_id].append(websocket)

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            feedback = compute_feedback(data)
            await websocket.send_text(json.dumps(feedback))

    except WebSocketDisconnect:
        connections[user_id].remove(websocket)
        if not connections[user_id]:
            del connections[user_id]

def compute_feedback(payload: dict) -> dict:
    posture   = payload.get("posture",   0)
    speech    = payload.get("speech",    0)
    eye       = payload.get("eye",       0)
    vocal     = payload.get("vocal",     0)
    emotion   = payload.get("emotion",   0)
    body_lang = payload.get("body_lang", 0)

    confidence = round(
        posture   * 0.28 +
        speech    * 0.22 +
        eye       * 0.17 +
        vocal     * 0.13 +
        emotion   * 0.20 +
        body_lang * 0.20,
        1
    )

    alerts = []
    if posture < 60:   alerts.append({"icon":"⚠️","text":"Improve posture"})
    if speech < 50:    alerts.append({"icon":"🗣️","text":"Reduce filler words"})
    if eye < 50:       alerts.append({"icon":"👁️","text":"Look at the camera"})
    if body_lang < 50: alerts.append({"icon":"🤲","text":"Open your body language"})
    if confidence > 85: alerts.append({"icon":"🔥","text":"Elite confidence!"})

    return {
        "confidence": confidence,
        "alerts":     alerts,
        "timestamp":  payload.get("timestamp", 0),
    }