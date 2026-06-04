from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from database import engine, Base

# Import all routers
import routers.auth      as auth_router
import routers.users     as users_router
import routers.sessions  as sessions_router
import routers.analytics as analytics_router
import routers.websocket as ws_router
import routers.ml_predict as ml_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create all tables on startup
    Base.metadata.create_all(bind=engine,checkfirst=True)
    print("✅ Database tables created")
    yield
    print("👋 Shutting down")

app = FastAPI(
    title="SpeakSharp",
    description=" Real-time Multimodal AI interview coach",
    version="3.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://confidence-ai.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(auth_router.router,      prefix="/api/auth",      tags=["Auth"])
app.include_router(users_router.router,     prefix="/api/users",     tags=["Users"])
app.include_router(sessions_router.router,  prefix="/api/sessions",  tags=["Sessions"])
app.include_router(analytics_router.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(ws_router.router,        prefix="/ws",            tags=["WebSocket"])
app.include_router(ml_router.router,        prefix="/api/ml",        tags=["ML"])
@app.get("/")
def root():
    return {"status": "ok", "app": "SpeakSpaRK3000", "version": "3.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "database": "connected"}