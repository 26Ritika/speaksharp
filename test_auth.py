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

def test_register():
    r = client.post("/api/auth/register", json={
        "email": "test@test.com",
        "name": "Test User",
        "password": "password123"
    })
    assert r.status_code == 200
    assert "access_token" in r.json()
    assert r.json()["user"]["email"] == "test@test.com"

def test_register_duplicate_email():
    data = {"email":"dup@test.com","name":"User","password":"pass123"}
    client.post("/api/auth/register", json=data)
    r = client.post("/api/auth/register", json=data)
    assert r.status_code == 400

def test_login():
    client.post("/api/auth/register", json={"email":"login@test.com","name":"User","password":"pass123"})
    r = client.post("/api/auth/login", data={"username":"login@test.com","password":"pass123"})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"

def test_login_wrong_password():
    client.post("/api/auth/register", json={"email":"wp@test.com","name":"User","password":"pass123"})
    r = client.post("/api/auth/login", data={"username":"wp@test.com","password":"wrong"})
    assert r.status_code == 401

def test_get_me():
    reg = client.post("/api/auth/register", json={"email":"me@test.com","name":"Me","password":"pass123"})
    token = reg.json()["access_token"]
    r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["email"] == "me@test.com"