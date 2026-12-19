from fastapi.testclient import TestClient

from app.main import create_app


def client_for(world):
    services, users = world
    return TestClient(create_app(services, chats_per_minute=3)), {n: {"X-API-Key": k} for n, (_, k) in users.items()}


def test_requires_api_key(world):
    client, _ = client_for(world)
    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/chat", json={"question": "hello there"}, headers={"X-API-Key": "nope"}).status_code == 401


def test_chat_flow_with_citations_feedback_and_analytics(world):
    client, h = client_for(world)
    r = client.post("/api/chat", json={"question": "How many days of annual leave?"}, headers=h["bob"])
    body = r.json()
    assert r.status_code == 200 and body["citations"] and "25" in body["answer"]
    follow = client.post("/api/chat", json={"question": "and who approves it?",
                                            "conversation_id": body["conversation_id"]}, headers=h["bob"])
    assert follow.status_code == 200
    assert client.post("/api/feedback", json={"query_id": body["query_id"], "rating": 1}, headers=h["bob"]).status_code == 200
    stats = client.get("/api/analytics", headers=h["root"]).json()
    assert stats["queries"] == 2 and stats["feedback"] == {"up": 1}
    assert client.get("/api/analytics", headers=h["bob"]).status_code == 403


def test_other_users_cannot_continue_or_rate_a_conversation(world):
    client, h = client_for(world)
    body = client.post("/api/chat", json={"question": "annual leave days"}, headers=h["bob"]).json()
    stolen = client.post("/api/chat", json={"question": "leave", "conversation_id": body["conversation_id"]},
                         headers=h["alice"])
    assert stolen.status_code == 404
    assert client.post("/api/feedback", json={"query_id": body["query_id"], "rating": -1}, headers=h["alice"]).status_code == 404


def test_upload_validation_and_permissions(world):
    client, h = client_for(world)
    ok = client.post("/api/documents", files={"file": ("a.md", b"# T\nSome text here.")}, data={"groups": ""}, headers=h["root"])
    assert ok.status_code == 200 and ok.json()["chunks"] == 1
    assert client.post("/api/documents", files={"file": ("a.exe", b"MZ")}, headers=h["root"]).status_code == 400
    assert client.post("/api/documents", files={"file": ("a.md", b"# T\ntext here.")}, data={"groups": ""},
                       headers=h["bob"]).status_code == 403
    assert client.post("/api/documents/url", json={"url": "http://127.0.0.1:8000/"}, headers=h["root"]).status_code == 400


def test_only_admins_create_users_or_delete(world):
    client, h = client_for(world)
    assert client.post("/api/users", json={"name": "x"}, headers=h["bob"]).status_code == 403
    created = client.post("/api/users", json={"name": "dave", "groups": ["hr"]}, headers=h["root"]).json()
    assert created["api_key"].startswith("kp_")
    assert client.delete("/api/documents/1", headers=h["bob"]).status_code == 403


def test_rate_limit(world):
    client, h = client_for(world)
    codes = [client.post("/api/chat", json={"question": f"annual leave {i}"}, headers=h["bob"]).status_code for i in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_search_endpoint_rejects_unknown_mode(world):
    client, h = client_for(world)
    assert client.post("/api/search", json={"query": "leave", "mode": "magic"}, headers=h["bob"]).status_code == 400
