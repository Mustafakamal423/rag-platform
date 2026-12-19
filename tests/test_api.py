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
    assert client.post("/api/documents", files={"file": ("a.md", b"# T\ntext here.")}, data={"groups": "finance"},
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


def test_same_file_twice_is_stored_once_and_becomes_newest(world):
    services, users = world
    client, h = client_for(world)
    upload = lambda name, text, **kw: client.post("/api/documents", files={"file": (name, text)}, headers=h["root"],
                                                  data=kw).json()
    first = upload("a.txt", b"The office opens at nine.")
    upload("b.txt", b"Parking is free on Friday.")
    with services.store.db.connect() as db:   # timestamps are per second; make the order unambiguous
        db.execute("UPDATE documents SET created=datetime('now', '-1 hour')")
    again = upload("a.txt", b"The office opens at nine.")
    docs = client.get("/api/documents", headers=h["root"]).json()
    assert again["duplicate"] and again["doc_id"] == first["doc_id"]
    assert [d["title"] for d in docs].count("a.txt") == 1 and docs[0]["title"] == "a.txt"
    assert not upload("a.txt", b"The office opens at nine.", groups="finance").get("duplicate")


def test_a_failed_vector_write_saves_nothing(world, monkeypatch):
    services, users = world
    client, h = client_for(world)
    before = len(client.get("/api/documents", headers=h["root"]).json())

    def down(*a, **k):
        raise ConnectionError("qdrant is down")

    monkeypatch.setattr(services.store.qdrant, "upsert", down)
    response = client.post("/api/documents", files={"file": ("new.txt", b"Fresh text here.")}, headers=h["root"])
    assert response.status_code == 503
    assert len(client.get("/api/documents", headers=h["root"]).json()) == before


def test_users_can_be_listed_rekeyed_and_removed(world):
    services, users = world
    client, h = client_for(world)
    alice_id = users["alice"][0].user_id
    assert client.get("/api/users", headers=h["alice"]).status_code == 403
    names = [u["name"] for u in client.get("/api/users", headers=h["root"]).json()]
    assert names == ["root", "alice", "bob"]          # never another tenant's users

    new = client.post(f"/api/users/{alice_id}/key", headers=h["root"]).json()["api_key"]
    assert client.get("/api/me", headers=h["alice"]).status_code == 401
    assert client.get("/api/me", headers={"x-api-key": new}).json()["name"] == "alice"

    assert client.delete(f"/api/users/{alice_id}", headers=h["root"]).status_code == 200
    assert client.get("/api/me", headers={"x-api-key": new}).status_code == 401
    assert client.delete(f"/api/users/{users['root'][0].user_id}", headers=h["root"]).status_code == 400
    assert client.delete(f"/api/users/{users['mallory'][0].user_id}", headers=h["root"]).status_code == 404
    created = client.post("/api/users", json={"name": "carol"}, headers=h["root"]).json()
    assert created["user_id"] != alice_id


def test_one_rating_per_person_per_answer(world):
    services, users = world
    client, h = client_for(world)
    query = client.post("/api/chat", json={"question": "How many days of annual leave?"}, headers=h["bob"]).json()
    for rating in (1, 1, 1, -1):
        client.post("/api/feedback", json={"query_id": query["query_id"], "rating": rating}, headers=h["bob"])
    assert client.get("/api/analytics", headers=h["root"]).json()["feedback"] == {"down": 1}


def test_asking_inside_a_document_and_reading_history(world):
    services, users = world
    client, h = client_for(world)
    docs = {d["title"]: d["id"] for d in client.get("/api/documents", headers=h["root"]).json()}
    ask = lambda who, question, **extra: client.post("/api/chat", json={"question": question, **extra}, headers=h[who])

    assert ask("bob", "What is the finance budget?", document_id=docs["budget.md"]).status_code == 404
    inside = ask("bob", "How many days of annual leave?", document_id=docs["handbook.md"]).json()
    assert {c["title"] for c in inside["citations"]} == {"handbook.md"}
    other = ask("alice", "How many days of annual leave?", document_id=docs["budget.md"]).json()
    assert "25" not in other["answer"]                 # never answered from a different document

    listed = client.get("/api/conversations", headers=h["bob"]).json()
    assert [c["document"] for c in listed] == ["handbook.md"]
    conv = inside["conversation_id"]
    assert len(client.get(f"/api/conversations/{conv}", headers=h["bob"]).json()["messages"]) == 2
    assert client.get(f"/api/conversations/{conv}", headers=h["alice"]).status_code == 404
    assert client.delete(f"/api/conversations/{conv}", headers=h["alice"]).status_code == 404

    services.store.delete_document(users["root"][0], docs["handbook.md"])
    hidden = client.get(f"/api/conversations/{conv}", headers=h["bob"]).json()["messages"][1]
    assert "25" not in hidden["content"] and hidden["meta"] == {}
    assert ask("bob", "and who approves it?", conversation_id=conv).status_code == 404


def test_an_employee_cannot_make_an_admin(world):
    services, users = world
    client, h = client_for(world)
    body = {"name": "eve", "is_admin": True}
    assert client.post("/api/users", json=body, headers=h["bob"]).status_code == 403
    assert client.post("/api/users", json=body).status_code == 401


def test_admin_key_from_the_environment(services):
    key = "kp_" + "x" * 40
    services.store.ensure_admin("company", key)
    services.store.ensure_admin("company", key)
    assert services.store.user_for_key(key).is_admin
    assert len(services.store.list_users(services.store.create_tenant("company"))) == 1


def test_an_employee_without_a_group_can_keep_a_private_file(world):
    services, users = world
    client, h = client_for(world)
    dave = services.store.create_user(users["root"][0].tenant_id, "dave", ["user:1"])[1]
    d = {"x-api-key": dave}
    assert client.get("/api/me", headers=d).json()["groups"] == []   # cannot be given someone's personal group
    made = client.post("/api/documents", files={"file": ("mine.txt", b"My locker code is kept here.")}, headers=d)
    assert made.status_code == 200
    seen = lambda who: [x["title"] for x in client.get("/api/documents", headers=who).json()]
    assert "mine.txt" in seen(d) and "mine.txt" in seen(h["root"])
    assert "mine.txt" not in seen(h["alice"]) and "mine.txt" not in seen(h["bob"])
    hits = client.post("/api/search", json={"query": "locker code"}, headers=h["alice"]).json()["hits"]
    assert all(x["title"] != "mine.txt" for x in hits)


def test_web_search_sends_only_the_question_and_can_be_disabled(world, monkeypatch):
    from app import config, web
    services, users = world
    client, h = client_for(world)
    ask = lambda **extra: client.post("/api/chat", json={"question": "How many days of annual leave?", **extra}, headers=h["bob"])
    assert ask(web=True).status_code == 403 and client.get("/api/me", headers=h["bob"]).json()["web_search"] is False

    sent = []
    monkeypatch.setattr(config, "TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(web, "search", lambda query, limit=5: sent.append(query) or [
        {"title": "Leave law", "url": "https://example.org/leave", "text": "A manager approves annual leave requests."}])
    body = ask(web=True).json()
    assert sent == ["How many days of annual leave?"] and body["citations"][0]["url"] == "https://example.org/leave"
    assert ask().json()["citations"][0]["title"] == "handbook.md" and len(sent) == 1   # off unless asked for

    assert client.put("/api/settings", json={"web_search": False}, headers=h["bob"]).status_code == 403
    client.put("/api/settings", json={"web_search": False}, headers=h["root"])
    other = client.post("/api/chat", json={"question": "capital city?", "web": True}, headers=h["alice"])
    assert other.status_code == 403 and len(sent) == 1


def test_web_results_keep_only_normal_links(monkeypatch):
    import io
    import json

    from app import config, web
    monkeypatch.setattr(config, "TAVILY_API_KEY", "test-key")
    reply = {"results": [{"url": "javascript:alert(1)", "title": "bad", "content": "x"},
                         {"url": "https://example.org/a", "title": "good", "content": "y"}]}
    monkeypatch.setattr(web.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(reply).encode()))
    assert [r["title"] for r in web.search("anything")] == ["good"]
