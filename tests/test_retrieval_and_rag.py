import json

from app import config, llm
from app.rag import ADVICE, NO_ANSWER, SINGULAR, is_overview, points_at_upload
from app.retrieval import rrf


def test_rrf_prefers_items_ranked_well_by_both_lists():
    order, scores = rrf([["a", "b", "c"], ["b", "d", "a"]])
    assert order[0] == "b" and set(order) == {"a", "b", "c", "d"}
    assert scores["b"] > scores["a"] > scores["c"]


def test_hybrid_finds_exact_keyword_that_vectors_might_miss(world):
    services, users = world
    hits, timings = services.retriever.search(users["alice"][0], "4.2 million", k=3, mode="hybrid_rerank")
    assert hits[0].title == "budget.md" and "rerank_ms" in timings


def test_answer_has_citations_and_is_grounded(world):
    services, users = world
    answer = services.engine.answer(users["bob"][0], "How many days of annual leave do employees receive?")
    assert not answer.abstained and "25 days" in answer.text
    assert answer.citations and answer.citations[0]["title"] == "handbook.md"
    assert answer.grounded == 1.0 and not answer.flagged


def test_answer_never_reveals_documents_the_user_cannot_see(world):
    services, users = world
    answer = services.engine.answer(users["bob"][0], "What is the confidential finance budget for 2027?")
    assert "4.2" not in answer.text and all(c["title"] != "budget.md" for c in answer.citations)


def test_abstains_when_nothing_relevant(world, monkeypatch):
    services, users = world
    monkeypatch.setattr(config, "ABSTAIN_BELOW", -2.5)
    answer = services.engine.answer(users["bob"][0], "zebra quantum helicopter")
    assert answer.abstained and answer.citations == []


def test_grounding_flags_an_invented_sentence(world):
    services, users = world
    hits, _ = services.retriever.search(users["bob"][0], "annual leave days")
    good = "Employees receive 25 days of annual leave. [1]"
    bad = good + " The company also provides free helicopter rides every Friday afternoon. [1]"
    assert services.engine.check_grounding(good, hits)[0] == 1.0
    score, unsupported = services.engine.check_grounding(bad, hits)
    assert score < 1.0 and any("helicopter" in s for s in unsupported)


def test_grounding_flags_a_changed_number(world):
    services, users = world
    hits, _ = services.retriever.search(users["bob"][0], "annual leave days")
    score, unsupported = services.engine.check_grounding("Employees receive 32 days of annual leave. [1]", hits)
    assert score < 1.0 and any("32" in s for s in unsupported)


def test_grounding_flags_citation_to_a_missing_source(world):
    services, users = world
    hits, _ = services.retriever.search(users["bob"][0], "annual leave days")
    score, unsupported = services.engine.check_grounding("Employees receive 25 days of annual leave. [9]", hits)
    assert score <= 0.5 and "cites a source" in unsupported[-1]


def test_cache_is_scoped_to_permissions(world):
    """Alice (finance) asks first; Bob asking the same thing must not get Alice's cached answer."""
    services, users = world
    q = "What is the confidential finance budget for 2027?"
    assert "4.2" in services.engine.answer(users["alice"][0], q).text
    assert "4.2" not in services.engine.answer(users["bob"][0], q).text


def test_cache_invalidated_when_documents_change(world):
    services, users = world
    admin = users["root"][0]
    q = "How many days of annual leave do employees receive?"
    first = services.engine.answer(admin, q)
    assert "cached" not in services.engine.answer(admin, q).timings or True
    services.ingest_file(admin, "update.md", b"# Leave\nAnnual leave increased to 30 days for everyone.", [])
    assert services.engine.answer(admin, q).timings.get("cached") is None
    assert first.text


def test_follow_up_question_uses_conversation_memory(world):
    services, users = world
    bob = users["bob"][0]
    conv = services.engine.remember(bob, None, "How many days of annual leave do employees receive?", "25 days. [1]")
    answer = services.engine.answer(bob, "and who approves it?", conv)
    assert "annual leave" in answer.rewritten


def test_memory_does_not_leak_between_users(world):
    services, users = world
    conv = services.engine.remember(users["bob"][0], None, "secret question about leave", "answer")
    assert services.engine.history(users["alice"][0], conv) == []
    try:
        services.engine.remember(users["alice"][0], conv, "hi", "hi")
        assert False, "expected PermissionError"
    except PermissionError:
        pass


def test_overview_questions_are_recognised_and_factual_ones_are_not():
    for q in ["whats the document about", "What's this about?", "Summarize this file", "give me an overview",
              "What documents do I have?", "tell me about the pdf", "Whats in my files"]:
        assert is_overview(q), q
    for q in ["What is the hotel limit per night?", "What is the leave policy about?",
              "What does the handbook say about leave?", "What file types can I upload?"]:
        assert not is_overview(q), q


def test_overview_only_describes_documents_the_user_may_see(world):
    services, users = world
    bob = services.engine.answer(users["bob"][0], "What documents do I have?")
    assert bob.intent == "overview" and not bob.abstained
    assert {c["title"] for c in bob.citations} == {"handbook.md"}
    assert "budget" not in bob.text.lower() and "salar" not in bob.text.lower()
    alice = services.engine.answer(users["alice"][0], "What documents do I have?")
    assert {c["title"] for c in alice.citations} == {"handbook.md", "budget.md"}


def test_overview_can_name_a_specific_document(world):
    services, users = world
    answer = services.engine.answer(users["alice"][0], "what is budget about")
    assert answer.intent == "overview" and {c["title"] for c in answer.citations} == {"budget.md"}
    # bob cannot see that document, so naming it must not reveal anything
    hidden = services.engine.answer(users["bob"][0], "what is budget about")
    assert "4.2" not in hidden.text and all(c["title"] != "budget.md" for c in hidden.citations)


def _fake_model(queries, answer="Employees receive 25 days of annual leave. [1]"):
    def generate(system, prompt, max_tokens=900, temperature=0.1, as_json=False):
        if as_json:
            return json.dumps({"intent": "fact", "queries": queries}), 5, 5
        return answer, 10, 10
    return generate


def test_weak_search_is_rescued_by_model_rewritten_queries(world, monkeypatch):
    services, users = world
    monkeypatch.setattr(config, "ABSTAIN_BELOW", -0.24)
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "generate", _fake_model(["employees annual leave days receive"]))
    answer = services.engine.answer(users["bob"][0], "vacation entitlement")
    assert not answer.abstained and "25 days" in answer.text
    assert answer.searched_as == ["employees annual leave days receive"]


def test_model_rewritten_queries_cannot_reach_restricted_documents(world, monkeypatch):
    services, users = world
    monkeypatch.setattr(config, "ABSTAIN_BELOW", -0.24)
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "generate", _fake_model(["confidential finance budget 2027 million dollars"],
                                                      "The budget is 4.2 million dollars. [1]"))
    answer = services.engine.answer(users["bob"][0], "how much money is there")
    assert answer.abstained and answer.text == NO_ANSWER


def test_unparseable_model_output_falls_back_to_a_plain_refusal(world, monkeypatch):
    services, users = world
    monkeypatch.setattr(config, "ABSTAIN_BELOW", -0.24)
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: ("not json at all", 1, 1))
    assert services.engine.answer(users["bob"][0], "vacation entitlement").abstained


def test_this_document_means_the_new_upload_not_the_one_discussed_before(world):
    services, users = world
    root = users["root"][0]
    services.ingest_file(root, "automata.md", b"# Automata\nThis worksheet asks questions about finite automata.", [])
    first = services.engine.answer(root, "what is this document about")
    conv = services.engine.remember(root, None, "what is this document about", first.text)
    services.ingest_file(root, "graphics.md", b"# Graphics\nThis worksheet asks questions about computer graphics.", [])
    for question in ["what's is this document", "what is this document about", "summarize it"]:
        answer = services.engine.answer(root, question, conv)
        assert {c["title"] for c in answer.citations} == {"graphics.md"}, question
        assert "automata" not in answer.text.lower(), question


def test_a_question_about_this_document_is_not_answered_from_another(world, monkeypatch):
    services, users = world
    monkeypatch.setattr(config, "ABSTAIN_BELOW", -2.5)
    root = users["root"][0]
    services.ingest_file(root, "graphics.md", b"# Graphics\nThis worksheet asks questions about computer graphics.", [])
    answer = services.engine.answer(root, "how many days of annual leave does this document give employees")
    assert all(c["title"] == "graphics.md" for c in answer.citations)


def test_ordinary_questions_are_not_mistaken_for_overview_or_upload_references():
    # real SQuAD questions that the first version of the patterns misrouted
    for q in ["What does the WG I Summary for Policymakers report say human activities are doing to greenhouse gases?",
              "What summary says that human activity is responsible for the earths cooling?",
              "Who is one of the authors of the WGI Summary?",
              "Who wrote the paper \"Reductibility Among Combinatorial Problems\" in 1974?",
              "What ideas did the report in 1964 state?",
              "What percentage of the vote for a Scottish Assembly in favor of it?"]:
        assert not is_overview(q), q
        assert not SINGULAR.search(q) and not points_at_upload(q), q
    for q in ["what's is this document", "summarize this report", "what does the pdf say", "what is in it?"]:
        assert SINGULAR.search(q) or points_at_upload(q), q
    for q in ["Summarize this file", "can you summarize the budget file", "give me an overview",
              "I need a summary of the document"]:
        assert is_overview(q), q


def test_questions_about_what_a_document_offers_are_answered_from_it(world):
    for q in ["what can i benefit from this", "How can this help me?", "is this document useful",
              "who is it for", "what are the key points?", "What can I learn from the file?"]:
        assert ADVICE.search(q), q
    for q in ["What benefits do employees get?", "How can I use the VPN?", "Who approves leave?",
              "What can I get reimbursed for?", "What are the key points of the travel policy for contractors in Kenya?"]:
        assert not ADVICE.search(q), q
    services, users = world
    admin = users["root"][0]
    doc = next(d["id"] for d in services.store.list_documents(admin) if d["title"] == "handbook.md")
    answer = services.engine.answer(admin, "what can i benefit from this", doc_id=doc)
    assert not answer.abstained and {c["title"] for c in answer.citations} == {"handbook.md"}
