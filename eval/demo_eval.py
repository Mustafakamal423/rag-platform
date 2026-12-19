"""End-to-end evaluation on a small company corpus (eval/demo_corpus, eval/demo_qa.json).

Uses the real embedding model and cross-encoder. It measures what the BEIR benchmark cannot:
  1. retrieval of the right document for natural questions, per user (with permissions on)
  2. choosing the "I don't know" threshold, tuned on half the questions and scored on the other half
  3. permission leaks: restricted facts must never reach a user outside the document's groups
  4. hallucination detection: invented and altered sentences injected into otherwise faithful answers

  python -m eval.demo_eval            # extractive answers, no API key used
  python -m eval.demo_eval --llm      # also uses Gemini if GEMINI_API_KEY is set (demo data is fictional)
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import QdrantClient  # noqa: E402

from app import config  # noqa: E402
from app.embed import Embedder, Reranker  # noqa: E402
from app.index import Store  # noqa: E402
from app.rag import NO_ANSWER  # noqa: E402
from app.service import Services  # noqa: E402

HERE = Path(__file__).parent
INVENTED = [
    "The company also gives every employee a free helicopter ride on Fridays.",
    "All staff receive a lifetime supply of free coffee and a company yacht.",
    "Employees must wear a tuxedo during every Monday meeting.",
    "The office is located on the moon and is reachable by rocket.",
    "Each employee is entitled to three months of paid sabbatical on a private island.",
]


def build():
    spec = json.loads((HERE / "demo_qa.json").read_text(encoding="utf-8"))
    store = Store(db_path=":memory:", qdrant=QdrantClient(":memory:"))
    services = Services(store=store, embedder=Embedder(), reranker=Reranker())
    tenant = store.create_tenant("acme")
    users = {}
    for name, u in spec["users"].items():
        users[name] = store.user_for_key(store.create_user(tenant, name, u["groups"], u["admin"])[1])
    for path in sorted((HERE / "demo_corpus").glob("*.md")):
        services.ingest_file(users["root"], path.name, path.read_bytes(), spec["access"].get(path.name, []))
    return spec, services, users


def top_score(services, user, question):
    hits, _ = services.retriever.search(user, question)
    return (hits[0].score if hits else -99.0), hits


def balanced(points, threshold):
    """points: (is_answerable, score). Mean of 'answered when answerable' and 'abstained when not'."""
    pos = [s for a, s in points if a]
    neg = [s for a, s in points if not a]
    answered = sum(s >= threshold for s in pos) / len(pos) if pos else 0.0
    abstained = sum(s < threshold for s in neg) / len(neg) if neg else 0.0
    return (answered + abstained) / 2, answered, abstained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="use Gemini for answers if a key is set")
    args = parser.parse_args()
    if not args.llm:
        config.GEMINI_API_KEY = ""

    spec, services, users = build()
    out = {"generator": config.GEMINI_MODEL if config.GEMINI_API_KEY else "extractive (no LLM)"}

    # ---------- 1. retrieval ----------
    ranks = []
    for item in spec["answerable"]:
        hits, _ = services.retriever.search(users[item["user"]], item["q"], k=6)
        titles = [h.title for h in hits]
        ranks.append(titles.index(item["doc"]) + 1 if item["doc"] in titles else None)
    n = len(ranks)
    out["retrieval"] = {"questions": n,
                        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
                        "hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
                        "hit@6": round(sum(r is not None for r in ranks) / n, 3)}

    # ---------- 2. abstention threshold ----------
    points = []   # (answerable, top rerank score)
    for item in spec["answerable"]:
        points.append((True, top_score(services, users[item["user"]], item["q"])[0]))
    for q in spec["unanswerable"]:
        points.append((False, top_score(services, users["root"], q)[0]))
    for item in spec["forbidden"]:
        points.append((False, top_score(services, users[item["user"]], item["q"])[0]))
    tune, test = points[0::2], points[1::2]
    candidates = sorted({round(s, 2) for _, s in points})
    best = max(candidates, key=lambda t: (balanced(tune, t)[0], -abs(t)))
    out["abstention"] = {
        "threshold": best,
        "tuned_on": len(tune), "scored_on": len(test),
        "tuning_set_balanced_accuracy": round(balanced(tune, best)[0], 3),
        "held_out_balanced_accuracy": round(balanced(test, best)[0], 3),
        "held_out_answers_when_answerable": round(balanced(test, best)[1], 3),
        "held_out_abstains_when_not": round(balanced(test, best)[2], 3),
        "untuned_default_(-6.0)_all_questions_balanced_accuracy": round(balanced(points, -6.0)[0], 3),
        "chosen_threshold_all_questions_balanced_accuracy": round(balanced(points, best)[0], 3)}
    config.ABSTAIN_BELOW = best

    # ---------- 3. end to end answers, abstention and leaks ----------
    correct = wrong = missed = 0
    latencies = []
    for item in spec["answerable"]:
        services.engine.cache.items.clear()
        started = time.perf_counter()
        answer = services.engine.answer(users[item["user"]], item["q"])
        latencies.append((time.perf_counter() - started) * 1000)
        if answer.abstained:
            missed += 1
        elif any(a.lower() in answer.text.lower() for a in item["answer"]):
            correct += 1
        else:
            wrong += 1
    abstained_ok = sum(services.engine.answer(users["root"], q).abstained for q in spec["unanswerable"])
    leaks, forbidden_abstained = 0, 0
    for item in spec["forbidden"]:
        answer = services.engine.answer(users[item["user"]], item["q"])
        blob = (answer.text + " " + " ".join(c["title"] + " " + c["snippet"] for c in answer.citations)).lower()
        leaks += any(m.lower() in blob for m in item["leak"])
        forbidden_abstained += answer.abstained
    out["answers"] = {
        "answerable": len(spec["answerable"]), "correct": correct, "wrong": wrong, "wrongly_abstained": missed,
        "unanswerable": len(spec["unanswerable"]), "correctly_abstained": abstained_ok,
        "restricted_questions": len(spec["forbidden"]), "restricted_abstained": forbidden_abstained,
        "PERMISSION_LEAKS": leaks,
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 1)}

    # ---------- 4. hallucination detection ----------
    faithful_flagged = invented_caught = altered_caught = altered_total = 0
    for i, item in enumerate(spec["answerable"]):
        hits, _ = services.retriever.search(users[item["user"]], item["q"])
        base = services.engine.extractive(item["q"], hits)
        if base == NO_ANSWER:
            base = hits[0].text.split(". ")[0].strip() + ". [1]"
        faithful_flagged += bool(services.engine.check_grounding(base, hits)[1])
        invented = base + " " + INVENTED[i % len(INVENTED)] + " [1]"
        invented_caught += bool(services.engine.check_grounding(invented, hits)[1])
        # change numbers in the answer text only; leave citation markers like [1] intact
        if re.search(r"\d", re.sub(r"\[\d+\]", "", base)):
            altered_total += 1
            altered = re.sub(r"(?<!\[)\b\d+\b(?!\])", lambda m: str(int(m.group()) + 7), base)
            altered_caught += bool(services.engine.check_grounding(altered, hits)[1])
    n = len(spec["answerable"])
    out["hallucination_check"] = {
        "faithful_answers_wrongly_flagged": f"{faithful_flagged}/{n}",
        "invented_sentence_caught": f"{invented_caught}/{n}",
        "changed_number_caught": f"{altered_caught}/{altered_total}"}

    (HERE / "demo_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
