"""Larger public evaluation on SQuAD 2.0 (Wikipedia paragraphs, human questions, and ~1/3 UNANSWERABLE questions).

What it measures, end to end, with the same code the API runs:
  1. Retrieval: is the gold paragraph found?  (hit@1/3/6 and MRR@10, all four retrieval modes)
  2. Abstention: can the reranker score separate answerable from unanswerable questions? (AUROC, and balanced
     accuracy at the product default, untuned, and tuned on one half / scored on the other)
  3. End to end (needs GEMINI_API_KEY, or --extractive): answer correctness, citation correctness, faithfulness
     (not flagged by the groundedness check), and how often unanswerable questions are wrongly answered.

  python -m eval.squad_eval                        # defaults: 10 articles, 200+100 retrieval questions, 60+40 end-to-end
  python -m eval.squad_eval --extractive           # no LLM
  python -m eval.squad_eval --ret 30 --e2e 6       # quick smoke run

Writes eval/squad_results.json and eval/SQUAD_RESULTS.md. SQuAD's unanswerable questions are written to look
answerable, so this is a hard abstention test; the numbers are reported as measured.
"""
import argparse
import json
import random
import re
import string
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import QdrantClient  # noqa: E402

from app import config  # noqa: E402
from app.embed import Embedder, Reranker  # noqa: E402
from app.index import Store  # noqa: E402
from app.models import Chunk, UserCtx  # noqa: E402
from app.rag import NO_ANSWER  # noqa: E402
from app.retrieval import MODES  # noqa: E402
from app.service import Services  # noqa: E402

URL = "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet"
WORK = Path(__file__).resolve().parent.parent / "data" / "squad"
HERE = Path(__file__).resolve().parent


def load():
    import pyarrow.parquet as pq
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "val.parquet"
    if not path.exists():
        print("downloading SQuAD 2.0 validation set ...")
        urllib.request.urlretrieve(URL, path)
    return pq.read_table(path).to_pylist()


def norm(text):
    text = text.lower()
    text = "".join(c for c in text if c not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains_gold(answer, golds):
    a = norm(answer)
    return any(norm(g) and norm(g) in a for g in golds)


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).mean() + 0.5 * (pos == neg).mean()))


def balanced_accuracy(pos, neg, threshold):
    tpr = float(np.mean(np.asarray(pos) >= threshold)) if len(pos) else 0.0
    tnr = float(np.mean(np.asarray(neg) < threshold)) if len(neg) else 0.0
    return (tpr + tnr) / 2


def best_threshold(pos, neg):
    candidates = sorted(set(pos) | set(neg))
    return max(candidates, key=lambda t: (balanced_accuracy(pos, neg, t), -abs(t)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", type=int, default=10)
    parser.add_argument("--ret", type=int, default=200, help="answerable questions for retrieval (unanswerable = half)")
    parser.add_argument("--e2e", type=int, default=60, help="answerable questions end to end (unanswerable = 2/3)")
    parser.add_argument("--extractive", action="store_true", help="no LLM")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between LLM questions (free-tier rate limit)")
    args = parser.parse_args()
    use_llm = bool(config.GEMINI_API_KEY) and not args.extractive
    if not use_llm:
        config.GEMINI_API_KEY = ""
    rows = load()
    titles = list(dict.fromkeys(r["title"] for r in rows))[:args.articles]
    rows = [r for r in rows if r["title"] in titles]
    contexts = {t: list(dict.fromkeys(r["context"] for r in rows if r["title"] == t)) for t in titles}
    answerable = [r for r in rows if r["answers"]["text"]]
    unanswerable = [r for r in rows if not r["answers"]["text"]]
    rng = random.Random(0)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    n_ret_a, n_ret_u = min(args.ret, len(answerable)), min(args.ret // 2, len(unanswerable))
    n_e2e_a, n_e2e_u = min(args.e2e, n_ret_a), min(args.e2e * 2 // 3, n_ret_u)
    ret_a, ret_u = answerable[:n_ret_a], unanswerable[:n_ret_u]
    print(f"{len(titles)} articles, {sum(map(len, contexts.values()))} paragraphs; "
          f"questions: {len(answerable)} answerable / {len(unanswerable)} unanswerable available; "
          f"using {n_ret_a}+{n_ret_u} for retrieval, {n_e2e_a}+{n_e2e_u} end to end; "
          f"generator: {config.GEMINI_MODEL if use_llm else 'extractive'}", flush=True)

    embedder, reranker = Embedder(), Reranker()
    store = Store(db_path=":memory:", qdrant=QdrantClient(":memory:"))
    services = Services(store=store, embedder=embedder, reranker=reranker)
    tenant = store.create_tenant("squad")
    ctx = UserCtx(user_id=1, tenant_id=tenant, groups=(), is_admin=True, name="eval")
    started = time.time()
    for title in titles:
        chunks = [Chunk(text=c, section=title, ord=i) for i, c in enumerate(contexts[title])]
        vectors = embedder.embed_documents([c.indexed_text(title) for c in chunks], batch_size=64)
        store.add_document(tenant, title, title, "article", [], chunks, vectors)
    print(f"indexed in {time.time() - started:.0f}s", flush=True)

    # ---------- 1. retrieval ----------
    retrieval, answerable_scores = {}, []
    for mode in MODES:
        ranks = []
        for n, r in enumerate(ret_a, 1):
            hits, _ = services.retriever.search(ctx, r["question"], k=10, mode=mode)
            rank = next((i + 1 for i, h in enumerate(hits) if h.text == r["context"]), None)
            ranks.append(rank)
            if mode == "hybrid_rerank":
                answerable_scores.append(hits[0].score if hits else -99.0)
            if mode == "hybrid_rerank" and n % 50 == 0:
                print(f"  rerank {n}/{len(ret_a)}", flush=True)
        retrieval[mode] = {"hit@1": round(float(np.mean([x == 1 for x in ranks])), 3),
                           "hit@3": round(float(np.mean([x is not None and x <= 3 for x in ranks])), 3),
                           "hit@6": round(float(np.mean([x is not None and x <= 6 for x in ranks])), 3),
                           "mrr@10": round(float(np.mean([1 / x if x else 0 for x in ranks])), 3)}
        print(mode, retrieval[mode], flush=True)

    # ---------- 2. abstention ----------
    unanswerable_scores = []
    for n, r in enumerate(ret_u, 1):
        hits, _ = services.retriever.search(ctx, r["question"], k=10, mode="hybrid_rerank")
        unanswerable_scores.append(hits[0].score if hits else -99.0)
    pos, neg = answerable_scores, unanswerable_scores
    tuned = best_threshold(pos[0::2], neg[0::2])
    abstention = {
        "auroc": round(auroc(pos, neg), 3),
        "median_top_score_answerable": round(float(np.median(pos)), 2),
        "median_top_score_unanswerable": round(float(np.median(neg)), 2),
        "balanced_accuracy_at_product_default": {str(t): round(balanced_accuracy(pos, neg, t), 3) for t in (-0.24, -6.0)},
        "threshold_tuned_on_half": round(float(tuned), 2),
        "held_out_balanced_accuracy": round(balanced_accuracy(pos[1::2], neg[1::2], tuned), 3),
        "held_out_answers_when_answerable": round(float(np.mean(np.asarray(pos[1::2]) >= tuned)), 3),
        "held_out_abstains_when_unanswerable": round(float(np.mean(np.asarray(neg[1::2]) < tuned)), 3)}
    print("abstention", abstention, flush=True)

    # ---------- 3. end to end ----------
    e2e_a, e2e_u = ret_a[:n_e2e_a], ret_u[:n_e2e_u]
    stats = {"answerable": len(e2e_a), "unanswerable": len(e2e_u), "correct": 0, "wrong": 0, "wrongly_abstained": 0,
             "correct_citation": 0, "answered": 0, "flagged": 0, "unanswerable_abstained": 0,
             "unanswerable_answered": 0, "generator_fallbacks": 0, "abstain_threshold": config.ABSTAIN_BELOW}
    examples = {"wrong": [], "unanswerable_answered": []}

    def ask(r):
        if use_llm:
            time.sleep(args.pause)
        a = services.engine.answer(ctx, r["question"])
        if use_llm and not a.abstained and a.generator == "extractive":
            stats["generator_fallbacks"] += 1
        return a

    for n, r in enumerate(e2e_a, 1):
        a = ask(r)
        if a.abstained:
            stats["wrongly_abstained"] += 1
        else:
            stats["answered"] += 1
            stats["flagged"] += a.flagged
            ok = contains_gold(a.text, r["answers"]["text"])
            stats["correct" if ok else "wrong"] += 1
            stats["correct_citation"] += any(c["snippet"] == r["context"][:300] for c in a.citations)
            if not ok and len(examples["wrong"]) < 3:
                examples["wrong"].append({"q": r["question"], "gold": r["answers"]["text"][0], "answer": a.text[:200]})
        if n % 20 == 0:
            print(f"  e2e answerable {n}/{len(e2e_a)}", flush=True)
    for n, r in enumerate(e2e_u, 1):
        a = ask(r)
        if a.abstained:
            stats["unanswerable_abstained"] += 1
        else:
            stats["unanswerable_answered"] += 1
            if len(examples["unanswerable_answered"]) < 3:
                examples["unanswerable_answered"].append({"q": r["question"], "answer": a.text[:200]})
        if n % 20 == 0:
            print(f"  e2e unanswerable {n}/{len(e2e_u)}", flush=True)
    answered = max(stats["answered"], 1)
    end_to_end = {**stats,
                  "answer_correct_rate_of_answerable": round(stats["correct"] / max(len(e2e_a), 1), 3),
                  "precision_when_answered": round(stats["correct"] / answered, 3),
                  "citation_correct_rate_of_answered": round(stats["correct_citation"] / answered, 3),
                  "faithful_rate_of_answered": round(1 - stats["flagged"] / answered, 3),
                  "unanswerable_refused_rate": round(stats["unanswerable_abstained"] / max(len(e2e_u), 1), 3),
                  "examples": examples}
    print("end_to_end", {k: v for k, v in end_to_end.items() if k != "examples"}, flush=True)

    out = {"dataset": "SQuAD 2.0 validation", "articles": len(titles), "paragraphs": sum(map(len, contexts.values())),
           "retrieval_questions": {"answerable": len(ret_a), "unanswerable": len(ret_u)},
           "generator": config.GEMINI_MODEL if use_llm else "extractive",
           "retrieval": retrieval, "abstention": abstention, "end_to_end": end_to_end}
    (HERE / "squad_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    names = {"bm25": "BM25 only", "vector": "Vector only", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}
    lines = [f"SQuAD 2.0: {len(titles)} articles, {out['paragraphs']} paragraphs.", "",
             "| Retrieval mode | hit@1 | hit@3 | hit@6 | MRR@10 |", "|---|---|---|---|---|"]
    lines += [f"| {names[m]} | {r['hit@1']:.3f} | {r['hit@3']:.3f} | {r['hit@6']:.3f} | {r['mrr@10']:.3f} |"
              for m, r in retrieval.items()]
    (HERE / "SQUAD_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
