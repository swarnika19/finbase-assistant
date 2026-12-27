"""python -m evaluation.evaluate  -> writes evaluation/RESULTS.md from a real run."""
import json
from pathlib import Path
from app import llm, main

here = Path(__file__).parent
tests = json.loads((here / "questions.json").read_text(encoding="utf-8"))
r = main.retriever()
rows, hit, mrr, prec = [], 0, 0, 0
for t in tests:
    res = main.chat(main.Chat(question=t["question"]))
    if t["source"]:
        src = [h["source"] for h in r.search(t["question"])]
        rank = src.index(t["source"]) + 1 if t["source"] in src else 0
        hit += bool(rank); mrr += 1 / rank if rank else 0; prec += src.count(t["source"]) / 4
        ok = all(m.lower() in res["answer"].lower() for m in t["must_include"])
        cite = any(s["document"] == t["source"] for s in res["sources"])
    else:
        ok = cite = res["answer"] == llm.NOT_FOUND
    rows.append((t["question"], ok, cite, res["mode"]))
n = sum(bool(t["source"]) for t in tests)
un = [x for x, t in zip(rows, tests) if not t["source"]]
an = [x for x, t in zip(rows, tests) if t["source"]]
out = [f"# Results (vector search: {r.col is not None}, LLM: {llm.provider() or 'none'})", "",
       f"- Hit@4: {hit/n:.0%} | MRR: {mrr/n:.2f} | Source precision@4: {prec/n:.0%}",
       f"- Answer contains expected facts: {sum(x[1] for x in an)}/{n}",
       f"- Correct document cited: {sum(x[2] for x in an)}/{n}",
       f"- Unsupported questions refused: {sum(x[1] for x in un)}/{len(un)}", "",
       "| Question | Answer | Citation | Mode |", "|---|---|---|---|"]
out += [f"| {q} | {'pass' if a else 'FAIL'} | {'pass' if c else 'FAIL'} | {m} |" for q, a, c, m in rows]
(here / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
