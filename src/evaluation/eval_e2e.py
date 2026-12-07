import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from src.evaluation.eval_retrieval import load_items
from src.generation.pipeline import ask
from src.retrieval.search import close

UNANSWERABLE = Path("eval/e2e_unanswerable.json")
ANSWERS = Path("eval/e2e_answers.json")
RESULTS = Path("eval/e2e_results.csv")
REFUSALS = ("no_answer", "no_results")


def run(fresh=False):
    if fresh and ANSWERS.exists():
        ANSWERS.unlink()
    records = []
    if ANSWERS.exists():
        records = json.loads(ANSWERS.read_text(encoding="utf-8"))
    done = {r["question"] for r in records}

    jobs = [("answerable", item) for item in load_items()]
    jobs += [("unanswerable", {"question": q}) for q in json.loads(UNANSWERABLE.read_text(encoding="utf-8"))]

    for kind, item in jobs:
        if item["question"] in done:
            continue
        result = ask(item["question"])
        sources = result.sources
        records.append(
            {
                "kind": kind,
                "question": item["question"],
                "reference_keyphrase": item.get("keyphrase"),
                "status": result.status,
                "answer": result.text,
                "cited": result.cited,
                "latency_s": round(result.latency_s, 1),
                "sources": [
                    {k: s.get(k) for k in ("n", "title", "page", "paper_id", "chunk_id", "cited")}
                    for s in sources
                ],
                "labeled_chunk_in_sources": (
                    item["chunk_id"] in {s.get("chunk_id") for s in sources}
                    if kind == "answerable" else None
                ),
                "right_paper_in_sources": (
                    item["paper_id"] in {s.get("paper_id") for s in sources}
                    if kind == "answerable" else None
                ),
                "grade": "",
            }
        )
        ANSWERS.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{len(records)}/{len(jobs)}] {kind}: {result.status} ({result.latency_s:.1f} s)")
    close()
    print(f"\nNow open {ANSWERS} and grade each answerable answer: correct / partial / wrong.")


def pct(k, n):
    return f"{k / n:.0%}" if n else "n/a"


def summary(name):
    records = json.loads(ANSWERS.read_text(encoding="utf-8"))
    ans = [r for r in records if r["kind"] == "answerable"]
    una = [r for r in records if r["kind"] == "unanswerable"]
    answered = [r for r in ans if r["status"] == "ok"]

    chunk_hit = sum(bool(r["labeled_chunk_in_sources"]) for r in ans)
    paper_hit = sum(bool(r["right_paper_in_sources"]) for r in ans)
    cited = sum(bool(r["cited"]) for r in answered)
    grades = Counter(r["grade"] for r in answered if r["grade"])
    ungraded = sum(1 for r in answered if not r["grade"])
    refused = sum(r["status"] in REFUSALS or r["grade"] == "acceptable" for r in una)
    latency = statistics.median(r["latency_s"] for r in records)

    print(f"\n== {name} ==")
    print(f"Answerable questions: {len(ans)}")
    print(f"  answered (not refused):        {pct(len(answered), len(ans))}")
    print(f"  labeled chunk in sources:      {pct(chunk_hit, len(ans))}")
    print(f"  right paper in sources:        {pct(paper_hit, len(ans))}")
    print(f"  answers with a valid citation: {pct(cited, len(answered))}")
    print(f"  graded correct / partial / wrong: {grades['correct']} / {grades['partial']} / {grades['wrong']}"
          f"  ({ungraded} answered but not graded yet)")
    print(f"  end-to-end correct:            {pct(grades['correct'], len(ans))}")
    print(f"Unanswerable questions: {len(una)}")
    print(f"  correctly refused:             {pct(refused, len(una))}")
    print(f"Median latency: {latency:.1f} s")

    header = ["name", "n_answerable", "answered", "chunk_hit", "paper_hit", "cited",
              "correct", "partial", "wrong", "n_unanswerable", "correct_refusal", "median_latency_s"]
    row = [name, len(ans), len(answered), chunk_hit, paper_hit, cited,
           grades["correct"], grades["partial"], grades["wrong"], len(una), refused, f"{latency:.1f}"]
    kept = []
    if RESULTS.exists():
        with RESULTS.open(newline="", encoding="utf-8") as f:
            kept = [r for r in list(csv.reader(f))[1:] if r and r[0] != name]
    kept.append([str(x) for x in row])
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(kept)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        run(fresh="fresh" in sys.argv[2:])
    elif mode == "summary":
        summary(sys.argv[2] if len(sys.argv) > 2 else "baseline")
    else:
        print("usage: python -m src.evaluation.eval_e2e [run [fresh] | summary [name]]")