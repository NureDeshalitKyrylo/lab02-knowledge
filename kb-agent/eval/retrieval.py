"""Compute hit@4, MRR and out-of-scope distance calibration."""

import json
from pathlib import Path

from kb.config import load_config
from kb.indexer import build_store


def evaluate() -> dict:
    cfg, store = build_store()
    cases = json.loads((Path(__file__).parent / "retrieval_set.json").read_text(encoding="utf-8"))
    rows = []
    reciprocal_ranks = []
    hits = []
    out_scope = []
    for case in cases:
        results = store.search(case["query"], k=4)
        expected = case["expected_path"]
        matches = [(i, hit.distance) for i, hit in enumerate(results, 1) if hit.path == expected] if expected else []
        rank, expected_distance = matches[0] if matches else (None, None)
        best_distance = results[0].distance if results else None
        if case["in_scope"]:
            hits.append(rank is not None)
            reciprocal_ranks.append(1 / rank if rank else 0)
        else:
            out_scope.append(best_distance)
        rows.append({"query": case["query"], "in_scope": case["in_scope"], "rank": rank,
                     "best_distance": best_distance, "expected_distance": expected_distance,
                     "accepted": best_distance is not None and best_distance <= cfg.max_distance})
    max_in = max((row["expected_distance"] for row in rows
                  if row["in_scope"] and row["expected_distance"] is not None), default=None)
    min_out = min((distance for distance in out_scope if distance is not None), default=None)
    return {
        "queries_in_scope": len(hits), "queries_out_of_scope": len(out_scope),
        "hit_at_4": sum(hits) / len(hits) if hits else 0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0,
        "kb_max_distance": cfg.max_distance,
        "max_best_distance_correct": max_in,
        "min_best_distance_out_of_scope": min_out,
        "threshold_separates_sets": (max_in is not None and min_out is not None
                                     and max_in <= cfg.max_distance < min_out),
        "rows": rows,
    }


def main() -> None:
    report = evaluate()
    output = Path("eval/retrieval_results.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
