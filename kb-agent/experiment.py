"""Run the required oneshot, naive RAG and agent comparison for five queries."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from agent.loop import run_agent
from baseline import one_shot_answer
from kb.tools import build_tools
from main import rag_answer, save_trace


def run_experiment() -> dict:
    cases = json.loads((Path(__file__).parent / "eval" / "experiment_set.json").read_text(encoding="utf-8"))
    tools = build_tools()
    output = Path(__file__).parent / "eval" / "experiment_results.json"
    prior = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    rows = [row for row in prior.get("rows", [])
            if not row.get("error") and (row.get("mode") != "agent" or
            any(item.get("action") == "search_knowledge" for item in row.get("trace", [])))]
    by_query = {case["query"]: case for case in cases}
    existing_keys = {(row.get("type"), row.get("mode")) for row in rows}
    for trace_path in (Path(__file__).parent / "traces").glob("trace_*.json"):
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        case = by_query.get(data.get("goal"))
        if not case or (case["type"], "agent") in existing_keys:
            continue
        if not any(item.get("action") == "search_knowledge" for item in data.get("trace", [])):
            continue
        rows.append({"type": case["type"], "purpose": case["purpose"], "query": case["query"],
                     "mode": "agent", "answer": data.get("final_answer", ""),
                     "llm_calls": data.get("llm_calls", 0),
                     "embedding_calls": data.get("embedding_calls", 0), "seconds": None,
                     "trace": data.get("trace", []),
                     "trace_path": trace_path.relative_to(Path(__file__).parent).as_posix(),
                     "correctness_score_0_to_2": None,
                     "hallucination_review": "pending manual review against vault notes"})
        existing_keys.add((case["type"], "agent"))
    completed = {(row.get("type"), row.get("mode")) for row in rows}
    for case in cases:
        for mode in ("oneshot", "rag", "agent"):
            if (case["type"], mode) in completed:
                continue
            started = time.perf_counter()
            before_embeddings = tools.store.embedder.calls
            row = {"type": case["type"], "purpose": case["purpose"],
                   "query": case["query"], "mode": mode}
            try:
                if mode == "oneshot":
                    answer = one_shot_answer(case["query"])
                    llm_calls = 1
                    trace = []
                elif mode == "rag":
                    answer = rag_answer(case["query"], tools)
                    llm_calls = 1
                    trace = []
                else:
                    state = run_agent(case["query"], tools=tools, verbose=False)
                    answer = state.final_answer or ""
                    llm_calls = state.llm_calls
                    trace = state.trace
                    if state.trace:
                        saved = save_trace(state, tools.store.embedder.calls)
                        row["trace_path"] = saved.relative_to(Path(__file__).resolve().parent).as_posix()
                    if state.stop_reason != "finish":
                        row["error"] = state.stop_reason or "agent did not finish"
                row.update(answer=answer, llm_calls=llm_calls, trace=trace)
            except Exception as exc:
                row.update(error=type(exc).__name__, http_status=getattr(exc, "status_code", None),
                           answer="", llm_calls=0, trace=[])
            row["embedding_calls"] = tools.store.embedder.calls - before_embeddings
            row["seconds"] = round(time.perf_counter() - started, 3)
            row["correctness_score_0_to_2"] = None
            row["hallucination_review"] = "pending manual review against vault notes"
            rows.append(row)
            result = {"created_at": datetime.now(timezone.utc).isoformat(), "rows": rows}
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"saved {case['type']} {mode} (error={row.get('error')})", flush=True)
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "rows": rows}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run_experiment()
    summary = [{"type": row["type"], "mode": row["mode"],
                "llm_calls": row["llm_calls"], "embedding_calls": row["embedding_calls"],
                "seconds": row["seconds"], "error": row.get("error")}
               for row in result["rows"]]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
