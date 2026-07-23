"""CLI for the customer churn alert agent.

    uv run python main.py                      # full agent run
    uv run python main.py --no-llm             # deterministic scores, no API key
    uv run python main.py --as-of "2026-07-20" # freeze the clock for a repeatable run
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="churn-agent", description="Detect customers at risk of churning."
    )
    parser.add_argument("--db", default=None, help="SQLite path (default: qcommerce.db)")
    parser.add_argument("--model", default=None, help="Gemini model (default: gemini-2.5-flash)")
    parser.add_argument("--top", type=int, default=12, help="Max findings in the report")
    parser.add_argument(
        "--as-of", default=None, help="Freeze the analysis clock (IST) for a reproducible run"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Print deterministic scores only. No model, no API key needed.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show agent tool calls")
    args = parser.parse_args()

    from churn_agent import db, report
    from churn_agent.config import db_path, freeze_as_of
    from churn_agent.metrics import churn

    freeze_as_of(args.as_of)
    db.configure(db_path(args.db))

    if args.no_llm:
        print(report.render_scores(churn.scores(), top=args.top))
        return 0

    from churn_agent.agent import build_agent, run

    agent = build_agent(args.db, args.model)
    print("Running churn analysis (3 subagents)...", file=sys.stderr)
    state = run(agent, top=args.top)

    if args.verbose:
        for message in state["messages"]:
            for call in getattr(message, "tool_calls", []) or []:
                target = call["args"].get("subagent_type", "")
                print(f"  {call['name']}{f' -> {target}' if target else ''}", file=sys.stderr)

    structured = state.get("structured_response")
    if structured is None:
        # The model answered in prose instead of filling the schema. Show what
        # it said rather than dying, and fall back to the deterministic table.
        print("Agent did not return a structured report. Raw reply:\n", file=sys.stderr)
        print(state["messages"][-1].content)
        print("\nFalling back to deterministic scores:\n", file=sys.stderr)
        print(report.render_scores(churn.scores(), top=args.top))
        return 1

    payload = structured if isinstance(structured, dict) else structured.model_dump()
    print(report.render_report(payload, churn.scores()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
