"""Batch evaluate saved query history with LLM judge.

Usage:
    python -m src.eval_history --kb demo
    python -m src.eval_history --kb demo --delay 2
    python -m src.eval_history --kb demo --limit 10
"""
import argparse
import logging
import time

from src.history import load_history
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.llm_eval import (
    evaluate_answer,
    load_llm_evals,
    save_llm_eval,
    summarize_llm_eval,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

_PARSER: argparse.ArgumentParser | None = None


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Batch evaluate saved query history with LLM judge",
    )
    _PARSER = parser
    parser.add_argument(
        "--kb",
        type=str,
        required=True,
        help="Knowledge base config name (e.g. 'demo')",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between evaluations (default: 0)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100000,
        help="Max history items to process (default: all available)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        kb_path = resolve_knowledge_base_path(kb_name=args.kb)
    except FileNotFoundError as exc:
        _PARSER.error(str(exc))

    kb = load_knowledge_base(kb_path)
    kb_id = kb["id"]
    logger.info("Knowledge base: %s (%s)", kb["name"], kb_id)

    logger.info("Loading history ...")
    history = load_history(kb_id, limit=args.limit)
    total_history = len(history)
    if total_history == 0:
        print(f"History:            0")
        print(f"No history found for KB '{kb_id}'.")
        return
    logger.info("Loaded %d history records", total_history)

    logger.info("Loading existing evaluations ...")
    existing = load_llm_evals(kb_id, limit=args.limit)
    evaluated_ids = {r["interaction_id"] for r in existing if r.get("interaction_id")}
    already_evaluated = len(evaluated_ids)
    if already_evaluated:
        logger.info("Found %d already evaluated interactions", already_evaluated)

    pending = [h for h in history if h.get("id") not in evaluated_ids]
    if not pending:
        print(f"History:            {total_history}")
        print(f"Already evaluated:  {already_evaluated}")
        print("All history items already evaluated.")
        return
    logger.info("Pending evaluation: %d items", len(pending))

    new_scores = []
    new_count = 0
    skipped = 0
    errors = 0

    for i, item in enumerate(pending, 1):
        interaction_id = item.get("id")
        question = item.get("question")
        answer = item.get("answer")

        if not question or not answer:
            logger.warning(
                "Skipping interaction %s: missing question or answer",
                interaction_id,
            )
            skipped += 1
            continue

        logger.info(
            "[%d/%d] Evaluating %s: %s",
            i, len(pending), interaction_id, question[:80],
        )

        try:
            eval_result = evaluate_answer(
                question=question,
                answer=answer,
                sources=item.get("sources"),
                llm_policy=kb.get("llm_policy"),
            )
            save_llm_eval(kb_id, interaction_id, eval_result)
            score = eval_result.get("evaluation", {}).get("score")
            if score is not None:
                new_scores.append(score)
                logger.info("  ✓ score=%.4f", score)
            else:
                logger.info("  ✓ parse error")
            new_count += 1
        except Exception as e:
            logger.error("  ✗ %s", e)
            errors += 1

        if args.delay > 0 and (new_count + skipped + errors) < len(pending):
            time.sleep(args.delay)

    avg_score = (
        round(sum(new_scores) / len(new_scores), 4) if new_scores else None
    )

    print()
    print(f"History:            {total_history}")
    print(f"Already evaluated:  {already_evaluated}")
    print(f"New evaluations:    {new_count}")
    print(f"Skipped:            {skipped}")
    print(f"Errors:             {errors}")
    print(
        f"Average score:      {avg_score:.4f}" if avg_score is not None
        else "Average score:      N/A"
    )
    print()


if __name__ == "__main__":
    main()
