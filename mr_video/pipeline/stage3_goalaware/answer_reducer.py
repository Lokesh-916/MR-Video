"""Stage 3 Goal-Aware Analysis — Reduce step (Final Answer Generation).

Collects all evidence items + captions → LLM generates final MCQ answers.
"""

import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient


async def run_answer_reduce(
    goalaware_results: list[dict],
    standardized_captions: dict,
    client: OllamaClient,
    answers_dir: str,
    force: bool = False,
) -> list[dict]:
    """
    Reduce function: generate final A/B/C/D answer for each question.

    Returns list of answer records with accuracy flag.
    """
    out_dir = Path(answers_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_clips     = standardized_captions.get("standardized_clips", [])
    final_answers = []

    async with client:
        for idx, record in enumerate(goalaware_results):
            q_id      = record["q_id"]
            out_file  = out_dir / f"{q_id}_answer.json"

            if out_file.exists() and not force:
                logger.info(f"Answer Reduce Q:{q_id} [{idx+1}/{len(goalaware_results)}] — cache hit")
                with open(out_file) as f:
                    final_answers.append(json.load(f))
                continue

            logger.reduce_op(
                f"Generating final answer for Q:{q_id} ({record['q_type']}) [{idx+1}/{len(goalaware_results)}]"
            )

            q_dict = {"text": record["question"], "options": record["options"]}
            evidence = record.get("evidence_items", [])

            # Provide relevant context captions (candidate clips + neighbours)
            best_ids    = record.get("reduced", {}).get("best_clip_ids", [])
            context_ids = set()
            for cid in best_ids:
                for offset in range(-1, 2):
                    context_ids.add(cid + offset)
            context_clips = [c for c in all_clips if c["clip_id"] in context_ids]
            # Always include full caption list for global context (truncated)
            global_ctx = all_clips[:30]

            t0 = time.time()
            try:
                resp = await client.generate_final_answer(
                    question=q_dict,
                    evidence_items=evidence,
                    context_captions=context_clips or global_ctx,
                )
                ans_data = resp["result"]

                predicted  = ans_data.get("answer", "A").strip().upper()
                # Guard: must be A/B/C/D
                if predicted not in {"A", "B", "C", "D"}:
                    predicted = "A"

                is_correct = predicted == record["answer"]
                confidence = float(ans_data.get("confidence", 0.5))

                answer_record = {
                    "q_id":            q_id,
                    "q_type":          record["q_type"],
                    "question":        record["question"],
                    "options":         record["options"],
                    "ground_truth":    record["answer"],
                    "predicted":       predicted,
                    "correct":         is_correct,
                    "justification":   ans_data.get("justification", ""),
                    "confidence":      confidence,
                    "evidence_quality":ans_data.get("evidence_quality", "unknown"),
                    "latency_sec":     time.time() - t0,
                }

                with open(out_file, "w") as f:
                    json.dump(answer_record, f, indent=2)

                final_answers.append(answer_record)
                logger.answer(q_id, predicted, is_correct, confidence)

            except Exception as e:
                logger.error(f"Answer reduce Q:{q_id} failed: {e}")
                answer_record = {
                    "q_id":         q_id,
                    "q_type":       record["q_type"],
                    "question":     record["question"],
                    "options":      record["options"],
                    "ground_truth": record["answer"],
                    "predicted":    "A",
                    "correct":      record["answer"] == "A",
                    "justification":"Generation failed",
                    "confidence":   0.0,
                    "evidence_quality": "none",
                    "error":        str(e),
                    "latency_sec":  time.time() - t0,
                }
                with open(out_file, "w") as f:
                    json.dump(answer_record, f, indent=2)
                final_answers.append(answer_record)

    # Save combined answers file
    combined_path = out_dir / "final_answers.json"
    with open(combined_path, "w") as f:
        json.dump(final_answers, f, indent=2)

    correct = sum(1 for a in final_answers if a["correct"])
    logger.ok(
        f"Answer generation complete: {correct}/{len(final_answers)} correct "
        f"({correct/len(final_answers):.1%})"
    )
    return final_answers
