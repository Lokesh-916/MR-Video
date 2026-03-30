"""Stage 2 Intention Analysis — Reduce step.

Aggregates segment-level relevance analyses into the top candidate
clip IDs and a purposeful visual query for Stage 3.
"""

import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient


async def run_intention_reduce(
    intention_records: list[dict],
    client: OllamaClient,
    intentions_dir: str,
    top_k: int = 3,
    force: bool = False,
) -> list[dict]:
    """
    Reduce function: for each question's segment analyses,
    call LLM to synthesise the best candidate clips and purposeful query.

    Returns list of reduced intention results.
    """
    out_dir = Path(intentions_dir)
    results = []

    async with client:
        for record in intention_records:
            q_id     = record["q_id"]
            out_file = out_dir / f"{q_id}_reduced.json"

            if out_file.exists() and not force:
                logger.info(f"Intention Reduce Q:{q_id} — cache hit")
                with open(out_file) as f:
                    results.append(json.load(f))
                continue

            logger.reduce_op(
                f"Q:{q_id} — aggregating {len(record['segment_analyses'])} segment analyses"
            )

            # Shortcut: if only one segment, skip LLM call — just aggregate directly
            seg_analyses = record["segment_analyses"]
            if not seg_analyses:
                logger.warn(f"Q:{q_id} — no segment analyses, using all clips as candidates")
                reduced = {
                    "best_clip_ids":        list(range(min(top_k, 30))),
                    "global_reasoning":     "No segment analysis available",
                    "key_subjects_to_verify": [],
                    "purposeful_query":     f"Find evidence to answer: {record['question']}",
                }
            else:
                t0 = time.time()
                q_dict = {
                    "text":    record["question"],
                    "options": record["options"],
                }
                try:
                    resp = await client.reduce_intention(q_dict, seg_analyses)
                    reduced = resp["result"]
                    # Clamp best_clip_ids to top_k
                    reduced["best_clip_ids"] = reduced.get("best_clip_ids", [])[:top_k]
                    logger.ok(
                        f"Q:{q_id} reduced → clips {reduced['best_clip_ids']} "
                        f"({time.time()-t0:.1f}s)"
                    )
                except Exception as e:
                    logger.error(f"Q:{q_id} intention reduce failed: {e}")
                    # Fallback: pick top-scoring clips from segment analyses
                    all_candidates = []
                    for sa in seg_analyses:
                        score = sa.get("relevance_score", 0)
                        for cid in sa.get("candidate_clip_ids", []):
                            all_candidates.append((score, cid))
                    all_candidates.sort(reverse=True)
                    best_clips = list(dict.fromkeys(c for _, c in all_candidates))[:top_k]
                    reduced = {
                        "best_clip_ids":         best_clips,
                        "global_reasoning":      "Fallback: picked highest-relevance segments",
                        "key_subjects_to_verify": [],
                        "purposeful_query":      f"Find evidence to answer: {record['question']}",
                    }

            full_record = {**record, "reduced": reduced}
            with open(out_file, "w") as f:
                json.dump(full_record, f, indent=2)

            results.append(full_record)

    return results
