"""Stage 2 Intention Analysis — Map step.

For each question, analyse video segments to find relevant clips.
Distributed: master handles half the questions, worker1 the rest.
"""

import asyncio
import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient


async def run_intention_map(
    questions: list[dict],
    standardized_captions: dict,
    client: OllamaClient,
    intentions_dir: str,
    scenes_per_segment: int = 32,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    """
    Map function: for each question, analyse all segments to find
    which clips are relevant and why.

    Returns list of intention results (one per question).
    """
    out_dir = Path(intentions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_clips = standardized_captions.get("standardized_clips", [])
    results   = []

    async with client:
        for idx, q in enumerate(questions):
            q_id     = q["id"]
            out_file = out_dir / f"{q_id}_intention.json"

            if out_file.exists() and not force:
                logger.info(f"[{node_name}] Q:{q_id} intention [{idx+1}/{len(questions)}] — cache hit")
                with open(out_file) as f:
                    results.append(json.load(f))
                continue

            logger.map_op(
                node_name,
                f"Intention Map Q:{q_id} ({q['type']}) [{idx+1}/{len(questions)}] — scanning {len(all_clips)} clips",
            )

            # Group clips into segments of scenes_per_segment
            segments = [
                all_clips[i: i + scenes_per_segment]
                for i in range(0, len(all_clips), scenes_per_segment)
            ]

            t0              = time.time()
            seg_analyses    = []

            for seg_idx, segment in enumerate(segments):
                if not segment:
                    continue
                seg_start = segment[0].get("start", 0)
                seg_end   = segment[-1].get("end", 0)

                try:
                    resp = await client.analyze_intention(
                        question=q,
                        segment_captions=segment,
                        seg_start=seg_start,
                        seg_end=seg_end,
                    )
                    analysis = resp["result"]
                    analysis["segment_idx"] = seg_idx
                    analysis["clip_ids_in_segment"] = [c["clip_id"] for c in segment]
                    seg_analyses.append(analysis)

                    logger.info(
                        f"  [{node_name}] Seg {seg_idx}: "
                        f"relevance={analysis.get('relevance_score', 0):.2f}, "
                        f"candidates={analysis.get('candidate_clip_ids', [])}"
                    )
                except Exception as e:
                    logger.warn(f"[{node_name}] Seg {seg_idx} intention failed: {e}")

            intention_record = {
                "q_id":              q_id,
                "q_type":            q["type"],
                "question":          q["text"],
                "options":           q["options"],
                "answer":            q["answer"],
                "segment_analyses":  seg_analyses,
                "latency_sec":       time.time() - t0,
                "node":              node_name,
            }

            with open(out_file, "w") as f:
                json.dump(intention_record, f, indent=2)

            results.append(intention_record)
            logger.ok(
                f"[{node_name}] Q:{q_id} intention mapped "
                f"({time.time()-t0:.1f}s, {len(seg_analyses)} segments)"
            )

    return results
