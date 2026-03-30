"""Stage 3 Goal-Aware Analysis — Map step.

Dense VLM queries on candidate clips identified by Stage 2.
"""

import asyncio
import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient
from core.frame_extractor import get_segment_frames, get_middle_frames


async def run_goalaware_map(
    intention_results: list[dict],
    all_clips: list[dict],
    client: OllamaClient,
    goalaware_dir: str,
    max_frames_per_call: int = 16,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    """
    Map function: dense VLM analysis of candidate clips per question.
    Also adds global context frames from non-candidate segments.

    Returns list of goal-aware records (one per question).
    """
    out_dir = Path(goalaware_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_map = {c["clip_id"]: c for c in all_clips}
    results  = []

    async with client:
        for idx, record in enumerate(intention_results):
            q_id     = record["q_id"]
            out_file = out_dir / f"{q_id}_goalaware.json"

            if out_file.exists() and not force:
                logger.info(f"[{node_name}] Q:{q_id} goal-aware [{idx+1}/{len(intention_results)}] — cache hit")
                with open(out_file) as f:
                    results.append(json.load(f))
                continue

            reduced          = record.get("reduced", {})
            best_clip_ids    = reduced.get("best_clip_ids", [])
            purposeful_query = reduced.get("purposeful_query",
                                           f"Find evidence for: {record['question']}")

            logger.map_op(
                node_name,
                f"Goal-Aware Q:{q_id} [{idx+1}/{len(intention_results)}] — dense analysis of clips {best_clip_ids}",
            )

            q_dict = {"text": record["question"], "options": record["options"]}
            evidence_items = []

            t0 = time.time()
            for cid in best_clip_ids:
                clip = clip_map.get(cid)
                if not clip:
                    logger.warn(f"[{node_name}] Clip {cid} not found — skipping")
                    continue

                # Dense: all frames in this clip (up to max_frames_per_call)
                frames = clip["frames"]
                if len(frames) > max_frames_per_call:
                    if max_frames_per_call == 1:
                        frames = [frames[len(frames) // 2]]
                    else:
                        step   = len(frames) / max_frames_per_call
                        frames = [frames[int(i * step)] for i in range(max_frames_per_call)]

                logger.info(
                    f"  [{node_name}] Q:{q_id} Scene clip {cid} "
                    f"({clip.get('start',0):.0f}s–{clip.get('end',0):.0f}s) "
                    f"→ {len(frames)} frames"
                )

                try:
                    resp = await client.goal_aware_analysis(
                        question=q_dict,
                        purposeful_query=purposeful_query,
                        frame_paths=frames,
                    )
                    ev = resp["result"]
                    ev["clip_id"] = cid
                    evidence_items.append(ev)

                    logger.info(
                        f"  [{node_name}] Clip {cid}: "
                        f"found={ev.get('evidence_found')}, "
                        f"supports={ev.get('supports_option')}, "
                        f"conf={ev.get('confidence', 0):.2f}"
                    )
                except Exception as e:
                    logger.error(f"[{node_name}] Goal-aware clip {cid} failed: {e}")
                    evidence_items.append({
                        "clip_id":           cid,
                        "evidence_found":    False,
                        "evidence_description": f"Analysis failed: {e}",
                        "on_screen_text":    [],
                        "relevant_visual_details": [],
                        "supports_option":   None,
                        "confidence":        0.0,
                    })

            goalaware_record = {
                **record,
                "evidence_items":    evidence_items,
                "latency_sec_stage3": time.time() - t0,
                "node_stage3":        node_name,
            }

            with open(out_file, "w") as f:
                json.dump(goalaware_record, f, indent=2)

            results.append(goalaware_record)
            found = sum(1 for e in evidence_items if e.get("evidence_found"))
            logger.ok(
                f"[{node_name}] Q:{q_id} goal-aware done — "
                f"{found}/{len(evidence_items)} clips with evidence "
                f"({time.time()-t0:.1f}s)"
            )

    return results
