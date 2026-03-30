"""Stage 1 Captioning — Map step.

Each clip is sent to VLM. Work is distributed:
  master  → clips 0 … N//2-1
  worker1 → clips N//2 … N-1  (via SSH / Hadoop Streaming)
"""

import asyncio
import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient
from core.frame_extractor import get_segment_frames


async def run_caption_map(
    clips: list[dict],
    client: OllamaClient,
    captions_raw_dir: str,
    max_frames_per_call: int = 16,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    out_dir = Path(captions_raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    async with client:
        await client.warmup()

        for idx, clip in enumerate(clips):
            clip_results = await _process_single_clip_recursive(
                clip=clip,
                client=client,
                out_dir=out_dir,
                max_frames_per_call=max_frames_per_call,
                node_name=node_name,
                force=force,
                depth=0,
                idx_info=f"{idx+1}/{len(clips)}"
            )
            results.extend(clip_results)

    return results


async def _process_single_clip_recursive(
    clip: dict,
    client: OllamaClient,
    out_dir: Path,
    max_frames_per_call: int,
    node_name: str,
    force: bool,
    depth: int = 0,
    idx_info: str = ""
) -> list[dict]:
    """Helper to process a clip with recursive split-on-failure logic."""
    cid = clip["clip_id"]
    # For nested clips, we create a sub-ID: e.g. 5 -> 5.1, 5.2
    part_info = f"_p{clip.get('part', 0)}" if clip.get('part', 0) > 0 else ""
    display_id = f"{cid}" if depth == 0 else f"{cid}.{depth}{part_info}"
    out_file = out_dir / f"clip_{cid:03d}{'' if depth == 0 else f'_d{depth}{part_info}'}.json"

    # Cache check (only for top-level clips to keep it simple, or unique paths)
    if out_file.exists() and not force:
        with open(out_file) as f:
            data = json.load(f)
            # If it was a split record, it might be a list or we might have multiple files
            if isinstance(data, list): return data
            return [data]

    # Attempt VLM call with retries
    retry_limit = 3
    last_err = None

    for attempt in range(1, retry_limit + 1):
        try:
            logger.map_op(
                node_name,
                f"Captioning clip {display_id} (Attempt {attempt}) "
                f"[{idx_info}] {len(clip['frames'])} frames",
            )

            # Subsample frames
            frames = clip["frames"]
            if len(frames) > max_frames_per_call:
                if max_frames_per_call == 1:
                    frames = [frames[len(frames) // 2]]
                else:
                    step = len(frames) / max_frames_per_call
                    frames = [frames[int(i * step)] for i in range(max_frames_per_call)]

            t0 = time.time()
            resp = await client.caption_clip(
                clip_id=cid,
                start=clip["start"],
                end=clip["end"],
                frame_paths=frames,
            )
            caption = resp["result"]
            latency = time.time() - t0

            # Enrich result
            caption["clip_id"] = cid
            caption["start"] = clip["start"]
            caption["end"] = clip["end"]
            caption["frame_dir"] = clip["frame_dir"]
            caption["vlm_latency"] = latency
            caption["recursive_depth"] = depth
            caption["part"] = clip.get("part", 0)

            with open(out_file, "w") as f:
                json.dump(caption, f, indent=2)

            logger.ok(f"[{node_name}] Clip {display_id} captioned successfully.")
            return [caption]

        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            logger.warn(f"[{node_name}] Clip {display_id} parse error on attempt {attempt}: {e}")
            if attempt < retry_limit:
                await asyncio.sleep(1) # mini backoff
        except Exception as e:
            # Non-parse errors (network etc) handled by OllamaClient retry, but if it hits here, it's fatal for this attempt
            last_err = e
            logger.error(f"[{node_name}] Clip {display_id} fatal error: {e}")
            break

    # If we reached here, all retries failed or fatal error occurred.
    # Recursion check: can we split? (Max depth 2: 10s -> 5s -> 2.5s)
    if depth < 2 and len(clip["frames"]) >= 2:
        logger.info(f"[{node_name}] !!! DENSE SCENE DETECTED at clip {display_id} !!! Splitting workload.")
        if client.metrics:
            client.metrics.dense_scene_splits += 1

        # Split frames into two halves
        mid = len(clip["frames"]) // 2
        mid_time = (clip["start"] + clip["end"]) / 2

        sub_a = {
            "clip_id": cid,
            "start": clip["start"],
            "end": mid_time,
            "frames": clip["frames"][:mid],
            "frame_dir": clip["frame_dir"],
            "part": 1
        }
        sub_b = {
            "clip_id": cid,
            "start": mid_time,
            "end": clip["end"],
            "frames": clip["frames"][mid:],
            "frame_dir": clip["frame_dir"],
            "part": 2
        }

        # Recursive calls
        res_a = await _process_single_clip_recursive(sub_a, client, out_dir, max_frames_per_call, node_name, force, depth + 1, idx_info)
        res_b = await _process_single_clip_recursive(sub_b, client, out_dir, max_frames_per_call, node_name, force, depth + 1, idx_info)
        
        combined = res_a + res_b
        # Save a summary file for this clip ID if needed, or rely on individual sub-files
        return combined

    # Final failure
    logger.error(f"[{node_name}] Clip {display_id} failed after split/recursion limit. Returning placeholder.")
    placeholder = {
        "clip_id": cid,
        "start": clip["start"],
        "end": clip["end"],
        "clip_summary": f"[Clip {display_id}: FAILED after recursive split]",
        "error": str(last_err),
        "recursive_depth": depth
    }
    with open(out_file, "w") as f:
        json.dump(placeholder, f, indent=2)
    return [placeholder]
