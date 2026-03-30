"""Stage 1 Captioning — Map step.

Each clip is sent to VLM. Work is distributed:
  master  → clips 0 … N//2-1
  worker1 → clips N//2 … N-1  (via SSH / Hadoop Streaming)

Includes "Recursive Map Expansion" (Self-Healing) for dense/complex scenes.
"""

import asyncio
import json
import time
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient
from core.frame_extractor import get_segment_frames


async def _process_single_clip_recursive(
    clip: dict,
    client: OllamaClient,
    out_dir: Path,
    depth: int = 0,
    part: int = 1,
    max_frames_per_call: int = 1,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    """
    Process a single clip with VLM. If it fails (JSON error), split it and retry.
    """
    cid = clip["clip_id"]
    # Handle recursive naming: clip_001.json, clip_001_d1_p1.json, etc.
    suffix = f"_d{depth}_p{part}" if depth > 0 else ""
    out_file = out_dir / f"clip_{cid:03d}{suffix}.json"

    # Cache check
    if out_file.exists() and not force:
        try:
            with open(out_file) as f:
                return [json.load(f)]
        except: pass

    # Prepare frames for this sub-clip
    duration = clip["end"] - clip["start"]
    # We use middle frames or subsampled frames based on max_frames_per_call
    frames = clip["frames"]
    if len(frames) > max_frames_per_call:
        if max_frames_per_call == 1:
            frames = [frames[len(frames) // 2]]
        else:
            step = len(frames) / max_frames_per_call
            frames = [frames[int(i * step)] for i in range(max_frames_per_call)]

    t0 = time.time()
    try:
        resp = await client.caption_clip(
            clip_id=cid,
            start=clip["start"],
            end=clip["end"],
            frame_paths=frames,
        )
        caption = resp["result"]
        # Basic metadata
        caption["clip_id"] = cid
        caption["start"]   = clip["start"]
        caption["end"]     = clip["end"]
        caption["depth"]   = depth
        caption["part"]    = part
        caption["vlm_latency"] = time.time() - t0

        with open(out_file, "w") as f:
            json.dump(caption, f, indent=2)
        
        logger.ok(f"[{node_name}] Clip {cid}{suffix} captioned ({time.time()-t0:.1f}s)")
        return [caption]

    except Exception as e:
        # SELF-HEALING: If depth < 2 and duration > 2s, split it!
        if depth < 2 and duration > 2.0:
            logger.warn(f"[{node_name}] Clip {cid}{suffix} FAILED (Dense scene?). Splitting depth {depth} -> {depth+1}")
            if client.metrics:
                client.metrics.dense_scene_splits += 1
            
            mid = clip["start"] + (duration / 2)
            # Split frames
            f1 = [f for f in clip["frames"] if clip["start"] <= float(Path(f).stem.split('_f')[0].split('_')[1])/2 <= mid] 
            # Note: frame path parsing is fragile, better to just slice the list
            split_idx = len(clip["frames"]) // 2
            
            c1 = {**clip, "end": mid, "frames": clip["frames"][:split_idx]}
            c2 = {**clip, "start": mid, "frames": clip["frames"][split_idx:]}
            
            res1 = await _process_single_clip_recursive(c1, client, out_dir, depth+1, 1, max_frames_per_call, node_name, force)
            res2 = await _process_single_clip_recursive(c2, client, out_dir, depth+1, 2, max_frames_per_call, node_name, force)
            return res1 + res2
        else:
            logger.error(f"[{node_name}] Clip {cid}{suffix} FAILED at max depth: {e}")
            placeholder = {
                "clip_id": cid, "start": clip["start"], "end": clip["end"],
                "depth": depth, "part": part,
                "clip_summary": f"[FAILED: {e}]", "on_screen_text": [], "characters": [], "error": str(e)
            }
            with open(out_file, "w") as f:
                json.dump(placeholder, f, indent=2)
            return [placeholder]


async def run_caption_map(
    clips: list[dict],
    client: OllamaClient,
    captions_raw_dir: str,
    max_frames_per_call: int = 1,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    """
    Map function with Self-Healing recursion.
    """
    out_dir = Path(captions_raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    async with client:
        await client.warmup()
        for idx, clip in enumerate(clips):
            logger.map_op(node_name, f"Processing clip {clip['clip_id']} [{idx+1}/{len(clips)}]")
            clip_results = await _process_single_clip_recursive(
                clip, client, out_dir, 0, 1, max_frames_per_call, node_name, force
            )
            results.extend(clip_results)

    return results
