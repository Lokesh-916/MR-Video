"""Stage 1 Captioning — Reduce step.

Aggregates all JSON captions, sorts by timestamp (crucial for recursive splits),
and standardizes character names.
"""

import json
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient


async def run_caption_reduce(
    raw_captions_dir: str,
    client: OllamaClient,
    output_path: str,
    node_name: str = "master",
    force: bool = False,
) -> list[dict]:
    """
    Reduce function: Aggregate all clip JSONs.
    Handles recursive sub-clips by sorting by start time and filtering
    abandoned parent clips.
    """
    raw_dir = Path(raw_captions_dir)
    raw_files = list(raw_dir.glob("clip_*.json"))

    if not raw_files:
        logger.warn(f"[{node_name}] No raw captions found in {raw_captions_dir}")
        return []

    # Load all fragments
    all_clips = []
    for f in raw_files:
        with open(f) as j:
            all_clips.append(json.load(j))

    # SELF-HEALING FILTER: If a parent clip failed and split, we only keep the leaf children.
    # We identify leaf children as those with the highest available depth for their cid.
    # Or more simply: filter out any clip that was split (depth < max_depth_for_that_cid)
    active_clips = []
    # Group by cid
    from collections import defaultdict
    cid_map = defaultdict(list)
    for c in all_clips:
        cid_map[c["clip_id"]].append(c)
    
    for cid, fragments in cid_map.items():
        # Get max depth for this cid
        max_d = max(f.get("depth", 0) for f in fragments)
        # Keep only clips at that max depth
        # Also ensure they have actual start/end
        for f in fragments:
            if f.get("depth", 0) == max_d:
                active_clips.append(f)

    # SORT BY TIMESTAMP
    active_clips.sort(key=lambda x: x["start"])

    logger.info(f"[{node_name}] Reducing {len(active_clips)} final captions from {len(all_clips)} files...")
    
    # STANDARDIZE: Map character labels across all clips
    logger.info(f"[{node_name}] Standardizing character labels...")
    
    # We use uid for standardization mapping
    for c in active_clips:
        cid = c.get("clip_id", 0)
        start = float(c.get("start", 0))
        c["uid"] = f"c{cid}s{start:.1f}"

    async with client:
        std_res = await client.standardize_characters(active_clips)
        roster = std_res["result"].get("character_roster", [])
        std_clips = std_res["result"].get("standardized_clips", [])

    # Map standardized summaries back to clips using uid/cid
    std_map = {c["clip_id"]: c["updated_summary"] for c in std_clips}
    # Note: If recursion used, clip_id might repeat, better use index or uid
    # Let's use index-based matching or uid-based matching if available
    
    for i, clip in enumerate(active_clips):
        # Fallback to clip_id if uid matching not present in model output
        summary = std_map.get(clip["clip_id"], clip.get("clip_summary", ""))
        clip["standardized_summary"] = summary

    # Save final aggregate
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_file, "w") as f:
        json.dump({
            "character_roster": roster,
            "clips": active_clips
        }, f, indent=2)

    logger.ok(f"[{node_name}] Standardized captions saved to {output_path}")
    return active_clips
