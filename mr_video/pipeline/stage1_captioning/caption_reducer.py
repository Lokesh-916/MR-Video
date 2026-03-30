"""Stage 1 Captioning — Reduce step.

Aggregates all per-clip captions, calls LLM to standardise
character names across the full video, then saves the final
standardised captions JSON.
"""

import json
from pathlib import Path

from core import logger
from core.ollama_client import OllamaClient


async def run_caption_reduce(
    raw_captions_dir: str,
    client: OllamaClient,
    output_path: str,
    force: bool = False,
) -> dict:
    """
    Reduce function: collect all clip captions → LLM standardises character names.

    Returns standardised_data dict with:
      character_roster, standardized_clips (sorted by clip_id)
    """
    output_path = Path(output_path)

    if output_path.exists() and not force:
        logger.info("Stage 1 Reduce — cache hit, loading standardised captions")
        with open(output_path) as f:
            return json.load(f)

    # Collect all raw captions
    raw_dir = Path(raw_captions_dir)
    caption_files = sorted(raw_dir.glob("clip_*.json"))

    if not caption_files:
        raise FileNotFoundError(f"No caption files found in {raw_captions_dir}")

    all_captions = []
    for fp in caption_files:
        with open(fp) as f:
            all_captions.append(json.load(f))

    # Filter out abandoned parent clips if sub-clips exist
    # If clip_005.json exists but clip_005_d1.json also exists, 
    # and clip_005.json contains "FAILED", we skip it.
    final_captions = []
    by_id_depth = {(c["clip_id"], c.get("recursive_depth", 0)): c for c in all_captions}
    
    for c in all_captions:
        cid = c["clip_id"]
        depth = c.get("recursive_depth", 0)
        # If this is a depth-0 clip that failed and has depth > 0 counterparts, skip it
        if depth == 0 and "FAILED" in c.get("clip_summary", ""):
            if any(other_depth > 0 for (other_id, other_depth) in by_id_depth if other_id == cid):
                continue
        final_captions.append(c)

    # Sort by start timestamp (critical for sub-clips)
    final_captions.sort(key=lambda x: x.get("start", 0))

    logger.reduce_op(
        f"Collected {len(final_captions)} captions (including sub-clips) — sending to LLM"
    )

    # Compact input for LLM
    compact = []
    for c in final_captions:
        # Use a unique ID for the LLM call to map back correctly
        uid = f"{c['clip_id']}_{c.get('start', 0)}"
        compact.append({
            "uid":          uid,
            "clip_id":      c["clip_id"],
            "time_range":   c.get("time_range", f"{c.get('start',0):.1f}s-{c.get('end',0):.1f}s"),
            "clip_summary": c.get("clip_summary", ""),
            "characters":   c.get("characters", []),
            "on_screen_text": c.get("on_screen_text", []),
        })

    async with client:
        resp = await client.standardize_characters(compact)

    std_data = resp["result"]

    # Merge raw captions back in using the unique ID
    raw_by_uid = {f"{c['clip_id']}_{c.get('start', 0)}": c for c in final_captions}
    std_clips  = std_data.get("standardized_clips", [])

    enriched_clips = []
    for sc in std_clips:
        uid  = sc.get("uid") or f"{sc['clip_id']}_{sc.get('start', 0)}"
        base = raw_by_uid.get(uid, {})
        enriched_clips.append({**base, **sc})

    # Add any missing clips
    seen_uids = {f"{sc['clip_id']}_{sc.get('start', 0)}" for sc in enriched_clips}
    for c in final_captions:
        uid = f"{c['clip_id']}_{c.get('start', 0)}"
        if uid not in seen_uids:
            enriched_clips.append(c)

    enriched_clips.sort(key=lambda x: x.get("start", 0))
    std_data["standardized_clips"] = enriched_clips

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(std_data, f, indent=2)

    logger.ok(
        f"Stage 1 Reduce done — {std_data.get('total_unique_characters', '?')} unique characters, "
        f"{len(enriched_clips)} clips standardised → {output_path}"
    )
    return std_data
