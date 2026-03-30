"""
Frame extractor using ffmpeg.
Extracts clips and frames for all pipeline stages.
"""

import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Optional

from core import logger


def _run_ffmpeg(cmd: list[str], desc: str = "") -> bool:
    """Run ffmpeg subprocess, return True on success."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120
        )
        if result.returncode != 0:
            logger.warn(f"ffmpeg error ({desc}): {result.stderr[-200:]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"ffmpeg timeout: {desc}")
        return False


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def extract_clips(
    video_path: str,
    output_dir: str,
    clip_duration: float = 10.0,
    fps: float = 2.0,
    force: bool = False,
) -> list[dict]:
    """
    Split video into fixed-duration clips and extract frames.

    Returns list of:
      {"clip_id": int, "start": float, "end": float,
       "frames": [path, ...], "frame_dir": str}
    """
    video_path = str(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    duration = get_video_duration(video_path)
    n_clips = int(duration / clip_duration) + (1 if duration % clip_duration > 1 else 0)

    logger.info(
        f"Video duration: {duration:.1f}s → {n_clips} clips of {clip_duration}s at {fps} fps"
    )

    clips = []
    t0 = time.time()

    for i in range(n_clips):
        start = i * clip_duration
        end   = min(start + clip_duration, duration)
        clip_dir = out / f"clip_{i:03d}"
        clip_dir.mkdir(exist_ok=True)

        # Skip if already extracted and not forced
        existing = sorted(clip_dir.glob("frame_*.jpg"))
        if existing and not force:
            clips.append({
                "clip_id":   i,
                "start":     start,
                "end":       end,
                "frames":    [str(p) for p in existing],
                "frame_dir": str(clip_dir),
            })
            continue

        logger.map_op(
            "master",
            f"Extracting clip {i+1}/{n_clips} ({start:.0f}s–{end:.0f}s) → {clip_dir.name}",
        )

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", video_path,
            "-t", str(end - start),
            "-vf", f"fps={fps}",
            "-q:v", "2",
            str(clip_dir / "frame_%04d.jpg"),
        ]
        ok = _run_ffmpeg(cmd, f"clip_{i:03d}")
        frames = sorted(clip_dir.glob("frame_*.jpg"))

        if not ok or not frames:
            logger.warn(f"No frames extracted for clip {i}")
            continue

        clips.append({
            "clip_id":   i,
            "start":     start,
            "end":       end,
            "frames":    [str(p) for p in frames],
            "frame_dir": str(clip_dir),
        })

    elapsed = time.time() - t0
    logger.ok(
        f"Frame extraction done: {len(clips)} clips, "
        f"{sum(len(c['frames']) for c in clips)} total frames in {elapsed:.1f}s"
    )
    return clips


def get_segment_frames(
    clips: list[dict],
    start_clip: int,
    end_clip: int,
    max_frames: int = 16,
) -> list[str]:
    """
    Pick evenly-spaced frames from a range of clips.
    Used for goal-aware analysis (dense sampling of candidate clips).
    """
    all_frames = []
    for c in clips:
        if start_clip <= c["clip_id"] <= end_clip:
            all_frames.extend(c["frames"])

    if not all_frames:
        return []

    if len(all_frames) <= max_frames:
        return all_frames

    # Evenly subsample
    step = len(all_frames) / max_frames
    return [all_frames[int(i * step)] for i in range(max_frames)]


def get_middle_frames(clips: list[dict], clip_ids: list[int]) -> list[str]:
    """Return the middle frame of each specified clip (for context)."""
    frames = []
    clip_map = {c["clip_id"]: c for c in clips}
    for cid in clip_ids:
        c = clip_map.get(cid)
        if c and c["frames"]:
            mid = c["frames"][len(c["frames"]) // 2]
            frames.append(mid)
    return frames
