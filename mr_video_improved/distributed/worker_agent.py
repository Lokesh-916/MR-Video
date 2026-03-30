#!/usr/bin/env python3
"""
Worker agent — runs on worker1 via SSH.

Usage (called by cluster.py via SSH):
    echo '<json_payload>' | python3 worker_agent.py --stage caption
    echo '<json_payload>' | python3 worker_agent.py --stage intention
    echo '<json_payload>' | python3 worker_agent.py --stage goalaware

Reads payload JSON from stdin.
Outputs results JSON to stdout.
All logging goes to stderr (so master can display it separately).
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Ensure imports work from project root dir (one level up from distributed/)
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from core.ollama_client import OllamaClient
from core.metrics_tracker import MetricsTracker
from core import logger
from core.frame_extractor import extract_clips

# ── Redirect rich logger to stderr so stdout stays clean JSON ────────────────
import core.logger as _logger_mod
from rich.console import Console
_logger_mod.console = Console(stderr=True, highlight=False)


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def make_client(cfg: dict, is_worker: bool, metrics) -> OllamaClient:
    node_cfg = cfg["cluster"]["worker1"] if is_worker else cfg["cluster"]["master"]
    return OllamaClient(
        base_url    = "http://localhost:11434",  # always local on worker
        vlm_model   = cfg["models"]["worker_vlm"],
        llm_model   = cfg["models"]["worker_llm"],
        temperature = cfg["models"]["temperature"],
        num_ctx     = cfg["models"]["num_ctx"],
        num_predict = cfg["models"]["num_predict"],
        num_gpu     = cfg["models"]["num_gpu"],
        metrics_tracker=metrics,
    )


# ── Stage handlers ───────────────────────────────────────────────────────────

async def handle_caption(payload: dict, cfg: dict) -> list:
    """
    payload: {"clips_meta": [...], "config": {...}}
    clips_meta: each item has clip_id, start, end
    Worker extracts its own frames from the local video copy.
    """
    from pipeline.stage1_captioning.caption_mapper import run_caption_map

    clips_meta = payload["clips_meta"]
    data_cfg   = cfg["output"]
    video_path = os.path.expanduser(cfg["video"]["worker_path"])

    force      = payload.get("force", False)

    # Extract frames locally for worker's assigned clips
    frames_dir = data_cfg["frames_dir"].replace(
        cfg["cluster"]["master"]["home_dir"],
        os.path.expanduser("~")
    )
    worker_clips = extract_clips(
        video_path  = video_path,
        output_dir  = frames_dir,
        clip_duration = cfg["video"]["clip_duration_sec"],
        fps         = cfg["video"]["caption_fps"],
        force       = False, # Ignore force on frames so we don't spam disk extracts
    )
    # Filter to only our assigned clip IDs
    assigned_ids = {c["clip_id"] for c in clips_meta}
    my_clips     = [c for c in worker_clips if c["clip_id"] in assigned_ids]

    captions_dir = data_cfg["captions_dir"].replace(
        cfg["cluster"]["master"]["home_dir"],
        os.path.expanduser("~")
    )
    raw_dir = captions_dir + "/raw"

    metrics = MetricsTracker(metrics_dir=data_cfg["metrics_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~")))
    client  = make_client(cfg, is_worker=True, metrics=metrics)

    results = await run_caption_map(
        clips              = my_clips,
        client             = client,
        captions_raw_dir   = raw_dir,
        max_frames_per_call= cfg["pipeline"]["max_frames_per_vlm_call"],
        node_name          = "worker1",
        force              = force,
    )
    return results, metrics


async def handle_intention(payload: dict, cfg: dict) -> list:
    from pipeline.stage2_intention.intention_mapper import run_intention_map
    from pipeline.stage2_intention.intention_reducer import run_intention_reduce

    questions   = payload["questions"]
    std_caps    = payload["standardized_captions"]
    data_cfg    = cfg["output"]

    force       = payload.get("force", False)

    intentions_dir = data_cfg["intentions_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~"))

    metrics = MetricsTracker(metrics_dir=data_cfg["metrics_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~")))
    client  = make_client(cfg, is_worker=True, metrics=metrics)

    # Map
    mapped = await run_intention_map(
        questions=questions,
        standardized_captions=std_caps,
        client=client,
        intentions_dir=intentions_dir,
        scenes_per_segment=cfg["pipeline"]["scenes_per_segment"],
        node_name="worker1",
        force=force,
    )
    # Reduce (each node reduces its own questions)
    client2 = make_client(cfg, is_worker=True, metrics=metrics)
    reduced = await run_intention_reduce(
        intention_records=mapped,
        client=client2,
        intentions_dir=intentions_dir,
        top_k=cfg["pipeline"]["top_k_scenes"],
        force=force,
    )
    return reduced, metrics


async def handle_goalaware(payload: dict, cfg: dict) -> list:
    from pipeline.stage3_goalaware.goalaware_mapper import run_goalaware_map
    from pipeline.stage3_goalaware.answer_reducer import run_answer_reduce

    intention_results  = payload["intention_results"]
    std_caps           = payload["standardized_captions"]
    all_clips          = payload["all_clips"]
    data_cfg           = cfg["output"]
    master_home        = cfg["cluster"]["master"]["home_dir"]
    local_home         = os.path.expanduser("~")

    # Path translation for all clips (frames)
    for clip in all_clips:
        if "frames" in clip:
            clip["frames"] = [f.replace(master_home, local_home) for f in clip["frames"]]

    force              = payload.get("force", False)

    goalaware_dir = data_cfg["goalaware_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~"))
    answers_dir   = data_cfg["answers_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~"))

    metrics = MetricsTracker(metrics_dir=data_cfg["metrics_dir"].replace(
        cfg["cluster"]["master"]["home_dir"], os.path.expanduser("~")))
    client  = make_client(cfg, is_worker=True, metrics=metrics)

    mapped = await run_goalaware_map(
        intention_results  = intention_results,
        all_clips          = all_clips,
        client             = client,
        goalaware_dir      = goalaware_dir,
        max_frames_per_call= cfg["pipeline"]["max_frames_per_vlm_call"],
        node_name          = "worker1",
        force              = force,
    )
    client2 = make_client(cfg, is_worker=True, metrics=metrics)
    answers = await run_answer_reduce(
        goalaware_results      = mapped,
        standardized_captions  = std_caps,
        client                 = client2,
        answers_dir            = answers_dir,
        force                  = force,
    )
    return answers, metrics


# ── Main ─────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",   required=True, choices=["caption", "intention", "goalaware"])
    parser.add_argument("--config",  default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    payload = json.loads(sys.stdin.read())

    # Dynamically overlay directory routing overrides if present to match the master's isolated map paths
    if "config" in payload:
        if "output" in payload["config"]:
            cfg["output"].update(payload["config"]["output"])
        if "video" in payload["config"]:
            cfg["video"].update(payload["config"]["video"])

    if args.stage == "caption":
        results, metrics = await handle_caption(payload, cfg)
    elif args.stage == "intention":
        results, metrics = await handle_intention(payload, cfg)
    elif args.stage == "goalaware":
        results, metrics = await handle_goalaware(payload, cfg)
    else:
        sys.exit(f"Unknown stage: {args.stage}")

    # Output JSON to stdout containing both payload answers and local node performance telemetry
    final_output = {
        "results": results,
        "metrics": metrics.to_dict()
    }
    print(json.dumps(final_output, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
