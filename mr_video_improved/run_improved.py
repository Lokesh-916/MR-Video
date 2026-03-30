#!/usr/bin/env python3
"""
MR. Video V2 - Improved Orchestrator.

Executed with:
python3 run_improved.py --youtube "URL" --questions "questions.json" --baseline_metrics "path/to/baseline.json"
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import yaml

from core import logger
from core.metrics_tracker import MetricsTracker
from core.ollama_client import OllamaClient
from core.frame_extractor import extract_clips
from core.motion_filter import MotionFilter
from core.audio_processor import AudioProcessor
from distributed.cluster import ClusterManager
from llm.caption_optimizer import CaptionOptimizer
from pipeline.stage1_captioning.caption_mapper import run_caption_map
from pipeline.stage1_captioning.caption_reducer import run_caption_reduce
from pipeline.stage2_intention.intention_mapper import run_intention_map
from pipeline.stage2_intention.intention_reducer import run_intention_reduce
from pipeline.stage3_goalaware.goalaware_mapper import run_goalaware_map
from pipeline.stage3_goalaware.answer_reducer import run_answer_reduce

try:
    from evaluate.plot_comparisons import ComparisonPlotter
except ImportError:
    ComparisonPlotter = None


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_questions(questions_path: str) -> list:
    with open(questions_path) as f:
        return json.load(f)


async def main():
    parser = argparse.ArgumentParser(description="MR. Video V2 - Improved")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--youtube", default=None)
    parser.add_argument("--questions", default="../questions.json")
    parser.add_argument("--baseline_metrics", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = load_questions(args.questions)
    
    run_id = time.strftime("run_v2_%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg["output"]["data_dir"], "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    
    # Isolate run paths
    cfg["output"]["captions_dir"] = os.path.join(run_dir, "captions")
    cfg["output"]["intentions_dir"] = os.path.join(run_dir, "intentions")
    cfg["output"]["goalaware_dir"] = os.path.join(run_dir, "goal_analysis")
    cfg["output"]["answers_dir"] = os.path.join(run_dir, "answers")
    cfg["output"]["metrics_dir"] = os.path.join(run_dir, "metrics")
    cfg["output"]["plots_dir"] = os.path.join(run_dir, "plots")

    metrics = MetricsTracker(metrics_dir=cfg["output"]["metrics_dir"], run_id=run_id)
    cluster = ClusterManager(cfg)
    motion_filter = MotionFilter()
    audio_proc = AudioProcessor()
    caption_opt = CaptionOptimizer()
    
    logger.header("MR. VIDEO V2 - IMPROVED PIPELINE")

    master_client = OllamaClient(
        base_url=cfg["cluster"]["master"]["ollama_url"],
        vlm_model=cfg["models"]["master_vlm"],
        llm_model=cfg["models"]["master_llm"],
        metrics_tracker=metrics,
    )

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(0, "Stage 0: Smart Setup", "Motion Analysis & Audio Transcription")
    metrics.start_stage("stage0")

    # Download YouTube if needed
    if args.youtube:
        import subprocess
        video_dir = os.path.join(cfg["output"]["data_dir"], "videos")
        os.makedirs(video_dir, exist_ok=True)
        yt_id = yt_id = subprocess.check_output(["yt-dlp", "--get-id", args.youtube], text=True).strip()
        dest = os.path.join(video_dir, f"{yt_id}.mp4")
        if not os.path.exists(dest):
            subprocess.run(["yt-dlp", "-f", "mp4", "-o", dest, args.youtube], check=True)
        cfg["video"]["path"] = dest

    video_path = os.path.expanduser(cfg["video"]["path"])
    
    # Auto-detect project root for rsync
    project_root = str(Path(__file__).parent.absolute())
    cfg["cluster"]["master"]["project_dir"] = project_root
    
    # Concurrent Setup Tasks
    logger.info("Starting Parallel Setup Tasks: Audio & Video...")
    audio_task = asyncio.to_thread(audio_proc.process_video, video_path, os.path.join(run_dir, "audio"))
    
    # Frame Extraction (Master)
    master_clips = extract_clips(
        video_path=video_path,
        output_dir=cfg["output"]["frames_dir"],
        clip_duration=cfg["video"]["clip_duration_sec"],
        fps=cfg["video"]["caption_fps"],
        force=args.force,
    )
    
    # Sync worker1 (Code)
    cluster.sync_code_to_worker(project_root)
    cluster.sync_video_to_worker(video_path)

    transcription = await audio_task
    metrics.end_stage("stage0")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(1, "Stage 1: Optimized Captioning", "MapReduce + Deduplication")
    metrics.start_stage("stage1")
    
    master_work, worker_work = cluster.split_clips(master_clips)
    
    worker_payload = {
        "clips_meta": [{"clip_id": c["clip_id"], "start": c["start"], "end": c["end"]} for c in worker_work],
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force
    }
    
    master_run = run_caption_map(
        clips=master_work,
        client=master_client,
        captions_raw_dir=cfg["output"]["captions_dir"] + "/raw",
        max_frames_per_call=cfg["pipeline"]["max_frames_per_vlm_call"],
        node_name="master",
        force=args.force,
    )
    
    master_res, worker_res_payload = await cluster.run_parallel(
        master_run, "caption", worker_payload, args.config
    )

    # Safety check for worker failure
    if not isinstance(worker_res_payload, dict):
        logger.error(f"Worker captioning failed: {worker_res_payload}")
        worker_res_payload = {"results": [], "worker_metrics": {}}

    # Save worker results to disk (respecting recursive depth/part naming)
    for clip in worker_res_payload.get("results", []):
        cid   = clip["clip_id"]
        depth = clip.get("depth", 0)
        part  = clip.get("part", 1)
        suffix = f"_d{depth}_p{part}" if depth > 0 else ""
        
        path = Path(cfg["output"]["captions_dir"]) / "raw" / f"clip_{cid:03d}{suffix}.json"
        with open(path, "w") as f:
            json.dump(clip, f, indent=2)

    if "worker_metrics" in worker_res_payload:
        metrics.merge_worker_metrics(worker_res_payload["worker_metrics"])

    # REDUCE + OPTIMIZE
    standardised_out = os.path.join(cfg["output"]["captions_dir"], "standardized.json")
    std_captions = await run_caption_reduce(
        raw_captions_dir=cfg["output"]["captions_dir"] + "/raw",
        client=master_client,
        output_path=standardised_out,
    )
    
    logger.info("Applying Semantic De-duplication...")
    optimized_captions = caption_opt.deduplicate(std_captions)
    caption_opt.save_optimized(os.path.join(cfg["output"]["captions_dir"], "optimized.json"), optimized_captions)
    
    metrics.end_stage("stage1")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(2, "Stage 2: Multimodal Intention", "Fusing Audio + Visual")
    metrics.start_stage("stage2")
    
    # In V2, we use optimized captions for Stage 2
    master_q, worker_q = cluster.split_questions(questions)
    worker_payload = {
        "questions": worker_q,
        "standardized_captions": optimized_captions,
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force,
    }
    
    master_run = run_intention_map(
        questions=master_q,
        standardized_captions=optimized_captions,
        client=master_client,
        intentions_dir=cfg["output"]["intentions_dir"],
    )
    
    master_res, worker_res_payload = await cluster.run_parallel(
        master_run, "intention", worker_payload, args.config
    )

    # Safety check for worker failure
    if not isinstance(worker_res_payload, dict):
        logger.error(f"Worker intention failed: {worker_res_payload}")
        worker_res_payload = {"results": [], "worker_metrics": {}}

    if "worker_metrics" in worker_res_payload:
        metrics.merge_worker_metrics(worker_res_payload["worker_metrics"])
        
    master_reduced = await run_intention_reduce(
        intention_records=master_res,
        client=master_client,
        intentions_dir=cfg["output"]["intentions_dir"],
    )
    
    all_intentions = master_reduced + (worker_res_payload.get("results", []) if "results" in worker_res_payload else [])
    metrics.end_stage("stage2")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(3, "Stage 3: Goal-Aware Synthesis", "Final Prediction")
    metrics.start_stage("stage3")
    
    m_intent, w_intent = cluster.split_questions(all_intentions)
    worker_payload = {
        "intention_results": w_intent,
        "standardized_captions": optimized_captions,
        "all_clips": master_clips,
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force,
    }
    
    master_run_goal = run_goalaware_map(
        intention_results=m_intent,
        all_clips=master_clips,
        client=master_client,
        goalaware_dir=cfg["output"]["goalaware_dir"],
        max_frames_per_call=cfg["pipeline"]["max_frames_per_vlm_call"],
    )
    
    master_ga_res, worker_res_payload = await cluster.run_parallel(
        master_run_goal, "goalaware", worker_payload, args.config
    )

    # Safety check for worker failure
    if not isinstance(worker_res_payload, dict):
        logger.error(f"Worker goalaware failed: {worker_res_payload}")
        worker_res_payload = {"results": [], "worker_metrics": {}}

    if "worker_metrics" in worker_res_payload:
        metrics.merge_worker_metrics(worker_res_payload["worker_metrics"])
        
    master_answers = await run_answer_reduce(
        goalaware_results=master_ga_res,
        standardized_captions=optimized_captions,
        client=master_client,
        answers_dir=cfg["output"]["answers_dir"],
    )
    
    all_answers = master_answers + (worker_res_payload.get("results", []) if "results" in worker_res_payload else [])
    
    # Save Final
    with open(Path(cfg["output"]["answers_dir"]) / "final_answers.json", "w") as f:
        json.dump(all_answers, f, indent=2)

    for ans in all_answers:
        metrics.record_question(
            q_id=ans["q_id"], q_type=ans["q_type"], predicted=ans["predicted"],
            correct=ans["correct"], confidence=ans.get("confidence", 0.0),
            evidence_quality=ans.get("evidence_quality", "none"),
            vlm_calls=ans.get("vlm_calls", 0), latency_sec=ans.get("latency_sec", 0.0),
        )

    metrics.end_stage("stage3")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(4, "Evaluation & Comparison", "Generating Impressive Report")
    metrics.save()
    
    if args.baseline_metrics and ComparisonPlotter:
        plotter = ComparisonPlotter(cfg["output"]["plots_dir"])
        plotter.create_full_report(args.baseline_metrics, str(Path(cfg["output"]["metrics_dir"]) / f"run_{run_id}.json"))
    
    logger.ok("Pipeline V2 complete!")

if __name__ == "__main__":
    asyncio.run(main())
