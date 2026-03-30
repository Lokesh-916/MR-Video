#!/usr/bin/env python3
"""
MR. Video Baseline Orchestrator.

Executes the MapReduce pipeline using local Ollama models across the master
and worker1 nodes efficiently.

Stages:
0. Setup & Sync (Extract frames, sync to worker1)
1. MapReduce Captioning (Video -> Text)
2. MapReduce Intention Analysis (Segment filtering per question)
3. MapReduce Goal-Aware Analysis (Final targeted inference)
4. Evaluation & Visualisation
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
from distributed.cluster import ClusterManager
from pipeline.stage1_captioning.caption_mapper import run_caption_map
from pipeline.stage1_captioning.caption_reducer import run_caption_reduce
from pipeline.stage2_intention.intention_mapper import run_intention_map
from pipeline.stage2_intention.intention_reducer import run_intention_reduce
from pipeline.stage3_goalaware.goalaware_mapper import run_goalaware_map
from pipeline.stage3_goalaware.answer_reducer import run_answer_reduce
from evaluate.evaluator import evaluate_answers
from evaluate.report_generator import generate_report


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)

def load_questions(questions_path: str) -> list:
    with open(questions_path) as f:
        return json.load(f)


async def main():
    parser = argparse.ArgumentParser(description="MR. Video Baseline")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--youtube", default=None, help="YouTube URL or ID to dynamically analyze")
    parser.add_argument("--questions", default="../questions.json", help="Path to questions list")
    parser.add_argument("--force", action="store_true", help="Force re-run all stages (ignore cache)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = load_questions(args.questions)
    
    # ── GENERATE RUN ID & ISOLATED DIRECTORIES ──
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg["output"]["data_dir"], "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    
    # Override paths to map into this specifically isolated run (frames stay globally shared to save time)
    cfg["output"]["captions_dir"] = os.path.join(run_dir, "captions")
    cfg["output"]["intentions_dir"] = os.path.join(run_dir, "intentions")
    cfg["output"]["goalaware_dir"] = os.path.join(run_dir, "goal_analysis")
    cfg["output"]["answers_dir"] = os.path.join(run_dir, "answers")
    cfg["output"]["metrics_dir"] = os.path.join(run_dir, "metrics")
    cfg["output"]["plots_dir"] = os.path.join(run_dir, "plots")
    
    # Initialize Core Components
    data_cfg = cfg["output"]
    metrics_timer = time.time()
    metrics = MetricsTracker(metrics_dir=data_cfg["metrics_dir"])
    cluster = ClusterManager(cfg)
    
    logger.header("MR. VIDEO BASELINE PIPELINE")

    # Define the client for the MASTER node
    master_client = OllamaClient(
        base_url="http://localhost:11434",
        vlm_model=cfg["models"]["master_vlm"],
        llm_model=cfg["models"]["master_llm"],
        temperature=cfg["models"]["temperature"],
        num_ctx=cfg["models"]["num_ctx"],
        num_predict=cfg["models"]["num_predict"],
        num_gpu=cfg["models"]["num_gpu"],
        metrics_tracker=metrics,
    )

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(0, "Setup & Synchronization", "Extract frames and sync worker1")

    # Download YouTube if argument passed natively
    if args.youtube:
        import subprocess
        video_dir = os.path.expanduser(os.path.join(cfg["output"]["data_dir"], "videos"))
        os.makedirs(video_dir, exist_ok=True)
        try:
            yt_id = subprocess.check_output(["yt-dlp", "--get-id", args.youtube], text=True).strip()
            dest = os.path.join(video_dir, f"{yt_id}.mp4")
            if not os.path.exists(dest):
                logger.info(f"Downloading YouTube video '{yt_id}' to 1080p limit...")
                subprocess.run([
                    "yt-dlp", 
                    "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best", 
                    "-o", dest, args.youtube
                ], check=True)
            else:
                logger.info(f"YouTube video '{yt_id}' natively cached 1080p locally.")
            cfg["video"]["path"] = dest
        except Exception as e:
            logger.error(f"yt-dlp pipeline failed natively: {e}")
            sys.exit(1)
    
    video_path = os.path.expanduser(cfg["video"]["path"])
    frames_dir = os.path.expanduser(data_cfg["frames_dir"])
    
    # Extract frames on MASTER
    master_clips = extract_clips(
        video_path=video_path,
        output_dir=frames_dir,
        clip_duration=cfg["video"]["clip_duration_sec"],
        fps=cfg["video"]["caption_fps"],
        force=args.force,
    )
    
    # Sync worker1 (Code AND Video)
    cluster.sync_code_to_worker(cfg["cluster"]["master"]["project_dir"])
    cluster.sync_video_to_worker(video_path)

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(1, "Dense Captioning", "MapReduce video to standardised text")
    metrics.start_stage("stage1")
    
    master_work, worker_work = cluster.split_clips(master_clips)
    
    # -> MAP phase
    worker_payload = {
        "clips_meta": [{"clip_id": c["clip_id"], "start": c["start"], "end": c["end"]} for c in worker_work],
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force
    }
    
    master_run = run_caption_map(
        clips=master_work,
        client=master_client,
        captions_raw_dir=data_cfg["captions_dir"] + "/raw",
        max_frames_per_call=cfg["pipeline"]["max_frames_per_vlm_call"],
        node_name="master",
        force=args.force,
    )
    
    master_results, worker_results_payload = await cluster.run_parallel(
        master_coro=master_run,
        worker_stage="caption",
        worker_payload=worker_payload,
        config_path=args.config,
    )
    
    worker_results = worker_results_payload["results"] if not isinstance(worker_results_payload, Exception) else []
    if isinstance(worker_results_payload, Exception):
        logger.error(f"Worker1 captioning failed, continuing with Master only. {worker_results_payload}")
    elif "worker_metrics" in worker_results_payload:
        metrics.merge_worker_metrics(worker_results_payload["worker_metrics"])
    
    metrics.record_network(bytes_received=worker_results_payload.get("bytes_received", 0), bytes_sent=worker_results_payload.get("bytes_sent", 0)) if not isinstance(worker_results_payload, Exception) else None
    metrics.record_clip_distribution(len(master_results), len(worker_results))
    
    # Locally write worker results down so the reducer can pick them up
    for wc in worker_results:
        depth = wc.get("recursive_depth", 0)
        part = wc.get("part", 0)
        part_info = f"_p{part}" if part > 0 else ""
        out_f = Path(data_cfg["captions_dir"]) / "raw" / f"clip_{wc['clip_id']:03d}{'' if depth == 0 else f'_d{depth}{part_info}'}.json"
        with open(out_f, "w") as f:
            json.dump(wc, f, indent=2)

    # -> REDUCE phase
    standardised_out = os.path.join(data_cfg["captions_dir"], "standardized.json")
    standardised_captions = await run_caption_reduce(
        raw_captions_dir=data_cfg["captions_dir"] + "/raw",
        client=master_client,
        output_path=standardised_out,
        force=args.force,
    )

    metrics.end_stage("stage1")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(2, "Intention Analysis", "MapReduce question relevance")
    metrics.start_stage("stage2")

    master_q, worker_q = cluster.split_questions(questions)

    worker_payload = {
        "questions": worker_q,
        "standardized_captions": standardised_captions,
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force,
    }

    master_run = run_intention_map(
        questions=master_q,
        standardized_captions=standardised_captions,
        client=master_client,
        intentions_dir=data_cfg["intentions_dir"],
        scenes_per_segment=cfg["pipeline"]["scenes_per_segment"],
        node_name="master",
        force=args.force,
    )

    master_results, worker_results_payload = await cluster.run_parallel(
        master_coro=master_run,
        worker_stage="intention",
        worker_payload=worker_payload,
        config_path=args.config,
    )
    
    worker_results = worker_results_payload["results"] if not isinstance(worker_results_payload, Exception) else []
    if isinstance(worker_results_payload, Exception):
        logger.error(f"Worker1 intention analysis failed. Error: {worker_results_payload}")
    elif "worker_metrics" in worker_results_payload:
        metrics.merge_worker_metrics(worker_results_payload["worker_metrics"])
        
    metrics.record_network(bytes_received=worker_results_payload.get("bytes_received", 0), bytes_sent=worker_results_payload.get("bytes_sent", 0)) if not isinstance(worker_results_payload, Exception) else None

    # -> REDUCE phase (Master handles its questions)
    master_intention_reduced = await run_intention_reduce(
        intention_records=master_results,
        client=master_client,
        intentions_dir=data_cfg["intentions_dir"],
        top_k=cfg["pipeline"]["top_k_scenes"],
        force=args.force,
    )
    
    # Collect Master and Worker Intention Reductions
    all_intentions = master_intention_reduced + worker_results
    metrics.end_stage("stage2")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(3, "Goal-Aware Analysis & Q/A", "Dense MapReduce Final Analysis")
    metrics.start_stage("stage3")

    m_intent, w_intent = cluster.split_questions(all_intentions)

    worker_payload = {
        "intention_results": w_intent,
        "standardized_captions": standardised_captions,
        "all_clips": master_clips,
        "config": {"output": cfg["output"], "video": cfg["video"]},
        "force": args.force,
    }

    master_run_goal = run_goalaware_map(
        intention_results=m_intent,
        all_clips=master_clips,
        client=master_client,
        goalaware_dir=data_cfg["goalaware_dir"],
        max_frames_per_call=cfg["pipeline"]["max_frames_per_vlm_call"],
        node_name="master",
        force=args.force,
    )

    master_ga_res, worker_results_payload = await cluster.run_parallel(
        master_coro=master_run_goal,
        worker_stage="goalaware",
        worker_payload=worker_payload,
        config_path=args.config,
    )
    
    worker_results = worker_results_payload["results"] if not isinstance(worker_results_payload, Exception) else []
    if isinstance(worker_results_payload, Exception):
        logger.error(f"Worker1 Goal-Aware failed. Error: {worker_results_payload}")
    elif "worker_metrics" in worker_results_payload:
        metrics.merge_worker_metrics(worker_results_payload["worker_metrics"])
        
    metrics.record_network(bytes_received=worker_results_payload.get("bytes_received", 0), bytes_sent=worker_results_payload.get("bytes_sent", 0)) if not isinstance(worker_results_payload, Exception) else None

    # -> REDUCE phase (Master generates final answers for its half)
    master_answers = await run_answer_reduce(
        goalaware_results=master_ga_res,
        standardized_captions=standardised_captions,
        client=master_client,
        answers_dir=data_cfg["answers_dir"],
        force=args.force,
    )
    
    all_answers = master_answers + worker_results
    
    # Save combined output properly if worker completed successfully
    combined_path = Path(data_cfg["answers_dir"]) / "final_answers.json"
    with open(combined_path, "w") as f:
        json.dump(all_answers, f, indent=2)

    # Register all answers to metrics object
    for ans in all_answers:
        metrics.record_question(
            q_id=ans["q_id"],
            q_type=ans["q_type"],
            predicted=ans["predicted"],
            correct=ans["correct"],
            confidence=ans.get("confidence", 0.0),
            evidence_quality=ans.get("evidence_quality", "none"),
            vlm_calls=ans.get("vlm_calls", 0),
            latency_sec=ans.get("latency_sec", 0.0),
        )

    metrics.end_stage("stage3")

    # ─────────────────────────────────────────────────────────────────────────
    logger.stage(4, "Evaluation & Metrics", "Compute score and generate report")

    m_data = metrics.to_dict()
    metrics.save()
    
    logger.metrics_table(m_data)

    generate_report(metrics_path=str(Path(data_cfg["metrics_dir"]) / f"run_{metrics.run_id}.json"), plots_dir=data_cfg["plots_dir"])

    total_t = time.time() - metrics_timer
    logger.ok(f"Pipeline executed successfully in {total_t / 60:.1f} minutes!")

if __name__ == "__main__":
    asyncio.run(main())
