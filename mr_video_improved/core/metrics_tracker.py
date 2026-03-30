"""
MetricsTracker — collects all pipeline metrics and saves to JSON/CSV.
Thread-safe via asyncio.Lock for concurrent Stage 2/3 updates.
"""

import asyncio
import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import psutil


class MetricsTracker:
    """Central store for all pipeline metrics."""

    def __init__(self, metrics_dir: str, run_id: Optional[str] = None):
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._lock = asyncio.Lock()
        self._wall_start = time.time()

        # ── Latency ────────────────────────────────────────────────────────
        self.stage_times: dict[str, float] = {}   # stage_name → duration_sec
        self._stage_starts: dict[str, float] = {}

        # ── API call counters ──────────────────────────────────────────────
        self.vlm_calls_count  = 0
        self.llm_calls_count  = 0
        self.vlm_tokens_in    = 0
        self.vlm_tokens_out   = 0
        self.llm_tokens_in    = 0
        self.llm_tokens_out   = 0
        self.vlm_latencies:  list[float] = []
        self.llm_latencies:  list[float] = []

        # ── Distribution ───────────────────────────────────────────────────
        self.master_clips_processed  = 0
        self.worker1_clips_processed = 0
        self.frames_processed        = 0
        self.ssh_bytes_sent          = 0
        self.ssh_bytes_received      = 0
        self.dense_scene_splits      = 0

        # ── Per-question detail ────────────────────────────────────────────
        self.question_records: list[dict] = []

        # ── System ────────────────────────────────────────────────────────
        self.peak_ram_gb    = 0.0
        self.peak_gpu_mb    = 0.0
        self.cpu_samples:   list[float] = []

    # ── Stage timing ────────────────────────────────────────────────────────

    def start_stage(self, name: str):
        self._stage_starts[name] = time.time()

    def end_stage(self, name: str):
        if name in self._stage_starts:
            self.stage_times[name] = time.time() - self._stage_starts[name]

    # ── Async-safe accumulation ──────────────────────────────────────────────

    async def record_vlm_call(self, tokens_in: int, tokens_out: int, latency: float):
        async with self._lock:
            self.vlm_calls_count += 1
            self.vlm_tokens_in   += tokens_in
            self.vlm_tokens_out  += tokens_out
            self.vlm_latencies.append(latency)

    async def record_llm_call(self, tokens_in: int, tokens_out: int, latency: float):
        async with self._lock:
            self.llm_calls_count += 1
            self.llm_tokens_in   += tokens_in
            self.llm_tokens_out  += tokens_out
            self.llm_latencies.append(latency)

    def add_vlm_call(self, tokens_in: int, tokens_out: int, latency: float):
        """Sync version used inside OllamaClient (called from within async task)."""
        self.vlm_calls_count += 1
        self.vlm_tokens_in   += tokens_in
        self.vlm_tokens_out  += tokens_out
        self.vlm_latencies.append(latency)

    def add_llm_call(self, tokens_in: int, tokens_out: int, latency: float):
        self.llm_calls_count += 1
        self.llm_tokens_in   += tokens_in
        self.llm_tokens_out  += tokens_out
        self.llm_latencies.append(latency)

    def record_clip_distribution(self, master_count: int, worker_count: int):
        self.master_clips_processed  += master_count
        self.worker1_clips_processed += worker_count

    def merge_worker_metrics(self, worker_metrics: dict):
        self.vlm_calls_count  += worker_metrics.get("vlm_calls_count", 0)
        self.llm_calls_count  += worker_metrics.get("llm_calls_count", 0)
        self.vlm_tokens_in    += worker_metrics.get("vlm_tokens_in", 0)
        self.vlm_tokens_out   += worker_metrics.get("vlm_tokens_out", 0)
        self.llm_tokens_in    += worker_metrics.get("llm_tokens_in", 0)
        self.llm_tokens_out   += worker_metrics.get("llm_tokens_out", 0)
        self.frames_processed += worker_metrics.get("frames_processed", 0)
        
        if "master_clips_processed" in worker_metrics:
            self.master_clips_processed += worker_metrics["master_clips_processed"]
        if "worker1_clips_processed" in worker_metrics:
            self.worker1_clips_processed += worker_metrics["worker1_clips_processed"]
        if "dense_scene_splits" in worker_metrics:
            self.dense_scene_splits += worker_metrics["dense_scene_splits"]

    def record_frames(self, count: int):
        self.frames_processed += count

    def record_network(self, bytes_sent: int = 0, bytes_received: int = 0):
        self.ssh_bytes_sent     += bytes_sent
        self.ssh_bytes_received += bytes_received

    def record_question(self, q_id: str, q_type: str, predicted: str,
                        correct: bool, confidence: float,
                        evidence_quality: str, vlm_calls: int,
                        latency_sec: float):
        self.question_records.append({
            "q_id":            q_id,
            "type":            q_type,
            "predicted":       predicted,
            "correct":         correct,
            "confidence":      confidence,
            "evidence_quality":evidence_quality,
            "vlm_calls":       vlm_calls,
            "latency_sec":     latency_sec,
        })

    # ── System sampling ─────────────────────────────────────────────────────

    def sample_system(self):
        """Call periodically to track peak RAM/GPU/CPU."""
        ram_gb = psutil.virtual_memory().used / 1e9
        self.peak_ram_gb = max(self.peak_ram_gb, ram_gb)

        cpu = psutil.cpu_percent(interval=None)
        self.cpu_samples.append(cpu)

        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip()
            gpu_mb = float(out.split("\n")[0])
            self.peak_gpu_mb = max(self.peak_gpu_mb, gpu_mb)
        except Exception:
            pass

    # ── Accuracy computation ─────────────────────────────────────────────────

    def compute_accuracy(self) -> dict:
        if not self.question_records:
            return {}

        by_type: dict[str, list[bool]] = {}
        for q in self.question_records:
            t = q["type"]
            by_type.setdefault(t, []).append(q["correct"])

        result = {
            "correct": sum(q["correct"] for q in self.question_records),
            "total":   len(self.question_records),
            "accuracy_overall": sum(q["correct"] for q in self.question_records)
                                / len(self.question_records),
        }
        for t, vals in by_type.items():
            result[f"accuracy_{t}"] = sum(vals) / len(vals) if vals else 0.0

        return result

    # ── Save ────────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        acc = self.compute_accuracy()
        total_latency = time.time() - self._wall_start

        return {
            "run_id":     self.run_id,
            "timestamp":  datetime.now().isoformat(),

            # Accuracy
            **acc,

            # Latency
            "total_latency_sec":  total_latency,
            "stage1_latency_sec": self.stage_times.get("stage1", 0),
            "stage2_latency_sec": self.stage_times.get("stage2", 0),
            "stage3_latency_sec": self.stage_times.get("stage3", 0),

            # API calls
            "vlm_calls_count": self.vlm_calls_count,
            "llm_calls_count": self.llm_calls_count,
            "vlm_tokens_in":   self.vlm_tokens_in,
            "vlm_tokens_out":  self.vlm_tokens_out,
            "llm_tokens_in":   self.llm_tokens_in,
            "llm_tokens_out":  self.llm_tokens_out,
            "mean_vlm_latency_sec": (
                sum(self.vlm_latencies) / len(self.vlm_latencies)
                if self.vlm_latencies else 0
            ),
            "mean_llm_latency_sec": (
                sum(self.llm_latencies) / len(self.llm_latencies)
                if self.llm_latencies else 0
            ),

            # Distribution
            "master_clips_processed":  self.master_clips_processed,
            "worker1_clips_processed": self.worker1_clips_processed,
            "frames_processed":        self.frames_processed,
            "ssh_bytes_sent":          self.ssh_bytes_sent,
            "ssh_bytes_received":      self.ssh_bytes_received,
            "dense_scene_splits":      self.dense_scene_splits,

            # System
            "peak_ram_gb":    self.peak_ram_gb,
            "peak_gpu_mb":    self.peak_gpu_mb,
            "avg_cpu_percent":(
                sum(self.cpu_samples) / len(self.cpu_samples)
                if self.cpu_samples else 0
            ),

            # Per-question detail
            "question_records": self.question_records,
        }

    def save(self) -> str:
        data = self.to_dict()
        # Full JSON
        json_path = self.metrics_dir / f"run_{self.run_id}.json"
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        # Append summary row to CSV
        csv_path = self.metrics_dir / "metrics_summary.csv"
        summary_keys = [
            "run_id", "timestamp",
            "accuracy_overall", "correct", "total",
            "total_latency_sec", "stage1_latency_sec", "stage2_latency_sec", "stage3_latency_sec",
            "vlm_calls_count", "llm_calls_count",
            "vlm_tokens_in", "vlm_tokens_out", "llm_tokens_in", "llm_tokens_out",
            "master_clips_processed", "worker1_clips_processed",
            "frames_processed", "peak_ram_gb", "peak_gpu_mb", "dense_scene_splits"
        ]
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary_keys)
            if write_header:
                writer.writeheader()
            writer.writerow({k: data.get(k, "") for k in summary_keys})

        return str(json_path)
