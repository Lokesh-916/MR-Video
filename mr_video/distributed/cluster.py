"""
Cluster manager: distributes work between master and worker1.

Strategy:
  - Stage 1 (captioning): split clips 50/50 by clip_id
  - Stage 2/3 (questions): split questions 50/50 by index
  - Worker1 runs worker_agent.py via SSH; results returned as JSON stdout
  - Measures bytes transferred (network metric)
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from core import logger


class ClusterManager:

    def __init__(self, cfg: dict):
        self.master_cfg  = cfg["cluster"]["master"]
        self.worker_cfg  = cfg["cluster"]["worker1"]
        self.worker_host = self.worker_cfg["host"]
        self.worker_user = self.worker_cfg["user"]
        self.worker_dir  = self.worker_cfg["project_dir"]

    # ── Work splitting ───────────────────────────────────────────────────────

    @staticmethod
    def split_clips(clips: list) -> tuple[list, list]:
        """Split clip list: first half → master, second half → worker1."""
        mid = len(clips) // 2
        return clips[:mid], clips[mid:]

    @staticmethod
    def split_questions(questions: list) -> tuple[list, list]:
        """Split questions: even indices → master, odd → worker1."""
        master  = [q for i, q in enumerate(questions) if i % 2 == 0]
        worker1 = [q for i, q in enumerate(questions) if i % 2 == 1]
        return master, worker1

    # ── SSH helpers ──────────────────────────────────────────────────────────

    def _ssh_cmd(self, remote_cmd: str) -> list[str]:
        return [
            "ssh", "-o", "StrictHostKeyChecking=no",
            f"{self.worker_user}@{self.worker_host}",
            remote_cmd,
        ]

    async def run_on_worker(
        self,
        stage: str,
        payload: dict,
        config_path: str,
    ) -> dict:
        """
        Run worker_agent.py on worker1 via SSH.
        Payload is passed as a JSON temp file, results returned via stdout JSON.
        Returns {"results": [...], "bytes_sent": N, "bytes_received": N}
        """
        # Write payload to a temp file that worker can read
        payload_json = json.dumps(payload)
        payload_bytes = len(payload_json.encode())

        # Push payload and run worker agent using its virtual environment
        remote_cmd = (
            f"cd {self.worker_dir} && "
            f"./venv/bin/python3 distributed/worker_agent.py --stage {stage}"
        )

        logger.info(
            f"SSH → worker1: running stage '{stage}', "
            f"payload {payload_bytes/1024:.1f} KB"
        )

        t0  = time.time()
        proc = await asyncio.create_subprocess_exec(
            *self._ssh_cmd(remote_cmd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate(input=payload_json.encode())
        elapsed = time.time() - t0

        if stderr:
            # Print worker stderr as info (it's our logging output)
            for line in stderr.decode(errors="replace").splitlines():
                logger.info(f"  [worker1-log] {line}")

        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker1 SSH command failed (rc={proc.returncode}): "
                f"{stderr.decode(errors='replace')[-500:]}"
            )

        result_bytes = len(stdout)
        logger.ok(
            f"Worker1 finished stage '{stage}' in {elapsed:.1f}s, "
            f"returned {result_bytes/1024:.1f} KB"
        )

        results = json.loads(stdout.decode())
        if isinstance(results, dict) and "metrics" in results:
            return {
                "results":        results["results"],
                "worker_metrics": results["metrics"],
                "bytes_sent":     payload_bytes,
                "bytes_received": result_bytes,
            }
        return {
            "results":        results,
            "bytes_sent":     payload_bytes,
            "bytes_received": result_bytes,
        }

    def sync_video_to_worker(self, video_path: str) -> bool:
        """rsync the input video to worker1 once (so it can extract its own frames)."""
        worker_bds = f"{self.worker_user}@{self.worker_host}:~/bds_project/"
        logger.info(f"Syncing video to worker1: {video_path} → {worker_bds}")
        cmd = [
            "rsync", "-avz", "--progress",
            video_path,
            worker_bds,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            logger.ok("Video synced to worker1 ✓")
            return True
        else:
            logger.warn(f"rsync failed: {result.stderr[-300:]}")
            return False

    def sync_code_to_worker(self, project_dir: str) -> bool:
        """rsync project code to worker1."""
        worker_dest = f"{self.worker_user}@{self.worker_host}:{self.worker_dir}/"
        logger.info(f"Syncing code to worker1 → {self.worker_dir}")
        cmd = [
            "rsync", "-avz", "--delete",
            "--exclude=data/",
            "--exclude=__pycache__/",
            "--exclude=*.pyc",
            project_dir + "/",
            worker_dest,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            logger.ok("Code synced to worker1 ✓")
            return True
        else:
            logger.warn(f"Code rsync failed: {result.stderr[-300:]}")
            return False

    async def run_parallel(
        self,
        master_coro,
        worker_stage: str,
        worker_payload: dict,
        config_path: str,
    ) -> tuple[Any, dict]:
        """Run master coroutine and worker1 SSH call in parallel."""
        master_task = asyncio.create_task(master_coro)
        worker_task = asyncio.create_task(
            self.run_on_worker(worker_stage, worker_payload, config_path)
        )
        master_result, worker_result = await asyncio.gather(
            master_task, worker_task, return_exceptions=True
        )
        return master_result, worker_result
