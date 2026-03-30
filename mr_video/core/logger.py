"""
Rich terminal logger for MR. Video pipeline.
Every stage prints clearly labelled, coloured progress so you always
know what's happening.
"""

import time
import sys
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, TaskProgressColumn
from rich.table import Table
from rich.text import Text
from rich import box
from rich.theme import Theme
from rich.live import Live

# ── Custom colour theme ──────────────────────────────────────────────────────
_theme = Theme({
    "stage":    "bold cyan",
    "map":      "bold yellow",
    "reduce":   "bold magenta",
    "node.master":  "bold green",
    "node.worker":  "bold blue",
    "ok":       "bold green",
    "warn":     "bold yellow",
    "error":    "bold red",
    "metric":   "bold white",
    "dim":      "dim white",
})

console = Console(theme=_theme, highlight=False)

_start_time: float = time.time()

def _elapsed() -> str:
    s = int(time.time() - _start_time)
    return f"[dim][{s//60:02d}:{s%60:02d}][/dim]"

# ── Public API ───────────────────────────────────────────────────────────────

def header(title: str):
    console.print()
    console.print(Panel(
        f"[bold white]{title}[/bold white]",
        border_style="cyan",
        expand=False,
        padding=(0, 4),
    ))

def stage(stage_num: int, name: str, detail: str = ""):
    tag = f"[stage]── STAGE {stage_num}: {name}[/stage]"
    suffix = f"  [dim]{detail}[/dim]" if detail else ""
    console.print(f"\n{_elapsed()} {tag}{suffix}")

def map_op(node: str, msg: str):
    node_style = "node.master" if node.lower() == "master" else "node.worker"
    console.print(f"  {_elapsed()} [map][MAP][/map] [{node_style}]{node}[/{node_style}] {msg}")

def reduce_op(msg: str):
    console.print(f"  {_elapsed()} [reduce][REDUCE][/reduce] {msg}")

def info(msg: str):
    console.print(f"  {_elapsed()} [dim]│[/dim]  {msg}")

def ok(msg: str):
    console.print(f"  {_elapsed()} [ok]✓[/ok]  {msg}")

def warn(msg: str):
    console.print(f"  {_elapsed()} [warn]⚠[/warn]  {msg}")

def error(msg: str):
    console.print(f"  {_elapsed()} [error]✗[/error]  {msg}")

def hadoop_op(msg: str):
    console.print(f"  {_elapsed()} [bold yellow][HADOOP][/bold yellow] {msg}")

def answer(q_id: str, letter: str, correct: bool, confidence: float):
    symbol = "[ok]✓[/ok]" if correct else "[error]✗[/error]"
    conf_bar = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
    console.print(
        f"  {_elapsed()} {symbol}  [metric]{q_id}[/metric]  → [bold cyan]{letter}[/bold cyan]"
        f"  conf:[yellow]{conf_bar}[/yellow] {confidence:.0%}"
    )

def metrics_table(metrics: dict):
    """Print a formatted metrics summary table."""
    t = Table(
        title="[bold cyan]── BASELINE RUN METRICS ──[/bold cyan]",
        box=box.DOUBLE_EDGE, border_style="cyan",
        show_header=True, header_style="bold white",
        padding=(0, 1),
    )
    t.add_column("Metric", style="dim white", min_width=30)
    t.add_column("Value",  style="bold cyan",  min_width=15)

    sections = {
        "ACCURACY": [
            ("Overall Accuracy", f"{metrics.get('correct',0)}/{metrics.get('total',15)} ({metrics.get('accuracy_overall',0):.1%})"),
            ("RE  (Recall/Entity)",    f"{metrics.get('accuracy_RE',0):.1%}"),
            ("EU  (Event Understand)", f"{metrics.get('accuracy_EU',0):.1%}"),
            ("KIR (Knowledge/Info)",   f"{metrics.get('accuracy_KIR',0):.1%}"),
            ("TG  (Temporal Ground)",  f"{metrics.get('accuracy_TG',0):.1%}"),
            ("REAS (Reasoning)",       f"{metrics.get('accuracy_REAS',0):.1%}"),
        ],
        "LATENCY": [
            ("Total Pipeline Time",    f"{metrics.get('total_latency_sec',0)/60:.1f} min"),
            ("Stage 1 – Captioning",   f"{metrics.get('stage1_latency_sec',0)/60:.1f} min"),
            ("Stage 2 – Intention",    f"{metrics.get('stage2_latency_sec',0)/60:.1f} min"),
            ("Stage 3 – Goal-Aware",   f"{metrics.get('stage3_latency_sec',0)/60:.1f} min"),
        ],
        "API CALLS": [
            ("VLM Calls (total)",      str(metrics.get('vlm_calls_count',0))),
            ("LLM Calls (total)",      str(metrics.get('llm_calls_count',0))),
            ("VLM Tokens In",          f"{metrics.get('vlm_tokens_in',0):,}"),
            ("VLM Tokens Out",         f"{metrics.get('vlm_tokens_out',0):,}"),
            ("LLM Tokens In",          f"{metrics.get('llm_tokens_in',0):,}"),
            ("LLM Tokens Out",         f"{metrics.get('llm_tokens_out',0):,}"),
        ],
        "DISTRIBUTION": [
            ("Master Clips Processed", str(metrics.get('master_clips_processed',0))),
            ("Worker1 Clips Processed",str(metrics.get('worker1_clips_processed',0))),
            ("Frames Sent to VLM",     str(metrics.get('frames_processed',0))),
            ("Network → Worker1 (MB)", f"{metrics.get('ssh_bytes_sent',0)/1e6:.1f}"),
        ],
    }
    for section_name, rows in sections.items():
        t.add_row(f"[bold yellow]{section_name}[/bold yellow]", "")
        for k, v in rows:
            t.add_row(f"  {k}", v)

    console.print()
    console.print(t)
    console.print()

def make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )
