"""
Report and plot generator using Seaborn and Matplotlib.
Creates impressive visualisations for the professor demo.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from core import logger


def set_theme():
    """Apply a premium dark-mode aesthetic for the plots."""
    sns.set_theme(style="darkgrid", context="talk")
    plt.rcParams.update({
        "figure.facecolor": "#1e1e1e",
        "axes.facecolor": "#2d2d2d",
        "axes.edgecolor": "#555555",
        "axes.labelcolor": "#ffffff",
        "text.color": "#ffffff",
        "xtick.color": "#ffffff",
        "ytick.color": "#ffffff",
        "grid.color": "#444444",
        "lines.linewidth": 2.5,
        "font.family": "sans-serif",
    })

def generate_report(metrics_path: str, plots_dir: str):
    """
    Generate comprehensive plots from a metrics JSON file.
    """
    logger.info("Generating demo plots...")
    set_theme()

    with open(metrics_path) as f:
        data = json.load(f)

    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = data.get("run_id", "latest")

    _plot_accuracy_breakdown(data, out_dir / f"accuracy_{run_id}.png")
    _plot_latency_pipeline(data, out_dir / f"latency_{run_id}.png")
    _plot_token_usage(data, out_dir / f"tokens_{run_id}.png")
    _plot_cluster_distribution(data, out_dir / f"cluster_{run_id}.png")
    _plot_confidence_distribution(data, out_dir / f"confidence_{run_id}.png")
    _plot_recursion_metrics(data, out_dir / f"recursion_{run_id}.png")
    _plot_frame_metrics(data, out_dir / f"visual_throughput_{run_id}.png")

    logger.ok(f"Plots saved to {out_dir}")

def _plot_accuracy_breakdown(data: dict, out_path: Path):
    """Bar chart of accuracy by question type."""
    q_types = ["overall", "RE", "EU", "KIR", "TG", "REAS"]
    accs = []
    labels = []
    
    for qt in q_types:
        val = data.get(f"accuracy_{qt}")
        if val is not None:
            accs.append(val * 100)  # to percentage
            labels.append(qt.upper())
            
    if not accs:
        return

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=labels, y=accs, hue=labels, palette="viridis", legend=False)
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy by Question Type", fontsize=18, pad=20)
    ax.set_ylabel("Accuracy (%)")

    # Add value labels
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha="center", va="center", xytext=(0, 10), 
                    textcoords="offset points", color="white", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_latency_pipeline(data: dict, out_path: Path):
    """Waterfall or stacked bar of pipeline stage latencies."""
    stages = ["Stage 1\n(Caption)", "Stage 2\n(Intention)", "Stage 3\n(Goal-Aware)"]
    times = [
        data.get("stage1_latency_sec", 0) / 60,
        data.get("stage2_latency_sec", 0) / 60,
        data.get("stage3_latency_sec", 0) / 60,
    ]
    
    if sum(times) == 0:
        return

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x=stages, y=times, hue=stages, palette="magma", legend=False)
    ax.set_title("Pipeline Stage Latency", fontsize=18, pad=20)
    ax.set_ylabel("Time (minutes)")

    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}m",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha="center", va="bottom", xytext=(0, 5), textcoords="offset points")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_token_usage(data: dict, out_path: Path):
    """Donut chart of token consumption (VLM vs LLM, In vs Out)."""
    labels = ["VLM In", "VLM Out", "LLM In", "LLM Out"]
    sizes = [
        data.get("vlm_tokens_in", 0),
        data.get("vlm_tokens_out", 0),
        data.get("llm_tokens_in", 0),
        data.get("llm_tokens_out", 0)
    ]
    
    if sum(sizes) == 0:
        return

    colors = sns.color_palette("Set2")
    
    plt.figure(figsize=(8, 8))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
            startangle=90, pctdistance=0.85, textprops={'color': 'white', 'weight': 'bold'})
    
    # Draw center circle for donut
    centre_circle = plt.Circle((0,0), 0.70, fc='#1e1e1e')
    fig = plt.gcf()
    fig.gca().add_artist(centre_circle)
    
    plt.title("Token Usage Breakdown", fontsize=18, pad=20)
    
    # Add total tokens in center
    total = sum(sizes)
    plt.text(0, 0, f"Total\n{total:,}", ha='center', va='center', fontsize=20, color="white", weight="bold")
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_cluster_distribution(data: dict, out_path: Path):
    """Pie chart showing work distribution across Master and Worker1."""
    m_clips = data.get("master_clips_processed", 0)
    w_clips = data.get("worker1_clips_processed", 0)
    
    if m_clips + w_clips == 0:
        return

    labels = ["Master Node", "Worker1 Node"]
    sizes = [m_clips, w_clips]
    colors = sns.color_palette("deep")[0:2]

    plt.figure(figsize=(7, 7))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%', 
            startangle=140, explode=(0.05, 0), shadow=True,
            textprops={'color': 'white', 'fontsize': 14, 'weight': 'bold'})
    
    plt.title("MapReduce Work Distribution\n(Clips Processed)", fontsize=18, pad=20)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_confidence_distribution(data: dict, out_path: Path):
    """Violin plot mapping Answer Confidence scores against distinct Question Types."""
    records = data.get("question_records", [])
    if not records:
        return
    df = pd.DataFrame(records)
    if "type" not in df.columns or "confidence" not in df.columns:
        return

    plt.figure(figsize=(10, 6))
    ax = sns.violinplot(x="type", y="confidence", data=df, palette="crest", inner="point")
    if ax:  # ensure it rendered
        ax.set_title("Answer Confidence Distribution by Question Type", fontsize=18, pad=20)
        ax.set_ylabel("Confidence Score (0.0-1.0)")
        ax.set_xlabel("Question Complexity Types")
        ax.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_frame_metrics(data: dict, out_path: Path):
    """Visual pipeline bar chart highlighting total frames analyzed natively."""
    f_proc = data.get("frames_processed", 0)
    v_calls = data.get("vlm_calls_count", 0)
    if not f_proc and not v_calls:
        return

    labels = ["Total Frames Evaluated", "VLM Scene Invocations"]
    sizes = [f_proc, v_calls]

    plt.figure(figsize=(7, 6))
    ax = sns.barplot(x=labels, y=sizes, hue=labels, palette="flare", legend=False)
    ax.set_title("Vision-Language Model Native Throughput", fontsize=18, pad=20)
    ax.set_ylabel("Total Count")

    # Add numeric labels overhead
    for p in ax.patches:
        height = int(p.get_height())
        ax.annotate(f"{height:,}",
                    (p.get_x() + p.get_width() / 2., height),
                    ha="center", va="bottom", xytext=(0, 5), textcoords="offset points", color="white", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def _plot_recursion_metrics(data: dict, out_path: Path):
    """Bar chart showing count of recursive splits (Self-Healing)."""
    splits = data.get("dense_scene_splits", 0)
    if splits == 0:
        return

    plt.figure(figsize=(6, 6))
    ax = sns.barplot(x=["Recursive Splits\n(Self-Healing)"], y=[splits], color="#FFD700")
    ax.set_title("Dense Scene Recovery Success", fontsize=18, pad=20)
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(splits + 2, 5))

    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha="center", va="bottom", xytext=(0, 5), textcoords="offset points", color="white", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        generate_report(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python report_generator.py <metrics.json> <out_dir>")
