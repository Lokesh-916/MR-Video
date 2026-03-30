import json
import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from rich.console import Console
from rich.table import Table

console = Console()

class ComparisonPlotter:
    """
    Generates aesthetic AI-powered comparison dashboards for MR. Video V2.
    """

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_metrics(self, path: str):
        with open(path, "r") as f:
            return json.load(f)

    def plot_latency_comparison(self, baseline: dict, improved: dict):
        """Aesthetic bar chart for stage-wise latency."""
        stages = ["Stage 1: Captioning", "Stage 2: Intention", "Stage 3: Goal-Aware", "Total Pipeline"]
        
        b_times = [
            baseline.get("stage1_latency_sec", 0),
            baseline.get("stage2_latency_sec", 0),
            baseline.get("stage3_latency_sec", 0),
            baseline.get("total_latency_sec", 0)
        ]
        
        i_times = [
            improved.get("stage1_latency_sec", 0),
            improved.get("stage2_latency_sec", 0),
            improved.get("stage3_latency_sec", 0),
            improved.get("total_latency_sec", 0)
        ]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Baseline", x=stages, y=b_times, marker_color="#C0392B"))
        fig.add_trace(go.Bar(name="V2 (Improved)", x=stages, y=i_times, marker_color="#27AE60"))
        
        fig.update_layout(
            title="⚡ Execution Latency Comparison (Lower is Better)",
            template="plotly_dark",
            yaxis_title="Time (Seconds)",
            barmode="group",
            hovermode="x unified",
            font=dict(family="Outfit, sans-serif", size=14)
        )
        
        fig.write_image(self.output_dir / "latency_comparison.png", scale=2)
        console.print(f"[green]✔[/green] Latency comparison plot saved to {self.output_dir / 'latency_comparison.png'}")

    def plot_efficiency_metrics(self, baseline: dict, improved: dict):
        """Radar or Bar chart for efficiency (Frames, Tokens, VLM calls)."""
        metrics = ["Frames Processed", "VLM Calls", "Tokens Used"]
        
        b_vals = [
            baseline.get("frames_processed", 0),
            baseline.get("vlm_calls_count", 0),
            baseline.get("vlm_tokens_in", 0) + baseline.get("vlm_tokens_out", 0)
        ]
        
        i_vals = [
            improved.get("frames_processed", 0),
            improved.get("vlm_calls_count", 0),
            improved.get("vlm_tokens_in", 0) + improved.get("vlm_tokens_out", 0)
        ]
        
        # Normalise for better visualization
        norm_b = [100 for _ in b_vals]
        norm_i = [(i/b)*100 if b > 0 else 0 for i, b in zip(i_vals, b_vals)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=norm_b, theta=metrics, fill="toself", name="Baseline", marker_color="#E74C3C"))
        fig.add_trace(go.Scatterpolar(r=norm_i, theta=metrics, fill="toself", name="V2 (Improved)", marker_color="#2ECC71"))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 120])),
            title="📉 Efficiency & Resource Savings (% of Baseline)",
            template="plotly_dark",
            showlegend=True,
            font=dict(family="Outfit, sans-serif")
        )
        
        fig.write_image(self.output_dir / "efficiency_radar.png", scale=2)
        console.print(f"[green]✔[/green] Efficiency radar plot saved.")

    def plot_accuracy_gain(self, baseline: dict, improved: dict):
        """Gauge chart for accuracy comparison."""
        b_acc = baseline.get("accuracy_overall", 0) * 100
        i_acc = improved.get("accuracy_overall", 0) * 100
        
        fig = go.Figure()
        
        fig.add_trace(go.Indicator(
            mode = "gauge+number+delta",
            value = i_acc,
            delta = {'reference': b_acc, 'position': "top", 'increasing': {'color': "#2ecc71"}},
            title = {'text': "Final Accuracy (V2)", 'font': {'size': 24}},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "#2ecc71"},
                'steps': [
                    {'range': [0, b_acc], 'color': "#34495e"},
                    {'range': [b_acc, 100], 'color': "#27ae60"}
                ]
            },
            domain = {'x': [0, 1], 'y': [0, 1]}
        ))
        
        fig.update_layout(template="plotly_dark", font=dict(family="Outfit, sans-serif"))
        fig.write_image(self.output_dir / "accuracy_gauge.png", scale=2)
        console.print(f"[green]✔[/green] Accuracy gauge plot saved.")

    def generate_summary_table(self, baseline: dict, improved: dict):
        table = Table(title="MR. Video Baseline vs V2 Improvements", title_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Baseline", style="red")
        table.add_column("V2 Improved", style="green")
        table.add_column("% Improvement", style="bold yellow")
        
        def add_row(name, b, i, inverse=False):
            if b == 0: 
                pct = "N/A"
            else:
                pct_val = ((i - b) / b) * 100 if not inverse else ((b - i) / b) * 100
                pct = f"{pct_val:+.1f}%"
            table.add_row(name, f"{b:.1f}", f"{i:.1f}", pct)
            
        add_row("Total Time (s)", baseline.get("total_latency_sec", 0), improved.get("total_latency_sec", 0), inverse=True)
        add_row("Frames Extracted", baseline.get("frames_processed", 0), improved.get("frames_processed", 0), inverse=True)
        add_row("VLM API Calls", baseline.get("vlm_calls_count", 0), improved.get("vlm_calls_count", 0), inverse=True)
        add_row("Accuracy", baseline.get("accuracy_overall", 0) * 100, improved.get("accuracy_overall", 0) * 100)
        
        console.print(table)


    def plot_category_accuracy(self, baseline: dict, improved: dict):
        """Bar chart for accuracy per question type."""
        cats = ["RE", "EU", "KIR", "REAS", "TG"]
        b_accs = [baseline.get(f"accuracy_{c}", 0) * 100 for c in cats]
        i_accs = [improved.get(f"accuracy_{c}", 0) * 100 for c in cats]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Baseline", x=cats, y=b_accs, marker_color="#E74C3C"))
        fig.add_trace(go.Bar(name="V2 Improved", x=cats, y=i_accs, marker_color="#2ECC71"))

        fig.update_layout(
            title="🎯 Accuracy by Question Category",
            template="plotly_dark",
            yaxis_title="Accuracy (%)",
            barmode="group",
            font=dict(family="Outfit, sans-serif")
        )
        fig.write_image(self.output_dir / "category_accuracy.png", scale=2)
        console.print(f"[green]✔[/green] Category accuracy plot saved.")

    def plot_token_distribution(self, improved: dict):
        """Donut chart for VLM vs LLM token usage."""
        labels = ["VLM In", "VLM Out", "LLM In", "LLM Out"]
        values = [
            improved.get("vlm_tokens_in", 0),
            improved.get("vlm_tokens_out", 0),
            improved.get("llm_tokens_in", 0),
            improved.get("llm_tokens_out", 0)
        ]

        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.4, marker_colors=["#3498DB", "#2980B9", "#9B59B6", "#8E44AD"])])
        fig.update_layout(
            title="🪙 Token Consumption Breakdown",
            template="plotly_dark",
            font=dict(family="Outfit, sans-serif")
        )
        fig.write_image(self.output_dir / "token_distribution.png", scale=2)
        console.print(f"[green]✔[/green] Token distribution plot saved.")

    def plot_confidence_analysis(self, improved: dict):
        """Analysis of how confidence relates to correctness."""
        records = improved.get("question_records", [])
        if not records: return
        
        correct = [r["confidence"] * 100 for r in records if r["correct"]]
        incorrect = [r["confidence"] * 100 for r in records if not r["correct"]]
        
        mean_c = sum(correct)/len(correct) if correct else 0
        mean_i = sum(incorrect)/len(incorrect) if incorrect else 0

        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Correct Answers", "Incorrect Answers"], y=[mean_c, mean_i], marker_color=["#27AE60", "#C0392B"]))
        
        fig.update_layout(
            title="🤝 Mean Confidence vs. Correctness",
            template="plotly_dark",
            yaxis_title="Mean Confidence (%)",
            font=dict(family="Outfit, sans-serif")
        )
        fig.write_image(self.output_dir / "confidence_analysis.png", scale=2)
        console.print(f"[green]✔[/green] Confidence analysis plot saved.")

    def plot_stage_latency_breakdown(self, improved: dict):
        """Pie chart of where time was spent in the pipeline."""
        labels = ["Captioning (Map+Reduce)", "Intention Analysis", "Goal-Aware Synthesis"]
        values = [
            improved.get("stage1_latency_sec", 0),
            improved.get("stage2_latency_sec", 0),
            improved.get("stage3_latency_sec", 0)
        ]

        fig = go.Figure(data=[go.Pie(labels=labels, values=values, marker_colors=["#F1C40F", "#E67E22", "#D35400"])])
        fig.update_layout(
            title="⏱️ Pipeline Runtime Breakdown",
            template="plotly_dark",
            font=dict(family="Outfit, sans-serif")
        )
        fig.write_image(self.output_dir / "stage_latency.png", scale=2)
        console.print(f"[green]✔[/green] Stage latency breakdown plot saved.")

    def create_full_report(self, baseline_path: str, improved_path: str):
        b = self.load_metrics(baseline_path)
        i = self.load_metrics(improved_path)
        
        console.rule("[bold green]✨ GENERATING V2 PERFORMANCE DASHBOARD ✨")
        self.plot_latency_comparison(b, i)
        self.plot_efficiency_metrics(b, i)
        self.plot_accuracy_gain(b, i)
        self.plot_category_accuracy(b, i)
        self.plot_token_distribution(i)
        self.plot_confidence_analysis(i)
        self.plot_stage_latency_breakdown(i)
        self.generate_summary_table(b, i)
        console.rule("[bold green]COMPLETED")
