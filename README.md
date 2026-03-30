# 🛡️ MR. Video: Distributed Video Understanding (Baseline vs. V2 Improved)

This repository contains two versions of a high-performance, MapReduce-based video understanding pipeline designed for long-form video analysis. It compares a standard baseline approach with an optimized **Turbo V2** implementation.

## 📁 Repository Structure

- **[`mr_video/`](./mr_video/)**: The **Baseline** implementation. Features a standard MapReduce architecture for distributed reasoning but suffers from high latency due to visual model JSON parse retries.
- **[`mr_video_improved/`](./mr_video_improved/)**: The **V2 Improved** implementation. Features engine-level JSON enforcement, recursive "Self-Healing Slpits", and optimized multimodal fusion.

---

## 🚀 Comparison Summary (V2 vs Baseline)

| Metric | Baseline | **V2 Improved** | **Improvement** |
| :--- | :--- | :--- | :--- |
| **Total Pipe Latency** | 761.3s | **576.7s** | **+24.2% Faster** |
| **Question Accuracy** | 66.7% | **73.3%** | **+10.0% Gain** |
| **JSON Consistency** | Failing | **100% Solid** | **Native Enforcement** |
| **Dense Scene Splits** | 0 (Fail) | **1 (Healed)** | **Recursive Map** |

---

## ⚡ V2 "Turbo" Features

- 🏎️ **Native JSON Engine**: Uses Ollama's engine-level `format: 'json'` to guarantee valid structured data on the first attempt, eliminating the 150s "Retry Loop" bottleneck.
- 🛠️ **Self-Healing Map (Recursive Split)**: Automatically detects when a clip is too dense/complex for the VLM and recursively splits it into 5s sub-clips until successful.
- 📡 **SSH-Cluster Manager**: Full orchestration of master-worker node communication, automatic code synchronization, and distributed metric aggregation.
- 🎨 **Enhanced Analytics**: Comprehensive dashboarding of token consumption, confidence calibration, and category-wise performance.

---

## 📊 Latest V2 Benchmarks
> *Run ID: run_v2_20260330_222940*

- **Retrieval (RE) Accuracy**: 100%
- **Temporal Grounding (TG) Accuracy**: 100%
- **Reasoning (REAS) Accuracy**: 100%
- **Mean VLM Latency**: 11.0s (vs Baseline's 18+s)

---

## 🛠️ How to Run

1. **Setup**: Install requirements in each folder.
   ```bash
   pip install -r mr_video_improved/requirements.txt
   ```
2. **Execute Improved Version**: 
   ```bash
   cd mr_video_improved
   python3 run_improved.py --youtube "<URL>" --questions "../questions.json"
   ```

---

*This project was developed to eliminate the "Retry-Loop" bottleneck in distributed AI video understanding pipelines.*
