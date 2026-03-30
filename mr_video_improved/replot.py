import os
from evaluate.plot_comparisons import ComparisonPlotter

def main():
    # Paths for the last successful run
    baseline_path = "/home/lokesh2_hadoop/bds_project/mr_video/data/metrics/run_20260330_182611.json"
    improved_run_id = "run_v2_20260330_222940"
    improved_path = f"/home/lokesh2_hadoop/bds_project/mr_video/data/runs/{improved_run_id}/metrics/run_{improved_run_id}.json"
    output_dir = f"/home/lokesh2_hadoop/bds_project/mr_video/data/runs/{improved_run_id}/plots"

    print(f"📈 Re-plotting dashboard for {improved_run_id}...")
    
    plotter = ComparisonPlotter(output_dir)
    plotter.create_full_report(baseline_path, improved_path)
    
    print(f"\n✨ NEW PLOTS GENERATED IN: {output_dir}")
    print("Files created:")
    for f in os.listdir(output_dir):
        if f.endswith(".png"):
            print(f" - {f}")

if __name__ == "__main__":
    main()
