
import pandas as pd
import matplotlib.pyplot as plt
import os

# Project folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
IMAGE_DIR = os.path.join(BASE_DIR, "..", "images")

os.makedirs(IMAGE_DIR, exist_ok=True)


def load_gpu_data(filename):
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert GPU utilization to numbers
    util_col = next(c for c in df.columns if "utilization.gpu" in c)
    memory_col = next(c for c in df.columns if "memory.used" in c)

    df["GPU Utilization"] = (
        df[util_col].astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .astype(float)
    )

    df["Memory Used"] = (
        df[memory_col].astype(str)
        .str.replace("MiB", "", regex=False)
        .str.strip()
        .astype(float)
    )

    return df


# Load actual monitoring data
baseline = load_gpu_data("smi_baseline.csv")
optimized = load_gpu_data("smi_optimized.csv")

# Chart 1: GPU utilization comparison
plt.figure(figsize=(10, 5))
plt.plot(baseline["GPU Utilization"], label="Baseline")
plt.plot(optimized["GPU Utilization"], label="Optimized")
plt.xlabel("Monitoring Sample")
plt.ylabel("GPU Utilization (%)")
plt.title("GPU Utilization: Baseline vs Optimized")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "gpu_utilization_comparison.png"))
plt.close()

# Chart 2: GPU memory usage comparison
plt.figure(figsize=(10, 5))
plt.plot(baseline["Memory Used"], label="Baseline")
plt.plot(optimized["Memory Used"], label="Optimized")
plt.xlabel("Monitoring Sample")
plt.ylabel("GPU Memory Used (MiB)")
plt.title("GPU Memory Usage: Baseline vs Optimized")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, "gpu_memory_comparison.png"))
plt.close()

print("Charts generated successfully!")
print("Saved in:", IMAGE_DIR)
