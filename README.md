# Experiment 7: Profiling and GPU Utilization

**KLE Technological University**  
**Lab Manual | 2-Hour Experiment | Single-GPU Workstation**

## 1. Aim

To profile a GPU workload, identify performance bottlenecks, and improve GPU utilization by overlapping data transfer with computation using pinned host memory and multiple CUDA streams.

## 2. Learning Outcomes

- Capture and analyze GPU execution timelines using PyTorch Profiler.
- Identify idle GPU gaps and host-to-device data transfers.
- Classify GPU kernels as compute-bound or memory-bound using arithmetic intensity.
- Understand pageable and pinned host memory.
- Implement asynchronous data transfers using CUDA streams.
- Apply double buffering to overlap data transfer and computation.
- Compare GPU utilization and execution time before and after optimization.

## 3. Experiment Overview

This experiment compares two GPU execution approaches:

| Baseline Execution | Optimized Execution |
|---|---|
| Pageable host memory | Pinned host memory |
| Single/default CUDA stream | Two CUDA streams |
| Blocking memory transfers | Non-blocking memory transfers |
| Sequential copy and computation | Overlapping copy and computation |
| GPU may remain idle during transfers | Better GPU utilization through pipelining |

The optimized implementation uses pinned memory, two CUDA streams, CUDA events, and double buffering to improve execution efficiency.

## 4. Technologies Used

- Python 3.9+
- PyTorch with CUDA
- `torch.profiler`
- NVIDIA CUDA GPU
- `nvidia-smi`
- Perfetto or Chrome Tracing
- Nsight Systems (optional)
- Matplotlib

## 5. Repository Structure

```text
PGC--EXP-8/
│
├── data/
│   ├── smi_baseline.csv
│   ├── smi_optimized.csv
│   ├── trace_baseline.json
│   └── trace_optimized.json
│
├── images/
│   ├── 01_baseline_execution.png
│   ├── 02_optimized_execution.png
│   ├── 03_trace_comparison.png
│   ├── 04_perfetto_baseline_timeline.png
│   ├── 05_perfetto_optimized_timeline.png
│   ├── kernel_and_transfer_analysis.png
│   ├── performance_comparison_dashboard.png
│   ├── profiler_timeline_breakdown.png
│   └── smi_utilization_profile.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── analyze_trace.py
│   └── gpu_workload.py
│
└── README.md
```

## 6. Implementation

### Step 1: Environment Setup

Check the NVIDIA GPU and Python installation.

```bash
nvidia-smi
python --version
```

Install PyTorch with CUDA support:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Step 2: Baseline GPU Execution

Run the workload using pageable host memory and the default CUDA stream.

```bash
python gpu_workload.py --mode baseline --profile
```

The baseline execution performs the following operations sequentially:

1. Copies input data from CPU memory to GPU memory.
2. Executes matrix multiplication (GEMM).
3. Performs ReLU, multiplication, and addition operations.
4. Performs sum reduction.
5. Copies the result back to CPU memory.

The execution trace is saved as `trace_baseline.json`.

### Step 3: Analyze the Baseline Timeline

Analyze the profiler trace:

```bash
python analyze_trace.py trace_baseline.json
```

Observe:

- GPU kernel execution time.
- Memory transfer time.
- GPU utilization.
- Idle gaps between kernels.
- Host-to-device and device-to-host transfers.

### Step 4: Optimized GPU Execution

The optimized implementation uses:

- Pinned host memory through `.pin_memory()`.
- Two CUDA streams for data transfer and computation.
- Non-blocking memory transfers.
- Double buffering.
- CUDA events for synchronization.

Run the optimized workload:

```bash
python gpu_workload.py --mode optimized --profile
```

The optimized trace is saved as `trace_optimized.json`.

### Step 5: Compare Both Executions

Run the trace analyzer:

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

Compare the baseline and optimized versions using:

- Total execution time.
- GPU utilization.
- Kernel busy time.
- Idle gaps.
- Copy and computation overlap.
- Execution throughput.

## 7. Results and Visualizations

The following screenshots and generated graphs document the experiment.

### 7.1 Baseline and Optimized Execution

**Baseline Execution**

![Baseline Execution](images/01_baseline_execution.png)

**Optimized Execution**

![Optimized Execution](images/02_optimized_execution.png)

### 7.2 Trace Comparison

![Trace Comparison](images/03_trace_comparison.png)

### 7.3 Perfetto Timeline Analysis

**Baseline Timeline**

![Baseline Perfetto Timeline](images/04_perfetto_baseline_timeline.png)

**Optimized Timeline**

![Optimized Perfetto Timeline](images/05_perfetto_optimized_timeline.png)

The timelines help identify sequential execution, idle periods, and the overlap between memory transfers and GPU computation.

### 7.4 Kernel and Transfer Analysis

![Kernel and Transfer Analysis](images/kernel_and_transfer_analysis.png)

### 7.5 Performance Comparison Dashboard

![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

### 7.6 Profiler Timeline Breakdown

![Profiler Timeline Breakdown](images/profiler_timeline_breakdown.png)

### 7.7 GPU Utilization Profile

![GPU Utilization Profile](images/smi_utilization_profile.png)

## 8. Performance Analysis

The lab manual provides the following sample reference results for a mid-range GPU. Actual results depend on the GPU hardware, driver, and system configuration.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total execution time | 4.76 s | 2.62 s |
| Time per batch | 23.8 ms | 13.1 ms |
| Throughput | 42 batches/s | 76 batches/s |
| Average GPU utilization | Approximately 55% | Approximately 96% |
| Kernel busy time / window | 52% | 94% |
| Idle gaps greater than 50 µs | 9 | 0 |

**Reference speedup:** Approximately 1.82×.

These are illustrative values from the lab manual, not a substitute for measurements from the actual experiment.

## 9. Key Concepts

### GPU Utilization

GPU utilization indicates how actively the GPU is performing work. Idle time caused by data transfers or CPU-side delays can reduce effective GPU utilization.

### Pinned Memory

Pinned memory is page-locked host memory that allows the GPU DMA engine to access data directly. It supports asynchronous memory transfers.

### CUDA Streams

CUDA streams allow GPU operations to be scheduled independently. Using separate streams for copying and computation can enable overlapping execution.

### Double Buffering

Two GPU buffers allow one batch to be processed while the next batch is being transferred, improving pipeline efficiency.

### Arithmetic Intensity

Arithmetic intensity is the ratio of floating-point operations to bytes transferred from GPU memory.

\[
AI = \frac{\text{FLOPs}}{\text{Bytes moved}}
\]

A higher arithmetic intensity generally indicates a more compute-intensive workload.

## 10. Observations

- The baseline implementation performs data transfers and computation sequentially.
- Pageable memory introduces additional overhead during data transfers.
- Pinned memory supports asynchronous host-to-device transfers.
- Two CUDA streams allow data transfers and computation to overlap.
- Double buffering helps prevent a buffer from being overwritten while it is still being used.
- Profiling helps identify performance bottlenecks and understand GPU execution behavior.

## 11. Viva Questions

**1. Define GPU utilization. Why can `nvidia-smi` show 100% even when the GPU is not fully efficient?**

GPU utilization indicates the percentage of time the GPU is actively executing work during the sampling interval. It does not necessarily indicate that all GPU processing units are being used efficiently.

**2. Why is pinned memory faster than pageable memory?**

Pinned memory is page-locked and can be accessed directly by the GPU DMA engine. This avoids the extra staging-buffer copy required for pageable memory and supports asynchronous transfers.

**3. Why does overlapping copy and computation need two streams and two device buffers?**

Separate streams allow data transfers and computation to be scheduled independently. Two device buffers allow one batch to be processed while another batch is being transferred.

**4. Define arithmetic intensity and ridge point. Is GEMM always compute-bound?**

Arithmetic intensity is the number of floating-point operations performed per byte of memory transferred. The ridge point is the ratio of peak compute performance to peak memory bandwidth. GEMM is often compute-bound for sufficiently large matrices, but small matrices may behave differently.

**5. Why might the speedup be less than the theoretical limit?**

Possible reasons include hardware limitations, memory bandwidth, synchronization overhead, transfer latency, and insufficient computation to hide data-transfer time.

**6. Why must the checksum of both versions match?**

The checksum verifies that the baseline and optimized implementations produce equivalent results. Performance improvements are only valid if correctness is maintained.

## 12. Conclusion

The experiment demonstrates how GPU profiling can identify performance bottlenecks caused by sequential memory transfers and computation. By using pinned host memory, two CUDA streams, and double buffering, data transfers can overlap with GPU computation. This approach can improve GPU utilization, reduce execution time, and make GPU workloads more efficient while maintaining computational correctness.

## 13. References

- KLE Technological University – Experiment 7: Profiling and GPU Utilization Lab Manual.
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch Profiler Documentation](https://pytorch.org/docs/stable/profiler.html)
- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)

---

**Experiment:** 7 – Profiling and GPU Utilization  
**Institution:** KLE Technological University
