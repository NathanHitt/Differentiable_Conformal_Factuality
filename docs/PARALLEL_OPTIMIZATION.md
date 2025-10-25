# Parallel Hyperparameter Optimization Guide

## The Thread Oversubscription Problem

### Issue

When running hyperparameter optimization with multiple workers on a multi-CPU system, you may experience **slower performance than single-threaded execution**. This happens due to **thread oversubscription**.

### Root Cause

**Example: 8-CPU VM with 7 workers**

- **7 joblib workers** (separate processes)
- **Each PyTorch process uses 8 threads by default**
- **Total: 7 × 8 = 56 threads competing for 8 CPUs**

This causes:
1. **Massive context switching**: OS constantly switching between 56 threads on 8 cores
2. **Cache thrashing**: Threads evicting each other's data from CPU caches
3. **Memory bandwidth saturation**: All threads competing for memory access
4. **Reduced performance**: Can be 2-10x slower than optimal configuration

### How to Detect

Check your current thread configuration:

```python
import torch
import os

print(f'PyTorch threads: {torch.get_num_threads()}')
print(f'OMP_NUM_THREADS: {os.environ.get("OMP_NUM_THREADS", "not set")}')
```

If `torch.get_num_threads()` returns a high number (like 8) and you're using multiple workers, you have oversubscription.

---

## Solution (Already Implemented)

The optimization framework has been fixed to use proper thread management:

### What Changed

**File**: `src/optimization/optimization_framework.py`

**Before**:
```python
results = Parallel(n_jobs=self.config.n_workers, verbose=0)(
    delayed(trial_fn)(params, alpha, return_model=False)
    for params in tqdm(combinations, desc=desc, ncols=100)
)
```

**After**:
```python
from joblib import parallel_backend

# Use loky backend with thread management to avoid oversubscription
# Each worker gets 1 thread to prevent: n_workers * n_threads > n_cpus
with parallel_backend('loky', inner_max_num_threads=1):
    results = Parallel(n_jobs=self.config.n_workers, verbose=0)(
        delayed(trial_fn)(params, alpha, return_model=False)
        for params in tqdm(combinations, desc=desc, ncols=100)
    )
```

### How It Works

- `parallel_backend('loky', inner_max_num_threads=1)`: Forces each worker to use **only 1 thread**
- With 7 workers: 7 × 1 = **7 threads total** (perfect for 8 CPUs)
- Leaves 1 CPU free for OS and other tasks

---

## Optimal Worker Configuration

### For Different CPU Counts

| CPUs | Recommended Workers | Threads per Worker | Total Threads |
|------|---------------------|-------------------|---------------|
| 4    | 3                   | 1                 | 3             |
| 8    | 7                   | 1                 | 7             |
| 16   | 15                  | 1                 | 15            |
| 32   | 31                  | 1                 | 31            |

**Rule of thumb**: Use `n_workers = n_cpus - 1` to leave one CPU for the main process and OS.

### Config Example

In your optimization config JSON:

```json
{
  "training_config": {
    "n_workers": 7,  // For 8-CPU machine
    ...
  }
}
```

---

## Alternative Approaches (If Needed)

### Option 1: Set Environment Variables (Global)

Add to your script **before importing torch**:

```python
import os

# Set threading for all parallel libraries
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import torch
torch.set_num_threads(1)
```

### Option 2: Fewer Workers, More Threads Each

For 8 CPUs, you could also use:
- **4 workers × 2 threads = 8 total**
- **2 workers × 4 threads = 8 total**

This may be better for:
- Memory-intensive workloads (fewer process copies)
- Tasks with good multi-threading support

To implement:

```python
with parallel_backend('loky', inner_max_num_threads=2):
    results = Parallel(n_jobs=4, verbose=0)(...)
```

### Option 3: Run Script with Environment Variables

```bash
# Set threading limits before running
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python3.10 src/optimization/optimization_cli.py config.json
```

---

## Performance Comparison

### Expected Speedup

**8-CPU Machine Example:**

| Configuration | Threads | Performance |
|--------------|---------|-------------|
| 1 worker, 8 threads | 8 | Baseline (1x) |
| 7 workers, 8 threads each | 56 | **0.3-0.5x** (SLOWER!) |
| 7 workers, 1 thread each | 7 | **5-6x** (optimal) |

### Why Not Perfect Linear Speedup?

Even with optimal configuration, you won't get perfect 7x speedup because of:
- **Amdahl's Law**: Some parts of code can't be parallelized
- **Memory bandwidth**: All workers share same RAM
- **I/O bottlenecks**: Dataset loading, file writing
- **Python GIL**: Some Python operations are single-threaded

Typical real-world speedup: **4-6x with 7 workers**

---

## Debugging Performance Issues

### 1. Check Thread Usage During Runtime

```bash
# Monitor CPU usage
htop

# Look for:
# - Are all CPUs at 100%? (Good)
# - Is CPU usage < 50%? (Bad - thread contention)
# - Are you seeing 100+ threads? (Bad - oversubscription)
```

### 2. Profile with cProfile

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Run your optimization
search.run_alpha_sweep()

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

### 3. Test Different Worker Counts

```bash
# Test 1 worker (baseline)
time python3.10 optimization_cli.py config.json --workers 1

# Test 4 workers
time python3.10 optimization_cli.py config.json --workers 4

# Test 7 workers
time python3.10 optimization_cli.py config.json --workers 7
```

Compare wall-clock time to find optimal configuration for your specific workload.

---

## Summary

✅ **Fix Applied**: The optimization framework now uses `inner_max_num_threads=1` to prevent oversubscription

✅ **Recommended**: Use `n_workers = n_cpus - 1` for optimal performance

✅ **Expected**: 4-6x speedup on 8-CPU machine with 7 workers (vs 1 worker)

⚠️ **Avoid**: Using `n_workers * threads_per_worker > n_cpus` causes slowdown

For questions or issues, see [PyTorch Threading Documentation](https://pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html) and [Joblib Parallel Documentation](https://joblib.readthedocs.io/en/latest/parallel.html).
