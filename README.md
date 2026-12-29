# CUDA from scratch

Small CUDA kernels I wrote while learning GPU programming on a 4 GB laptop GPU, with measurements for the memory and matrix multiply ones.

**The main lesson so far:** a GPU is often slow because it is waiting for data, not because it is short on compute.

## What I found

### 1. Fewer memory reads did not mean the same speedup

Tiling a 1024 x 1024 matrix multiply cuts per-thread VRAM reads by 16x on paper. The real speedup was 1.3x.

| Kernel | Time | Throughput |
|---|---|---|
| Straightforward | 8.2 ms | ~260 GFLOP/s |
| Tiled, 16 x 16 | 6.2 ms | ~350 GFLOP/s |
| Tiled, 32 x 32 | 6.6 ms | ~325 GFLOP/s |

The likely reason is that the simple version was already saving reads: threads in the same warp share a fetch, and the cache covers part of the rest. I have not confirmed this with a profiler yet.

The bigger tile was about 7% slower. The two tile sizes were run 5 times each and their timings never overlapped (6.1-6.3 ms against 6.6-6.7 ms).

### 2. VRAM is about 20x slower than shared memory

Measured with a pointer chase, one thread, 10,000 dependent reads.

| Memory | Cycles per read |
|---|---|
| Shared memory, 4 KB | 23 |
| VRAM, 4 KB (fits in cache) | 41 |
| VRAM, 256 MB (does not fit in cache) | 468 |

### 3. GPU against CPU

The straightforward GPU kernel took 8.2 ms. A naive single-core CPU loop took about 1,280 ms, so the GPU was about 156x faster. This is not a comparison with an optimized CPU library such as OpenBLAS, which would be far quicker than my loop.

Every matrix result was compared with the CPU answer, with 0 mismatches.

## Kernels

| Folder | What it covers |
|---|---|
| `01_add` | Vector add: threads, blocks, copying between RAM and VRAM |
| `02_saxpy` | SAXPY, with the full host program |
| `03_shared` | Reversing each block: shared memory and `__syncthreads()` |
| `04_memory` | Read latency of shared memory, cache and VRAM |
| `05_matmul` | Matrix multiply, straightforward and tiled |

## Ideas in my own words

- **Finding your element:** `i = blockIdx.x * blockDim.x + threadIdx.x`
- **2D data in 1D memory:** `index = row * width + column`
- **`__shared__` is a label.** It says where the data lives: on the chip, visible to one block.
- **`__syncthreads()` is a function.** It says when it is safe to continue. Tiling needs it twice: after filling the tile, so nobody reads an empty slot, and after using it, so nobody overwrites a value that is still needed.
- **Tiling:** bring one small piece into shared memory, reuse it as much as possible, then bring the next.

## Run it

Needs an NVIDIA GPU and the CUDA toolkit.

```bash
cd 05_matmul
nvcc -O2 tiled.cu -o tiled
./tiled
```

In the output, `galat` is the number of wrong results, so `galat = 0` means every value matched. `tez` means faster.

**Setup:** RTX 3050 Laptop GPU (4 GB), Ryzen 5 7535HS, Ubuntu 24.04 on WSL2, CUDA 13.5.

## Next

- Profile the matrix multiply to find where the remaining time goes
- Compare against cuBLAS

Earlier work: [llm-inference-4gb](https://github.com/Vaidik-Dave23/llm-inference-4gb), LLM inference benchmarks on the same laptop.
