# CUDA from scratch

Small CUDA kernels from learning GPU programming on a 4 GB laptop GPU, with measurements for the memory and matrix multiply ones.

**Best result so far:** a matrix multiply that runs faster than NVIDIA's cuBLAS at 5 of the 6 sizes I tested, on an RTX 3050 Laptop GPU, and at 4 of 6 on an RTX 4050 Laptop GPU. It loses at every size on a Tesla T4.

**The main lesson so far:** a GPU is often slow because it is waiting for data, not because it is short on compute.

## Matrix multiply against cuBLAS

### RTX 3050 Laptop

Square, single precision, random inputs. Median of 41 rounds of wall-clock time, alternating the two, with no profiler attached.

| Size | This kernel | cuBLAS | Speedup | Throughput |
|---|---|---|---|---|
| 1024 | 0.530 ms | 0.571 ms | **1.08x** | 4.05 TFLOP/s |
| 1280 | 1.258 ms | 1.154 ms | 0.92x (slower) | 3.33 TFLOP/s |
| 1536 | 1.864 ms | 1.895 ms | 1.02x | 3.89 TFLOP/s |
| 2048 | 4.005 ms | 4.461 ms | **1.11x** | 4.29 TFLOP/s |
| 3072 | 14.15 ms | 16.13 ms | **1.14x** | 4.10 TFLOP/s |
| 4096 | 32.65 ms | 38.21 ms | **1.17x** | 4.21 TFLOP/s |

The largest difference from cuBLAS in any output value was 3.4e-04, at size 4096.

**What this does not show.** cuBLAS handles any size, shape and GPU. This kernel only handles square matrices whose size is a multiple of 256, and it was tuned on the RTX 3050 at 1024.

**Why 1280 loses (likely).** Each block computes a 128 x 256 piece, and one block runs per SM. Size 1280 needs 50 blocks on 16 SMs, so the last round has 2 blocks and 14 idle SMs. Sizes 1024, 2048, 3072 and 4096 divide evenly.

### RTX 4050 Laptop

The same kernel with no changes, compiled for this GPU and run on a friend's laptop, once in each of its three power modes. Times are from turbo mode:

| Size | This kernel | cuBLAS | Speedup, turbo | Rounds won, turbo | Speedup, performance | Speedup, default |
|---|---|---|---|---|---|---|
| 1024 | 0.295 ms | 0.294 ms | 1.00x (about even) | 5/41 | 0.99x | 1.01x |
| 1280 | 0.538 ms | 0.537 ms | 1.00x (about even) | 10/41 | 0.99x | 0.95x |
| 1536 | 0.855 ms | 0.914 ms | **1.07x** | 40/41 | 1.06x | 1.05x |
| 2048 | 1.974 ms | 2.135 ms | **1.08x** | 41/41 | 1.07x | 1.05x |
| 3072 | 6.672 ms | 7.122 ms | **1.07x** | 40/41 | 1.06x | 1.07x |
| 4096 | 15.11 ms | 16.68 ms | **1.10x** | 41/41 | 1.11x | 1.14x |

From 1536 up it was faster in all three modes, by 5% to 14%. At 1024 it is a tie, and at 1280 it was slower in every mode, by 0.3% to 5%.

The program used for these runs compared the outputs with cuBLAS but did not check separately for NaN values. The later versions in this repo do.

### On a Tesla T4 it loses

Same program on a Google Colab T4 (Turing, CUDA 13.0), first run:

| Size | This kernel | cuBLAS | Time vs cuBLAS | SMs kept busy |
|---|---|---|---|---|
| 1024 | 0.651 ms | 0.451 ms | 1.44x | 80% |
| 1280 | 1.668 ms | 0.748 ms | 2.23x | 62% |
| 1536 | 2.016 ms | 1.699 ms | 1.19x | 90% |
| 2048 | 5.523 ms | 3.616 ms | 1.53x | 80% |
| 3072 | 17.15 ms | 12.07 ms | 1.42x | 90% |
| 4096 | 35.43 ms | 30.06 ms | 1.18x | 98% |

"SMs kept busy" is calculated, not measured: the number of blocks divided by the slots they take up on 40 SMs. The worst loss is where the most SMs sit idle, and the smallest losses are where nearly all of them have work. That is not the whole story, since it still loses at 98%. A T4 SM has 64 cores against 128 on the RTX 3050, and the block, tile and register sizes were all chosen for the RTX 3050.

Changing the register cap (192 to 255) made no real difference on the T4.

### A smaller block is steadier

A second kernel (`chhoti` in `race/teen_team.cu`) computes 128 x 128 per block instead of 128 x 256, with two blocks per SM. Speedup over cuBLAS on the RTX 3050, same run for both:

| Size | 128 x 256 | 128 x 128 |
|---|---|---|
| 1024 | **1.11x** | 1.09x |
| 1280 | 0.85x | **0.99x** |
| 1536 | 1.01x | **1.10x** |
| 2048 | **1.13x** | 1.11x |
| 3072 | 1.12x | 1.12x |
| 4096 | **1.16x** | 1.14x |

It gives up a little at some sizes and nearly removes the loss at 1280. That 0.99x was a good run: measured again it was 0.96x to 0.97x, so 1280 is still a loss. I timed 12 versions of this kernel at 1280 (`race/chhoti_tune.cu`) and none beat cuBLAS.

### How it got there

GPU cycles at 1024 x 1024, measured with Nsight Compute (`ncu`). At best, the multiply-adds alone need about 524,000 cycles on this GPU.

| Kernel | Cycles | What changed |
|---|---|---|
| `matmul.cu` | 8,520,000 | Straightforward version |
| `jeb88.cu` | 1,505,000 | Each thread computes an 8 x 8 piece in registers |
| `jeb88k.cu` | 1,249,000 | Read A four values at a time, stepping `k` by 4 |
| `shaadi.cu` | 1,128,000 | Shared-memory tiles feeding the register blocks |
| `shaadi32.cu` | 1,095,000 | Deeper tiles, half as many barriers |
| `shaadi32c.cu` | 1,047,000 | Write C four values at a time, registers capped at 128 |
| `dbl.cu` | 980,000 | Double buffering: fetch the next tile while computing this one |
| `bada2.cu` | 863,000 | 8 x 16 register blocks |
| `race/j16rowlmend.cu` | **763,000** | A stored transposed in shared memory, registers capped at 208 |
| cuBLAS | 848,000 | |

(`jeb` is Hindi for pocket: registers. `shaadi` is a wedding: tiling married to register blocking.)

### What went wrong on the way

- **Writing C four values at a time first made it 6% slower.** It pushed register use up, so only one block fitted on each SM instead of two. Capping registers at 128 brought the second block back and turned it into a win.
- **Smaller blocks (`chhoti.cu`) were about 38% slower,** even with more blocks per SM. Threads spent much longer waiting on shared memory.
- **Dividing the work evenly was not enough.** For 1280 I tried 160 x 160 blocks, which give exactly 4 per SM. It was the slowest of the three block sizes there, at 0.82x.
- **One thing I cannot explain yet.** The final kernel uses 207 registers with no cap and takes 866,000 cycles. Capped at 208, it takes 763,000. The compiler is probably ordering the instructions differently.

### Who did what

I built this with an AI assistant (Claude). I typed the kernels up to `shaadi32c.cu` with its guidance, and ran and profiled everything on my laptop. Stepping `k` by 4 and double buffering were my ideas. Claude wrote the code for `khidki.cu`, `dbl.cu`, `dbl2.cu`, `bada2.cu`, the final kernels in `race/` and the benchmarks. The 128 x 256 kernel was the fastest of 16 generated and timed variants. Rewriting these from memory is next on my list.

## Other findings

### 1. Fewer memory reads did not mean the same speedup

Tiling a 1024 x 1024 matrix multiply cuts per-thread VRAM reads by 16x on paper. The real speedup was 1.3x.

| Kernel | Time | Throughput |
|---|---|---|
| Straightforward | 8.2 ms | ~260 GFLOP/s |
| Tiled, 16 x 16 | 6.2 ms | ~350 GFLOP/s |
| Tiled, 32 x 32 | 6.6 ms | ~325 GFLOP/s |

The likely reason is that the simple version was already saving reads: threads in the same warp share a fetch, and the cache covers part of the rest. Profiling later pointed to L1 cache throughput as the limit, not VRAM.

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

At 1024 x 1024, every kernel's result was compared with the CPU answer, with 0 mismatches.

## Kernels

| Folder | What it covers |
|---|---|
| `01_add` | Vector add: threads, blocks, copying between RAM and VRAM |
| `02_saxpy` | SAXPY, with the full host program |
| `03_shared` | Reversing each block: shared memory and `__syncthreads()` |
| `04_memory` | Read latency of shared memory, cache and VRAM |
| `05_matmul` | Matrix multiply, from straightforward to faster than cuBLAS |

## Ideas in my own words

- **Finding your element:** `i = blockIdx.x * blockDim.x + threadIdx.x`
- **2D data in 1D memory:** `index = row * width + column`
- **`__shared__` is a label.** It says where the data lives: on the chip, visible to one block.
- **`__syncthreads()` is a function.** It says when it is safe to continue. Tiling needs it twice: after filling the tile, so nobody reads an empty slot, and after using it, so nobody overwrites a value that is still needed.
- **Tiling:** bring one small piece into shared memory, reuse it as much as possible, then bring the next.

## Run it

Needs an NVIDIA GPU and the CUDA toolkit.

The race against cuBLAS (use your own GPU's `-arch`; `sm_86` is the RTX 30 series):

```bash
cd 05_matmul/race
nvcc -std=c++17 -O2 -arch=sm_86 --maxrregcount=208 check.cu -o check -lcublas
./check
```

`tera` is this kernel, `tera/NV` below 1 means it was faster, `tera jeeta` is rounds won, and `max farq` is the largest difference from cuBLAS.

To compare the block sizes, build `teen_team.cu` the same way without `--maxrregcount`. There, above 1 means faster than cuBLAS.

A single kernel:

```bash
cd 05_matmul
nvcc -O2 tiled.cu -o tiled
./tiled
```

Here `galat` is the number of wrong results, so `galat = 0` means every value matched. `tez` means faster.

**Main setup:** RTX 3050 Laptop GPU (4 GB), Ryzen 5 7535HS, Ubuntu 24.04 on WSL2, CUDA 13.5.

## Next

- Rewrite the double-buffered kernel from memory
- Run the 128 x 128 kernel on the RTX 4050 and the T4

Earlier work: [llm-inference-4gb](https://github.com/Vaidik-Dave23/llm-inference-4gb), LLM inference benchmarks on the same laptop.
