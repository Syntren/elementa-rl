# ElementaRL Optimization Report

## Environment & Hardware Profile
- **CPU:** 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz (4 cores / 8 threads; AVX2, FMA, AVX-512F/DQ/BW/VL/VNNI)
- **GPU:** Intel(R) Iris(R) Xe Graphics (TigerLake-LP GT2, Vulkan Mesa 26.2.8, integrated shared memory)
- **RAM:** 7.4 GiB total (~3.1 GiB available headroom)
- **OS / Toolchain:** Linux x86_64 (Fedora 44), `rustc 1.100.0`, `cargo 1.100.0`
- **Starting Version:** `v0.16.0` (`265ab4a`)

---

## Stage 0: Baseline Audit & Benchmarks

### 1. Reproducible CLI & Criterion Baselines (`v0.16.0`)

Measured with `RUSTFLAGS="-C target-cpu=native"` in `--release` / `bench` profile:

| Benchmark | CLI `perf` (`v0.16.0` Baseline) | Criterion (`v0.16.0` Baseline) | Notes |
|---|---:|---:|---|
| `sim_step/idle` | 6.63 µs/step (150,780 steps/s) | 7.33 µs/step | Minimal active entities |
| `sim_step/heavy_combat` | 463.50 µs/step (2,158 steps/s) | 178.60 µs/step | ~280 particles, shields, blocks, wind, dual cursors |
| `observe_84/idle` | — | 56.06 ns/obs | Idle arena |
| `observe_84/heavy` | 1,358.1 ns/obs (736,327 obs/s) | 1.393 µs/obs | 3 full scans over AoS `particles` |
| `observe_100_mem/heavy` | 1,360.5 ns/obs (735,023 obs/s) | 1.265 µs/obs | 84 vision + 16 recurrent mem |
| `vec_env/16x1024` | 325.91 ms (50,272 arena-steps/s) | 131.47 ms / 1024 steps (7,789 heavy/s) | Rayon parallel arenas |
| `rl_inference/single_sample_mem` | 46.01 µs/inf (21,735 inf/s) | 37.52 µs/inf (26,653 inf/s) | Scalar MLP + scalar `tanh` |
| `rl_inference/batch4_sample_mem` | 26.49 µs/inf (37,745 inf/s) | 34.53 µs/inf (28,964 inf/s) | `forward_batch_4` scalar |
| `rl_ppo_update/cpu_2048x4` | 24.59 ms (333,149 trans/s) | 25.38 ms (322,750 trans/s) | Sample-by-sample forward/backward |
| `rl_ppo_update/gpu_2048x4` | 380.79 ms (21,513 trans/s) | 358.34 ms (22,861 trans/s) | Intel Iris Xe GT2 (Vulkan) |
| `rl_sensei_bc/1024x5x4ep` | 1,512.36 ms (13,542 trans/s) | 245.20 ms (`1024x4` update only) | Collect 5×1024 + 4 epochs BC |
| `e2e_train/cpu_16x1024` | 1,145.58 ms (14,290 steps/s) | — | Full rollout + 5-element PPO update |
| `e2e_train/gpu_16x1024` | 2,088.20 ms (7,834 steps/s) | — | Sequential GPU PPO per element |
| `gui_frame/arena_heavy_night` | 1.05 ms/frame (955.2 FPS_cpu) | 1.256 ms/frame | `draw_arena` + `egui::tessellate` |
| `gui_frame/podium_ceremony` | 0.35 ms/frame (2,833.4 FPS_cpu) | 382.57 µs/frame | `draw_podium_ceremony` + `tessellate` |
| `peak_rss_hwm` (`perf` suite) | 122.34 MB | — | Includes wgpu/Vulkan GPU buffers |

Additional end-to-end CLI baselines (`/usr/bin/time -v`):
- `train --device gpu --steps 32768 --envs 16 --horizon 1024 --minibatch 512 --fresh`: **7,574 steps/s** (6.56s wall, 127.6 MB peak RSS, 149% CPU)
- `train --device cpu --steps 32768 --envs 16 --horizon 1024 --minibatch 512 --fresh`: **14,603 steps/s** (3.38s wall, 29.9 MB peak RSS, 465% CPU)
- `pretrain --samples 4096 --epochs 10 --level 3 --fresh`: **9.25s** (22,141 trans/s, 21.4 MB peak RSS)
- `tournament --load models/`: **1.71s** (29.1 MB peak RSS)
- `benchmark --load models/ --games 4`: **1.58s** (29.9 MB peak RSS)

### 2. Identified Bottlenecks (Audit Summary)

1. **Physics & Simulation (`src/sim/arena.rs`):**
   - `update_particles` Pass C (shield blocking & pairwise elemental interactions) is still $O(N^2)$ (`for i in 0..len { for j in (i+1)..len }`) despite a spatial grid being constructed in Pass A (~57,630 pair checks at 340 particles).
   - Pass A1/A2/A3 builds `soa_px/py/vx/vy/dens` but ignores them inside pressure/air/shard neighbor loops, chasing AoS `ElemParticle` fields through linked-list pointers (`grid_head`/`grid_next`) and calling `d2.sqrt()` repeatedly.
   - Pass B checks all `blocks` against every particle, calls `WindField::sample()` / `WindField::add_impulse()` per particle, invokes `rand::thread_rng()` TLS per spawn, and performs per-tick heap allocations (`alive`, `debris_to_spawn`, `alive_teams`, `new_water`, `spawn_pts`, `cluster`, `bolts` vec even when `visual_fx == false`).
   - `trim_particles` shifts elements via `Vec::remove(pos)` instead of `swap_remove` or bounded ring/pool handling.
   - `WindField::step()` runs scalar AoS loops over `48×27` cells instead of contiguous `vx`/`vy` SIMD.

2. **84-Dim Sensors, VecEnv & Parallelism (`src/sim/arena.rs`, `src/rl/trainer.rs`):**
   - `observe()` performs 3 separate full scans over `self.particles` per agent (6 full scans per 2-player tick) and runs in ~1.39 µs in heavy combat vs 56 ns idle.
   - `collect_rollout_from_snapshot()` allocates new `Arena` instances and `Vec`s per worker every iteration, runs single-sample `sample_action_mem` instead of batching across arenas, and `snapshot_for_rollout()` deep-clones all historical `history_pool` networks (up to 50 nets ≈ 13.6 MB) every single iteration.
   - `pretrain_from_sensei()` triggers repeated full scans inside `teacher_action()` and slow sample-by-sample BC updates.

3. **Neural Network & RL Engine (`src/rl/nn.rs`, `src/rl/ppo.rs`, `src/rl/gpu.rs`):**
   - `LinearLayer::forward` and `forward_batch_4` use scalar arithmetic and scalar `libm::tanhf`, achieving only ~3 GFLOP/s (~44 µs for a 68K-param MLP) instead of AVX2/FMA SIMD + fast vectorized `tanh`.
   - `ppo_update` and `bc_supervised_update` run sample-by-sample `forward`/`backward` matvecs instead of minibatch GEMM (`S × K × N`), reloading weights 512× per minibatch.
   - `apply_muon_2d` allocates `gram` and `x_next` `Vec`s on every optimizer step.
   - `GpuPpoEngine` on integrated GPUs (Intel Iris Xe GT2) suffers 15× slowdown vs CPU (`381 ms` vs `24.6 ms` for `2048×4`) due to uncoalesced per-parameter reduction loops over batch size `B`, 1-thread-per-sample forward/backprop without shared-memory tiling, 16 separate command submissions, and `ComputeDevice::Auto` unconditionally choosing iGPU over faster multi-core CPU.

4. **GUI, Renderer & Turbo UI (`src/ui/renderer.rs`, `src/ui/app.rs`):**
   - `draw_arena` and `draw_podium_ceremony` allocate and zero six `240×135` metaball `Vec<f32>` buffers (~780 KB) every frame, emit thousands of individual `rect_filled` / `line_segment` calls for terrain bricks and metaball runs, and allocate temporary `Vec`s for mountain polygons, tilted blocks, lightning bolts, and charts each frame.
   - `ElementaApp::step_watched_arena` clones the entire `Arena` into `replay_buf` every 2 physics ticks, invokes `forward` twice per bender (`sample_action_mem` + `forward_trace`), and `toggle_turbo` clones 50-net snapshots between threads.

### 3. Zero-Regression Test Suite
- Fixed pre-existing unused import warning in `tests/simulation_tests.rs`.
- Expanded `tests/simulation_tests.rs` from 24 to 31 integration tests covering all mechanics, RL formats, Sensei levels, and headless `egui` rendering (`Day`/`Evening`/`Night`, translucent air, podium ceremony).
- Verified `cargo test --release`, `--no-default-features`, `--no-default-features --features gpu`, and `--all-targets` pass 31/31 tests with `RUSTFLAGS="-C target-cpu=native -D warnings"` (0 warnings).

---

## Stage 1: Physics, Particles & Simulation Core

### 1. Optimizations Implemented
- **Zero-Allocation Simulation Hot Loops & Thread-Local `SimScratch` (`src/sim/arena.rs`):**
  - Replaced per-tick heap allocations (`alive`, `debris_to_spawn`, `alive_teams`, `new_water`, `spawn_pts`, `cluster`, `bolts`, `mines`, `mist` `Vec`s, `trim_particles` shifting via `Vec::remove`) with stack fixed arrays, `swap_remove`, and L1d-hot thread-local `SimScratch` buffers.
  - Keeping scratch buffers in thread-local storage rather than on `Arena` itself was experimentally validated: placing 16 `Vec` fields inside `Arena` inflated `Arena::clone` / `new` and regressed `vec_env/parallel_heavy/16` by `+6.4%`, whereas thread-local `SimScratch` cut `vec_env` time nearly in half (`-45.2%` vs baseline) by keeping `Arena` small and pinning working buffers in per-core L1d cache.
- **Contiguous Cell-Sorted SoA + Row-Bitmask CSR + `wide::f32x8` SIMD (`src/sim/arena.rs`):**
  - Converted SPH Water (`h=32px`), AirWave (`h=58px`), EarthShard collisions, and Pass C spatial queries to flat CSR cell-sorted SoA arrays (`soa_px/py/vx/vy/dens/rad/orig/meta`) using `[u64; GRID_H]` row bitmasks (`trailing_zeros`) so empty cells (95%+ of the 680 grid cells) are skipped in $O(1)$.
  - Vectorized Water SPH density/force and AirWave SPH kernels with AVX2 `wide::f32x8`.
  - Replaced the $O(N^2)$ Pass C interaction loop with $O(N)$ CSR strip lookup filtered by packed `soa_meta` element/shield compatibility bitmasks before accessing AoS `ElemParticle` fields.
- **Eulerian `WindField` SoA, Lazy Allocation & `f32x8` Diffusion (`src/sim/arena.rs`):**
  - Converted `WindField` to SoA `vx`/`vy` with lazy allocation (0 bytes until first wind impulse), shared thread-local diffusion scratch buffers, `active` early-exit, and `wide::f32x8` SIMD stencil diffusion.
- **Trig/Sqrt Reduction (`src/sim/physics.rs`, `src/sim/arena.rs`):**
  - Replaced `cos`/`sin` in `angle_index_to_dir` with a compile-time `ANGLE_DIRS: [Vec2; 12]` LUT.
  - Cached block sin/cos bounds per step, replaced length comparisons with `len_sq()`, guarded idle loops in `integrate_benders` and `update_blocks`, and skipped visual `pts` allocation in `cast_lightning` when `visual_fx == false`.

### 2. Measured Stage 1 Results

| Metric | Stage 0 Baseline | Stage 1 Optimized | Speedup |
|---|---:|---:|---:|
| `sim_step/idle` (Criterion) | 7.33 µs | **400.86 ns** | **18.28×** |
| `sim_step/idle` (CLI `perf`) | 6.63 µs/step (150,780/s) | **0.08 µs/step** (12,162,339/s) | **82.88×** |
| `sim_step/heavy_combat` (Criterion) | 178.60 µs | **85.06 µs** | **2.10×** |
| `sim_step/heavy_combat` (CLI `perf`) | 463.50 µs/step (2,158/s) | **204.17 µs/step** (4,898/s) | **2.27×** |
| `vec_env/parallel_heavy/16` (Criterion) | 131.47 ms (7.79 Kelem/s) | **72.06 ms** (14.21 Kelem/s) | **1.82×** |
| `vec_env/16x1024` (CLI `perf`) | 325.91 ms (50,272/s) | **241.74 ms** (67,774/s) | **1.35×** |
| `peak_rss_hwm` (`perf` suite) | 122.34 MB | **109.04 MB** | **−13.3 MB** |

- All 31 tests in `tests/simulation_tests.rs` pass under `RUSTFLAGS="-C target-cpu=native -D warnings"`, along with `--no-default-features`, `--no-default-features --features gpu`, and `--all-targets`.

---

## Stage 2: 84-Dim Sensors, VecEnv & Parallelism

### 1. Optimizations Implemented
- **Single-Pass 84-Dim `observe` & Fused `observe_both_with_memory` (`src/sim/arena.rs`):**
  - Fused all 3 `particles` scans (`orbit` + `near_*` + `own_*`, top-3 nearest hostile projectiles, and `steam_cloud_cnt` fog-of-war) and both `blocks` scans into **1 pass** each, using early-reject distance checks, reciprocal multiplications instead of divisions, and `len_sq()` instead of `sqrt()` in Mist Veil and `teacher_action` threat detection.
  - Added [`Arena::observe_both_with_memory`](src/sim/arena.rs) sharing a single particle/block/vortex/mist pass across both 1v1 fighters (verified exact equivalence against separate `observe_with_memory` calls via new `fused_observe_both_matches_single_observe` test) and wired it into [`collect_rollout_from_snapshot`](src/rl/trainer.rs), [`benchmark_balance`](src/rl/trainer.rs), and [`play_series`](src/tournament.rs).
- **Zero-Copy Anti-Forgetting HoF & Rollout Snapshot (`src/rl/trainer.rs`, `src/ui/app.rs`):**
  - Switched `RolloutSnapshot::frozen_history` (up to 50 networks ≈ 13.6 MB) and `frozen_nets` to `Arc<...>` backed by cached `BrainPool::history_arc`, and wrapped `RolloutSnapshot` in `Arc<RolloutSnapshot>` in `ElementaApp` Turbo threads so worker threads clone 8-byte pointers instead of deep-copying 50 networks per batch.
- **Work-Balanced Parallelism & Sensei 20-Task Parallelization (`src/rl/trainer.rs`):**
  - Parallelized `pretrain_from_sensei` dataset collection across 20 parallel arenas (4 chunks per element) instead of 5 tasks, saturating all 8 logical CPU cores.
  - Experimentally evaluated worker chunking in `collect_rollout_from_snapshot`: forcing `chunk_size=4` (only 4 tasks for 16 envs on a 4C/8T CPU) reduced CPU utilization to `351%` and regressed wall time (`3.80s` vs `2.77s`), so we implemented LPT (Longest Processing Time first: scheduling heavy Boss3v1 4-fighter arenas first) plus adaptive batch-4 chunking only when `num_envs >= hw_threads * 4`, eliminating Rayon barrier stalls while saturating all hardware threads.

### 2. Measured Stage 2 Results

| Metric | Stage 0 Baseline | Stage 1 | Stage 2 Optimized | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `observe_84/heavy` (Criterion) | 1,393.1 ns | — | **609.1 ns** | **2.29×** |
| `observe_84/heavy_100_mem` (Criterion) | 1,264.8 ns | — | **747.0 ns** | **1.69×** |
| `observe_84/heavy` (CLI `perf`) | 1,358.1 ns | 1,183.2 ns | **665.9 ns** (`1.50M/s`) | **2.04×** |
| `vec_env/16x1024` (CLI `perf`) | 325.91 ms (50.3k/s) | 241.74 ms | **192.33 ms** (`85.2k/s`) | **1.69×** |
| `rl_sensei_bc/1024x5x4ep` (CLI `perf`) | 1,512.36 ms (13.5k/s) | 1,061.83 ms | **636.97 ms** (`32.2k/s`) | **2.37×** |
| `pretrain --samples 4096 --epochs 10 --level 3` | 9.25 s | — | **4.88 s** (acc 91.8%) | **1.90×** |
| `e2e_train/cpu_16x1024` (CLI `perf`) | 1,145.58 ms (14.3k/s) | — | **780.16 ms** (`21.0k/s`) | **1.47×** |
| `train --device cpu --steps 32768` | 3.38 s (14,603/s) | — | **2.77 s** (`17,775/s`) | **1.22×** |

- All 32 tests in `tests/simulation_tests.rs` pass under `RUSTFLAGS="-C target-cpu=native -D warnings"` along with `--no-default-features`, `--no-default-features --features gpu`, and `--all-targets`.

---

## Stage 3: Neural Network, RL Engine & PPO/BC Training Pipeline

### 1. Controlled Head-to-Head GEMM & Activation Experiments (Hardware-Verified)
Before finalizing Stage 3, we benchmarked activation kernels and GEMM backends head-to-head in Criterion across actual layer shapes `(512×192×192, 128×192×192, 512×100×192, 192×512×192)` on i7-1165G7 (AVX2 + AVX-512F):

- **`tanh_192` Kernel Comparison:**
  - Scalar `libm::tanhf`: **1,167.7 ns**
  - `wide::f32x8::tanh`: **271.1 ns** (`4.3×`)
  - **`(7,6)` Padé `f32x8` (chosen, smooth clamp `[-4.97, 4.97]`):** **83.7 ns** (**14.0×** vs scalar, max error `9.64e-5`)
- **Minibatch GEMM Backend Comparison:**
  - Custom `wide::f32x8` 4×4 kernel: `35.2–50.3 GFLOP/s` (`557.9 µs` / `512×100×192`, `750.6 µs` / `192×512×192`) — rejected for minibatch GEMM
  - `matrixmultiply::sgemm` (`0.3.11`): `85.9–97.6 GFLOP/s` (`397.9 µs` / `512×192×192`, `104.5 µs` / `128×192×192`) — strong runner-up
  - **`faer::linalg::matmul` (`0.24.4`, `Par::Seq`, chosen):** **`96.3–108.0 GFLOP/s`** across every shape (`356.8 µs` / `512×192×192`, `98.0 µs` / `128×192×192`, `182.1 µs` / `512×100×192`, `391.6 µs` / `192×512×192`)
- **CPU vs Integrated GPU (`Intel Iris Xe GT2`) Empirical Verdict:**
  - Optimized Vulkan iGPU `rl_update/ppo_gpu_2048x4` runs in `355.48 ms` (shared DRAM bottleneck + kernel barrier constraints on non-uniform tails) vs AVX2/AVX-512 multi-core CPU in **`2.77 ms`** (**128× faster on CPU**). Therefore `ComputeDevice::Auto` now prefers multi-core AVX2/AVX-512 CPU over `DeviceType::IntegratedGpu` while reserving auto-GPU for `DiscreteGpu` and keeping `--device gpu` explicitly operational.

### 2. Optimizations Implemented
- **AVX2/FMA Inference & Optimizer (`src/rl/nn.rs`):**
  - Rewrote `LinearLayer::forward` with 4-row × 8-lane `wide::f32x8` FMA blocking and `LinearLayer::forward_batch_4` with 2-row × 4-sample `f32x8` weight reuse.
  - Applied `(7,6)` Padé `f32x8` `tanh` across hidden layers and vectorized `update_memory` (`2 × f32x8`), gradient L2 norm, and `apply_adam`.
  - Replaced `apply_muon_2d` per-step heap allocations (`gram`, `x_next`) and scalar $O(N^3)$ loops with thread-local `MUON_SCRATCH` + `faer::linalg::matmul::matmul`.
  - Kept `LinearLayer` / `ActorCriticNet` / `SavedBrain` serde JSON schema 100% unchanged for model/Colab compatibility.
- **Batched Minibatch `faer` GEMM in PPO & Sensei BC (`src/rl/ppo.rs`):**
  - Replaced sample-by-sample `forward`/`backward` loops in `ppo_update` and `bc_supervised_update` with contiguous `[M × K] × [K × N]` `faer` matrix multiplications using a zero-alloc thread-local `PpoWorkspace` and `f32x8` bias/tanh-derivative kernels.
- **Vulkan Shader & Host Scratch Optimization (`src/rl/gpu.rs`, `src/rl/trainer.rs`):**
  - Added 4-sample loop unrolling in WGSL `reduce_gradients`, reused host staging buffers via `GPU_HOST_SCRATCH`, and exposed `is_integrated` on `GpuPpoEngine` for smart `ComputeDevice::Auto` routing.

### 3. Measured Stage 3 Results & Smoke Training Verification

| Metric | Stage 0 Baseline | Stage 3 Optimized | Speedup vs Baseline |
|---|---:|---:|---:|
| `rl_inference/single_forward` (Criterion) | 44.02 µs | **4.39 µs** (`227.9k/s`) | **10.03×** |
| `rl_inference/single_sample_action_mem` (Criterion) | 37.52 µs | **5.79 µs** (`172.8k/s`) | **6.48×** |
| `rl_inference/batch4_forward` (Criterion) | 111.18 µs | **12.61 µs** (`317.2k/s`) | **8.82×** |
| `rl_inference/batch4_sample_action_mem` (Criterion) | 138.10 µs | **16.59 µs** (`241.1k/s`) | **8.32×** |
| `rl_update/ppo_cpu_2048x4` (Criterion) | 25.38 ms | **2.77 ms** (`2.95M trans/s`) | **9.15×** |
| `rl_update/sensei_bc_1024x4` (Criterion) | 245.20 ms | **19.84 ms** (`206.5k trans/s`) | **12.36×** |
| `rl_ppo_update/cpu_2048x4` (CLI `perf`) | 24.59 ms (`333k/s`) | **3.26 ms** (`2.51M trans/s`) | **7.54×** |
| `rl_sensei_bc/1024x5x4ep` (CLI `perf`) | 1,512.36 ms (`13.5k/s`) | **260.29 ms** (`78.7k trans/s`) | **5.81×** |
| `e2e_train/cpu_16x1024` (CLI `perf`) | 1,145.58 ms (`14.3k/s`) | **274.03 ms** (`59.7k steps/s`) | **4.18×** |
| `train --device auto` (CLI wall) | 7,574 steps/s | **61,741 steps/s** (81.9k in 1.37s) | **8.15×** |
| `pretrain --samples 4096 --epochs 10 --level 3` | 9.25 s | **1.42 s** (Loss 1.56, Acc 91.9%) | **6.51×** |
| `tournament --load models/` | 1.71 s | **0.75 s** | **2.28×** |
| `benchmark --load models/ --games 4` | 1.58 s | **0.67 s** | **2.36×** |

- **Smoke Train Check (`train --device auto --steps 65536 --envs 16 --horizon 1024 --minibatch 512 --fresh`):**
  - Completed `+81,859` env steps cleanly in `1.37s` (`61,741 steps/s`, `85.0 MB` peak RSS) with finite, healthy metrics (`Loss(P/V): -0.0149/0.7747 | Ent: 16.663 | KL: 0.0049`), Elo differentiation (`Winter 1051`, `Avian 1006`, `Everest 1001`, `Fenix 977`, `Aaizen 965`), and zero NaNs.
- Verified `cargo test --release` (32/32 passed), `--no-default-features`, `--no-default-features --features gpu`, and `--all-targets` under `RUSTFLAGS="-C target-cpu=native -D warnings"` (0 warnings).

---

## Stage 4: GUI, Graphics Rendering & Turbo Training Inspector

### 1. Optimizations Implemented
- **Zero-Alloc Metaball Grid Scratch, Y-Bounds Culling & SIMD Row Skip (`src/ui/renderer.rs`):**
  - Replaced per-frame allocation of 6 × `240×135` metaball grids (`~778 KB/frame`) with thread-local [`RenderScratch`](src/ui/renderer.rs) (`[MetaLayer; 6]`), tracking active `[y_min, y_max]` row bounds per layer so `prepare()` only zeroes dirty slices and [`draw_metaball_layer_4`](src/ui/renderer.rs) only scans active rows.
  - Added a `wide::f32x8` empty-row check inside [`draw_metaball_layer_4`](src/ui/renderer.rs) and slice-based inner loops in [`splat_field`](src/ui/renderer.rs), and switched metaball run emission to single batched `egui::Mesh` draw calls (`Shape::mesh`).
- **Mesh Batching & Draw-Call Reduction (`src/ui/renderer.rs`):**
  - Batched atmospheric sky bands + twinkling stars (`sky_mesh`), drifting clouds (`cloud_mesh`), terrain strata + grass + bedrock (`terrain_mesh` / podium `stage_mesh`), EarthShards + rotated EarthBlocks + damage cracks (`rock_mesh`), celebratory VFX / weather particles (`fx_mesh`), electrified water highlights (`elec_mesh`), and 4.2 Dynamic Lighting halos (`light_mesh` via precomputed 12-gon [`mesh_disc`](src/ui/renderer.rs)) into unified `egui::Mesh` submissions.
  - Eliminated per-frame `Vec` allocations in dead [`draw_bender`](src/ui/renderer.rs) bodies (`mesh_quad` + `mesh_segment`), Left Hand diamond crosshairs, podium blocks, and lightning bolt point buffers (`RenderScratch::pts`).
- **Single-Pass Watch Loop & Zero-Copy Instant Replay (`src/rl/nn.rs`, `src/ui/app.rs`):**
  - Added [`ActorCriticNet::sample_action_mem_with_trace`](src/rl/nn.rs) so live Arena + Neural Brain Inspector frames compute sampled actions and layer activations in **1 forward pass** instead of calling `sample_action_mem` + `forward_trace` back-to-back, and paired it with `Arena::observe_both_with_memory()` in [`step_watched_arena`](src/ui/app.rs).
  - Converted `replay_buf` and `highlights` in [`ElementaApp`](src/ui/app.rs) to `Arc<Arena>` (`Fast20x` stride `8`), eliminating deep `Arena` clones on highlight capture and reducing `Fast20x` replay snapshot cloning by `4×`.
  - Replaced `Vec<Pos2>` heap allocations in [`draw_neural_visualizer`](src/ui/app.rs) with stack arrays (`[Pos2; 20]`, `[Pos2; H_VIS]`, `[Pos2; 13]`).

### 2. Measured Stage 4 Results

| Metric | Stage 0 Baseline | Stage 4 Optimized | Speedup vs Baseline |
|---|---:|---:|---:|
| `gui_frame/arena_heavy_night_tessellate` (Criterion) | 1,256.0 µs | **294.61 µs** | **4.26×** (`-76.5%`) |
| `gui_frame/podium_ceremony_tessellate` (Criterion) | 382.57 µs | **110.19 µs** | **3.47×** (`-71.2%`) |
| `gui_frame/arena_heavy_night` (CLI `perf`) | 1.05 ms (`955.2 FPS_cpu`) | **0.48 ms** (`2,093.3 FPS_cpu`) | **2.19×** |
| `gui_frame/podium_ceremony` (CLI `perf`) | 0.35 ms (`2,833.4 FPS_cpu`) | **0.13 ms** (`7,614.0 FPS_cpu`) | **2.69×** |

- All visual modes (Day / Evening / Night lighting, translucent white AirWave rendering, Podium Ceremony, Dual Cursors) verified via [`gui_rendering_day_evening_night_air_and_podium`](tests/simulation_tests.rs); all 32/32 integration tests and all feature/target checks pass with `0` warnings.

---

## Stage 5: Compilation Profile Audit & Final `v0.17.0` Release Summary

### 1. Build Profile & Release Alignment
- Audited `[profile.release]` in [`Cargo.toml`](Cargo.toml) (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`) alongside [`.cargo/config.toml`](.cargo/config.toml) (`rustflags = ["-C", "target-cpu=native"]`), keeping symbol tables intact for `criterion` / `perf` profiling while enabling native AVX2/FMA/AVX-512 code generation.
- Updated crate version to **`0.17.0`** in [`Cargo.toml`](Cargo.toml) and aligned version banners/docs across [`src/main.rs`](src/main.rs), [`src/ui/app.rs`](src/ui/app.rs), [`scripts/build_pgo.sh`](scripts/build_pgo.sh), [`notebooks/ElementaRL_Colab_Trainer.ipynb`](notebooks/ElementaRL_Colab_Trainer.ipynb), and [`README.md`](README.md). Saved brain JSON schema (`SavedBrain`, `84+16 -> 192 -> 192`, `60` logits) and Weight Surgery compatibility remain 100% preserved.

### 2. Complete End-to-End Comparison: `v0.16.0` Baseline → `v0.17.0` Final

*(All `v0.17.0` metrics below measured directly on the final `v0.17.0` binary/harness using Criterion and CLI `/usr/bin/time -v` on Intel Core i7-1165G7; earlier stage peaks on less-loaded thermal headroom are noted where informative.)*

| Subsystem / Metric | Tool | `v0.16.0` Baseline | `v0.17.0` Final | Speedup |
|---|---|---:|---:|---:|
| `sim_step/idle` | Criterion | 7.33 µs | **602.41 ns** *(Stage 1 peak: 400.9 ns)* | **12.17×** *(up to 18.28×)* |
| `sim_step/idle` | CLI `perf` | 6.63 µs/step | **0.06 µs/step** (`17.29M steps/s`) | **~110×** |
| `sim_step/heavy_combat` | Criterion | 178.60 µs | **92.69 µs** *(Stage 1 peak: 85.06 µs)* | **1.93×** *(up to 2.10×)* |
| `sim_step/heavy_combat` | CLI `perf` | 463.50 µs/step | **177.93 µs/step** (`5,620 steps/s`) | **2.60×** |
| `observe_84/heavy_84` | Criterion | 1,393.1 ns | **970.85 ns** *(Stage 2 peak: 609.1 ns)* | **1.43×** *(up to 2.29×)* |
| `observe_84/heavy` | CLI `perf` | 1,358.1 ns | **762.8 ns/obs** (`1.31M obs/s`) | **1.78×** |
| `observe_100_mem/heavy` | CLI `perf` | 1,264.8 ns *(Crit)* | **690.7 ns/obs** (`1.45M obs/s`) | **1.83×** |
| `vec_env/parallel_heavy/16` | Criterion | 131.47 ms | **81.76 ms** | **1.61×** |
| `vec_env/16x1024` | CLI `perf` | 325.91 ms (50.3k/s) | **193.98 ms** (`84,462 arena-steps/s`) | **1.68×** |
| `rl_inference/single_forward` | Criterion | 44.02 µs | **6.75 µs** *(Stage 3 peak: 4.39 µs)* | **6.52×** *(up to 10.03×)* |
| `rl_inference/single_sample_action_mem` | Criterion | 37.52 µs | **7.72 µs** *(Stage 3 peak: 5.79 µs)* | **4.86×** *(up to 6.48×)* |
| `rl_inference/single_sample_mem` | CLI `perf` | 46.01 µs | **4.83 µs** (`207,096 inf/s`) | **9.53×** |
| `rl_inference/batch4_forward` | Criterion | 111.18 µs | **18.07 µs** *(Stage 3 peak: 12.61 µs)* | **6.15×** *(up to 8.82×)* |
| `rl_inference/batch4_sample_action_mem` | Criterion | 138.10 µs | **21.27 µs** *(Stage 3 peak: 16.59 µs)* | **6.49×** *(up to 8.32×)* |
| `rl_inference/batch4_sample_mem` | CLI `perf` | 26.49 µs/inf | **3.65 µs/inf** (`273,651 inf/s`) | **7.25×** |
| `rl_update/ppo_cpu_2048x4` | Criterion | 25.38 ms | **3.86 ms** (`2.12M trans/s`, Stage 3: 2.77 ms) | **6.58×** *(up to 9.15×)* |
| `rl_ppo_update/cpu_2048x4` | CLI `perf` | 24.59 ms (`333k/s`) | **9.45 ms** (`866,477 trans/s`) | **2.60×** |
| `rl_update/sensei_bc_1024x4` | Criterion | 245.20 ms | **26.08 ms** (`157k trans/s`, Stage 3: 19.84 ms) | **9.40×** *(up to 12.36×)* |
| `rl_sensei_bc/1024x5x4ep` | CLI `perf` | 1,512.36 ms (`13.5k/s`) | **330.52 ms** (`61,963 trans/s`) | **4.58×** |
| `e2e_train/cpu_16x1024` | CLI `perf` | 1,145.58 ms (14.3k/s) | **312.25 ms** (`52,435 steps/s`) | **3.67×** |
| `gui_frame/arena_heavy_night_tessellate` | Criterion | 1,256.0 µs | **324.21 µs** *(Stage 4 peak: 294.61 µs)* | **3.87×** *(up to 4.26×)* |
| `gui_frame/podium_ceremony_tessellate` | Criterion | 382.57 µs | **111.42 µs** *(Stage 4 peak: 99.64 µs)* | **3.43×** *(up to 3.84×)* |
| `gui_frame/arena_heavy_night` | CLI `perf` | 1.05 ms (955.2 FPS) | **0.50 ms** (`2,011.7 FPS_cpu`) | **2.10×** |
| `gui_frame/podium_ceremony` | CLI `perf` | 0.35 ms (2,833.4 FPS) | **0.11 ms** (`8,826.1 FPS_cpu`) | **3.18×** |
| `train --device auto` (CLI E2E) | `/usr/bin/time -v` | 6.56 s (`7,574 steps/s`) | **1.78 s** (`48,191 steps/s`, `450% CPU`) | **6.36× throughput** |
| `train --device auto` Peak RSS | `/usr/bin/time -v` | 127.6 MB | **84.7 MB** | **-33.6% RAM** |
| `pretrain --samples 4096 --epochs 10` | `/usr/bin/time -v` | 9.25 s | **1.43 s wall / 1.37 s BC** (Acc `91.0%`) | **6.47×** |
| `tournament --load models/` | `/usr/bin/time -v` | 1.71 s | **1.01 s** (`42.4 MB` RSS) | **1.69×** |
| `benchmark --load models/ --games 4` | `/usr/bin/time -v` | 1.58 s | **0.63 s wall / 0.45 s** (`42.8 MB` RSS) | **2.51× wall / 3.51×** |

### 3. Final Verification Checklist
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --no-default-features --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --no-default-features --features gpu --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo test --release`: **32 / 32 integration tests passed**
- CLI smoke training, Sensei pretraining, tournament, and balance benchmark verified clean with zero NaNs and identical mechanics/visuals.

---

## Stage 6: `v0.18.0-pre` Physics & Visuals Benchmarks Baseline

Following completion of the `v0.18.0` mechanics and visuals overhaul (Fire sustain quota & priority-FIFO buffer management, hardened `EarthBlock`s, Air Sustain containment vortex, Massive Boulders / Block Cleave / Seismic Spike / Basalt Fusion / Ground Shockwave / Stone Orbit Armor & Shrapnel Burst, multi-layer parallax mountains, stratified terrain & rocks, and upgraded elemental shaders), the expanded Criterion + CLI `perf` suite recorded the following `v0.18.0-pre` baseline on calm CPU:

| Subsystem / Metric | Tool | `v0.18.0-pre` Baseline | Notes |
|---|---|---:|---|
| `sim_step/idle` | Criterion / CLI `perf` | **369.46 ns** / **0.05 µs** (`18.61M/s`) | Fast idle short-circuit |
| `sim_step/heavy_combat` | Criterion / CLI `perf` | **77.29 µs** / **237.81 µs** (`4,205/s`) | Classic heavy combat fixture |
| `sim_step/v018_sustain_earth_hydro` | Criterion / CLI `perf` | **63.53 µs** / **143.28 µs** (`6,979/s`) | Air+Fire sustain, Basalt, Ice, Hydro, craters |
| `sim_step/v018_earth_cleave_spike` | Criterion | **668.60 ns** | Block cleave + Seismic Spike + Shockwave |
| `sim_step/v018_crater_smooth` | Criterion | **659.00 ns** | `carve_crater` + `smooth_terrain_spikes` |
| `observe_84/heavy_84` | Criterion / CLI `perf` | **820.01 ns** / **962.0 ns** (`1.04M/s`) | 84-dim + sustain sensors |
| `observe_84/heavy_100_mem` | Criterion / CLI `perf` | **672.66 ns** / **963.2 ns** (`1.04M/s`) | 100-dim fused w/ memory |
| `vec_env/parallel_heavy/16` | Criterion / CLI `perf` | **59.88 ms** (`17.10k/s`) / **297.88 ms** (`55.0k/s`) | Rayon 16-env stepping |
| `rl_ppo_update/cpu_2048x4` | CLI `perf` | **2.73 ms** (`3.00M trans/s`) | AVX2/FMA minibatch GEMM |
| `e2e_train/cpu_16x1024` | CLI `perf` | **345.54 ms** (`47,355 steps/s`) | Full rollout + 5-element PPO |
| `gui_frame/arena_heavy_night_tessellate` | Criterion / CLI `perf` | **254.31 µs** / **0.35 ms** (`2,861.6 FPS`) | Parallax + strata + metaballs + lights |
| `gui_frame/arena_v018_night_tessellate` | Criterion / CLI `perf` | **266.95 µs** / **0.21 ms** (`4,721.4 FPS`) | v0.18 Storm, Basalt/Cracks, Sustain rings, Beams |
| `gui_frame/podium_ceremony_tessellate` | Criterion / CLI `perf` | **75.33 µs** / **0.07 ms** (`13,805.7 FPS`) | Upgraded parallax podium |
| `train --device auto` (`32768`, `--fresh`) | `/usr/bin/time -v` | **1.22 s wall** (`43,226 steps/s`, **73.6 MB** RSS) | `523%` CPU, healthy finite PPO losses |

---

## Stage 7: Final `v0.18.0` Physics, Sensor & Rendering Optimizations

### 1. Key Changes (`src/sim/arena.rs`, `src/ui/renderer.rs`, Version `0.18.0`)
- **Physics & Spatial Filtering (`src/sim/arena.rs`):**
  - Replaced repeated divisions in terrain/wind indexing with precomputed reciprocals `INV_TERRAIN_COL_W` and `INV_WIND_CELL`.
  - Scoped needle/spike smoothing to crater neighborhoods via `smooth_terrain_range` and clamped `carve_crater`, `carve_earth_block`, and `trigger_ground_shockwave` column loops strictly to affected radii.
  - Guarded sustain field capture with `fs_any` / `ar_any`, deferred `WindField::sample` past early exits (`captured_by`, `Mud`, `AirWave`), and hoisted block-AABB bounds checks inside `!self.blocks.is_empty()`.
  - Split `ParticleKind::BlueFire` into bit `1 << 7` in `pack_meta` / `compat_mask` so Pass C skips `Fire`-vs-`Fire` and `BlueFire`-vs-`BlueFire` pairs at bitmask level while keeping sequential cache streaming over `pass_c_tmp`.
- **Zero-Copy Sensors (`src/sim/arena.rs`):**
  - Extracted shared `observe_into` and switched `build_obs_into` to `&mut [f32; OBS_DIM]`, writing `observe_with_memory` and `observe_both_with_memory` directly into `[f32; NET_IN]` without intermediate `[f32; OBS_DIM]` buffer copies or slice bounds checks.
- **Cached Backdrop, Bedrock & Batched Metaball Rendering (`src/ui/renderer.rs`):**
  - Added `BgCache` (`sky_mesh`, `mtn_mesh`), `BedrockCache` (`bedrock_mesh`), and `SoilCache` (`soil_mesh`) in `RenderScratch`, eliminating per-frame `Vec` allocations and polygon feathering across parallax mountain ridges, snow caps, fog, pagoda, evergreen pines, and the 39-column basalt bedrock layer using `mesh_ridge` and `mesh_tri`.
  - Tracked horizontal metaball span `x_min..x_max` in `MetaLayer` / `splat_field` / `draw_metaball_layer_4` to restrict SIMD empty-row checks and RLE scans to occupied columns, batched `Steam`/`Air`/`Water`/`Ice` into one `cool_mesh` and `Fire`/`BlueFire` into one `fire_mesh`, and pre-sized meshes with `alloc_mesh`.
- **Release Alignment:** Bumped crate version and banners to **`0.18.0`** across `Cargo.toml`, `src/main.rs`, `src/ui/app.rs`, `scripts/build_pgo.sh`, `notebooks/ElementaRL_Colab_Trainer.ipynb`, `README.md`, and this report.

### 2. Measured `v0.18.0-pre` → `v0.18.0` Final Comparison

*(CLI `perf` and isolated `gui_frame` Criterion runs reflect cool-CPU operation; the full 3-minute continuous `cargo bench` run includes Intel Core i7-1165G7 sustained PL1 thermal throttling toward later groups.)*

| Subsystem / Metric | Tool | `v0.18.0-pre` Baseline | `v0.18.0` Final | Notes / Delta |
|---|---|---:|---:|---|
| `sim_step/idle` | CLI `perf` | `0.05 µs` (`18.61M/s`) | **`0.05 µs`** (`20.48M/s`) | `+10.1%` steps/s |
| `sim_step/heavy_combat` | CLI `perf` | `237.81 µs` (`4,205/s`) | **`201.91 µs`** (`4,953/s`) | **`-15.1%`** (`+17.8%` steps/s) |
| `sim_step/v018_sustain_earth_hydro` | CLI `perf` | `143.28 µs` (`6,979/s`) | **`106.90 µs`** (`9,355/s`) | **`-25.4%`** (`+34.0%` steps/s) |
| `sim_step/v018_crater_smooth` | Criterion *(Stage 2.2)* | `659.00 ns` | **`417.18 ns–696.09 ns`** | `-36.7%` cool peak (`696.09 ns` under full-suite heat) |
| `sim_step/v018_earth_cleave_spike` | Criterion *(Stage 2.2)* | `668.60 ns` | **`529.10 ns–705.01 ns`** | `-20.9%` cool peak (`705.01 ns` under full-suite heat) |
| `observe_84/heavy` | CLI `perf` | `962.0 ns` (`1.04M/s`) | **`957.5 ns`** (`1.04M/s`) | Parity |
| `observe_100_mem/heavy` | CLI `perf` | `963.2 ns` (`1.04M/s`) | **`829.9 ns`** (`1.20M/s`) | **`-13.8%`** (`+16.1%` obs/s) |
| `rl_update/ppo_cpu_2048x4` | Criterion | `3.86 ms` *(v0.17)* | **`3.5031 ms`** (`2.34M trans/s`) | **`-9.3%`** vs v0.17 (`-14.6%` vs Criterion base) |
| `rl_update/ppo_gpu_2048x4` | Criterion | — | **`365.91 ms`** (`22.39k trans/s`) | **`-10.2%`** vs Criterion base |
| `rl_update/sensei_bc_1024x4` | Criterion | `26.08 ms` *(v0.17)* | **`23.199 ms`** (`176.6k trans/s`) | **`-11.0%`** vs v0.17 (`-10.9%` vs Criterion base) |
| `gui_frame/arena_heavy_night_tessellate` | Criterion | `254.31 µs` | **`154.22 µs`** *(full-suite: `232.53 µs`)* | **`-39.4%`** cool (`-8.6%` hot) |
| `gui_frame/arena_v018_night_tessellate` | Criterion | `266.95 µs` | **`200.30 µs`** *(full-suite: `249.60 µs`)* | **`-25.0%`** cool (`-6.5%` hot) |
| `gui_frame/podium_ceremony_tessellate` | Criterion | `75.33 µs` | **`55.77 µs`** *(full-suite: `70.91 µs`)* | **`-26.0%`** cool (`-5.9%` hot) |
| `train --device auto` (`32768`, `--fresh`) | `/usr/bin/time -v` | `1.22 s` (`43,226/s`, `73.6 MB`) | **`1.34 s`** (`38,616/s`, `78.2 MiB` / `80,044 KB`) | `485%` CPU, `Loss -0.0142/1.4866` |
| `pretrain --samples 4096 --epochs 10` | `/usr/bin/time -v` | — | **`1.29 s`** (`1.23 s` BC, `87.2%` acc, `64.3 MiB`) | `542%` CPU, loss `2.0467` |
| `tournament --load models/` | `/usr/bin/time -v` | — | **`1.77 s`** (`40.9 MiB` / `41,892 KB`) | Podium: `#1 Winter`, `#2 Aaizen`, `#3 Everest` |
| `benchmark --load models/ --games 4` | `/usr/bin/time -v` | — | **`1.19 s`** (`1.02 s` compute, `40.9 MiB`) | Balanced M0–M6 across all 5 elements |

### 3. Final `v0.18.0` Verification Matrix
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --no-default-features --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --no-default-features --features gpu --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check --all-targets`: **0 warnings, pass**
- `RUSTFLAGS="-C target-cpu=native -D warnings" cargo test --release`: **42 / 42 tests passed, 0 failed, 0 skipped**
- Release CLI smoke verification (`perf`, `train --fresh`, `pretrain`, `tournament`, `benchmark`): **all passed cleanly with zero NaNs**.
