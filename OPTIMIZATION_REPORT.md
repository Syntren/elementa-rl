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
