# ElementaRL

Pure-Rust physical elemental bending Deep RL (PPO) combat simulation with `wgpu` GPU compute shaders, `egui` Live Neural Lab, and procedural audio.

## What's New in v0.18.1 (Build Speed & Fast-Iteration Edition)
- **Fast Linker & Memory-Safe Parallelism (`.cargo/config.toml`)**: Configured `mold` linking on `x86_64-unknown-linux-gnu` (`4.0×` faster debug linking) and `jobs = 6` to fit 4C/8T & 7.4 GiB RAM (`6.7×` less `zram`/swap spill), while preserving Colab portability (`RUSTFLAGS="-C target-cpu=native"` + `CARGO_BUILD_JOBS`).
- **Build Profiles & Zero-Cache-Busting Lints (`Cargo.toml`)**: Added `[lints.rust] warnings = "deny"` (`0.66s` warning check vs `1m 14.82s` `RUSTFLAGS` cache bust), optimized `[profile.dev]` (`opt-level = 1, debug = 0`) + `[profile.dev.package."*"]` (`opt-level = 3, debug = 0`), and introduced `[profile.fast]` (`lto = false, codegen-units = 16, incremental = true`) for `16.2×` faster optimized rebuilds (`8.34s` vs `2m 14.86s`) while keeping `lto = "fat"` in `--release`.
- **Dependency Trimming & Developer Docs (`Cargo.toml`, `BUILD_BENCHMARKS.md`, `AGENTS.md`)**: Disabled unused default features in `eframe`, `egui`, `wgpu`, and `clap` (`426 -> 326` crates, `-38.3%` clean `--release` build time, `0` runtime regressions). See [`BUILD_BENCHMARKS.md`](BUILD_BENCHMARKS.md) and [`AGENTS.md`](AGENTS.md).

## What's New in v0.18.0 (Combat Overhaul, Earth Arsenal & Rendering Cache Edition)
- **Fire Sustain Quota & Chi Resilience (`src/sim/arena.rs`)**: Added priority-FIFO particle eviction (`trim_particles_keep`), `MAX_SUSTAINED_PER_BENDER = 16`, and proper Chi/compression gating so prolonged Fire/BlueFire duels never exhaust particle slots or Chi.
- **Air Sustain Containment Vortex (`src/sim/arena.rs`, `src/ui/renderer.rs`)**: Added swirling orbital containment around the cursor with radius/velocity tracking, active projectile deflection, and magnetic containment ring visuals.
- **Hardened `EarthBlock`s & 6 Earthbender Techniques (`src/sim/arena.rs`, `src/ui/app.rs`)**: Scaled block HP (`w * h * 0.095`, clamped `75..480`) and velocity thresholds (`-sep > 220`) for durable cover & block stacking, alongside **Massive Boulders** (`92x74` Overdrive Mode 1 + `88x84` Dual-Hand Monolith), **Block Cleave** (`cleave_earth_block`, Mode 3 Precise/`X`, dual-hand cut, Air scythe), **Seismic Spike**, **Compressed Basalt Fusion** (`is_basalt`, `1.65x` mass, Fire/BlueFire armor), **Ground Shockwave**, and **Stone Orbit Armor + Shrapnel Burst cone**.
- **Visual Overhaul & Cached Rendering (`src/ui/renderer.rs`)**: Smooth vertex-interpolated Day/Evening/Night skies, multi-layer parallax alpine peaks with two-tone snow caps & atmospheric fog, stratified soil + indestructible basalt bedrock, textured/cracked blocks (Earth, Basalt, Obsidian, Ice), Air streamlines & dynamic lighting, plus thread-local `BgCache` / `BedrockCache` / `SoilCache`, `MetaLayer` `x_min..x_max` culling, and batched cool/fire metaball meshes.
- **Physics & Sensor Optimizations (`src/sim/arena.rs`)**: Localized crater smoothing (`smooth_terrain_range`), clamped column loops, `fs_any`/`ar_any` sustain guards, deferred `WindField::sample`, Pass C `BlueFire` bit-7 mask split, and zero-copy fixed-size `build_obs_into(&mut [f32; OBS_DIM])`. See [`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md) for measured `v0.18.0` benchmarks.

## What's New in v0.17.0 (Full-Stack Performance Edition)
- **Zero-Alloc SoA Physics & AVX2 SIMD SPH (`src/sim/`)**: Replaced hot-loop heap allocations with thread-local `SimScratch`, CSR spatial uniform grids with row bitmasks, `wide::f32x8` vectorized Water/Air SPH + wind updates, lazy wind stepping, and bitmask-filtered elemental interactions.
- **Single-Pass 84-Dim Vision & LPT Vectorized Stepping (`src/sim/`, `src/rl/trainer.rs`)**: Fused 84-dim `observe` and shared 1v1 `observe_both_with_memory()`, zero-copy `Arc` Hall-of-Fame snapshots, 20-task Sensei pretraining, and Longest-Processing-Time-first Rayon scheduling.
- **Padé SIMD `tanh` & Batched `faer` GEMM PPO/BC (`src/rl/`)**: Vectorized 4-row/4-sample FMA inference, `(7,6)` Padé `f32x8` `tanh`, contiguous batched `faer::linalg::matmul` forward/backward passes in PPO & Sensei BC, zero-alloc Muon orthogonalization, and hardware-aware `ComputeDevice::Auto` selection.
- **Batched `egui::Mesh` Rendering & Zero-Copy UI (`src/ui/`)**: Per-layer Y-bounds metaball culling (`RenderScratch`) with SIMD empty-row skip, batched sky/terrain/rock/VFX/lighting meshes, single-pass `sample_action_mem_with_trace`, and `Arc<Arena>` instant replay/highlights.
- See [`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md) for the complete Stage 0 → Stage 5 benchmark table (zero mechanical/JSON/visual regressions; all 32 regression tests passing).

## What's New in v0.16.0
- **Cursor Flick / Gesture Inertia (`v_cursor`)**: Pulled water, fire, air, and earth blocks inherit the bender's cursor velocity vector, allowing fluid telekinetic arcs and whip-flings.
- **Dual-Hand Synergy Compression**: Converging Right (`R`) and Left (`L`) cursors within `62px` while both hands are active compresses the element into a signature technique — **Hydro Lance**, **Solar Sphere**, **Grav Orb**, **Monolith**, or **Elemental Nova**.
- **Counter-Bend Element Hijack (`"HIJACK!"`)**: Benders of the same element (or the Avatar) physically contest control of airborne particles and `EarthBlock`s — stronger power and closer cursor proximity hijack ownership mid-flight.
- **Flow Shape Modifier (`shape_mode`: Lance / Wall / Ring)**: Expanded the neural policy to 11 factorized heads (`60` logits, `68,221` params, with lossless automatic Weight Surgery from v0.7–v0.15) so benders dynamically switch between narrow high-speed lances, wide defensive walls, and spinning orbital rings (`G` = Wall, `H` = Ring in `Play P1`).
- **Tilted Stone & Ice Platforms**: Magnetizing `EarthBlock`s rotates them toward the cursor angle (`±49°`) to build ramps, slanted shields, or overhead roofs against `StormCloud` lightning.

## Architecture Summary

- **Observation Space (`84` tactical floats + `16` gated recurrent memory = `100` inputs, canonical opponent-right frame)**: Self kinematics/HP/Chi/orbit-shield/sustain, opponent kinematics/orbit-shield/sustain/live bending cursor `(dx, dy, dir)`, 4 terrain/pit probes, local 2D gas wind, own elemental matter centroid `(dx, dy, vx, vy)` + nearby element counts, nearest 2 EarthBlocks `(dx, dy, vx, vy, own)`, nearest 3 hostile particles `(dx, dy, vx, vy, kind, is_shield)`, and nearest active AirVortex.
- **Factored Multi-Discrete Action Space (`11` heads, `60` logits, `ACTION_REPEAT = 4`)**: `Move` (`3`), `Jump` (`2`), `Cursor Angle` (`12`), `Cursor Range` (`4`), `Cursor Power` (`3`: Precise / Normal / Overdrive), `Bend Mode` (`7`: Rest + Modes 1–6), symmetrical `Left Hand` (`Angle`/`Range`/`Power`/`Mode`), and `Shape Mode` (`3`: Lance / Wall / Ring).
- **Pure-Rust GPU PPO (`wgpu` / WGSL)**: Batched forward pass, clipped policy & value losses, approx KL, activation backprop, and parallel gradient reduction across all 58,394 weights.

---

## Build & Run

### Prerequisites (Fedora Linux)

```bash
sudo dnf install -y gcc mold pkg-config libxkbcommon-devel wayland-devel libX11-devel libXcursor-devel libXi-devel mesa-libGL-devel
```

> **Linker & Colab note:** `.cargo/config.toml` uses `mold` on `x86_64-unknown-linux-gnu` and caps `jobs = 6` to fit 7.4 GiB RAM hosts. On Linux systems without `mold` (or on Google Colab), pass `RUSTFLAGS="-C target-cpu=native" CARGO_BUILD_JOBS=$(nproc)`.

### Fast Development & Testing (Recommended for Iteration)

See [`AGENTS.md`](AGENTS.md) and [`BUILD_BENCHMARKS.md`](BUILD_BENCHMARKS.md) for full rules and timings.

```bash
# Instant type/warning check across all targets (0-warning policy enforced via [lints.rust]):
cargo check --all-targets --no-default-features   # sim + rl only (116 crates)
cargo check --all-targets                         # full project (326 crates)

# Fast physics & RL unit/integration tests (~3s run, ~8-13s incremental):
cargo test --no-default-features                  # 45 tests (CPU headless)
cargo test --no-default-features --features gpu   # 45 tests (+ wgpu GPU)
cargo test                                        # all 46 tests (+ GUI rendering)

# Fast optimized binary/bench iteration (~8s incremental rebuild, lto = false):
cargo build --profile fast
cargo test --profile fast
cargo run --profile fast -- perf
```

### Final Production Release Build (`lto = "fat"`, `codegen-units = 1`)

```bash
cargo test --release
cargo build --release
```

### Run Interactive GUI (with League TURBO TRAIN)

```bash
cargo run --release
# Or load trained v0.7 checkpoints:
cargo run --release -- --load models/
```

### Accelerated Headless League Training (GPU / CPU — Auto-Resumes!)

> **Note:** v0.7.0 upgrades the observation & network architecture from `56 -> 192 -> 192` to `84 -> 192 -> 192` (`58,394` weights). Legacy v0.4–v0.6 checkpoints are automatically detected and skipped so fresh v0.7.0 brains initialize cleanly (pass `--fresh` to overwrite old files).

```bash
# Auto-detect GPU (Vulkan/Metal/DX12) with fallback to CPU:
cargo run --release -- train --steps 1000000 --envs 16 --horizon 1024 --minibatch 512 --save models/ --fresh

# Auto-resume and train another +1,000,000 steps:
cargo run --release -- train --steps 1000000 --envs 16 --horizon 1024 --minibatch 512 --save models/

# Force GPU or CPU explicitly:
cargo run --release -- --device gpu train --steps 1000000 --save models/
cargo run --release -- --device cpu train --steps 1000000 --save models/
```

### Headless GPU Build (Google Colab / Servers without GUI)

```bash
cargo build --release --no-default-features --features gpu
```

### Run Championship Tournament (CLI)

```bash
cargo run --release -- --load models/ tournament
```

### Human Playtest Controls (`Play P1` in GUI)

- `A` / `D` (or Arrow keys) — Move left / right
- `W` / `Space` — Jump
- `S` — Aim straight down underfoot (ride water cloud / lift earth!)
- `Q` / `E` — Step cursor range closer / farther (`4` range tiers); `Shift` = Overdrive power, `Ctrl` = Precise power
- `1–6` (or `J / K / L / U / I / O`) — Right-hand bending modes 1–6 (`LMB` sustains Mode 2 at cursor)
- `B` — Overdrive Fire Sustain / Blue Fire Compression; `X` — Precise Block Cleave / Phase Melt
- `Q / E / R / F / C / V` — Left-hand bending modes 1–6 (`RMB` dual-casts at cursor)
- `G` / `H` — Flow shape modifier (`Wall` / `Ring`)

## License

MIT — see [LICENSE](LICENSE).
