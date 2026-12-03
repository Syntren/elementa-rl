# ElementaRL

Pure-Rust physical elemental bending Deep RL (PPO) combat simulation with `wgpu` GPU compute shaders, `egui` Live Neural Lab, and procedural audio.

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

- **Observation Space (`84` floats, canonical opponent-right frame)**: Self kinematics/HP/Chi/orbit-shield/Avatar State, opponent kinematics/orbit-shield/Avatar State/live bending cursor `(dx, dy, dir)`, 4 terrain/pit probes, local 2D gas wind, own elemental matter centroid `(dx, dy, vx, vy)` + nearby element counts, nearest 2 EarthBlocks `(dx, dy, vx, vy, own)`, nearest 3 hostile particles `(dx, dy, vx, vy, kind, is_shield)`, and nearest active AirVortex.
- **Factored Multi-Discrete Action Space (`25` logits)**:
  - `Move` (`3`: Retreat / Idle / Advance)
  - `Jump` (`2`: No / Yes)
  - `Cursor Angle` (`12`: 360° in 30° increments)
  - `Cursor Range` (`2`: Near 64px / Far 170px)
  - `Bend Mode` (`6`: Rest + 5 element-specific push/pull/transform modes)
- **Pure-Rust GPU PPO (`wgpu` / WGSL)**: Batched forward pass, clipped policy & value losses, approx KL, activation backprop, and parallel gradient reduction across all 58,394 weights.

---

## Build & Run

### Prerequisites (Fedora Linux)

```bash
sudo dnf install -y gcc pkg-config libxkbcommon-devel wayland-devel libX11-devel libXcursor-devel libXi-devel mesa-libGL-devel
```

### Build & Test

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

### Human Playtest Controls (`Play as Left` in GUI)

- `A` / `D` — Move left / right
- `W` / `Space` — Jump
- `S` — Aim straight down underfoot (ride water cloud / lift earth!)
- `Shift` — Near cursor range (shield / gather / ice)
- `1–5` (or `J / K / L / U / I`) — Bending modes 1–5

## License

MIT — see [LICENSE](LICENSE).
