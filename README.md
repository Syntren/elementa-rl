<p align="center">
  <img src="assets/logo.svg" width="140" alt="ElementaRL Logo" />
</p>

<h1 align="center">ElementaRL v0.3.0</h1>

<p align="center">
  <b>1-to-1 Physics-Based Elemental Bending Deep RL Arena in Pure Rust</b><br/>
  Winter (Water) • Everest (Earth) • Fenix (Fire) • Avian (Air) • <b>Aaizen (Avatar)</b>
</p>

---

## What's New in V0.3.0

- **Pure-Rust GPU Compute Backend (`wgpu` / WGSL)**: Batched PPO Actor-Critic forward pass, clipped surrogate loss, activation backpropagation, and parallel parameter gradient reduction now run directly on **GPU** (Vulkan / Metal / DX12 — works on both **NVIDIA Tesla T4** in Google Colab and **Intel Iris Xe** on Fedora Linux!) with automatic fallback to multi-core Rayon CPU.
- **Device & Minibatch CLI Flags**: `--device auto|gpu|cpu` and `--minibatch 512` (larger minibatches saturate GPU compute units).
- **Headless GPU Build for Colab**: `cargo build --release --no-default-features --features gpu` compiles with zero X11/Wayland GUI dependencies.

## What's New in V0.2.0

Completely rebuilt 1-to-1 around the emergent physics bending format:
- **Flat Elevated Island Stage with Ring-Out Ledges**: Win by **KO (0 HP)** or **knocking your opponent off the left/right cliff edge** (or through an excavated earth pit!).
- **Pixel-Art Mountain Arena & Benders**: Misty layered mountains with snowy peak, clouds, grass-topped excavatable dirt stage, rectangular pixel-art benders (**Winter**, **Everest**, **Fenix**, **Avian**, **Aaizen** with blue Avatar arrow), greyscale KO state, and animated **`> > > O`** (push) / **`< < < O`** (pull) bending cursors.
- **Real Matter Physics & Emergent Riding**:
  - **Winter (Water)**: Pulls water from her hip pouch, throws waves, **draws water underfoot to ride/fly on a floating water cloud**, freezes water into **ice that sticks to opponents and makes them heavier**, and melts ice back to water.
  - **Everest (Earth)**: Literally **carves holes out of the stage** to pull small chunks, medium blocks, or large columns of earth; draws earth blocks underfoot to **ride atop floating earth**, or hurls barrages.
  - **Fenix (Fire)**: Generates orange fire & hotter **blue fire**, gathers fire into a **giant swirling fireball** to throw, and fires **lightning** that conducts through water puddles!
  - **Avian (Air)**: Fires **air blasts**, wide **gusts**, **reverse pull**, protective **air shield bubble**, and **push/pull vortices** that deflect fire, water, ice, and earth.
  - **Aaizen (Avatar)**: Wields **all four elements** (Fire/Blue Fire, Water/Ice, Earth terrain-carving, Air blast/shield, and Lightning).
- **Real Elemental Interactions**:
  - **Fire + Water → Steam**
  - **Fire + Ice → Melts Ice into Water + Steam**
  - **Fire + Earth → Heats Earth (glows orange) and shatters it**
  - **Lightning + Water → Conducts through connected water puddles**
  - **Air + Any Element → Deflects & pushes particles and blocks**
- **Exact Championship Format**: 4-Element Round-Robin (Best of 3) → Grand Final (Best of 5) → **Grand Grand Final vs Aaizen the Avatar (Best of 7)** + **1st/2nd/3rd Podium**!

---

## Neural Network & PPO Architecture (Pure Rust)

- **Observation Space (`44` floats)**: Self kinematics, HP, Chi, grounded/riding state, stuck-ice weight, shield status, distances to both cliff edges, element one-hot, opponent relative state, nearest 2 EarthBlocks, and nearest 2 hostile element particles.
- **Factored Multi-Discrete Action Space (`25` logits)**:
  - `Move` (`3`: Left / Idle / Right)
  - `Jump` (`2`: No / Yes)
  - `Cursor Angle` (`12`: 360° in 30° increments, including straight down for water/earth riding)
  - `Cursor Range` (`2`: Near 64px / Far 170px)
  - `Bend Mode` (`6`: Rest + 5 element-specific push/pull/transform modes)
- **Pure-Rust PPO**: Actor-Critic MLP (`44 -> 128 -> 128 -> 25 + 1`), exact analytical backprop, Adam optimizer, GAE (`gamma=0.99`, `lambda=0.95`), clipped surrogate (`eps=0.2`), multi-core **Rayon** parallel rollouts.

---

## Build & Run

### Prerequisites (Fedora Linux)

```bash
sudo dnf install -y gcc pkg-config libxkbcommon-devel wayland-devel libX11-devel libXcursor-devel libXi-devel mesa-libGL-devel
```

### Build & Test

```bash
cargo test --no-default-features
cargo build --release
```

### Run Interactive GUI (with Multi-Core Turbo Training)

```bash
cargo run --release
# Or load trained checkpoints:
cargo run --release -- --load models/
```

### Accelerated Headless Training (CLI — Auto-Resumes!)

`train` automatically loads existing checkpoints from `--save` and adds `--steps` more steps on top (with automatic periodic saving every `100,000` steps). Pass `--fresh` to reset weights.

```bash
# Run 1: trains 0 -> 500,000 steps
cargo run --release -- train --steps 500000 --envs 16 --horizon 512 --save models/

# Run 2: auto-resumes and trains 500,000 -> 1,000,000 steps!
cargo run --release -- train --steps 500000 --envs 16 --horizon 512 --save models/

# Start completely from scratch:
cargo run --release -- train --steps 500000 --save models/ --fresh
```

### Train on Google Colab

Open `notebooks/ElementaRL_Colab_Trainer.ipynb` in Google Colab to install Rust, compile headless (`--no-default-features`), train with auto-save to Google Drive, plot reward/win-rate curves, and download `models/*.json` for your local GUI.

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
