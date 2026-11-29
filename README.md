<p align="center">
  <img src="assets/logo.svg" width="140" alt="ElementaRL Logo" />
</p>

<h1 align="center">ElementaRL</h1>

<p align="center">
  <b>Physics-Based Elemental Bending Deep Reinforcement Learning Arena in Pure Rust</b><br/>
  Fire • Water • Earth • Air • <b>Avatar</b>
</p>

---

## Overview

**ElementaRL** is a self-contained, zero-Python **Deep Reinforcement Learning (PPO)** combat simulation written 100% in **Rust**. Inspired by physics-driven bending AI experiments (*Avatar: The Last Airbender* meets Deep RL), five independent neural networks learn to move, aim, dodge, deflect projectiles, launch themselves with Newtonian recoil and earth pillars, and battle each other in a 2D physics arena — including the **Avatar**, who masters all four elements and awakens the **Avatar State**.

### Key Features

- **Pure-Rust Deep RL (PPO + GAE + Adam)**: Custom Actor-Critic MLP (`38 -> 128 -> 128 -> 18 factored logits + 1 value`) with exact analytical backpropagation, gradient clipping, advantage normalization, and entropy regularization — no Python, PyTorch, or ONNX runtime required.
- **Emergent Physics & Recoil Mechanics**:
  - **Waterbenders** fire rapid *Hydro Streams* with real Newtonian recoil — aiming downward allows them to hover and fly across the arena.
  - **Earthbenders** erupt solid, destructible *Earth Pillars* that block incoming projectiles and launch anyone standing above them sky-high.
  - **Airbenders** unleash *Air Gusts* that physically deflect and reverse enemy projectiles back at the caster, plus persistent *Tornadoes*.
  - **Firebenders** dominate mid-range with burning *Fireballs*, 3-way *Flame Waves*, and *Fire Jet* dashes.
  - **Avatar** wields **all four elements** (*Fireball*, *Hydro Stream*, *Earth Pillar*, *Air Gust*) and awakens **Avatar State** below 38% HP (glowing cyan-white aura, orbiting 4-element rings, boosted damage, speed, cooldowns, and chi regen).
- **Accelerated Multi-Core Training**:
  - **GUI Turbo Mode**: Toggle `TURBO TRAIN (Multi-Core)` to run 12+ parallel Rayon arenas in the background while watching live updated weights fight in real time (`0.5x` to `20x` watch speeds).
  - **Headless CLI Trainer**: Blast through hundreds of thousands of environment steps across all CPU cores and save checkpoints (`models/*.json`).
- **Live Neural Network Inspector**: Watch real-time softmax ability probabilities and critic value estimates `V(s)` for both fighters during every match.
- **5-Element Tournament & Play vs AI**: Run automated round-robin tournaments across all 5 elements or toggle **Play as P1** to fight your trained neural networks yourself.

---

## Elemental Roster & Abilities

| Element | HP | Ability 1 | Ability 2 | Ability 3 | Ability 4 | Special Mechanic |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Fire** | 100 | Fireball | Flame Wave (3-spread) | Fire Jet (Dash) | — | Burn DoT on hit |
| **Water** | 100 | Hydro Stream | Ice Lance (Slows) | Water Barrier | — | Strong recoil flight + barrier heal |
| **Earth** | 115 | Boulder Toss | Earth Pillar | Seismic Slam | — | Solid destructible cover + pillar launch |
| **Air** | 100 | Air Gust | Air Scooter (Dash) | Tornado Vortex | — | Projectile deflection & reversal |
| **Avatar** | 115 | Fireball | Hydro Stream | Earth Pillar | Air Gust | **Avatar State** (< 38% HP: +32% power, +25% speed, orbiting 4-element aura) |

---

## Neural Network & PPO Architecture

- **Observation Space (`38` normalized floats)**:
  - Self position, velocity, HP, Chi, grounded flag, facing, 4 cooldown timers, Avatar State flag, 5-dim element one-hot (`18`)
  - Opponent relative position, velocity, HP, Chi, grounded flag, 5-dim element one-hot (`12`)
  - Nearest 2 hostile projectiles relative `(dx, dy, dvx, dvy)` (`8`)
- **Factored Multi-Discrete Action Space (`18` logits)**:
  - `Move` (`3`: Left / Idle / Right)
  - `Jump` (`2`: No / Yes)
  - `Aim` (`8`: 8-way compass, including straight down for recoil/pillar launches)
  - `Ability` (`5`: None / Slot 1 / Slot 2 / Slot 3 / Slot 4)
- **PPO Hyperparameters**: `gamma = 0.99`, `gae_lambda = 0.95`, `clip_eps = 0.2`, `lr = 3e-4`, `vf_coef = 0.5`, `ent_coef = 0.015`, `epochs = 4`, `minibatch_size = 128`.

---

## Installation & Build

### Prerequisites

- **Rust** (`1.75+`, tested on `1.100.0`) via [rustup.rs](https://rustup.rs/)
- On **Fedora Linux (Wayland/X11)** for the native GUI (`eframe`/`egui`):
  ```bash
  sudo dnf install -y gcc pkg-config libxkbcommon-devel wayland-devel libX11-devel libXcursor-devel libXi-devel mesa-libGL-devel
  ```

### Build

```bash
# Release build (strongly recommended for fast RL training!)
cargo build --release

# Headless-only build (no GUI dependencies)
cargo build --release --no-default-features
```

---

## Usage

### 1. Launch Interactive GUI (Watch + Live Turbo Training)

```bash
cargo run --release
```

Load previously saved checkpoints directly into the GUI:

```bash
cargo run --release -- --load models/
```

### 2. Accelerated Headless Training (CLI)

Train all 5 elements across 16 parallel arenas for 500,000 steps:

```bash
cargo run --release -- train --steps 500000 --envs 16 --horizon 512 --save models/
```

Continue training from existing checkpoints:

```bash
cargo run --release -- --load models/ train --steps 1000000 --envs 16 --save models/
```

### 3. Run a 5-Element Tournament (CLI)

```bash
cargo run --release -- --load models/ tournament --rounds 30
```

### 4. Human Playtest Controls (`Play as P1` in GUI)

- `A` / `D` or `Left` / `Right` — Move
- `W` or `Space` — Jump
- `S` — Aim straight down (Water recoil flight / Earth underfoot pillar launch!)
- `1`, `2`, `3`, `4` (or `J`, `K`, `L`, `U`) — Cast Bending Abilities

---

## Project Structure

```text
elementa-rl/
├── assets/
│   └── logo.svg               # Project emblem (4 elements + Avatar core)
├── models/
│   └── .gitkeep               # Saved JSON neural network checkpoints
├── src/
│   ├── main.rs                # CLI entrypoint (gui / train / tournament)
│   ├── lib.rs                 # Crate root
│   ├── tournament.rs          # Parallel 5-element round-robin evaluator
│   ├── sim/
│   │   ├── physics.rs         # 2D vectors, AABB/circle collisions, constants
│   │   ├── elements.rs        # Fire, Water, Earth, Air, Avatar definitions
│   │   └── arena.rs           # Physics step, abilities, Avatar State, obs/rewards
│   ├── rl/
│   │   ├── nn.rs              # Pure-Rust Actor-Critic MLP + backprop + Adam
│   │   ├── ppo.rs             # GAE + clipped PPO surrogate update
│   │   └── trainer.rs         # Multi-core Rayon BrainPool + checkpoint I/O
│   └── ui/
│       ├── renderer.rs        # 60 FPS custom egui 2D arena & FX renderer
│       └── app.rs             # Dashboard, Turbo toggle, NN inspector, tournament UI
├── tests/
│   └── simulation_tests.rs    # Integration tests (physics, Avatar, PPO, tournament)
├── Cargo.toml
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
cargo test --no-default-features
```

## License

MIT — see [LICENSE](LICENSE).
