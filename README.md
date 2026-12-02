## What's New in v0.15.0
- **GPU-Resident Multi-Epoch AdamW (`src/rl/gpu.rs`)**: Added a 3rd WGSL compute shader (`adam_update`) so ALL PPO minibatches across all epochs run directly in VRAM with **1 single CPU↔GPU sync** per update instead of 16–32 `map_async` stalls.
- **4-Way Batched SIMD Actor Inference & Decoupled Async Rollout Pool**: Added L1-cache-friendly `forward_batch_4` in `nn.rs` and decoupled continuous actor producer threads feeding a bounded `sync_channel` into the GPU learner (`TURBO TRAIN`), plus **Boss Rush 3v1** curriculum episodes for Avatar Aaizen.
- **Mud & Wet EarthBlock Water Extraction**: Dark-brown `Mud` blobs now persist and Waterbenders cleanly extract Water from `Mud` (320px radius) and soaked `EarthBlock`s (`blk.wet`).
- **Electrolysis Storm Clouds, Obsidian Quenching & Metalbending**: Lightning hitting dense `Steam` spawns a crackling `StormCloud` (`"STORM STRIKE!"`); Water hitting molten `EarthBlock` (`heat > 0.70`) quenches it into fireproof 2×-HP **Obsidian** (`"OBSIDIAN!"`); Everest with `crystal_armor` gains **Magnetic Repulse** (`Mode 5`) and airborne **Meteor Slam** (`Mode 4`).

## What's New in v0.14.0
- **Water Phase Mastery & Persistent Steam**: Steam persists indefinitely until floating off-screen; Waterbenders & Avatar can **condense Steam → Water**, **extract Water from wet terrain (`surface_wet`) & Mud**, and **bidirectionally freeze Water → Ice OR melt Ice/Ice-blocks → Water** (`Mode 3 Precise` or `Mode 2 Overdrive`).
- **Fire Thermal Extraction (`HEAT DRAIN!`)**: Firebenders & Avatar can drain thermal energy from superheated `EarthBlock`s and molten `EarthShard`s (`Mode 2`), cooling the rock to restore Chi and pull Fire/BlueFire!
- **Unmistakable Dual-Hand Visuals**: Always draws both arms, distinct **`R`** (circular) and **`L`** (magenta diamond crosshair) cursors, and a glowing dual-cast resonance ring when both hands act together.
- **Zero-Alloc Rollouts & 4-Wide SIMD MLP**: Eliminated per-step heap allocations in `observe()` (stack top-2/top-3 selection) and `update_particles()` (reused scratch buffers), added 4-wide FMA-friendly unrolled `LinearLayer::forward()`, faster 1-step Muon, and bumped default `TURBO TRAIN` to `12 envs × 768 horizon`.

## What's New in v0.13.0
- **Dual Cursors ("Two Hands") + Automatic Weight Surgery**: Full symmetrical 10-head Dual-Hand policy (`left_angle [12]`, `left_range [4]`, `left_power [3]`, `left_mode [7]`): every bender can attack, defend, magnetize, fly, or cast any of their 7 element modes with BOTH hands independently! Legacy v0.7–v0.12 checkpoints auto-migrate losslessly into the 57-logit architecture with zero lost training hours.
- **High-Throughput Optimizations**: Double-Buffered Async Rollout + GPU/CPU Learner pipeline, contiguous Structure-of-Arrays (SoA) particle neighbor buffers, 4-wide FMA-unrolled WGSL compute shaders, **Muon 2D Newton-Schulz orthogonalized momentum** + Cosine LR Annealing, trained 16-dim GRU recurrent memory during PPO rollouts, `lto = "fat"` + `panic = "abort"`, and `scripts/build_pgo.sh`.
- **Balance Overhaul & Elemental Statuses**: Avian edge-knockback damping & reduced passive `M0` Chi regen, Winter Ice shatter bonus vs `EarthBlock`/`crystal_armor` & water-shield knockback resistance, Fenix Fire Jet edge recovery boost, **Wet Status** (`1.5×` Lightning damage, `0.6×` regular Fire damage), and **Dense Steam Fog-of-War** sensor blur.
- **GUI & Telemetry**: Dual-hand cursor rendering, human `Play P1` dual-hand controls (RMB = Shield, Shift+RMB = Magnet/Support, `Q` = Off-Hand Blast), **Auto-Highlight Reel (`★ Highlights`)**, and **Live Hyperparameter Tuning** (`LR`, `Ent`, `PFSP`, `Muon`) during `TURBO TRAIN`.

<p align="center">
  <img src="assets/logo.svg" width="140" alt="ElementaRL Logo" />
</p>

<h1 align="center">ElementaRL v0.12.0</h1>

<p align="center">
  <b>Physics-Based Elemental Bending Deep RL Arena in Pure Rust (SPH Water • 2D Gas Wind • League PPO • wgpu GPU)</b><br/>
  Winter (Water) • Everest (Earth) • Fenix (Fire) • Avian (Air) • <b>Aaizen (Avatar)</b>
</p>

---

## What's New in v0.12.0

- **Zero-Allocation Flat Spatial Hash Grid**: Replaced per-tick `Vec<Vec<usize>>` heap allocations with reusable flat linked-list buffers (`grid_head` / `grid_next`) for faster SPH Water, Cohesive Air, and `EarthShard` simulation.
- **Persistent Water (Never Despawns!)**: Water droplets now persist indefinitely in puddles & lakes until evaporated by Fire/Lava or pushed offstage.
- **EarthBlock Splitting & Shard-to-Boulder Merging + Thermal Conduction**: Shattered `EarthBlock`s break into smaller blocks + persistent `EarthShard`s; Everest can fuse `>=6` clustered `EarthShard`s back into a solid boulder (`Mode 2` Overdrive); superheated boulders conduct heat & boil water; Lightning deals `1.65×` conductive damage vs `Crystal Armor` (`CONDUCTED!`).
- **Physical Bender ↔ Bender Collisions**: Benders physically collide and transfer momentum during dashes & scooter charges.
- **New Modes & Live Controls**: **Boss Fight `3v1`** (vs 240 HP Aaizen), **King of the Hill** (`+22 Chi/s` center capture zone), **Sandbox Training Room** (`+Water / +Earth / +Fire` spawners), **P2 Sensei Lv.1 / Lv.2 / Lv.3** live sparring selector, **`0.25x` Slow-Mo & Instant Replay (`⏪ Replay 0.25x`)**, **Elo Curves**, persisted **5×5 Matchup Heatmap** (`league_meta.json`), and the **`benchmark`** Balance Analyzer CLI!

## What's New in v0.11.0

- **3-Level Curriculum Sensei Bot (Lv.1 Novice → Lv.2 Tactician → Lv.3 Grandmaster) + Behavioral Cloning (`pretrain`)**:
  - Elo-scaled sparring during PPO (`<980` Lv.1, `980–1150` Lv.2, `1150+` Lv.3) + fast supervised `pretrain` CLI (`elementa-rl pretrain --samples 4096 --epochs 10 --level 3`), GUI **`Sensei BC (Lv.3)`** button, and Colab option.
- **Fixed Championship Podium Positioning**: All 3 medalists now land squarely on top of the `1920 × 1080` stepped `#2 | #1 | #3` pedestals.
- **Removed Avatar State**: Aaizen now masters all 4 elements on equal footing without any mid-fight Avatar State heal or infinite-Chi buff.
- **Physical EarthShard Conservation**: Small `EarthShard`s can no longer be conjured out of thin air — they only appear when shattering an `EarthBlock` or excavating real soil (and cannot be conjured on indestructible Bedrock).
- **Water & Ice Buoyant Flight Support**: Winter can magnetize & lift both Water and Ice underfoot to smoothly surf and fly through the air (without bunny-hopping off liquid water).
- **Firebender Self-Burn Absorption**: If Fenix (or Aaizen) is burning, casting Fire bending absorbs the flames (`burn_timer = 0`, `+8` Chi) and fires them back at the opponent (`ABSORB!`).
- **Real Air ↔ Fire, Air ↔ Water Clashes & Resilient Blue Fire**: Air physically blasts/snuffs Orange Fire and sprays Water waves, while **Blue Fire** cuts through Air, vaporizes up to **3 Water droplets** per particle, and melts `EarthBlock`s 2.2× faster!

## What's New in v0.10.0

- **16 New Signature Elemental Techniques for the 4 Base Elements** (100% checkpoint-compatible with `v0.9.0` `100 → 192 → 192 → 31 + 1` via `bend_mode + cursor_range + cursor_power`, leaving Avatar untouched!):
  - **Winter (Water)**: **Ice Spikes** (erupts vertical spikes from floor), **Water Whip** (grabs & flings enemies/blocks toward cliffs), **Mist Veil** (dense fog cloud that blurs enemy sensors), and **Ice Prism Wall** (solid crystalline barrier that shatters into 8 Ice shards).
  - **Everest (Earth)**: **Seismic Ripple** (shockwave levels dug pits & launches grounded foes), **Earth Burrow** (underground dash with brief i-frames + upward eruption), **Rock Trap Cage** (raises dual clamping stone walls around the enemy), and **Sandstorm** (gravel + wind + sensor blur).
  - **Fenix (Fire)**: **Fire Dash** (blazing dash with projectile i-frames), **Ring of Fire** (dual spreading floor flame walls), **Solar Beam** (shield-piercing plasma laser), and **Fire Mines** (proximity explosive embers in mid-air).
  - **Avian (Air)**: **Air Scooter** (`1.55×` speed spinning air sphere underfoot), **Vacuum Implosion** (yanks enemies & projectiles inward then blasts outward), **Air Scythe** (razor crescent that slices `EarthBlock`s in half), and **Air Step** (crisp mid-air directional dodge).

## What's New in v0.9.0

- **16-Dim Gated Recurrent Memory (`100 → 192 → 192 → 31 + 1`, `62,624` params on CPU + GPU WGSL)**:
  - Every bender now carries a GRU-style gated 16-dim recurrent memory state fed back into `fc1` so agents remember recent trajectories, thrown boulders, and traps across ticks — with **automatic lossless migration** from `v0.7` and `v0.8` checkpoints!
- **4 Multi-Biome Maps & 4 Dynamic Weather Presets**:
  - **Mountain Island** (indestructible basalt bedrock), **Lake Valley** (carved central SPH water basin), **Volcanic Crater** (glowing lava sea under ledges), and **Air Temple** (multi-level floating sky platforms).
  - **Clear / Rain / Snow / Storm** weather affecting real arena physics (rain spawns water & douses fire, snow frosts ground, storm injects wind gusts).
- **2v2 Team Battle & 4-Element Free-For-All (`1v1 | 2v2 | FFA 4`)**:
  - Switch battle modes live in the GUI on the expanded `1920 × 1080` arena!
- **Deep Elemental Combos & Balance**:
  - **Blue Fire Shield** (Fenix `Mode 2` near + Overdrive power — stronger than Orange Fire Shield, blocks EarthBlocks with 1 particle!).
  - **Weaker Small `EarthShard`s** (rebalanced to tactical chip/cover/mud ingredients) + **Crystal / Metal Armor** (`Everest Mode 3` near + Overdrive: `-35%` dmg, `-40%` knockback).
  - **Mud (`Water + EarthShard`)** sticky slow, **Fire Tornado (`Fire + AirVortex`)**, **Lightning Redirection (Parry)** for Fire & Avatar, and **Scorched Grass / Frosted Ground**.
- **5×5 Matchup Win-Rate Heatmap & Procedural Pure-Rust Audio (`rodio`)**:
  - Live color-coded 5×5 matchup matrix in the sidebar + zero-asset synthesized elemental sound effects (`SFX: ON / OFF`).

## What's New in v0.8.0

- **Continuous High-Pressure Streams / Jets (`Mode 6`) + Buffed Fenix (Fire)**:
  - Every bender now has **7 bend modes** (`Rest` + 6 active techniques): **Water Jet `>>>`**, **Rock Stream `>>>`**, **Air Jet `>>>`**, **Elemental Stream `>>>`** (Avatar), plus Fenix's buffed **Flamethrower `>>>`** (`Mode 1`), **Blue Jet Flight** (`Mode 3`), and **Combustion Blast `*`** (`Mode 6`: AoE thermal shockwave that shatters earth blocks and boils water into steam!).
- **Full Cursor Manipulation (`4` Ranges × `3` Magnetism Power Levels)**:
  - Upgraded factored action space to **6 heads / `31` logits** (`84 -> 192 -> 192 -> 31 + 1`, `59,552` params on CPU + GPU WGSL): agents can dynamically zoom their cursor across 4 distances (`48 / 96 / 155 / 225 px`) and dial magnetism/push power (`0.65× / 1.0× / 1.65×`).
  - Dramatically reduced Chi costs for element manipulation (`Mode 2` Magnet/Lift now costs only `1.0–1.2` Chi).
- **Cohesive Gas / Air Physics**:
  - Added SPH-lite gas cohesion & velocity blending for `AirWave` particles so Air gathers into dense swirling clouds and streams just like Water instead of scattering into isolated dots.
- **Persistent Solid `EarthShard`s & Full Earth Self-Collision**:
  - `EarthShard` particles no longer despawn on a timer, collide solidly with each other, bounce off `EarthBlock`s, displace water, block hostile projectiles, and have full physical collision with **both** benders (including Everest's own earth blocks & shards so he can build walls, stairs, and platforms!).
- **Pure Avatar State Rework**:
  - Entering Avatar State now grants **only +50% max HP heal** and **infinite Chi** for its duration — no hidden speed, jump, or damage multipliers.
- **Native SIMD Builds (`.cargo/config.toml`) & Full Colab `v5e-1 TPU` Support**:
  - `.cargo/config.toml` enables `-C target-cpu=native` (AVX2/FMA/AVX-512) automatically on every build, and `notebooks/ElementaRL_Colab_Trainer.ipynb` auto-detects `v5e-1 TPU` multi-core runtimes (`PARALLEL_ENVS = 64`).

## What's New in v0.7.0

- **Truly "Sighted" Neural Networks (`84`-Dim Full Tactical Vision & `58,394`-Param CPU/GPU Policy)**:
  - Upgraded the canonical opponent-right observation vector from `56` to **`84` floats** (`84 -> 192 -> 192 -> 25 + 1`, `58,394` weights synced across CPU Rayon and wgpu WGSL GPU compute shaders):
    - **Opponent Tactics**: sees opponent's active physical orbiting shield density (`opp_orbit`), Avatar State, live bending cursor position `(dx, dy)` and Push/Pull cast direction (`-1 / 0 / +1`).
    - **Own Elemental Matter**: tracks the centroid & velocity `(dx, dy, vx, vy)` of the agent's own active water/fire/air/shards so benders can magnetize, lift, freeze, and surf their own element deliberately.
    - **Full Threat & Cover Perception**: nearest 2 `EarthBlock`s with full 2D velocity + ownership `(dx, dy, vx, vy, own)` (distinguishing cover vs incoming enemy boulders), nearest 3 hostile projectiles with element type + orbit-shield flag `(dx, dy, vx, vy, kind, is_shield)`, nearest active `AirVortex`, and 4 terrain/pit probes (`underfoot`, `+48px`, `+96px`, `-48px`).
  - Legacy `v0.4–v0.6` (`56`-dim) checkpoints are automatically skipped so fresh `v0.7.0` brains train cleanly (`--fresh`).
- **Modern Esports / AI-Lab GUI Redesign**:
  - Sleek dark-slate theme (`#0C1018` canvas, `#161C2B` cards, `#28344C` borders, `#38BDF8` cyan accents) with segmented navigation pills and an arena HUD badge.
  - Card-based right inspector with live **HP / Chi bars**, **Critic `V` value badge**, `SHIELD` / `AVATAR` status pills, element-colored top-action probability bars, sorted **League Elo Leaderboard** (`#1–#5`, HoF snapshots, Adaptive LR & KL telemetry), and gridlined reward sparkline.
  - Upgraded **Tournament & Podium** view with hero banner, stepped 3-column podium, side-by-side Finals cards, and 2-column Group Stage match cards with `▶ Watch` live replay buttons.
- **Updated Google Colab GPU Trainer (`notebooks/ElementaRL_Colab_Trainer.ipynb`)**:
  - Updated for `v0.7.0` (`HORIZON = 1024`, `FRESH_START = True` for 84-dim models, automatic backup of `models/hof/` Hall-of-Fame snapshots).

## What's New in v0.6.0

- **Real Physical Orbiting Shields for ALL 4 Elements (No Fake Invincibility!)**:
  - Replaced the old unbreakable `shield_timer` bubble with **physical orbiting shield particles (`shield_orbit`)** that block/deflect incoming projectiles and **break/dissipate on impact**.
  - **Air Ring Shield** (Avian / Aaizen), **Shattered Rock Armor (`EarthShard`)** (Everest / Aaizen), **Orbiting Water Shield** (Winter), and **Flame Ring / Swirling Fireball** (Fenix).
- **Cursor Magnetism (`< < < O`)**: Pull/Magnet modes smoothly magnetize each bender's element to orbit tightly around their `O` cursor (countering gravity while magnetized) and launch violently on Push (`> > > O`).
- **Realistic Water Buoyancy & Lifting**: Removed the cheesy "jump off liquid water" exploit — benders float buoyantly on water and rise only by physically lifting/magnetizing the water upward beneath them.
- **Fire-Jet Flight (Newton's 3rd Law)**: Fenix's **Blue Fire Jet** (`mode 3`) generates rocket thrust in the opposite direction — aiming downward lets Fenix hover, fly over pits, and recover from ring-outs!
- **Anti-Forgetting League RL Upgrades**: Persistent disk-backed **Hall of Fame** (`models/hof/`, up to 10 snapshots per element saved/reloaded across restarts + automatic Peak-Elo archiving), **Adaptive KL Learning Rate** (`5e-5..3.5e-4`), **AdamW decoupled weight decay** (`1e-4`), healthy entropy floor (`0.014`), anti-passive Rest shaping, and anti-tunneling terrain collision.
- **Live Full Tournament & Elemental Podium Ceremony**: Click **▶ Watch Full Tournament Live** to watch every Bo3/Bo5/Bo7 series live in the arena, ending with all 3 medalists ascending their pedestals using their own elements!
- **High-Res `240 × 135` 4-Tier Pixel-Art Metaballs, VFX & Fixed Tournament GUI**:
  - Atmospheric sky gradient, sun glow, grass tufts, cracked/molten rotated earth blocks, beveled orbiting earth shards, magnetic cursor pulse ring, impact/elemental `VfxSpark` bursts, and screen-shake.
  - Fixed the 3-column stepped **Tournament Podium** (`#2 Silver | #1 Gold | #3 Bronze`) and added **"Watch"** buttons for every tournament match.

## What's New in v0.5.0

- **1-to-1 Video Pixel-Art Metaball Renderer (`160 × 90` RLE grid)**:
  - **Water**: Continuous pixel-art liquid waves, puddles, splashes, and rideable water clouds with bright cyan surface rim, royal-blue interior, and deep navy core.
  - **Ice**: Spiky frosted glacier chunks with bright white-cyan rim that shatter and stick to opponents.
  - **Fire & Blue Fire**: Continuous dark-outlined pixel-art flame ribbons and giant **swirling fireballs** (tangential vortex gather).
  - **Air**: Translucent pixel-art **crescent blast walls**, 7-wave expanding **fan gusts**, thick swirling **Air Shield rings**, and 6-arm spinning **Air Vortex pinwheels**.
  - **Rotated Rigid Earth & KO Benders**: Earth blocks physically rotate and tumble with beveled 3D shading and molten-orange heat glow; KO'd benders tumble sideways in greyscale.
- **4-Element + Avatar Combat Rebalance**:
  - **Everest (Earth)**: `120 HP`, `0.72×` knockback resistance, cheaper chi costs, safe carving offset (no self-pit suicides), and **Earth blocks now physically block ALL enemy projectiles** (Fire, Water, Ice, and Air).
  - **Avian (Air)**: Removed triple-stacked knockback; low direct HP chip (`1.8`) paired with crisp crescent deflection, high mobility, and skillful ring-out pressure.
  - **Winter (Water)** & **Fenix (Fire)**: Long-lived `8.5s` SPH fluid puddles for freezing/riding/lightning conduction, balanced flame/blue-fire/ice DPS, and full checkpoint compatibility with `v0.4.0` (`56 → 192 → 192`).

## What's New in v0.4.0

### 1. Real Physical Elements (Fluid, Gas, Thermal & Rigid-Body)
- **SPH-Lite Fluid Water**: Water particles simulate hydrostatic pressure, surface-tension cohesion, XSPH viscosity, floor splashing, pooling inside carved earth pits, fluid-solid splashing against earth blocks, and real temperature-driven phase changes (**Water ↔ Ice ↔ Steam**).
- **2D Eulerian Gas / Wind Field (`32 × 18` grid)**: Air blasts, gusts, vacuum pulls, vortices, and thermal fire updrafts inject momentum into a real 2D gas velocity field that diffuses across the arena and applies aerodynamic drag/lift to benders, water droplets, flames, steam, and earth blocks — rendered as live **wind streamlines**.
- **Thermal Fire & Convection**: Orange (`380°C`) and Blue (`750°C`) fire rise via buoyancy, generate upward convection currents, boil water to steam, melt ice, and superheat earth blocks until thermal shock shatters them into burning shrapnel.
- **Mass-Based Rigid Earth & Seismic Slam**: Carved earth blocks have mass proportional to volume, collide with each other with momentum transfer, cool when splashed with water, and trigger **seismic ground shockwaves** when heavy blocks slam into the stage.
- **Aaizen's Avatar State**: Dropping below 42% HP awakens the **Avatar State** (glowing cyan-white aura & eyes, +45% chi regen, reduced chi costs, boosted elemental force).

### 2. Smarter & Dramatically Faster Neural Networks (CPU + GPU WGSL)
- **Upgraded Actor-Critic Architecture**: `56 -> 192 -> 192 -> 25 + 1` (**53,018 parameters**) running identically on multi-core Rayon CPU and **wgpu WGSL GPU compute shaders** (Vulkan / Metal / DX12).
- **4× Action Repeat (15 Hz RL Decisions at 60 FPS Physics)**: Eliminates 60 Hz micro-jitter, quadruples wall-clock rollout throughput, and extends GAE credit-assignment horizon 4× further into the future.
- **Opponent-Facing Canonical Mirroring (2× Sample Efficiency)**: Observations and actions are automatically mirrored so the opponent is always in the `+X` direction — every skill learned on the left side transfers 100% to the right side immediately.
- **Exact Per-Trajectory GAE**: Eliminates cross-fighter and cross-worker advantage corruption in mirror matches and truncated rollouts.
- **Stabilized PPO**: Clipped value loss, approximate KL early stopping (`target_kl = 0.03`), and smooth LR (`3e-4 → 1.05e-4`) + entropy (`0.020 → 0.007`) annealing.
- **Richer 56-Dim Observations & Dense Combat Shaping**: Includes unit aim vectors, pit/cliff depth underfoot/ahead/behind, local gas wind velocity, nearby elemental matter counts, aim-alignment shaping, combo bonuses, and offstage recovery rewards.

### 3. League Self-Play (AlphaStar-Style) & Elo Ratings
- **PFSP (Prioritized Fictitious Self-Play)**: All 5 elements fight 1v1 across every matchup, dynamically weighting harder / closer opponents instead of uniform random pairing.
- **Historical Hall-of-Fame Pool**: Periodically snapshots past checkpoints (up to 6 per element) and pits live agents against past versions (~22% of bouts) to prevent catastrophic forgetting and strategy cycling.
- **Curriculum Sparring Bot**: Early bouts include a smart aiming/dodging/ledge-aware heuristic bot (decaying from 22% → 5%) so fresh networks receive immediate combat signals from step 1.
- **Live Elo Ratings**: Every element tracks a persistent Elo rating displayed in the CLI, GUI telemetry panel, and saved checkpoints.

---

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
