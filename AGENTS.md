# AGENTS.md — Fast Build & Iteration Rules for ElementaRL

This repository is configured for rapid AI-agent and developer iteration under a 4C/8T & 7.4 GiB RAM memory budget while preserving maximum runtime speed (`lto = "fat"`, `codegen-units = 1`, `target-cpu=native`) in final `--release` binaries.

See [`BUILD_BENCHMARKS.md`](BUILD_BENCHMARKS.md) for measured timings, Peak RSS, and experimental rationale.

---

## 1. Strict Iteration Commands (Use These!)

### A. Typecheck & Warnings Check (Fastest: ~1.4s incremental)
- Use:
  ```bash
  cargo check --all-targets --no-default-features   # 116 crates (sim + rl only)
  cargo check --all-targets                         # 326 crates (full + gui/gpu/audio)
  ```
- Using `--all-targets` ensures `dev-dependencies` feature unification matches `cargo test`, preventing unnecessary recompilation between `check` and `test`.

### B. Logic, Physics & RL Tests (~3s runtime, ~7–13s incremental)
- **Iterating on `src/sim/`, `src/rl/`, or `src/tournament.rs`:**
  ```bash
  cargo test --no-default-features
  ```
  - Compiles only `116` crates (skips `eframe`/`egui`/`wgpu`/`rodio`), passes `45/45` physics & RL tests in `~3s` (thanks to `[profile.dev] opt-level = 1, debug = 0` + `[profile.dev.package."*"] opt-level = 3, debug = 0` + `mold`).
- **Iterating on GPU compute shaders (`src/rl/gpu.rs`):**
  ```bash
  cargo test --no-default-features --features gpu
  ```
- **Iterating on UI/rendering (`src/ui/`) or running the full suite (`46/46`):**
  ```bash
  cargo test
  ```

### C. Optimized Benchmarks, Training Dry-Runs & GUI Playtesting (`--profile fast`: ~8–14s incremental)
- **NEVER use `--release` for iterative testing or benchmarking!** `--release` forces single-threaded `lto = "fat"` + `codegen-units = 1` (`~1m 45s`–`4m 20s`).
- Instead, use **`--profile fast`** (`opt-level = 3`, `lto = false`, `codegen-units = 16`, `incremental = true`, `panic = "unwind"`):
  ```bash
  cargo build --profile fast
  cargo test --profile fast
  cargo run --profile fast -- perf
  cargo run --profile fast -- --load models/
  ```
  - `--profile fast` delivers near-release runtime speed (`~4,500–6,000 steps/s` heavy combat, `~2.0M trans/s` CPU PPO) with `8.3s` incremental rebuilds and `~530 MiB` Peak RSS.

---

## 2. Strictly Forbidden Cache-Busting Practices

1. **NEVER pass `RUSTFLAGS="-D warnings"` (or alter `RUSTFLAGS`)!**
   - Overriding `RUSTFLAGS` invalidates Cargo's fingerprint for **all 326 crates** (`>1m 14s` rebuild on `check`, `>4m` on `build`) and bloats `target/` with duplicate hashes.
   - `Cargo.toml` already configures:
     ```toml
     [lints.rust]
     warnings = "deny"
     ```
     This enforces `-D warnings` on `elementa-rl` (`lib`, `bin`, `tests`, `benches`) automatically on every `cargo check` / `cargo test` / `cargo build` **without touching dependencies**.
2. **Do NOT override `.cargo/config.toml` `jobs = 6` locally on 7.4 GiB RAM machines.**
   - `jobs = 8` causes `+1.1 GiB` `zram0`/swap spill and `9×` more major page faults for virtually zero speedup.
   - Only high-core servers/Colab VMs should override `CARGO_BUILD_JOBS=$(nproc)`.
3. **Do NOT force `lto = "thin"` in `[profile.fast]`** — benchmarks proved ThinLTO slows incremental builds by `9×–10.5×` (`1m 39s`–`2m 57s`) vs `lto = false` (`8.3s`–`13.6s`).
4. **Do NOT use `/tmp` as a `--target-dir`** on Fedora/Linux hosts where `/tmp` is `tmpfs` (consumes RAM).

---

## 3. When to Run the Full `--release` (`lto = "fat"`) Build

Run full `--release` **only at final handoff / release verification / production training** after all fast-profile tests and checks already pass:

```bash
cargo build --release
./target/release/elementa-rl perf
cargo test --release
```

And for headless Colab/server builds (`notebooks/ElementaRL_Colab_Trainer.ipynb`):

```bash
RUSTFLAGS="-C target-cpu=native" CARGO_BUILD_JOBS=$(nproc) cargo build --release --no-default-features --features gpu
```
