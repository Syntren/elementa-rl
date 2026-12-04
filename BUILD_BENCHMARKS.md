# ElementaRL Build Benchmarks & Audit (`BUILD_BENCHMARKS.md`)

## Середовище та інструментарій

- **CPU:** 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz (4 cores / 8 threads)
- **RAM:** 7.4 GiB фізичної пам'яті (~3.3 GiB вільно до запуску компіляції; Swap: 8.9 GiB `zram0` + 8 GiB `swapfile`)
- **ОС / Toolchain:** Fedora Linux, `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- **Системні інструменти:**
  - `mold 2.40.4` (`/usr/bin/mold`) — встановлений, але не налаштований у `.cargo/config.toml` (бейзлайн використовує стандартний GNU `ld` через `gcc`)
  - `lld` / `wild` / `sccache` / `cargo-nextest` — відсутні
- **Примітка про Peak RSS:** `/usr/bin/time -v` показує максимум `Maximum resident set size` одного дочірнього процесу (`rustc` / `ld`), тоді як при паралельних процесах `rustc` сумарне споживання RAM системою вище (підвищена кількість `Major page faults` свідчить про тиск на RAM/`zram0`).

---

## Етап 0: Аудит і бейзлайн

### 1. Поточна конфігурація збірки (бейзлайн)

- **`.cargo/config.toml`:**
  ```toml
  [build]
  rustflags = ["-C", "target-cpu=native"]
  ```
- **`Cargo.toml`:**
  - `[features]`: `default = ["gui", "gpu", "audio"]` (`eframe`, `egui`, `wgpu`, `pollster`, `bytemuck`, `rodio`)
  - `[profile.release]`: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`
  - Відсутні `[profile.dev]` / `[profile.dev.package."*"]` (уся математика `faer`, `wide`, `rayon` і сам проєкт компілюються з `opt-level = 0` у `cargo test`)
  - Відсутні `[profile.fast]` і `[lints.rust]`
- **Кількість крейтів у дереві залежностей (`cargo tree --prefix none | sort -u | wc -l`):**
  - `default` (`gui,gpu,audio`): **426** крейтів (`435` build units у `dev`, `451` у `release`)
  - `--no-default-features --features gpu`: **177** крейтів
  - `--no-default-features` (чистий CPU `sim + rl`): **123** крейта
- **Початковий розмір `target/`:** **23 GiB** (`14 GiB` `debug` + `8.7 GiB` `release`, з ~80 хешами у `target/debug/build/elementa-rl/` через зміну `RUSTFLAGS` і фіч; `target/debug/elementa-rl` = `368 MB`).

### 2. Бейзлайн часу компіляції (`cargo build --timings` + `/usr/bin/time -v`)

Для чистих замірів використовувались ізольовані директорії (`--target-dir`), щоб не пошкодити існуючий кеш. Для інкрементальної правки 1 рядка вставлявся нетривіальний оператор (`let _ = std::hint::black_box(...);`) усередину `Arena::new` у `src/sim/arena.rs` перед кожним заміром і потім файл повертався до точного початкового стану (перевірено через `sha256sum`).

| Сценарій | Стіна (Wall-clock) | Деталі часу (build / test) | Peak RSS (1 proc) | Major page faults | Примітки |
|---|---:|---|---:|---:|---|
| Чистий `cargo build` (`dev`) | **3m 08.86s** | Cargo: `3m 08s` | 1,304,684 KB (1.24 GiB) | 75,242 | 435 units, 514% CPU |
| Чистий `cargo build --release` | **7m 01.04s** | Cargo: `7m 00s` | 1,741,024 KB (1.66 GiB) | 193,549 | 451 units, 350% CPU (`bin` = 158.42s) |
| Інкрементальний `cargo check` (1 рядок у `arena.rs`) | **2.03s** | Cargo: `1.99s` (`lib` 1.59s + `bin` 0.21s) | 347,172 KB (339 MiB) | 527 | 72% CPU |
| Інкрементальний `cargo test` (`dev`, 46 тестів) | **52.12s** | Build: `18.49s` + Run: `32.49s` | 1,304,280 KB (1.24 GiB) | 3,569 | Паралельно лінкує 4 бінарники (`bin` 15.65s, `simulation_tests` 13.85s) + повільні тести без оптимізацій |
| Інкрементальний `cargo test --release` (46 тестів) | **2m 51.55s** | Build: `2m 47s` + Run: `2.91s` | 1,594,992 KB (1.52 GiB) | 809,822 | 4 окремі `lto = "fat"` + `codegen-units = 1` лінкування конкурують за CPU/RAM (`bin` 151.41s, `simulation_tests` 115.47s) |
| Інкрементальний `cargo build --release` (1 рядок у `arena.rs`) | **2m 14.86s** | Cargo: `2m 14s` (`lib` 11.74s + `bin` 121.93s) | 1,741,164 KB (1.66 GiB) | 1,014 | 98% CPU (однопотоковий `lto = "fat"` + GNU `ld`) |
| `RUSTFLAGS="-C target-cpu=native -D warnings" cargo check` (на теплому кеші) | **1m 14.82s** | Cargo: `1m 14s` | 912,744 KB (891 MiB) | 8,947 | **Інвалідує кеш і перевіряє/компілює 321 крейт заново** |

### 3. Топ найповільніших крейтів і фаз (`cargo build --timings`)

#### Розподіл фаз у чистих збірках (сума тривалостей усіх build units)
- **Clean `dev` (`3m 08.86s`, 435 units, сума 1,250.1s):**
  - `frontend`: `598.6s` (47.9%)
  - `codegen`: `503.3s` (40.3%)
  - `other / link`: `148.2s` (11.8%)
  - `elementa-rl (lib)`: `6.87s` (`frontend 3.38s`, `codegen 3.49s`), `elementa-rl (bin)`: `11.94s`
- **Clean `release` (`7m 01.04s`, 451 units, сума 1,868.9s):**
  - `frontend`: `719.7s` (38.5%)
  - `codegen`: `880.2s` (47.1%)
  - `other / link`: `268.9s` (14.4%)
  - `elementa-rl (lib)`: `13.91s` (`frontend 3.43s`, `codegen 10.48s`), **`elementa-rl (bin)`: `158.42s`** (1-потоковий `lto = "fat"` + GNU `ld`)

#### Топ-15 найповільніших крейтів

| # | Крейт (Clean `dev`) | Час (`dev`) | Frontend / Codegen | Крейт (Clean `release`) | Час (`release`) | Frontend / Codegen |
|---:|---|---:|---|---:|---:|---|
| 1 | `x11rb-protocol 0.13.2` | 62.46s | 29.11s / 33.35s | `elementa-rl 0.18.0 (bin)` | **158.42s** | LTO=fat + `ld` |
| 2 | `naga 22.1.0` | 45.44s | 15.21s / 30.23s | `atspi-proxies 0.6.0` | 99.38s | 6.53s / 92.85s |
| 3 | `zbus 4.4.0` | 40.49s | 13.77s / 26.72s | `zbus 4.4.0` | 90.90s | 16.34s / 74.56s |
| 4 | `ash 0.38.0+1.3.281` | 39.59s | 35.82s / 3.77s | `x11rb-protocol 0.13.2` | 77.71s | 35.38s / 42.33s |
| 5 | `nano-gemm-f32 0.2.1` | 36.41s | 19.97s / 16.44s | `naga 22.1.0` | 77.55s | 17.07s / 60.48s |
| 6 | `nano-gemm-c32 0.2.1` | 36.31s | 20.47s / 15.84s | `accesskit_unix 0.12.3` | 63.12s | 5.62s / 57.50s |
| 7 | `egui 0.29.1` | 31.90s | 9.63s / 22.27s | `faer 0.24.4` | 59.01s | 58.69s / 0.32s |
| 8 | `nano-gemm-f64 0.2.1` | 29.26s | 16.69s / 12.57s | `egui 0.29.1` | 57.90s | 11.50s / 46.40s |
| 9 | `nano-gemm-c64 0.2.1` | 29.22s | 16.03s / 13.19s | `ash 0.38.0+1.3.281` | 39.07s | 35.72s / 3.35s |
| 10 | `winit 0.30.13` | 27.74s | 11.41s / 16.33s | `wayland-protocols 0.32.13` | 38.90s | 14.87s / 24.03s |
| 11 | `faer 0.24.4` | 27.62s | 27.29s / 0.33s | `winit 0.30.13` | 33.97s | 10.51s / 23.46s |
| 12 | `wayland-protocols 0.32.13` | 25.51s | 13.85s / 11.66s | `atspi-common 0.6.0` | 33.15s | 10.34s / 22.81s |
| 13 | `wgpu-hal 22.0.0` | 23.26s | 6.74s / 16.52s | `wgpu 22.1.0` | 31.30s | 7.65s / 23.65s |
| 14 | `moxcms 0.8.1` | 21.43s | 8.67s / 12.76s | `wgpu-hal 22.0.0` | 30.96s | 8.67s / 22.29s |
| 15 | `atspi-proxies 0.6.0` | 19.74s | 5.05s / 14.69s | `image 0.25.10` + `moxcms 0.8.1` | 30.25s + 30.23s | 15.47s / 45.01s |

### 4. Виявлені вузькі місця (аудит)

1. **`lto = "fat"` + `codegen-units = 1` + `panic = "abort"` у `[profile.release]`:**
   - Кожна правка 1 рядка для релізного білду або `cargo test --release` запускає однопотокову LTO по всіх 426 крейтах (`121.9s` для `bin`!).
   - `panic = "abort"` у `[profile.release]` змушує `cargo test --release` (якому потрібен `panic = "unwind"`) підтримувати **другий окремий кеш усіх 426 залежностей** і компілювати/лінкувати 4 тестові бінарники паралельно з `lto = "fat"`, що дає 809,822 major page faults і `2m 51.55s` на інкрементальний тест!
2. **GNU `ld` лінкер і повний debuginfo у `dev`:**
   - У `dev` бінарники мають розмір ~`368 MB`, тому GNU `ld` витрачає `11.94s–15.65s` на лінкування `bin` та `13.85s` на `simulation_tests`.
3. **Неоптимізований `[profile.dev]` для залежностей і тестів:**
   - `cargo test` витрачає `32.49s` лише на виконання 46 тестів (`opt-level = 0` у `faer`, `wide`, `rayon`, `sim`).
4. **Інвалідація кешу через `RUSTFLAGS`:**
   - Будь-який запуск з `RUSTFLAGS="-C target-cpu=native -D warnings"` міняє прапори для всього графу залежностей, перекомпільовуючи **321+ крейтів** заново (`1m 14.82s` навіть для `cargo check`).
5. **Надлишкові залежності та дублікати (`cargo tree --duplicates`):**
   - `eframe` з дефолтними фічами тягне важкий стек accessibility (`accesskit_winit -> accesskit_unix -> zbus -> atspi -> atspi-proxies`, `futures-util`, `nix`, `zvariant`), браузер (`webbrowser -> url -> idna -> icu_* -> zerovec/yoke`), та `image`/`moxcms`/`glow`. Лише `atspi-proxies + zbus + accesskit_unix + atspi-common` разом забирають **>286 CPU-секунд** у `release`!
   - `wgpu` з дефолтними фічами може тягнути зайві бекенди/шейдерні фічі (`dx12`, `metal`, `webgpu` навіть на Linux, `glow` v0.13.1 дублює `glow` v0.14.2 з `eframe`).
   - `faer` (навіть з `default-features = false, features = ["std"]`) збирає всі 4 типи точності в `nano-gemm-{f32,c32,f64,c64}` (`>130 CPU-s` у `dev`) і дублює `equator` (`0.2.2` та `0.6.0`).
   - У дереві наявні дублікати версій: `calloop` (`0.13`, `0.14`), `smithay-client-toolkit` (`0.19`, `0.20`), `cfg_aliases` (`0.1`, `0.2`), `equator` (`0.2`, `0.6`), `getrandom` (`0.2`, `0.4`), `glow` (`0.13`, `0.14`), `hashbrown` (`0.15`, `0.17`), `linux-raw-sys` (`0.4`, `0.12`), `miniz_oxide` (`0.8`, `0.9`), `quick-xml` (`0.30`, `0.41`), `rustix` (`0.38`, `1.1`), `syn` (`1.0`, `2.0`, `3.0`), `thiserror` (`1.0`, `2.0`).
   - `criterion` у `[dev-dependencies]` додає фічі `std`/`use_std` до `either` (використовується `rayon`) і `alloc` до `serde`, що додатково розширює тестовий граф.

### 5. Бейзлайн рантайм-продуктивності (`./target/release/elementa-rl perf`, v0.18.0)

Опорні значення для перевірки відсутності регресій фінального релізного бінарника (`46/46` тестів у `tests/simulation_tests.rs` проходять за `2.91s–3.15s` у `--release`):

| Бенчмарк | Значення | Пропускна здатність |
|---|---:|---:|
| `sim_step/idle` | 0.05 us/step | 19,250,890 steps/s |
| `sim_step/heavy_combat` | 220.78 us/step | 4,529 steps/s |
| `sim_step/v018_sustain_earth_hydro` | 121.74 us/step | 8,214 steps/s |
| `observe_84/heavy` | 655.1 ns/obs | 1,526,471 obs/s |
| `observe_100_mem/heavy` | 649.9 ns/obs | 1,538,727 obs/s |
| `vec_env/16x1024` | 317.25 ms | 51,644 arena-steps/s |
| `rl_inference/single_sample_mem` | 4341.0 ns/inf | 230,360 inf/s |
| `rl_inference/batch4_sample_mem` | 4905.4 ns/inf | 203,856 inf/s |
| `rl_ppo_update/cpu_2048x4` | 4.33 ms | 1,890,513 trans/s |
| `rl_ppo_update/gpu_2048x4` | 392.70 ms | 20,861 trans/s (`Intel Iris Xe GT2`) |
| `rl_sensei_bc/1024x5x4ep` | 284.94 ms | 71,874 trans/s (`loss=5.499, acc=59.7%`) |
| `e2e_train/cpu_16x1024` | 365.00 ms | 44,866 steps/s |
| `e2e_train/gpu_16x1024` | 1739.15 ms | 9,410 steps/s |
| `gui_frame/arena_heavy_night` | 0.29 ms/frame | 3,430.3 FPS_cpu |
| `gui_frame/arena_v018_night` | 0.24 ms/frame | 4,139.3 FPS_cpu |
| `gui_frame/podium_ceremony` | 0.08 ms/frame | 13,006.1 FPS_cpu |
| `peak_rss_hwm` | 131.57 MB | — |
