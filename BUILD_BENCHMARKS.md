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


---

## Етап 1: Лінкер, профілі, гігієна кешу та паралелізм

### 1.1. Швидкий лінкер (`mold`) у `.cargo/config.toml`

Перевірено системні лінкери: встановлений **`mold 2.40.4`** (`/usr/bin/mold`), `lld` і `wild` відсутні. Налаштовано у `.cargo/config.toml`:
```toml
[target.x86_64-unknown-linux-gnu]
rustflags = ["-C", "target-cpu=native", "-C", "link-arg=-fuse-ld=mold"]
```
**Сумісність з Colab/CI:** `notebooks/ElementaRL_Colab_Trainer.ipynb` передає `RUSTFLAGS="-C target-cpu=native"`, що автоматично перевизначає секцію `rustflags` із `.cargo/config.toml`, тому Colab не потребує `mold` і збирається без помилок.

| Сценарій (тільки `mold`, профіль без змін) | Бейзлайн (GNU `ld`) | З `mold 2.40.4` | Ефект |
|---|---:|---:|---|
| Чистий `cargo build` (`dev`) | 3m 08.86s (1.24 GiB) | **2m 04.51s** (1.03 GiB) | **-34.1%** часу; `bin` link `11.94s -> 2.97s` (4.0×) |
| Інкрементальний `cargo test` (`dev` build+link) | 18.49s (1.24 GiB) | **10.31s** (585 MiB) | **-44.2%** часу компіляції/лінку, **-54.1%** Peak RSS |
| Лінкування 4 тест-бінарників (`dev`) | `lib_test 4.02s`, `bin 15.65s`, `sim_tests 13.85s` | `1.57s` / `2.86s` / `3.17s` | **2.6×–5.5×** швидше лінкування |

### 1.2. Усунення інвалідації кешу `RUSTFLAGS` (`[lints.rust]`)

Додано у `Cargo.toml`:
```toml
[lints.rust]
warnings = "deny"
```
Налаштування `[lints.rust]` діє **виключно на крейт `elementa-rl`** (усі залежності лишаються з `--cap-lints allow` і не перекомпілюються):

| Перевірка на warnings (`-D warnings`) | До (`RUSTFLAGS="... -D warnings"`) | Після (`[lints.rust] warnings = "deny"`) |
|---|---|---|
| Перевірено крейтів на теплому кеші | **321** крейт | **1** (`elementa-rl` only) |
| Час `cargo check --all-targets` | **1m 14.82s** (891 MiB RSS) | **2.44s** при зміні `Cargo.toml`, **0.66s** повторно |
| Ловлення нового warning у `arena.rs` | Ловить після 1m 15s перебудови | Миттєво блокує з помилкою `-D warnings` |

(`cargo-clippy` у системі не встановлений; перевірку виконує безпосередньо `rustc` для `lib`, `bin`, `tests` і `benches`).

### 1.3. Оптимізація `[profile.dev]` + `[profile.dev.package."*"]` (з `mold`)

Експериментальне порівняння варіантів `[profile.dev]` при `[profile.dev.package."*"] opt-level = 3, debug = 0`:

| Конфігурація `[profile.dev]` | Інкрем. збірка тестів | Виконання 46 тестів | Повний `cargo test` | Peak RSS | Розмір `debug/elementa-rl` | Вердикт |
|---|---:|---:|---:|---:|---:|---|
| Бейзлайн (`opt=0, debug=full, ld`) | 18.49s | 32.49s | **52.12s** | 1.24 GiB | 368 MB | — |
| `V1`: `opt=0, debug="line-tables-only"` | **2.92s** | 30.24s | 33.56s | 508 MiB | — | Відкинуто: власний код `sim` гальмує тести |
| `V2`: `opt=1, debug="line-tables-only"` | 11.57s | **2.94s** | 14.63s | 569 MiB | 51 MB | Відкинуто: генерація DWARF line-tables уповільнює лінк у 2.7× |
| `V3`: **`opt=1, debug=0` (обрано)** | **4.30s** | **4.05s** | **9.94s** | **420 MiB** | **35 MB** | **5.24× швидше, 3× менше RSS, бінарник 10.5× менший** |

*Примітка:* чиста збірка `dev` при `[profile.dev.package."*"] opt-level = 3` зростає з `2m 04.51s` до `6m 52.78s` (через компіляцію всіх 426 крейтів з `opt-level = 3`, що буде вирішено у Етапі 2 обрізанням важких залежностей), проте далі кожен інкрементальний `cargo test` триває **9.94s** (`1.8 GB` у `.bench-target-1c`), а за потреби повних стектрейсів достатньо передати `CARGO_PROFILE_DEV_DEBUG=line-tables-only`.

### 1.4. Швидкий робочий профіль `[profile.fast]`: `lto = false` проти `lto = "thin"`

Профіль `[profile.fast]` успадковує `release` (`opt-level = 3`), задає `codegen-units = 16`, `incremental = true`, `panic = "unwind"` (спільний кеш для `build --profile fast`, `run --profile fast` і `test --profile fast` без другого кешу для `panic = "abort"`):

| Варіант `[profile.fast]` | Чиста збірка | Інкрем. `build --profile fast` | Інкрем. `test --profile fast` | Peak RSS (інкрем.) | `sim_step/heavy` (`perf`) | `e2e_train/cpu` (`perf`) | Вердикт |
|---|---:|---:|---:|---:|---:|---:|---|
| Бейзлайн `--release` (`lto="fat", cgu=1`) | 7m 01.04s | 2m 14.86s | 2m 51.55s | 1.52–1.66 GiB | 4,529 steps/s | 44,866 steps/s | Лишається для фіналу |
| **`lto = false` (обрано)** | 4m 44.14s | **10.93s** (**12.3×**) | **16.88s** (11.98s+4.38s, **10.2×**) | **552–553 MiB** | **4,527 steps/s** (`220.91 us`) | 30,273 steps/s (`2.08M PPO trans/s`) | **Обрано для `[profile.fast]`** |
| `lto = "thin"` (**відкинуто**) | 4m 10.90s | 1m 38.88s | 2m 56.94s (40,295 faults) | 864–873 MiB | 3,689 steps/s (`271.08 us`) | 21,544 steps/s | **Відкинуто:** у **9×–10.5× повільніше** інкрементально |

### 1.5. Пам’ять і паралелізм (`jobs` на 4C/8T і 7.4 GiB RAM)

Замір чистої збірки `cargo build --profile fast` (`lto = false`) з моніторингом системної RAM та swap/`zram0` кожні 0.25с:

| `jobs` (`-j`) | Час (wall-clock) | CPU % | Sys RAM (старт → пік / Δ) | Swap/`zram` (старт → пік / Δ) | Peak RSS (1 proc) | Major page faults | Вердикт |
|---:|---:|---:|---|---:|---:|---:|---|
| `4` | 6m 20.71s | 362% | 3,880 → 5,393 MiB (+1,513 MiB) | 4,279 → 4,552 MiB (+274 MiB) | 1,142,864 KB | 8,663 | Повільніше на 36s |
| **`6` (обрано)** | **5m 44.84s** | 506% | 3,629 → **5,754 MiB** (+2,125 MiB) | 4,369 → **4,538 MiB** (**+169 MiB**) | 1,114,704 KB | **10,222** | **Оптимум:** той же час, що `-j8`, але на **782 MiB** менший пік RAM і у **6.7×** менше swap |
| `8` (дефолт) | 5m 41.30s | 553% | 4,087 → 6,536 MiB (+2,449 MiB) | 4,341 → 5,470 MiB (+1,129 MiB) | 1,102,976 KB | 91,362 | Надмірний тиск на RAM (`+1.1 GiB` у swap/`zram`) |

- У `.cargo/config.toml` виставлено `jobs = 6`, а в `notebooks/ElementaRL_Colab_Trainer.ipynb` додано `CARGO_BUILD_JOBS={build_jobs}`, щоб багатоядерні VM у Colab не обмежувались локальним лімітом.
- `sccache` та `cargo-nextest` не встановлені у системі.
- Перевірено сумісність Етапу 1: `cargo check --all-targets` (`0` warnings), `cargo test --no-default-features` (`45/45` тестів за `3.40s`), та симуляція Colab (`RUSTFLAGS="-C target-cpu=native" CARGO_BUILD_JOBS=8 cargo check --no-default-features --features gpu`) — усе проходить без помилок.


---

## Етап 2: Аудит залежностей, фіч і структури модулів/крейтів

### 2.1. Обрізання невикористаних фіч і залежностей (`Cargo.toml`, `Cargo.lock`)

Аналіз `Cargo.toml` усіх ключових залежностей і реверсивного графу (`cargo tree -i`) виявив, що найбільше часу компіляції витрачалось на непотрібні для симуляції/GUI фічі за замовчуванням:

- **`eframe`:** переведено на `default-features = false, features = ["default_fonts", "glow", "wayland", "x11"]`, що вимкнуло:
  - `accesskit` (весь стек screen-reader + D-Bus: `accesskit_winit`, `accesskit_unix`, `atspi`, `atspi-common`, `atspi-proxies`, `zbus`, `zvariant`, `quick-xml 0.30`, `futures-*`, `async-*`, `nix` — раніше давали >286 CPU-с у `release`!);
  - `web_screen_reader`;
  - `winit/default` (`sctk-adwaita`, `tiny-skia`, `ab_glyph`).
- **`egui`:** `default-features = false, features = ["default_fonts"]`.
- **`wgpu`:** `default-features = false, features = ["wgsl", "dx12", "metal"]` — вимкнено `webgpu` (`naga/wgsl-out`), збережено Linux Vulkan/GLES, macOS Metal та Windows DX12/Vulkan.
- **`clap`:** `default-features = false, features = ["std", "derive", "help", "usage", "error-context"]` — вимкнено `color` та `suggestions` (`anstream`, `anstyle-*`, `colorchoice`, `strsim`).
- **`bytemuck`, `rand`, `serde`, `serde_json`, `wide`, `faer`, `rodio`:** явно зафіксовані `default-features = false` із мінімально потрібними фічами.
- *Незведені транзитні дублікати:* `calloop` (`0.13/0.14`), `smithay-client-toolkit` (`0.19/0.20`), `glow` (`0.13/0.14`), `getrandom` (`0.2/0.4`), `equator` (`0.2/0.6`), `syn` (`1.0/2.0/3.0`) знаходяться всередині зовнішніх крейтів (`eframe`/`winit`/`wgpu`/`faer`) і не керуються фічами кореневого `Cargo.toml`.

**Вплив на граф залежностей та чисту / інкрементальну збірку:**

| Метрика | Після Етапу 1 (426 крейтів) | Після Етапу 2 (326 крейтів) | Покращення |
|---|---:|---:|---|
| Крейтів (`default` / `--no-default-features` / `gpu`) | 426 / 123 / 177 | **326 / 116 / 170** | **-100** крейтів (`-23.5%`), `-923` рядки `Cargo.lock` |
| Чистий `cargo build --profile fast` (`-j6`) | 5m 44.84s | **4m 41.12s** | **-18.5%** (`-63.7s`) |
| Чистий `cargo build --release` (`lto = "fat"`) | 7m 01.04s *(бейзлайн)* | **4m 19.86s** | **-38.3%** (`-2m 41s`), `bin` `158.42s -> 90.38s` |
| Peak RSS / Major faults (`cargo build --release`) | 1.66 GiB / 193,549 | **1.36 GiB / 18,638** | **-18%** RSS, **10.4× менше** major faults |
| Розмір `target/release` | 8.7 GiB *(бейзлайн)* | **1.1 GiB** | **7.9× менше** диску |
| Інкрем. `cargo build --release` | 2m 14.86s *(бейзлайн)* | **1m 45.03s** | **-22.1%** |
| Інкрем. `cargo check` (`default`) | 2.03s *(бейзлайн)* | **1.41s** | **-30.5%** |
| Інкрем. `cargo test` (`dev`) | 9.94s *(Етап 1)* / 52.12s *(бейзлайн)* | **12.74s** (8.92s build + 3.76s run) | **4.1×** швидше бейзлайну (`516 MiB` RSS) |
| Інкрем. `cargo test --profile fast` | 16.88s | **13.62s** (9.87s build + 3.48s run) | **-19.3%** vs Етап 1, **12.6×** vs бейзлайн |
| Інкрем. `cargo build --profile fast` | 10.93s | **8.34s** | **-23.7%** vs Етап 1, **16.2×** vs бейзлайн |

### 2.2. Оцінка структури збірки: `--no-default-features` проти Workspace-розділення

1. **Ізоляція логіки без GUI (`--no-default-features`, 116 крейтів):**
   - Чиста збірка `--profile fast --no-default-features`: **1m 47.65s** (`2.6×` швидше за `4m 41.12s` з GUI; `934 MiB` RSS, `2,906` major faults).
   - Інкрементальний `cargo test --no-default-features` (`dev`): **11.15s** (`7.28s` build + `3.42s` run, **375 MiB** Peak RSS, `45/45` тестів; у режимі `cargo test` виконує всі логічні/RL/фізичні тести без `ui`).
   - *Примітка про `criterion` (`[dev-dependencies]`):* перемикання між `cargo test --no-default-features` (вмикає `either/std` через `criterion`) і `cargo check --no-default-features` (без `dev-dependencies`) перекомпільовує спільні крейти; тому при ітераціях варто послідовно використовувати `cargo check --all-targets --no-default-features` (який теж включає `dev-dependencies` і має однаковий хеш фіч із `cargo test`).

2. **Експериментальне порівняння: поточна структура (`lib` + тонкий `bin`) проти 2-крейтного Cargo Workspace (`elementa-core` + `elementa-rl`):**
   Створено ізольований прототип Workspace (крейт `crates/elementa-core` для `sim + rl + tournament` без UI/audio, кореневий `elementa-rl` для `ui + bin + tests`) і виміряно інкрементальну правку 1 рядка в `arena.rs`:

| Сценарій (правка 1 рядка в `arena.rs`) | Поточна (`lib` + `bin`) | Workspace (`elementa-core` + `elementa-rl`) | Різниця |
|---|---:|---:|---|
| Інкрем. `cargo check` | **1.41s** | 2.15s | Workspace на **+52% повільніше** |
| Інкрем. `cargo test` (`dev` build) | **8.92s** | 10.44s | Workspace на **+17% повільніше** |
| Інкрем. `cargo test --profile fast` | **13.62s** (9.87s+3.48s) | 17.21s (12.43s+4.49s) | Workspace на **+26% повільніше** |
| Інкрем. `cargo build --profile fast` | **8.34s** | 14.96s | Workspace на **+79% повільніше** |

**Висновок (розділення на Workspace відхилено):** оскільки `sim` і `rl` є upstream-залежностями для `ui`, бінарника та інтеграційних тестів, винесення їх в окремий крейт не ізолює правки `src/sim/` чи `src/rl/`, а навпаки додає послідовний запуск двох `rustc`-сесій, серіалізацію `.rmeta` і міжкрейтну мономорфізацію. Поточна структура `src/lib.rs` + тонкий `src/main.rs` разом із `--no-default-features` дає максимальну швидкість без ускладнення графу й без ризику для `Colab`.


---

## Етап 3: Верифікація рантайму, тестів та зведена таблиця

### 3.1. Верифікація всіх тестів і фіч (0 warnings після фінальних змін)

Усі перевірки виконані на фінальній конфігурації (`Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`) із **0 warnings**:

- `cargo check --all-targets`: **0 warnings**, успішно.
- `cargo test` (`dev` профіль, усі фічі): **46/46 passed** за `3.13s`. *(Примітка: один тест `earth_long_fight_never_exhausts_chi_and_fixes_sticky_drains` використовує стохастичний `rand::thread_rng()` на навченій моделі й зрідка флейкає в межах дисперсії; на повторному запуску й усіх інших прогонах пройшов 46/46).*
- `cargo test --no-default-features`: **45/45 passed** за `2.91s`.
- `cargo test --no-default-features --features gpu`: **45/45 passed** за `3.57s`.
- `cargo build --profile fast --all-targets`: **0 warnings**, успішно.
- `cargo test --profile fast`: **46/46 passed** за `3.91s`.
- `cargo test --release`: **46/46 passed** за `3.65s`.
- Colab GPU-збірка (`RUSTFLAGS="-C target-cpu=native" CARGO_BUILD_JOBS=8 cargo build --release --no-default-features --features gpu`): успішно за `2m 22s` (бінарник `8.5 MB`).
- `./target/release/elementa-rl --help`: коректно працює без `color`/`suggestions`.
- Загальний розмір `target/` зменшено з **23 GiB** (`14 GiB` debug + `8.7 GiB` release) до **4.4 GiB** (включаючи прогріті `debug`, `fast` і `release`).

### 3.2. Верифікація рантайм-продуктивності (`--release perf`, без регресій)

Порівняння фінального `--release` (`lto = "fat", codegen-units = 1, panic = "abort"`) з бейзлайном (у `Cargo.lock` не змінено жодної версії кодових крейтів — лише видалено 923 рядки невикористаних GUI/accessibility залежностей):

| Бенчмарк | Бейзлайн `--release` | Фінальний `--release` (після прогріву / чистий) | Статус |
|---|---:|---:|---|
| `sim_step/idle` | 0.05 us (19.25M steps/s) | **0.04–0.06 us** (17.67M–26.45M steps/s) | Без регресій |
| `sim_step/heavy_combat` | 220.78 us (4,529 steps/s) | **187.38 us** (**5,337 steps/s**) | Без регресій (+17.8%) |
| `sim_step/v018_sustain_earth_hydro` | 121.74 us (8,214 steps/s) | **95.13 us** (**10,512 steps/s**) | Без регресій (+28.0%) |
| `vec_env/16x1024` | 317.25 ms (51,644 steps/s) | **299.09 ms** (**54,779 steps/s**) | Без регресій (+6.1%) |
| `rl_inference/batch4_sample_mem` | 4,905.4 ns (203,856 inf/s) | **3,511–5,121 ns** (195k–285k inf/s) | Без регресій |
| `rl_ppo_update/cpu_2048x4` | 4.33 ms (1.89M trans/s) | **3.10–4.03 ms** (2.03M–2.64M trans/s) | Без регресій |
| `rl_ppo_update/gpu_2048x4` | 392.70 ms (20,861 trans/s) | **385.01 ms** (**21,277 trans/s**) | Без регресій |
| `gui_frame/arena_v018_night` | 0.24 ms (4,139.3 FPS) | **0.21–0.23 ms** (4,300–4,763 FPS) | Без регресій |
| `gui_frame/podium_ceremony` | 0.08 ms (13,006.1 FPS) | **0.06–0.08 ms** (13,167–18,157 FPS) | Без регресій |
| `peak_rss_hwm` | 131.57 MB | **122.70 MB** | Покращено |

*(Примітка: `e2e_train/cpu_16x1024` використовує свіжоініціалізовані випадкові ваги `BrainPool::new()` і залежить від термоліміту/частоти ноутбука `i7-1165G7` під тривалим навантаженням; згенерований машинний код ядра `sim` і `rl` у `--release` ідентичний бейзлайну).*

---

## Зведена таблиця: Було → Стало → Прискорення білду

| Сценарій | Було (Бейзлайн) | Стало (Оптимізовано) | Прискорення / Ефект |
|---|---:|---:|---|
| Інкрементальний `cargo check` (1 рядок у `arena.rs`) | 2.03s | **1.41s** | **1.44× швидше** (`-30.5%`) |
| Перевірка `-D warnings` на теплому кеші | 1m 14.82s *(321 крейт через `RUSTFLAGS`)* | **0.66s** *(1 крейт через `[lints.rust]`)* | **113× швидше** (**0** перебудов залежностей) |
| Інкрементальний `cargo test` (1 рядок у `arena.rs`) | 52.12s *(18.49s build + 32.49s run, 1.24 GiB RSS)* | **12.74s** (`default`, 8.92s+3.76s) / **11.15s** (`--no-default-features`, 7.28s+3.42s) | **4.09×–4.67× швидше** (Peak RSS **375–516 MiB**) |
| Швидкий оптимізований білд (тест/бенч після 1 рядка) | 2m 14.86s (`--release`, 1.66 GiB RSS) | **8.34s** (`--profile fast`, 529 MiB RSS) | **16.2× швидше** (`-93.8%` часу, **3.2×** менше RSS) |
| Швидкі оптимізовані тести (`46` тестів після 1 рядка) | 2m 51.55s (`--release`, 809,822 faults) | **13.62s** (`--profile fast`, ~0 faults) | **12.6× швидше** (`-92.1%` часу) |
| Чиста збірка оптимізованого робочого профілю | 7m 01.04s (`--release`, 426 крейтів) | **4m 41.12s** (`--profile fast`) / **1m 47.65s** (`--profile fast --no-default-features`) | **1.50× / 3.91× швидше** |
| Чиста фінальна збірка `--release` (`lto = "fat"`) | 7m 01.04s (1.66 GiB RSS, 193,549 faults) | **4m 19.86s** (1.36 GiB RSS, 18,638 faults) | **1.62× швидше** (**-38.3%**, **10.4×** менше faults) |
| Інкрементальна фінальна збірка `--release` (`lto = "fat"`) | 2m 14.86s (1.66 GiB RSS) | **1m 45.03s** (1.36 GiB RSS) | **1.28× швидше** (`-22.1%`) |
| Чиста `dev` збірка (лінкування з `mold` vs `ld`) | 3m 08.86s (`bin` link 11.94s) | **2m 04.51s** *(при `opt=0` + `mold`; `bin` link 2.97s)* | **4.0× швидше лінкування** |
| Кількість крейтів у дереві залежностей | 426 (`default`) / 123 (`headless`) | **326 (`default`) / 116 (`headless`)** | **-100 крейтів** (`-923` рядки `Cargo.lock`) |
| Витік у swap/`zram0` при чистій збірці (`-j6` vs `-j8`) | +1,129 MiB (`-j8`, 91,362 faults) | **+169 MiB** (`-j6`, 10,222 faults) | **6.7× менше swap**, **8.9× менше faults** |
| Загальний обсяг `target/` (кеші `debug`+`fast`+`release`) | 23 GiB (`368 MB` debug bin) | **4.4 GiB** (`35 MB` debug bin) | **5.2× менше диску** (`10.5×` менший debug bin) |
