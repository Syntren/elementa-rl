use clap::{Parser, Subcommand, ValueEnum};
use elementa_rl::rl::{BrainPool, ComputeDevice};
use elementa_rl::sim::{Element, TeacherLevel};
use elementa_rl::tournament::run_video_tournament;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    /// Automatically use hardware GPU (Vulkan/Metal/DX12) if available, otherwise CPU
    Auto,
    /// Force multi-core Rayon CPU
    Cpu,
    /// Force hardware GPU (errors if no GPU adapter is available)
    Gpu,
}

impl From<DeviceArg> for ComputeDevice {
    fn from(d: DeviceArg) -> Self {
        match d {
            DeviceArg::Auto => ComputeDevice::Auto,
            DeviceArg::Cpu => ComputeDevice::Cpu,
            DeviceArg::Gpu => ComputeDevice::Gpu,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "elementa-rl",
    version,
    about = "Physics-Based Elemental Bending Deep RL Simulation in Pure Rust (SPH Water + 2D Gas Wind + League PPO + wgpu GPU)"
)]
struct Cli {
    /// Directory containing saved element checkpoints (*.json) to load on startup
    #[arg(long, global = true)]
    load: Option<PathBuf>,

    /// Compute device for PPO neural network training (auto, gpu, cpu)
    #[arg(long, global = true, value_enum, default_value_t = DeviceArg::Auto)]
    device: DeviceArg,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive GUI arena & live training dashboard
    Gui,

    /// Run headless GPU/CPU League PPO training at maximum speed (auto-resumes existing checkpoints!)
    Train {
        /// Additional environment physics steps to train in THIS run (added on top of loaded steps)
        #[arg(long, default_value_t = 500_000)]
        steps: u64,

        /// Number of parallel arenas per PPO rollout batch
        #[arg(long, default_value_t = 16)]
        envs: usize,

        /// Physics steps collected per arena before each PPO update (divided by 4x Action Repeat)
        #[arg(long, default_value_t = 1024)]
        horizon: usize,

        /// PPO minibatch size (larger values like 512-1024 saturate GPUs like Tesla T4!)
        #[arg(long, default_value_t = 512)]
        minibatch: usize,

        /// Directory for reading/saving trained neural network checkpoints
        #[arg(long, default_value = "models")]
        save: PathBuf,

        /// Auto-save checkpoints every N additional steps (0 = only save at the end)
        #[arg(long, default_value_t = 100_000)]
        save_every: u64,

        /// Start from freshly initialized neural networks instead of auto-resuming from --save
        #[arg(long, default_value_t = false)]
        fresh: bool,
    },

    /// Behavioral Cloning pre-training from the 3-Level Sensei Bot (Lv.1 Novice, Lv.2 Tactician, Lv.3 Grandmaster)
    Pretrain {
        /// Number of Sensei demonstrations collected per element
        #[arg(long, default_value_t = 4096)]
        samples: usize,

        /// Supervised cross-entropy epochs per element
        #[arg(long, default_value_t = 10)]
        epochs: usize,

        /// Sensei Teacher tier (1=Novice, 2=Tactician, 3=Grandmaster)
        #[arg(long, default_value_t = 3)]
        level: u8,

        /// Directory for reading/saving checkpoints
        #[arg(long, default_value = "models")]
        save: PathBuf,

        /// Start from fresh networks instead of fine-tuning existing checkpoints
        #[arg(long, default_value_t = false)]
        fresh: bool,
    },

    /// Fast parallel Balance Analyzer: runs round-robin bouts across all 10 pairs and prints 5x5 Win-Rate Matrix & Mode Usage %
    Benchmark {
        /// Games per element pair (10 pairs total)
        #[arg(long, default_value_t = 10)]
        games: usize,
    },

    /// Run the exact video tournament (Bo3 Groups -> Bo5 Grand Final -> Bo7 Grand Grand Final vs Aaizen)
    Tournament,

    /// Reproducible full-stack performance & memory (RSS) throughput benchmark suite
    Perf {
        /// Parallel arenas for vectorized stepping & end-to-end training benchmark
        #[arg(long, default_value_t = 16)]
        envs: usize,

        /// Physics steps per arena for vectorized stepping & end-to-end training benchmark
        #[arg(long, default_value_t = 1024)]
        steps: usize,
    },
}

fn main() {
    let cli = Cli::parse();
    let compute_device: ComputeDevice = cli.device.into();

    match cli.command.unwrap_or(Commands::Gui) {
        Commands::Gui => {
            #[cfg(feature = "gui")]
            {
                if let Err(e) = elementa_rl::ui::run_gui(cli.load, compute_device) {
                    eprintln!("GUI error: {}", e);
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "gui"))]
            {
                eprintln!("Built without 'gui' feature. Run with `train` or `tournament`, or rebuild with `--features gui`.");
                std::process::exit(1);
            }
        }
        Commands::Train {
            steps,
            envs,
            horizon,
            minibatch,
            save,
            save_every,
            fresh,
        } => {
            let mut pool = match BrainPool::new_with_device(compute_device, minibatch) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Failed to initialize compute device: {}", e);
                    std::process::exit(1);
                }
            };
            println!("Compute Backend: {}", pool.device_label);

            if !fresh {
                let load_src = cli.load.unwrap_or_else(|| save.clone());
                match pool.load_dir(&load_src) {
                    Ok(n) if n > 0 => println!(
                        "Auto-resumed {} existing v0.17 brains from {} (starting at {} total steps / {:.2}h eq.)",
                        n,
                        load_src.display(),
                        pool.total_env_steps,
                        pool.simulated_hours()
                    ),
                    Ok(_) => println!(
                        "No existing checkpoints in {} — starting fresh v0.17 neural networks (100(84+16mem)->192->192).",
                        load_src.display()
                    ),
                    Err(e) => eprintln!("Note loading checkpoints from {}: {}", load_src.display(), e),
                }
            } else {
                println!("--fresh flag set: starting from newly initialized v0.17 neural networks (100(84+16mem)->192->192).");
            }

            let start_steps = pool.total_env_steps;
            let target_steps = start_steps.saturating_add(steps);
            let mut next_autosave = if save_every > 0 {
                start_steps.saturating_add(save_every)
            } else {
                u64::MAX
            };

            println!(
                "Starting League PPO training: +{} steps (target={} total) | envs={} | horizon={} | minibatch={} | save={}",
                steps,
                target_steps,
                envs,
                horizon,
                minibatch,
                save.display()
            );
            let start = Instant::now();
            let mut iter = 0u64;

            while pool.total_env_steps < target_steps {
                iter += 1;
                let metrics = pool.train_iteration(envs, horizon);
                let run_steps = pool.total_env_steps.saturating_sub(start_steps);

                if iter % 5 == 0 || pool.total_env_steps >= target_steps {
                    let secs = start.elapsed().as_secs_f32().max(0.001);
                    let sps = run_steps as f32 / secs;
                    println!(
                        "[Iter {:4}] Run: +{:>8}/{} | Total: {:>9} ({:.0} steps/s | {:.2}h eq.) | Ep: {:>5} | Loss(P/V): {:.4}/{:.4} | Ent: {:.3} | KL: {:.4}",
                        iter,
                        run_steps,
                        steps,
                        pool.total_env_steps,
                        sps,
                        pool.simulated_hours(),
                        pool.total_episodes,
                        metrics.policy_loss,
                        metrics.value_loss,
                        metrics.entropy,
                        metrics.approx_kl
                    );
                }

                if pool.total_env_steps >= next_autosave && pool.total_env_steps < target_steps {
                    if let Err(e) = pool.save_dir(&save) {
                        eprintln!("Auto-save warning: {}", e);
                    } else {
                        println!("  [Auto-saved checkpoints to {}/ at {} total steps]", save.display(), pool.total_env_steps);
                    }
                    next_autosave = pool.total_env_steps.saturating_add(save_every);
                }
            }

            if let Err(e) = pool.save_dir(&save) {
                eprintln!("Failed to save models: {}", e);
                std::process::exit(1);
            }
            println!("\nSaved all 5 trained brains to {}/ (total {} steps / {:.2}h eq.)", save.display(), pool.total_env_steps, pool.simulated_hours());
            for e in Element::ALL {
                let st = &pool.stats[e.index()];
                println!(
                    "  {:<16} Elo {:4.0} | {:5.1}% ({}W / {}L / {}D)",
                    e.display_title(),
                    st.elo,
                    st.win_rate() * 100.0,
                    st.wins,
                    st.losses,
                    st.draws
                );
            }
        }
        Commands::Pretrain {
            samples,
            epochs,
            level,
            save,
            fresh,
        } => {
            let mut pool = match BrainPool::new_with_device(compute_device, 256) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Failed to initialize compute device: {}", e);
                    std::process::exit(1);
                }
            };
            if !fresh {
                let load_path = cli.load.as_ref().unwrap_or(&save);
                if let Ok(n) = pool.load_dir(load_path) {
                    if n > 0 {
                        println!("Loaded {} existing brains from {} for Sensei fine-tuning.", n, load_path.display());
                    }
                }
            }
            let lvl = TeacherLevel::from_u8(level);
            println!(
                "Starting Behavioral Cloning from Sensei Lv.{} ({} samples/element x {} epochs)...",
                lvl as u8, samples, epochs
            );
            let t0 = Instant::now();
            let (loss, acc) = pool.pretrain_from_sensei(samples, epochs, lvl);
            let dt = t0.elapsed().as_secs_f32();
            println!(
                "Sensei BC Pretraining complete in {:.2}s | Cross-Entropy Loss: {:.4} | Mode Accuracy: {:.1}%",
                dt, loss, acc * 100.0
            );
            if let Err(e) = pool.save_dir(&save) {
                eprintln!("Failed to save models: {}", e);
            } else {
                println!("Saved Sensei-pretrained brains to {}/", save.display());
            }
        }
        Commands::Benchmark { games } => {
            let mut pool = BrainPool::new_with_device(ComputeDevice::Cpu, 256).expect("CPU init");
            let load_dir = cli.load.unwrap_or_else(|| PathBuf::from("models"));
            if let Ok(n) = pool.load_dir(&load_dir) {
                println!("Loaded {} brains from {}/ for Balance Benchmark...", n, load_dir.display());
            }
            let t0 = Instant::now();
            let bm = pool.benchmark_balance(games);
            println!("\n=== ElementaRL v0.17 Balance Benchmark ({} games/pair, {:.2}s) ===", games, t0.elapsed().as_secs_f32());
            println!("\n5x5 Win-Rate Matrix (Row vs Col):");
            print!("{:<10}", "Element");
            for e in Element::ALL { print!("{:>8}", e.bender_name()); }
            println!("{:>10}", "Avg Dmg");
            for a in 0..Element::COUNT {
                print!("{:<10}", Element::from_index(a).bender_name());
                for b in 0..Element::COUNT {
                    if a == b {
                        print!("{:>8}", "—");
                    } else {
                        let g = bm.games[a][b].max(1);
                        let wr = bm.wins[a][b] as f32 * 100.0 / g as f32;
                        print!("{:>7.0}%", wr);
                    }
                }
                let avg_d = bm.total_dmg[a] / bm.bouts_played[a].max(1) as f32;
                println!("{:>10.1}", avg_d);
            }
            println!("\nMode Usage Distribution (Rest, M1..M6):");
            for a in 0..Element::COUNT {
                let tot: u64 = bm.mode_uses[a].iter().sum::<u64>().max(1);
                print!("  {:<9}:", Element::from_index(a).bender_name());
                for s in 0..7 {
                    print!(" M{}:{:4.1}%", s, bm.mode_uses[a][s] as f32 * 100.0 / tot as f32);
                }
                println!();
            }
        }
        Commands::Tournament => {
            let mut pool = BrainPool::new_with_device(ComputeDevice::Cpu, 256).expect("CPU init");
            let dir = cli.load.unwrap_or_else(|| PathBuf::from("models"));
            match pool.load_dir(&dir) {
                Ok(n) => println!("Loaded {} brains from {}", n, dir.display()),
                Err(e) => eprintln!("Note: {} (using fresh brains)", e),
            }

            println!("Running ElementaRL Championship (4-Element Bo3 -> Bo5 Grand Final -> Bo7 vs Aaizen)...");
            let t = run_video_tournament(&pool);
            println!("\n=== GROUP STAGE (Best of 3) ===");
            for m in &t.group_matches {
                println!(
                    "  {} {} - {} {}",
                    m.a.unwrap().display_title(),
                    m.wins_a,
                    m.wins_b,
                    m.b.unwrap().display_title()
                );
            }
            println!("\n=== GRAND FINAL (Best of 5) ===");
            println!(
                "  {} {} - {} {}",
                t.grand_final.a.unwrap().display_title(),
                t.grand_final.wins_a,
                t.grand_final.wins_b,
                t.grand_final.b.unwrap().display_title()
            );
            println!("\n=== GRAND GRAND FINAL (Best of 7 vs Aaizen the Avatar) ===");
            println!(
                "  {} {} - {} {}",
                t.grand_grand_final.a.unwrap().display_title(),
                t.grand_grand_final.wins_a,
                t.grand_grand_final.wins_b,
                t.grand_grand_final.b.unwrap().display_title()
            );
            println!("\n=== PODIUM ===");
            println!("  #1 {}", t.podium[0].display_title());
            println!("  #2 {}", t.podium[1].display_title());
            println!("  #3 {}", t.podium[2].display_title());
        }
        Commands::Perf { envs, steps } => {
            run_perf_suite(envs, steps);
        }
    }
}

fn read_peak_rss_mb() -> f64 {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn run_perf_suite(envs: usize, steps: usize) {
    use elementa_rl::rl::ppo::{ppo_update, PpoConfig, Transition};
    use elementa_rl::rl::ActorCriticNet;
    use elementa_rl::sim::{Action, Arena, MEM_DIM};
    use rayon::prelude::*;
    use std::hint::black_box;
    use std::time::Duration;

    println!(
        "=== ElementaRL v{} Full-Stack Performance Benchmark (envs={}, steps={}) ===",
        env!("CARGO_PKG_VERSION"),
        envs,
        steps
    );

    // 1. sim_step (idle)
    {
        let mut arena = Arena::new(Element::Water, Element::Fire, false);
        let n_steps = 40_000usize;
        let t0 = Instant::now();
        for i in 0..n_steps {
            let out = arena.step([Action::default(), Action::default()]);
            black_box(out);
            if i % 1500 == 1499 {
                arena.reset(Element::Water, Element::Fire);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} us/step  | {:>11.0} steps/s",
            "sim_step/idle",
            (dt * 1e6) / n_steps as f64,
            n_steps as f64 / dt
        );
    }

    // 2. sim_step (heavy_combat)
    {
        let template = Arena::heavy_combat_fixture(false);
        let acts = Arena::heavy_combat_actions();
        let batch_arenas = 128usize;
        let steps_per_arena = 8usize;
        let rounds = 4usize;
        let total_steps = batch_arenas * steps_per_arena * rounds;
        let mut elapsed = Duration::ZERO;
        let mut arenas = vec![template.clone(); batch_arenas];
        for _ in 0..rounds {
            for a in &mut arenas {
                *a = template.clone();
            }
            let t0 = Instant::now();
            for a in &mut arenas {
                for _ in 0..steps_per_arena {
                    black_box(a.step(acts));
                }
            }
            elapsed += t0.elapsed();
        }
        let dt = elapsed.as_secs_f64();
        println!(
            "{:<34} {:>10.2} us/step  | {:>11.0} steps/s",
            "sim_step/heavy_combat",
            (dt * 1e6) / total_steps as f64,
            total_steps as f64 / dt
        );

        let v018_tmpl = Arena::v018_heavy_fixture(false);
        let v018_acts = Arena::v018_heavy_actions();
        let mut v018_elapsed = Duration::ZERO;
        for _ in 0..rounds {
            for a in &mut arenas {
                *a = v018_tmpl.clone();
            }
            let t0 = Instant::now();
            for a in &mut arenas {
                for _ in 0..steps_per_arena {
                    black_box(a.step(v018_acts));
                }
            }
            v018_elapsed += t0.elapsed();
        }
        let dt_v18 = v018_elapsed.as_secs_f64();
        println!(
            "{:<34} {:>10.2} us/step  | {:>11.0} steps/s",
            "sim_step/v018_sustain_earth_hydro",
            (dt_v18 * 1e6) / total_steps as f64,
            total_steps as f64 / dt_v18
        );
    }

    // 3. 84-dim & 100-dim observations
    {
        let heavy = Arena::heavy_combat_fixture(false);
        let n_obs = 50_000usize;
        let t0 = Instant::now();
        for i in 0..n_obs {
            black_box(heavy.observe(i & 1));
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.1} ns/obs   | {:>11.0} obs/s",
            "observe_84/heavy",
            (dt * 1e9) / n_obs as f64,
            n_obs as f64 / dt
        );

        let t1 = Instant::now();
        for i in 0..n_obs {
            black_box(heavy.observe_with_memory(i & 1));
        }
        let dt1 = t1.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.1} ns/obs   | {:>11.0} obs/s",
            "observe_100_mem/heavy",
            (dt1 * 1e9) / n_obs as f64,
            n_obs as f64 / dt1
        );
    }

    // 4. Vectorized parallel stepping of N arenas
    {
        let acts = Arena::heavy_combat_actions();
        let mut arenas: Vec<Arena> = (0..envs)
            .map(|i| Arena::new(Element::from_index(i), Element::from_index(i + 1), false))
            .collect();
        let total = envs * steps;
        let t0 = Instant::now();
        arenas.par_iter_mut().for_each(|a| {
            for _ in 0..steps {
                let out = a.step(acts);
                black_box(out);
                if out.done {
                    a.reset(a.benders[0].element, a.benders[1].element);
                }
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms       | {:>11.0} arena-steps/s",
            format!("vec_env/{}x{}", envs, steps),
            dt * 1e3,
            total as f64 / dt
        );
    }

    // 5. RL Inference (single & batch4)
    {
        let mut rng = rand::thread_rng();
        let net = ActorCriticNet::new(&mut rng);
        let obs = Arena::heavy_combat_fixture(false).observe_with_memory(0);
        let mem = [0.1f32; MEM_DIM];
        let n_inf = 40_000usize;

        let t0 = Instant::now();
        for _ in 0..n_inf {
            black_box(net.sample_action_mem(&obs, &mem, &mut rng));
        }
        let dt0 = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.1} ns/inf   | {:>11.0} inf/s",
            "rl_inference/single_sample_mem",
            (dt0 * 1e9) / n_inf as f64,
            n_inf as f64 / dt0
        );

        let batches = n_inf / 4;
        let t1 = Instant::now();
        for _ in 0..batches {
            black_box(net.sample_action_mem_batch_4([&obs, &obs, &obs, &obs], [&mem, &mem, &mem, &mem], &mut rng));
        }
        let dt1 = t1.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.1} ns/inf   | {:>11.0} inf/s",
            "rl_inference/batch4_sample_mem",
            (dt1 * 1e9) / (batches * 4) as f64,
            (batches * 4) as f64 / dt1
        );
    }

    // 6. PPO update (CPU & GPU)
    {
        let n_trans = 2048usize;
        let epochs = 4usize;
        let total_trans = n_trans * epochs;
        let heavy = Arena::heavy_combat_fixture(false);
        let obs = heavy.observe_with_memory(0);
        let act = Arena::heavy_combat_actions()[0];
        let base_trans: Vec<Transition> = (0..n_trans)
            .map(|i| Transition {
                obs,
                action: act,
                old_log_prob: -5.1,
                value: 0.2,
                reward: -0.0014,
                done: i % 256 == 255,
                advantage: ((i % 7) as f32 - 3.0) * 0.25,
                ret_target: 0.3,
            })
            .collect();
        let cfg = PpoConfig {
            epochs,
            minibatch_size: 512,
            ..PpoConfig::default()
        };

        let mut rng = rand::thread_rng();
        let mut net = ActorCriticNet::new(&mut rng);
        let mut adam = net.new_adam();
        let mut tr_cpu = base_trans.clone();
        let t0 = Instant::now();
        black_box(ppo_update(&mut net, &mut adam, &mut tr_cpu, &cfg, 3e-4, 0.02, &mut rng));
        let dt0 = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms       | {:>11.0} trans/s",
            "rl_ppo_update/cpu_2048x4",
            dt0 * 1e3,
            total_trans as f64 / dt0
        );

        #[cfg(feature = "gpu")]
        if let Ok(gpu) = elementa_rl::rl::gpu::GpuPpoEngine::try_new(512) {
            let mut tr_gpu = base_trans;
            let t1 = Instant::now();
            black_box(elementa_rl::rl::ppo::ppo_update_gpu(
                &gpu, &mut net, &mut adam, &mut tr_gpu, &cfg, 3e-4, 0.02, &mut rng,
            ));
            let dt1 = t1.elapsed().as_secs_f64();
            println!(
                "{:<34} {:>10.2} ms       | {:>11.0} trans/s ({})",
                "rl_ppo_update/gpu_2048x4",
                dt1 * 1e3,
                total_trans as f64 / dt1,
                gpu.adapter_name
            );
        }
    }

    // 7. Sensei Behavioral Cloning (collect 1024/elem + 4 epochs)
    {
        let mut pool = BrainPool::new_with_device(ComputeDevice::Cpu, 256).expect("CPU pool");
        let t0 = Instant::now();
        let (loss, acc) = pool.pretrain_from_sensei(1024, 4, TeacherLevel::Grandmaster);
        let dt = t0.elapsed().as_secs_f64();
        let total_bc = 1024.0 * 5.0 * 4.0;
        println!(
            "{:<34} {:>10.2} ms       | {:>11.0} trans/s (loss={:.3}, acc={:.1}%)",
            "rl_sensei_bc/1024x5x4ep",
            dt * 1e3,
            total_bc / dt,
            loss,
            acc * 100.0
        );
    }

    // 8. End-to-End train_iteration (CPU & GPU)
    {
        let mut pool_cpu = BrainPool::new_with_device(ComputeDevice::Cpu, 512).expect("CPU pool");
        let t0 = Instant::now();
        let _ = pool_cpu.train_iteration(envs, steps);
        let dt0 = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms       | {:>11.0} steps/s",
            format!("e2e_train/cpu_{}x{}", envs, steps),
            dt0 * 1e3,
            pool_cpu.total_env_steps as f64 / dt0
        );

        #[cfg(feature = "gpu")]
        if let Ok(mut pool_gpu) = BrainPool::new_with_device(ComputeDevice::Gpu, 512) {
            let t1 = Instant::now();
            let _ = pool_gpu.train_iteration(envs, steps);
            let dt1 = t1.elapsed().as_secs_f64();
            println!(
                "{:<34} {:>10.2} ms       | {:>11.0} steps/s",
                format!("e2e_train/gpu_{}x{}", envs, steps),
                dt1 * 1e3,
                pool_gpu.total_env_steps as f64 / dt1
            );
        }
    }

    // 9. GUI / Turbo Frame CPU Render + Tessellation
    #[cfg(feature = "gui")]
    {
        use elementa_rl::sim::{Bender, Vec2, BENDER_H, FLOOR_Y};
        use elementa_rl::ui::renderer::{draw_arena, draw_podium_ceremony, TimeOfDay};

        let arena = Arena::heavy_combat_fixture(true);
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 840.0))),
            ..Default::default()
        };
        let frames = 60usize;
        let t0 = Instant::now();
        for f in 0..frames {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_arena(
                        ui.painter(),
                        rect,
                        &arena,
                        f as f64 * 0.016,
                        1.5,
                        2,
                        1,
                        Some("LIVE BENCH"),
                        TimeOfDay::Night,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        }
        let dt0 = t0.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms/frame | {:>11.1} FPS_cpu",
            "gui_frame/arena_heavy_night",
            (dt0 * 1e3) / frames as f64,
            frames as f64 / dt0
        );

        let v018_arena = Arena::v018_heavy_fixture(true);
        let t_v18 = Instant::now();
        for f in 0..frames {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_arena(
                        ui.painter(),
                        rect,
                        &v018_arena,
                        f as f64 * 0.016,
                        1.5,
                        2,
                        1,
                        Some("V018 BENCH"),
                        TimeOfDay::Night,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        }
        let dt_v18 = t_v18.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms/frame | {:>11.1} FPS_cpu",
            "gui_frame/arena_v018_night",
            (dt_v18 * 1e3) / frames as f64,
            frames as f64 / dt_v18
        );

        let medalists = [
            Bender::new(Element::Fire, Vec2::new(960.0, FLOOR_Y - 210.0 - BENDER_H * 0.5), 1.0),
            Bender::new(Element::Water, Vec2::new(765.0, FLOOR_Y - 140.0 - BENDER_H * 0.5), 1.0),
            Bender::new(Element::Air, Vec2::new(1155.0, FLOOR_Y - 100.0 - BENDER_H * 0.5), -1.0),
        ];
        let t1 = Instant::now();
        for f in 0..frames {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_podium_ceremony(
                        ui.painter(),
                        rect,
                        &arena,
                        &medalists,
                        "Fenix",
                        4.2 + f as f64 * 0.016,
                        4.2,
                        TimeOfDay::Evening,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        }
        let dt1 = t1.elapsed().as_secs_f64();
        println!(
            "{:<34} {:>10.2} ms/frame | {:>11.1} FPS_cpu",
            "gui_frame/podium_ceremony",
            (dt1 * 1e3) / frames as f64,
            frames as f64 / dt1
        );
    }

    println!("{:<34} {:>10.2} MB", "peak_rss_hwm", read_peak_rss_mb());
}
