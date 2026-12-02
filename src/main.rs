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
                        "Auto-resumed {} existing v0.16 brains from {} (starting at {} total steps / {:.2}h eq.)",
                        n,
                        load_src.display(),
                        pool.total_env_steps,
                        pool.simulated_hours()
                    ),
                    Ok(_) => println!(
                        "No existing checkpoints in {} — starting fresh v0.16 neural networks (100(84+16mem)->192->192).",
                        load_src.display()
                    ),
                    Err(e) => eprintln!("Note loading checkpoints from {}: {}", load_src.display(), e),
                }
            } else {
                println!("--fresh flag set: starting from newly initialized v0.16 neural networks (100(84+16mem)->192->192).");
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
            println!("\n=== ElementaRL v0.16 Balance Benchmark ({} games/pair, {:.2}s) ===", games, t0.elapsed().as_secs_f32());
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
    }
}
