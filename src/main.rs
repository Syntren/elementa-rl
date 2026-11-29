use clap::{Parser, Subcommand};
use elementa_rl::rl::BrainPool;
use elementa_rl::sim::Element;
use elementa_rl::tournament::run_round_robin;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "elementa-rl",
    version,
    about = "Physics-based Elemental Bending Deep RL Simulation in Pure Rust (Fire, Water, Earth, Air, Avatar)"
)]
struct Cli {
    /// Directory containing saved element checkpoints (*.json) to load on startup
    #[arg(long, global = true)]
    load: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive GUI arena & live training dashboard
    Gui,

    /// Run headless multi-core PPO training at maximum speed
    Train {
        /// Total environment steps to simulate across parallel arenas
        #[arg(long, default_value_t = 300_000)]
        steps: u64,

        /// Number of parallel arenas per PPO rollout batch
        #[arg(long, default_value_t = 16)]
        envs: usize,

        /// Steps collected per arena before each PPO update
        #[arg(long, default_value_t = 512)]
        horizon: usize,

        /// Output directory for trained neural network checkpoints
        #[arg(long, default_value = "models")]
        save: PathBuf,
    },

    /// Run a headless round-robin tournament across all 5 elements
    Tournament {
        /// Number of matches per element pair
        #[arg(long, default_value_t = 20)]
        rounds: u32,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command.unwrap_or(Commands::Gui) {
        Commands::Gui => {
            #[cfg(feature = "gui")]
            {
                if let Err(e) = elementa_rl::ui::run_gui(cli.load) {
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
            save,
        } => {
            let mut pool = BrainPool::new();
            if let Some(load_dir) = cli.load {
                match pool.load_dir(&load_dir) {
                    Ok(n) => println!("Loaded {} existing brains from {}", n, load_dir.display()),
                    Err(e) => eprintln!("Warning loading checkpoints: {}", e),
                }
            }

            println!(
                "Starting headless multi-core PPO training: target={} steps | envs={} | horizon={}",
                steps, envs, horizon
            );
            let start = Instant::now();
            let mut iter = 0u64;

            while pool.total_env_steps < steps {
                iter += 1;
                let metrics = pool.train_iteration(envs, horizon);
                if iter % 5 == 0 || pool.total_env_steps >= steps {
                    let secs = start.elapsed().as_secs_f32().max(0.001);
                    let sps = pool.total_env_steps as f32 / secs;
                    println!(
                        "[Iter {:4}] Steps: {:>8}/{} ({:.0} steps/s) | Ep: {:>5} | Loss(P/V): {:.4}/{:.4} | Ent: {:.3}",
                        iter,
                        pool.total_env_steps,
                        steps,
                        sps,
                        pool.total_episodes,
                        metrics.policy_loss,
                        metrics.value_loss,
                        metrics.entropy
                    );
                }
            }

            if let Err(e) = pool.save_dir(&save) {
                eprintln!("Failed to save models: {}", e);
                std::process::exit(1);
            }
            println!("\nSaved all 5 trained brains to {}/", save.display());
            println!("Final Training Win Rates:");
            for e in Element::ALL {
                let st = &pool.stats[e.index()];
                println!(
                    "  {:<7} {:5.1}% ({}W / {}L / {}D)",
                    e.name(),
                    st.win_rate() * 100.0,
                    st.wins,
                    st.losses,
                    st.draws
                );
            }
        }
        Commands::Tournament { rounds } => {
            let mut pool = BrainPool::new();
            let dir = cli.load.unwrap_or_else(|| PathBuf::from("models"));
            match pool.load_dir(&dir) {
                Ok(n) => println!("Loaded {} brains from {}", n, dir.display()),
                Err(e) => eprintln!("Warning: {} (using fresh brains)", e),
            }

            println!("Running 5-Element Round-Robin Tournament ({} rounds per pair)...", rounds);
            let summary = run_round_robin(&pool, rounds);
            println!("\n=== TOURNAMENT LEADERBOARD ===");
            for (i, (e, wins, games, wr)) in summary.leaderboard.iter().enumerate() {
                println!(
                    "  #{:<2} {:<7} — {:5.1}% ({}/{} wins)",
                    i + 1,
                    e.name(),
                    wr * 100.0,
                    wins,
                    games
                );
            }
        }
    }
}
