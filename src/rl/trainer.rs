use crate::rl::nn::{ActorCriticNet, AdamState};
use crate::rl::ppo::{ppo_update, PpoConfig, Transition, UpdateMetrics};
use crate::sim::{Arena, Element};
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElementStats {
    pub wins: u64,
    pub losses: u64,
    pub draws: u64,
    pub total_steps: u64,
    pub ability_uses: [u64; 4],
    pub reward_history: Vec<f32>,
    pub winrate_history: Vec<f32>,
}

impl Default for ElementStats {
    fn default() -> Self {
        Self {
            wins: 0,
            losses: 0,
            draws: 0,
            total_steps: 0,
            ability_uses: [0; 4],
            reward_history: Vec::with_capacity(256),
            winrate_history: Vec::with_capacity(256),
        }
    }
}

impl ElementStats {
    pub fn win_rate(&self) -> f32 {
        let total = self.wins + self.losses + self.draws;
        if total == 0 {
            0.0
        } else {
            self.wins as f32 / total as f32
        }
    }

    fn push_history(&mut self, mean_reward: f32) {
        self.reward_history.push(mean_reward);
        self.winrate_history.push(self.win_rate());
        if self.reward_history.len() > 240 {
            self.reward_history.remove(0);
        }
        if self.winrate_history.len() > 240 {
            self.winrate_history.remove(0);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedBrain {
    pub element: Element,
    pub net: ActorCriticNet,
    pub stats: ElementStats,
}

/// Holds independent PPO neural networks for all 5 elements (Fire, Water, Earth, Air, Avatar)
/// and runs parallel multi-core cross-element league training.
pub struct BrainPool {
    pub nets: [ActorCriticNet; Element::COUNT],
    pub adams: [AdamState; Element::COUNT],
    pub stats: [ElementStats; Element::COUNT],
    pub ppo_cfg: PpoConfig,
    pub total_env_steps: u64,
    pub total_episodes: u64,
    pub last_metrics: UpdateMetrics,
}

impl BrainPool {
    pub fn new() -> Self {
        let mut rng = rand::thread_rng();
        let nets = std::array::from_fn(|_| ActorCriticNet::new(&mut rng));
        let adams = std::array::from_fn(|i| nets[i].new_adam());
        let stats = std::array::from_fn(|_| ElementStats::default());
        Self {
            nets,
            adams,
            stats,
            ppo_cfg: PpoConfig::default(),
            total_env_steps: 0,
            total_episodes: 0,
            last_metrics: UpdateMetrics::default(),
        }
    }

    pub fn net(&self, elem: Element) -> &ActorCriticNet {
        &self.nets[elem.index()]
    }

    /// Collect parallel rollouts across `num_envs` arenas using Rayon, then run PPO updates
    /// on every element's brain.
    pub fn train_iteration(&mut self, num_envs: usize, steps_per_env: usize) -> UpdateMetrics {
        let frozen_nets = self.nets.clone();

        // Each parallel worker runs a cross-element matchup and records transitions per element.
        let worker_outputs: Vec<WorkerBatch> = (0..num_envs)
            .into_par_iter()
            .map(|env_id| {
                let mut rng = rand::thread_rng();
                let mut per_elem: [Vec<Transition>; Element::COUNT] =
                    std::array::from_fn(|_| Vec::with_capacity(steps_per_env / 2));
                let mut wins = [0u64; Element::COUNT];
                let mut losses = [0u64; Element::COUNT];
                let mut draws = [0u64; Element::COUNT];
                let mut ab_uses = [[0u64; 4]; Element::COUNT];
                let mut episodes = 0u64;

                let mut e0 = Element::from_index(env_id % Element::COUNT);
                let mut e1 = Element::from_index(rng.gen_range(0..Element::COUNT));
                let mut arena = Arena::new(e0, e1, false);

                for _ in 0..steps_per_env {
                    let obs0 = arena.observe(0);
                    let obs1 = arena.observe(1);

                    let (act0, lp0, v0) = frozen_nets[e0.index()].sample_action(&obs0, &mut rng);
                    let (act1, lp1, v1) = frozen_nets[e1.index()].sample_action(&obs1, &mut rng);

                    let outcome = arena.step([act0, act1]);

                    per_elem[e0.index()].push(Transition {
                        obs: obs0,
                        action: act0,
                        old_log_prob: lp0,
                        value: v0,
                        reward: outcome.rewards[0],
                        done: outcome.done,
                    });
                    per_elem[e1.index()].push(Transition {
                        obs: obs1,
                        action: act1,
                        old_log_prob: lp1,
                        value: v1,
                        reward: outcome.rewards[1],
                        done: outcome.done,
                    });

                    if outcome.done {
                        episodes += 1;
                        for s in 0..4 {
                            ab_uses[e0.index()][s] += arena.benders[0].ability_uses[s];
                            ab_uses[e1.index()][s] += arena.benders[1].ability_uses[s];
                        }
                        match outcome.winner {
                            Some(0) => {
                                wins[e0.index()] += 1;
                                losses[e1.index()] += 1;
                            }
                            Some(1) => {
                                wins[e1.index()] += 1;
                                losses[e0.index()] += 1;
                            }
                            _ => {
                                draws[e0.index()] += 1;
                                draws[e1.index()] += 1;
                            }
                        }

                        // Rotate opponent for diverse cross-element training
                        e0 = Element::from_index(rng.gen_range(0..Element::COUNT));
                        e1 = Element::from_index(rng.gen_range(0..Element::COUNT));
                        arena.reset(e0, e1);
                    }
                }

                WorkerBatch {
                    per_elem,
                    wins,
                    losses,
                    draws,
                    ab_uses,
                    episodes,
                }
            })
            .collect();

        // Merge batches per element
        let mut merged: [Vec<Transition>; Element::COUNT] = std::array::from_fn(|_| Vec::new());
        for wb in worker_outputs {
            self.total_episodes += wb.episodes;
            for (e, batch) in wb.per_elem.into_iter().enumerate() {
                self.stats[e].wins += wb.wins[e];
                self.stats[e].losses += wb.losses[e];
                self.stats[e].draws += wb.draws[e];
                for s in 0..4 {
                    self.stats[e].ability_uses[s] += wb.ab_uses[e][s];
                }
                merged[e].extend(batch);
            }
        }

        self.total_env_steps += (num_envs * steps_per_env) as u64;

        // Run PPO updates in parallel across all 5 element brains!
        let cfg = self.ppo_cfg.clone();
        let metrics_per_elem: Vec<(usize, UpdateMetrics, usize)> = self
            .nets
            .par_iter_mut()
            .zip(self.adams.par_iter_mut())
            .enumerate()
            .map(|(e, (net, adam))| {
                let mut rng = rand::thread_rng();
                let count = merged[e].len();
                let m = ppo_update(net, adam, &merged[e], &cfg, &mut rng);
                (e, m, count)
            })
            .collect();

        let mut agg = UpdateMetrics::default();
        let mut active = 0.0f32;
        for (e, m, count) in metrics_per_elem {
            if count > 0 {
                self.stats[e].total_steps += count as u64;
                self.stats[e].push_history(m.mean_reward);
                agg.policy_loss += m.policy_loss;
                agg.value_loss += m.value_loss;
                agg.entropy += m.entropy;
                agg.mean_reward += m.mean_reward;
                active += 1.0;
            }
        }
        if active > 0.0 {
            agg.policy_loss /= active;
            agg.value_loss /= active;
            agg.entropy /= active;
            agg.mean_reward /= active;
        }
        self.last_metrics = agg.clone();
        agg
    }

    /// Save all 5 element neural networks and stats to a directory as JSON checkpoints.
    pub fn save_dir(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("Failed to create dir {:?}: {}", dir, e))?;
        for elem in Element::ALL {
            let idx = elem.index();
            let payload = SavedBrain {
                element: elem,
                net: self.nets[idx].clone(),
                stats: self.stats[idx].clone(),
            };
            let path = dir.join(format!("{}.json", elem.slug()));
            let json = serde_json::to_string(&payload)
                .map_err(|e| format!("Serialize error for {}: {}", elem, e))?;
            fs::write(&path, json).map_err(|e| format!("Write error {:?}: {}", path, e))?;
        }
        Ok(())
    }

    /// Load element checkpoints from a directory (gracefully keeps fresh brains for missing files).
    pub fn load_dir(&mut self, dir: &Path) -> Result<usize, String> {
        let mut loaded = 0;
        for elem in Element::ALL {
            let path = dir.join(format!("{}.json", elem.slug()));
            if !path.exists() {
                continue;
            }
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("Read error {:?}: {}", path, e))?;
            let saved: SavedBrain = serde_json::from_str(&text)
                .map_err(|e| format!("Parse error {:?}: {}", path, e))?;
            let idx = elem.index();
            self.adams[idx] = saved.net.new_adam();
            self.nets[idx] = saved.net;
            self.stats[idx] = saved.stats;
            loaded += 1;
        }
        self.total_env_steps = self.stats.iter().map(|s| s.total_steps).sum::<u64>() / 2;
        Ok(loaded)
    }
}

impl Default for BrainPool {
    fn default() -> Self {
        Self::new()
    }
}

struct WorkerBatch {
    per_elem: [Vec<Transition>; Element::COUNT],
    wins: [u64; Element::COUNT],
    losses: [u64; Element::COUNT],
    draws: [u64; Element::COUNT],
    ab_uses: [[u64; 4]; Element::COUNT],
    episodes: u64,
}
