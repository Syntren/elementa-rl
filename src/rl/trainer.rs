#[cfg(feature = "gpu")]
use crate::rl::gpu::GpuPpoEngine;
use crate::rl::nn::{ActorCriticNet, AdamState};
#[cfg(feature = "gpu")]
use crate::rl::ppo::ppo_update_gpu;
use crate::rl::ppo::{bc_supervised_update, finalize_trajectory_gae, ppo_update, BcSample, PpoConfig, Transition, UpdateMetrics};
use crate::sim::{Arena, BattleMode, Element, TeacherLevel, ACTION_REPEAT};
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::Arc;

fn default_elo() -> f32 {
    1000.0
}

fn deserialize_mode_uses<'de, D>(deserializer: D) -> Result<[u64; 7], D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Vec<u64> = Vec::deserialize(deserializer)?;
    let mut arr = [0u64; 7];
    for (i, &val) in v.iter().take(7).enumerate() {
        arr[i] = val;
    }
    Ok(arr)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElementStats {
    pub wins: u64,
    pub losses: u64,
    pub draws: u64,
    pub total_steps: u64,
    #[serde(default = "default_elo")]
    pub elo: f32,
    #[serde(deserialize_with = "deserialize_mode_uses")]
    pub mode_uses: [u64; 7],
    pub reward_history: Vec<f32>,
    pub winrate_history: Vec<f32>,
    #[serde(default)]
    pub elo_history: Vec<f32>,
}

impl Default for ElementStats {
    fn default() -> Self {
        Self {
            wins: 0,
            losses: 0,
            draws: 0,
            total_steps: 0,
            elo: 1000.0,
            mode_uses: [0; 7],
            reward_history: Vec::with_capacity(256),
            winrate_history: Vec::with_capacity(256),
            elo_history: Vec::with_capacity(256),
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
        self.elo_history.push(self.elo);
        if self.reward_history.len() > 240 {
            self.reward_history.remove(0);
        }
        if self.winrate_history.len() > 240 {
            self.winrate_history.remove(0);
        }
        if self.elo_history.len() > 240 {
            self.elo_history.remove(0);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LeagueMeta {
    matchup_wins: [[u64; Element::COUNT]; Element::COUNT],
    matchup_games: [[u64; Element::COUNT]; Element::COUNT],
}

#[derive(Debug, Clone)]
pub struct BalanceBenchmark {
    pub wins: [[u64; Element::COUNT]; Element::COUNT],
    pub games: [[u64; Element::COUNT]; Element::COUNT],
    pub total_dmg: [f32; Element::COUNT],
    pub bouts_played: [u64; Element::COUNT],
    pub mode_uses: [[u64; 7]; Element::COUNT],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedBrain {
    pub element: Element,
    pub net: ActorCriticNet,
    pub stats: ElementStats,
}

/// Opponent selection mode for League Self-Play (Round-Robin + PFSP + Hall of Fame + Curriculum Bot).
#[derive(Clone, Copy)]
enum OpponentKind {
    /// Current latest weights of element `e` (both fighters learn!)
    Live(Element),
    /// Frozen historical snapshot `(element, snapshot_idx)` — prevents catastrophic forgetting!
    Historical(Element, usize),
    /// Heuristic scripted curriculum bot — provides immediate aiming/combat signal from step 1!
    CurriculumBot(Element),
}

pub struct BrainPool {
    pub nets: [ActorCriticNet; Element::COUNT],
    pub adams: [AdamState; Element::COUNT],
    pub stats: [ElementStats; Element::COUNT],
    /// Rolling Hall-of-Fame historical snapshots (up to 6 per element) for League Self-Play.
    pub history_pool: [Vec<ActorCriticNet>; Element::COUNT],
    history_arc: Arc<[Vec<ActorCriticNet>; Element::COUNT]>,
    /// Pairwise win-rate tracking `matchup_wins[a][b]` for PFSP opponent prioritization.
    pub matchup_wins: [[u64; Element::COUNT]; Element::COUNT],
    pub matchup_games: [[u64; Element::COUNT]; Element::COUNT],
    pub best_elo: [f32; Element::COUNT],
    pub adaptive_lr: f32,
    /// PFSP prioritization exponent (0.0 = uniform, 1.5 = default, 3.0 = hard-counter focus; tunable live in GUI!)
    pub pfsp_strength: f32,
    pub train_iters: u64,
    pub ppo_cfg: PpoConfig,
    pub total_env_steps: u64,
    pub total_episodes: u64,
    pub last_metrics: UpdateMetrics,
    pub device_label: String,
    #[cfg(feature = "gpu")]
    gpu: Option<GpuPpoEngine>,
}

impl BrainPool {
    pub fn new() -> Self {
        Self::new_with_device(ComputeDevice::Auto, 512).unwrap_or_else(|_| {
            Self::new_with_device(ComputeDevice::Cpu, 256).expect("CPU init cannot fail")
        })
    }

    pub fn new_with_device(device: ComputeDevice, minibatch_size: usize) -> Result<Self, String> {
        let mut rng = rand::thread_rng();
        let nets = std::array::from_fn(|_| ActorCriticNet::new(&mut rng));
        let adams = std::array::from_fn(|i| nets[i].new_adam());
        let stats = std::array::from_fn(|_| ElementStats::default());
        let history_pool: [Vec<ActorCriticNet>; Element::COUNT] = std::array::from_fn(|_| Vec::with_capacity(6));
        let history_arc = Arc::new(history_pool.clone());
        let mut ppo_cfg = PpoConfig::default();
        ppo_cfg.minibatch_size = minibatch_size.max(32);

        #[cfg(feature = "gpu")]
        let (gpu, device_label) = match device {
            ComputeDevice::Cpu => (None, "CPU (Rayon multi-core)".to_string()),
            ComputeDevice::Auto => match GpuPpoEngine::try_new(ppo_cfg.minibatch_size) {
                Ok(engine) if !engine.is_integrated => {
                    let lbl = format!("GPU: {} ({})", engine.adapter_name, engine.backend_name);
                    (Some(engine), lbl)
                }
                Ok(engine) => {
                    let lbl = format!(
                        "CPU (Rayon + AVX2/AVX-512 GEMM — faster than iGPU {})",
                        engine.adapter_name
                    );
                    (None, lbl)
                }
                Err(_) => (None, "CPU (Rayon + AVX2/AVX-512 GEMM)".to_string()),
            },
            ComputeDevice::Gpu => {
                let engine = GpuPpoEngine::try_new(ppo_cfg.minibatch_size)?;
                let lbl = format!("GPU: {} ({})", engine.adapter_name, engine.backend_name);
                (Some(engine), lbl)
            }
        };

        #[cfg(not(feature = "gpu"))]
        let device_label = match device {
            ComputeDevice::Gpu => {
                return Err("Binary was compiled without `--features gpu`. Rebuild with `--features gpu`.".to_string());
            }
            _ => "CPU (Rayon multi-core)".to_string(),
        };

        Ok(Self {
            nets,
            adams,
            stats,
            history_pool,
            history_arc,
            matchup_wins: [[0; Element::COUNT]; Element::COUNT],
            matchup_games: [[0; Element::COUNT]; Element::COUNT],
            best_elo: [1000.0; Element::COUNT],
            adaptive_lr: ppo_cfg.lr,
            pfsp_strength: 1.5,
            train_iters: 0,
            ppo_cfg,
            total_env_steps: 0,
            total_episodes: 0,
            last_metrics: UpdateMetrics::default(),
            device_label,
            #[cfg(feature = "gpu")]
            gpu,
        })
    }

    pub fn net(&self, elem: Element) -> &ActorCriticNet {
        &self.nets[elem.index()]
    }

    pub fn simulated_hours(&self) -> f32 {
        self.total_env_steps as f32 / 216_000.0
    }

    /// Cosine LR annealing + Adaptive KL control + healthy entropy floor!
    fn current_schedules(&self) -> (f32, f32) {
        let progress = (self.total_env_steps as f32 / 12_000_000.0).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * ((self.train_iters % 400) as f32 / 400.0)).cos());
        let eff_lr = (self.adaptive_lr * (0.45 + 0.55 * cosine)).max(4e-5);
        let ent = (self.ppo_cfg.ent_coef * (1.0 - 0.32 * progress)).max(0.012);
        (eff_lr, ent)
    }

    /// Pick a PFSP opponent element (prioritizes harder / closer matchups across all 5 elements).
    fn pick_pfsp_opponent(&self, e0: Element, rng: &mut impl Rng) -> Element {
        let i = e0.index();
        let mut weights = [0.0f32; Element::COUNT];
        let mut total = 0.0f32;
        for j in 0..Element::COUNT {
            let games = self.matchup_games[i][j];
            let wr = if games < 4 {
                0.5
            } else {
                self.matchup_wins[i][j] as f32 / games as f32
            };
            // Hard-opponent PFSP weighting: (1 - wr)^pfsp_strength + base exploration floor
            let mut w = (1.0 - wr).clamp(0.1, 0.95).powf(self.pfsp_strength.clamp(0.0, 3.0)) + 0.15;
            // Slightly reduce mirror-match frequency so cross-element combat dominates
            if j == i {
                w *= 0.45;
            }
            weights[j] = w;
            total += w;
        }
        let mut r = rng.gen_range(0.0..total);
        for (j, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return Element::from_index(j);
            }
        }
        Element::from_index(rng.gen_range(0..Element::COUNT))
    }

    /// Captures a frozen snapshot of the league so CPU workers can collect rollouts asynchronously
    /// while the GPU/CPU learner updates the previous batch (Double-Buffered APPO!).
    pub fn snapshot_for_rollout(&self) -> RolloutSnapshot {
        let frozen_history = if (0..Element::COUNT).any(|i| self.history_pool[i].len() != self.history_arc[i].len()) {
            Arc::new(self.history_pool.clone())
        } else {
            Arc::clone(&self.history_arc)
        };
        RolloutSnapshot {
            frozen_elos: std::array::from_fn(|i| self.stats[i].elo),
            frozen_nets: Arc::new(self.nets.clone()),
            frozen_history,
            matchup_wins: self.matchup_wins,
            matchup_games: self.matchup_games,
            pfsp_strength: self.pfsp_strength,
            gamma: self.ppo_cfg.gamma,
            lambda: self.ppo_cfg.gae_lambda,
            total_env_steps: self.total_env_steps,
        }
    }

    /// Runs a single synchronous iteration (collect + update).
    pub fn train_iteration(&mut self, num_envs: usize, steps_per_env: usize) -> UpdateMetrics {
        let snap = self.snapshot_for_rollout();
        let pkg = Self::collect_rollout_from_snapshot(&snap, num_envs, steps_per_env);
        self.apply_rollout_and_update(pkg)
    }

    /// Purely read-only parallel rollout collection — safe to run on a background thread while learning!
    pub fn collect_rollout_from_snapshot(
        snap: &RolloutSnapshot,
        num_envs: usize,
        steps_per_env: usize,
    ) -> RolloutPackage {
        let frozen_elos = snap.frozen_elos;
        let frozen_nets = snap.frozen_nets.as_ref();
        let frozen_history = snap.frozen_history.as_ref();
        let gamma = snap.gamma;
        let lambda = snap.lambda;
        let bot_prob = (0.22 - (snap.total_env_steps as f32 / 3_000_000.0) * 0.17).clamp(0.05, 0.22);
        let decision_steps = (steps_per_env / ACTION_REPEAT).max(16);

        let mut plan_rng = rand::thread_rng();
        struct PlannedEnv {
            e0: Element,
            opp_kind: OpponentKind,
            is_boss_rush: bool,
        }

        let mut planned: Vec<PlannedEnv> = (0..num_envs)
            .map(|env_id| {
                let e0 = Element::from_index(env_id % Element::COUNT);
                let opp_elem = pick_pfsp_from_tables(&snap.matchup_wins, &snap.matchup_games, snap.pfsp_strength, e0, &mut plan_rng);
                let roll: f32 = plan_rng.gen();
                let opp_kind = if roll < bot_prob {
                    OpponentKind::CurriculumBot(opp_elem)
                } else if roll < bot_prob + 0.22 && !frozen_history[opp_elem.index()].is_empty() {
                    let h_idx = plan_rng.gen_range(0..frozen_history[opp_elem.index()].len());
                    OpponentKind::Historical(opp_elem, h_idx)
                } else {
                    OpponentKind::Live(opp_elem)
                };
                let is_boss_rush = e0 == Element::Avatar && plan_rng.gen_bool(0.14);
                PlannedEnv { e0, opp_kind, is_boss_rush }
            })
            .collect();

        // Schedule heaviest tasks (Boss3v1 4-fighter arenas) FIRST so no straggler stalls Rayon barriers,
        // and only group into batch-4 chunks when num_envs >= 4 * hw_threads (keeping all CPU threads busy).
        planned.sort_by_key(|p| (!p.is_boss_rush, p.e0.index()));
        const MAX_CHUNK: usize = 4;
        let hw_threads = rayon::current_num_threads().max(1);
        let chunk_size = if num_envs >= hw_threads * MAX_CHUNK { MAX_CHUNK } else { 1 };
        let plan_chunks: Vec<Vec<(Element, OpponentKind, bool)>> = planned
            .chunks(chunk_size)
            .map(|c| c.iter().map(|p| (p.e0, p.opp_kind, p.is_boss_rush)).collect())
            .collect();

        let worker_outputs: Vec<WorkerBatch> = plan_chunks
            .into_par_iter()
            .map(|chunk| {
                use crate::sim::NET_IN;
                struct EnvSlot {
                    e0: Element,
                    opp_kind: OpponentKind,
                    e1: Element,
                    is_boss_rush: bool,
                    arena: Arena,
                    traj0: Vec<Transition>,
                    traj1: Vec<Transition>,
                }

                let mut rng = rand::thread_rng();
                let mut per_elem: [Vec<Transition>; Element::COUNT] =
                    std::array::from_fn(|_| Vec::with_capacity(decision_steps * chunk.len()));
                let mut wins = [0u64; Element::COUNT];
                let mut losses = [0u64; Element::COUNT];
                let mut draws = [0u64; Element::COUNT];
                let mut mode_uses = [[0u64; 7]; Element::COUNT];
                let mut elo_results: Vec<(usize, usize, f32)> = Vec::new();
                let mut episodes = 0u64;
                let mut physics_steps = 0u64;

                let mut slots: Vec<EnvSlot> = chunk
                    .into_iter()
                    .map(|(e0, opp_kind, is_boss_rush)| {
                        let e1 = match opp_kind {
                            OpponentKind::Live(e) | OpponentKind::Historical(e, _) | OpponentKind::CurriculumBot(e) => e,
                        };
                        let mut arena = Arena::new(e0, e1, false);
                        if is_boss_rush {
                            arena.reset_multi(BattleMode::Boss3v1, [Element::Water, Element::Earth, Element::Fire, Element::Avatar]);
                        }
                        EnvSlot {
                            e0,
                            opp_kind,
                            e1,
                            is_boss_rush,
                            arena,
                            traj0: Vec::with_capacity(decision_steps),
                            traj1: Vec::with_capacity(decision_steps),
                        }
                    })
                    .collect();

                let k_slots = slots.len();
                let mut obs_buf: [[[f32; NET_IN]; 2]; MAX_CHUNK] = [[[0.0; NET_IN]; 2]; MAX_CHUNK];
                let mut acts_res: [[Option<(crate::sim::Action, f32, f32)>; 2]; MAX_CHUNK] = [[None; 2]; MAX_CHUNK];
                let mut world_acts: [[crate::sim::Action; 2]; MAX_CHUNK] = [[crate::sim::Action::default(); 2]; MAX_CHUNK];

                for _ in 0..decision_steps {
                    // Bucket live 1v1 requests by Element index for batch-4 inference
                    let mut buckets: [[(usize, usize); MAX_CHUNK * 2]; Element::COUNT] = [[(0, 0); MAX_CHUNK * 2]; Element::COUNT];
                    let mut bucket_lens = [0usize; Element::COUNT];
                    let mut has_1v1 = false;

                    for s in 0..k_slots {
                        if slots[s].is_boss_rush {
                            let slot = &mut slots[s];
                            let obs_a = slot.arena.observe_with_memory(3);
                            let (ca_a, lp_a, v_a, nm_a) = frozen_nets[Element::Avatar.index()].sample_action_mem(&obs_a, &slot.arena.benders[3].mem, &mut rng);
                            slot.arena.benders[3].mem = nm_a;
                            let mut acts = [crate::sim::Action::default(); 4];
                            for bi in 0..3 {
                                if slot.arena.benders[bi].is_alive() {
                                    let ob = slot.arena.observe_with_memory(bi);
                                    let el = slot.arena.benders[bi].element.index();
                                    let (ca, _, _, nm) = frozen_nets[el].sample_action_mem(&ob, &slot.arena.benders[bi].mem, &mut rng);
                                    slot.arena.benders[bi].mem = nm;
                                    acts[bi] = slot.arena.unmirror_action(bi, ca);
                                }
                            }
                            acts[3] = slot.arena.unmirror_action(3, ca_a);
                            let prev_step = slot.arena.step_count;
                            let mut total_r = 0.0f32;
                            let mut done_b = false;
                            for _ in 0..ACTION_REPEAT {
                                let o = slot.arena.step_multi(&acts);
                                total_r += o.rewards[1];
                                done_b = o.done;
                                if done_b { break; }
                            }
                            physics_steps += (slot.arena.step_count - prev_step) as u64;
                            slot.traj0.push(Transition {
                                obs: obs_a,
                                action: ca_a,
                                old_log_prob: lp_a,
                                value: v_a,
                                reward: total_r,
                                done: done_b,
                                advantage: 0.0,
                                ret_target: 0.0,
                            });
                            if done_b {
                                episodes += 1;
                                finalize_trajectory_gae(&mut slot.traj0, 0.0, gamma, lambda);
                                per_elem[Element::Avatar.index()].append(&mut slot.traj0);
                                slot.is_boss_rush = false;
                                slot.e0 = Element::from_index(rng.gen_range(0..Element::COUNT));
                                slot.e1 = pick_pfsp_from_tables(&snap.matchup_wins, &snap.matchup_games, snap.pfsp_strength, slot.e0, &mut rng);
                                slot.opp_kind = OpponentKind::Live(slot.e1);
                                slot.arena.reset(slot.e0, slot.e1);
                            }
                            continue;
                        }

                        has_1v1 = true;
                        let (o0, o1) = slots[s].arena.observe_both_with_memory();
                        obs_buf[s][0] = o0;
                        obs_buf[s][1] = o1;

                        let e0_idx = slots[s].e0.index();
                        buckets[e0_idx][bucket_lens[e0_idx]] = (s, 0);
                        bucket_lens[e0_idx] += 1;

                        match slots[s].opp_kind {
                            OpponentKind::Live(e) => {
                                let ei = e.index();
                                buckets[ei][bucket_lens[ei]] = (s, 1);
                                bucket_lens[ei] += 1;
                            }
                            OpponentKind::Historical(e, h_idx) => {
                                let (ca, _, _, nm1) = frozen_history[e.index()][h_idx].sample_action_mem(
                                    &obs_buf[s][1],
                                    &slots[s].arena.benders[1].mem,
                                    &mut rng,
                                );
                                slots[s].arena.benders[1].mem = nm1;
                                acts_res[s][1] = None;
                                world_acts[s][1] = slots[s].arena.unmirror_action(1, ca);
                            }
                            OpponentKind::CurriculumBot(_) => {
                                let elo0 = frozen_elos[e0_idx];
                                let lvl = if elo0 < 980.0 {
                                    TeacherLevel::Novice
                                } else if elo0 < 1150.0 {
                                    TeacherLevel::Tactician
                                } else {
                                    TeacherLevel::Grandmaster
                                };
                                acts_res[s][1] = None;
                                world_acts[s][1] = slots[s].arena.teacher_action(1, lvl, &mut rng);
                            }
                        }
                    }

                    if !has_1v1 {
                        continue;
                    }

                    for el in 0..Element::COUNT {
                        let cnt = bucket_lens[el];
                        if cnt == 0 {
                            continue;
                        }
                        let mut pos = 0usize;
                        while pos + 4 <= cnt {
                            let (s0, side0) = buckets[el][pos];
                            let (s1, side1) = buckets[el][pos + 1];
                            let (s2, side2) = buckets[el][pos + 2];
                            let (s3, side3) = buckets[el][pos + 3];
                            let res4 = frozen_nets[el].sample_action_mem_batch_4(
                                [&obs_buf[s0][side0], &obs_buf[s1][side1], &obs_buf[s2][side2], &obs_buf[s3][side3]],
                                [
                                    &slots[s0].arena.benders[side0].mem,
                                    &slots[s1].arena.benders[side1].mem,
                                    &slots[s2].arena.benders[side2].mem,
                                    &slots[s3].arena.benders[side3].mem,
                                ],
                                &mut rng,
                            );
                            for (q, (ca, lp, v, nm)) in res4.into_iter().enumerate() {
                                let (sq, sideq) = buckets[el][pos + q];
                                slots[sq].arena.benders[sideq].mem = nm;
                                acts_res[sq][sideq] = Some((ca, lp, v));
                                world_acts[sq][sideq] = slots[sq].arena.unmirror_action(sideq, ca);
                            }
                            pos += 4;
                        }
                        while pos < cnt {
                            let (sq, sideq) = buckets[el][pos];
                            let (ca, lp, v, nm) = frozen_nets[el].sample_action_mem(
                                &obs_buf[sq][sideq],
                                &slots[sq].arena.benders[sideq].mem,
                                &mut rng,
                            );
                            slots[sq].arena.benders[sideq].mem = nm;
                            acts_res[sq][sideq] = Some((ca, lp, v));
                            world_acts[sq][sideq] = slots[sq].arena.unmirror_action(sideq, ca);
                            pos += 1;
                        }
                    }

                    for s in 0..k_slots {
                        if slots[s].is_boss_rush {
                            continue;
                        }
                        let slot = &mut slots[s];
                        let Some((can_act0, lp0, v0)) = acts_res[s][0] else { continue; };
                        let prev_step = slot.arena.step_count;
                        let outcome = slot.arena.step_repeated(world_acts[s]);
                        physics_steps += (slot.arena.step_count - prev_step) as u64;

                        slot.traj0.push(Transition {
                            obs: obs_buf[s][0],
                            action: can_act0,
                            old_log_prob: lp0,
                            value: v0,
                            reward: outcome.rewards[0],
                            done: outcome.done,
                            advantage: 0.0,
                            ret_target: 0.0,
                        });
                        if let Some((can_act1, lp1, v1)) = acts_res[s][1] {
                            slot.traj1.push(Transition {
                                obs: obs_buf[s][1],
                                action: can_act1,
                                old_log_prob: lp1,
                                value: v1,
                                reward: outcome.rewards[1],
                                done: outcome.done,
                                advantage: 0.0,
                                ret_target: 0.0,
                            });
                        }

                        if outcome.done {
                            episodes += 1;
                            finalize_trajectory_gae(&mut slot.traj0, 0.0, gamma, lambda);
                            per_elem[slot.e0.index()].append(&mut slot.traj0);
                            if !slot.traj1.is_empty() {
                                finalize_trajectory_gae(&mut slot.traj1, 0.0, gamma, lambda);
                                per_elem[slot.e1.index()].append(&mut slot.traj1);
                            }
                            for m_idx in 0..7 {
                                mode_uses[slot.e0.index()][m_idx] += slot.arena.benders[0].mode_uses[m_idx];
                                if matches!(slot.opp_kind, OpponentKind::Live(_)) {
                                    mode_uses[slot.e1.index()][m_idx] += slot.arena.benders[1].mode_uses[m_idx];
                                }
                            }
                            let live_pvp = matches!(slot.opp_kind, OpponentKind::Live(_));
                            match outcome.winner {
                                Some(0) => {
                                    wins[slot.e0.index()] += 1;
                                    if live_pvp {
                                        losses[slot.e1.index()] += 1;
                                        elo_results.push((slot.e0.index(), slot.e1.index(), 1.0));
                                    }
                                }
                                Some(1) => {
                                    losses[slot.e0.index()] += 1;
                                    if live_pvp {
                                        wins[slot.e1.index()] += 1;
                                        elo_results.push((slot.e0.index(), slot.e1.index(), 0.0));
                                    }
                                }
                                _ => {
                                    draws[slot.e0.index()] += 1;
                                    if live_pvp {
                                        draws[slot.e1.index()] += 1;
                                        elo_results.push((slot.e0.index(), slot.e1.index(), 0.5));
                                    }
                                }
                            }
                            slot.e0 = Element::from_index(rng.gen_range(0..Element::COUNT));
                            slot.e1 = pick_pfsp_from_tables(&snap.matchup_wins, &snap.matchup_games, snap.pfsp_strength, slot.e0, &mut rng);
                            let roll: f32 = rng.gen();
                            slot.opp_kind = if roll < bot_prob {
                                OpponentKind::CurriculumBot(slot.e1)
                            } else if roll < bot_prob + 0.22 && !frozen_history[slot.e1.index()].is_empty() {
                                let h_idx = rng.gen_range(0..frozen_history[slot.e1.index()].len());
                                OpponentKind::Historical(slot.e1, h_idx)
                            } else {
                                OpponentKind::Live(slot.e1)
                            };
                            slot.arena.reset(slot.e0, slot.e1);
                        }
                    }
                }

                for slot in &mut slots {
                    if !slot.traj0.is_empty() {
                        let bi0 = if slot.is_boss_rush { 3 } else { 0 };
                        let el0 = if slot.is_boss_rush { Element::Avatar.index() } else { slot.e0.index() };
                        let next_v0 = frozen_nets[el0].forward(&slot.arena.observe_with_memory(bi0)).value;
                        finalize_trajectory_gae(&mut slot.traj0, next_v0, gamma, lambda);
                        per_elem[el0].append(&mut slot.traj0);
                    }
                    if !slot.traj1.is_empty() {
                        let next_v1 = frozen_nets[slot.e1.index()].forward(&slot.arena.observe_with_memory(1)).value;
                        finalize_trajectory_gae(&mut slot.traj1, next_v1, gamma, lambda);
                        per_elem[slot.e1.index()].append(&mut slot.traj1);
                    }
                }

                WorkerBatch {
                    per_elem,
                    wins,
                    losses,
                    draws,
                    mode_uses,
                    elo_results,
                    episodes,
                    physics_steps,
                }
            })
            .collect();

        RolloutPackage { worker_outputs }
    }

    /// Consumes a collected `RolloutPackage` and runs the GPU/CPU PPO+Muon update + Elo/PFSP bookkeeping.
    pub fn apply_rollout_and_update(&mut self, pkg: RolloutPackage) -> UpdateMetrics {
        self.train_iters += 1;
        let mut hof_dirty = false;
        for e in 0..Element::COUNT {
            let new_peak = self.stats[e].elo > self.best_elo[e] + 25.0;
            if new_peak {
                self.best_elo[e] = self.stats[e].elo;
            }
            if self.train_iters % 20 == 0 || new_peak {
                self.history_pool[e].push(self.nets[e].clone());
                if self.history_pool[e].len() > 10 {
                    self.history_pool[e].remove(1);
                }
                hof_dirty = true;
            }
        }
        if hof_dirty {
            self.history_arc = Arc::new(self.history_pool.clone());
        }
        let worker_outputs = pkg.worker_outputs;
        let mut merged: [Vec<Transition>; Element::COUNT] = std::array::from_fn(|_| Vec::new());
        let mut iter_physics_steps = 0u64;
        for wb in worker_outputs {
            self.total_episodes += wb.episodes;
            iter_physics_steps += wb.physics_steps;
            for (e, batch) in wb.per_elem.into_iter().enumerate() {
                self.stats[e].wins += wb.wins[e];
                self.stats[e].losses += wb.losses[e];
                self.stats[e].draws += wb.draws[e];
                for s in 0..7 {
                    self.stats[e].mode_uses[s] += wb.mode_uses[e][s];
                }
                merged[e].extend(batch);
            }
            for (a, b, score_a) in wb.elo_results {
                if a == b { continue; }
                let ra = self.stats[a].elo;
                let rb = self.stats[b].elo;
                let exp_a = 1.0 / (1.0 + 10.0f32.powf((rb - ra) / 400.0));
                let k = 12.0f32;
                self.stats[a].elo = (ra + k * (score_a - exp_a)).clamp(400.0, 2600.0);
                self.stats[b].elo = (rb + k * ((1.0 - score_a) - (1.0 - exp_a))).clamp(400.0, 2600.0);
                self.matchup_games[a][b] += 1;
                self.matchup_games[b][a] += 1;
                if score_a > 0.75 {
                    self.matchup_wins[a][b] += 1;
                } else if score_a < 0.25 {
                    self.matchup_wins[b][a] += 1;
                }
            }
        }
        self.total_env_steps += iter_physics_steps;
        let cfg = self.ppo_cfg.clone();
        let (lr, ent_coef) = self.current_schedules();

        #[cfg(feature = "gpu")]
        let metrics_per_elem: Vec<(usize, UpdateMetrics, usize)> = if let Some(gpu) = &self.gpu {
            let mut rng = rand::thread_rng();
            (0..Element::COUNT)
                .map(|e| {
                    let count = merged[e].len();
                    let m = ppo_update_gpu(gpu, &mut self.nets[e], &mut self.adams[e], &mut merged[e], &cfg, lr, ent_coef, &mut rng);
                    (e, m, count)
                })
                .collect()
        } else {
            self.nets.par_iter_mut().zip(self.adams.par_iter_mut()).zip(merged.par_iter_mut()).enumerate().map(|(e, ((net, adam), batch))| {
                let mut rng = rand::thread_rng();
                let count = batch.len();
                let m = ppo_update(net, adam, batch, &cfg, lr, ent_coef, &mut rng);
                (e, m, count)
            }).collect()
        };

        #[cfg(not(feature = "gpu"))]
        let metrics_per_elem: Vec<(usize, UpdateMetrics, usize)> = self
            .nets.par_iter_mut().zip(self.adams.par_iter_mut()).zip(merged.par_iter_mut()).enumerate().map(|(e, ((net, adam), batch))| {
                let mut rng = rand::thread_rng();
                let count = batch.len();
                let m = ppo_update(net, adam, batch, &cfg, lr, ent_coef, &mut rng);
                (e, m, count)
            }).collect();

        let mut agg = UpdateMetrics::default();
        let mut active = 0.0f32;
        for (e, m, count) in metrics_per_elem {
            if count > 0 {
                self.stats[e].total_steps += (count * ACTION_REPEAT) as u64;
                self.stats[e].push_history(m.mean_reward);
                agg.policy_loss += m.policy_loss;
                agg.value_loss += m.value_loss;
                agg.entropy += m.entropy;
                agg.mean_reward += m.mean_reward;
                agg.approx_kl += m.approx_kl;
                active += 1.0;
            }
        }
        if active > 0.0 {
            agg.policy_loss /= active;
            agg.value_loss /= active;
            agg.entropy /= active;
            agg.mean_reward /= active;
            agg.approx_kl /= active;
        }
        if self.ppo_cfg.target_kl > 0.0 && agg.approx_kl.is_finite() {
            if agg.approx_kl > self.ppo_cfg.target_kl * 1.4 {
                self.adaptive_lr = (self.adaptive_lr * 0.88).max(5e-5);
            } else if agg.approx_kl < self.ppo_cfg.target_kl * 0.45 {
                self.adaptive_lr = (self.adaptive_lr * 1.04).min(3.5e-4);
            }
        }
        self.last_metrics = agg.clone();
        agg
    }

    #[allow(dead_code)]
    fn _legacy_train_iteration_unused(&mut self, num_envs: usize, steps_per_env: usize) -> UpdateMetrics {
        self.train_iters += 1;

        // Snapshot into Hall-of-Fame every 20 iterations OR on new Peak Elo (keep up to 10 diverse snapshots per element!)
        for e in 0..Element::COUNT {
            let new_peak = self.stats[e].elo > self.best_elo[e] + 25.0;
            if new_peak {
                self.best_elo[e] = self.stats[e].elo;
            }
            if self.train_iters % 20 == 0 || new_peak {
                self.history_pool[e].push(self.nets[e].clone());
                if self.history_pool[e].len() > 10 {
                    // Keep the very first (earliest) + most recent 9 for maximum diversity!
                    self.history_pool[e].remove(1);
                }
            }
        }

        let frozen_elos: [f32; Element::COUNT] = std::array::from_fn(|i| self.stats[i].elo);
        let frozen_nets = self.nets.clone();
        let frozen_history = self.history_pool.clone();
        let gamma = self.ppo_cfg.gamma;
        let lambda = self.ppo_cfg.gae_lambda;

        // Curriculum bot ratio decays from 22% early -> 5% late so agents never forget basics
        let bot_prob = (0.22 - (self.total_env_steps as f32 / 3_000_000.0) * 0.17).clamp(0.05, 0.22);

        // Number of RL decision steps per worker (each decision runs ACTION_REPEAT=4 physics ticks!)
        let decision_steps = (steps_per_env / ACTION_REPEAT).max(16);

        // Pre-plan balanced matchups per worker
        let mut plan_rng = rand::thread_rng();
        let worker_plans: Vec<(Element, OpponentKind)> = (0..num_envs)
            .map(|env_id| {
                let e0 = Element::from_index(env_id % Element::COUNT);
                let opp_elem = self.pick_pfsp_opponent(e0, &mut plan_rng);
                let roll: f32 = plan_rng.gen();
                let opp = if roll < bot_prob {
                    OpponentKind::CurriculumBot(opp_elem)
                } else if roll < bot_prob + 0.22 && !frozen_history[opp_elem.index()].is_empty() {
                    let h_idx = plan_rng.gen_range(0..frozen_history[opp_elem.index()].len());
                    OpponentKind::Historical(opp_elem, h_idx)
                } else {
                    OpponentKind::Live(opp_elem)
                };
                (e0, opp)
            })
            .collect();

        let worker_outputs: Vec<WorkerBatch> = worker_plans
            .into_par_iter()
            .map(|(initial_e0, initial_opp)| {
                let mut rng = rand::thread_rng();
                let mut per_elem: [Vec<Transition>; Element::COUNT] =
                    std::array::from_fn(|_| Vec::with_capacity(decision_steps));
                let mut wins = [0u64; Element::COUNT];
                let mut losses = [0u64; Element::COUNT];
                let mut draws = [0u64; Element::COUNT];
                let mut mode_uses = [[0u64; 7]; Element::COUNT];
                let mut elo_results: Vec<(usize, usize, f32)> = Vec::new();
                let mut episodes = 0u64;
                let mut physics_steps = 0u64;

                let mut e0 = initial_e0;
                let mut opp_kind = initial_opp;
                let mut e1 = match opp_kind {
                    OpponentKind::Live(e) | OpponentKind::Historical(e, _) | OpponentKind::CurriculumBot(e) => e,
                };
                let mut arena = Arena::new(e0, e1, false);

                // Strictly separate continuous per-fighter trajectories -> clean GAE!
                let mut traj0: Vec<Transition> = Vec::with_capacity(decision_steps);
                let mut traj1: Vec<Transition> = Vec::with_capacity(decision_steps);

                for _ in 0..decision_steps {
                    let obs0 = arena.observe_with_memory(0);
                    let obs1 = arena.observe_with_memory(1);

                    let (can_act0, lp0, v0, nm0) = frozen_nets[e0.index()].sample_action_mem(&obs0, &arena.benders[0].mem, &mut rng);
                    arena.benders[0].mem = nm0;
                    let world_act0 = arena.unmirror_action(0, can_act0);

                    let (can_act1_opt, world_act1) = match opp_kind {
                        OpponentKind::Live(e) => {
                            let (ca, lp, v, nm1) = frozen_nets[e.index()].sample_action_mem(&obs1, &arena.benders[1].mem, &mut rng);
                            arena.benders[1].mem = nm1;
                            (Some((ca, lp, v)), arena.unmirror_action(1, ca))
                        }
                        OpponentKind::Historical(e, h_idx) => {
                            let (ca, _, _, nm1) = frozen_history[e.index()][h_idx].sample_action_mem(&obs1, &arena.benders[1].mem, &mut rng);
                            arena.benders[1].mem = nm1;
                            (None, arena.unmirror_action(1, ca))
                        }
                        OpponentKind::CurriculumBot(_) => {
                            let elo0 = frozen_elos[e0.index()];
                            let lvl = if elo0 < 980.0 {
                                TeacherLevel::Novice
                            } else if elo0 < 1150.0 {
                                TeacherLevel::Tactician
                            } else {
                                TeacherLevel::Grandmaster
                            };
                            (None, arena.teacher_action(1, lvl, &mut rng))
                        }
                    };

                    let prev_step = arena.step_count;
                    let outcome = arena.step_repeated([world_act0, world_act1]);
                    physics_steps += (arena.step_count - prev_step) as u64;

                    traj0.push(Transition {
                        obs: obs0,
                        action: can_act0,
                        old_log_prob: lp0,
                        value: v0,
                        reward: outcome.rewards[0],
                        done: outcome.done,
                        advantage: 0.0,
                        ret_target: 0.0,
                    });

                    if let Some((can_act1, lp1, v1)) = can_act1_opt {
                        traj1.push(Transition {
                            obs: obs1,
                            action: can_act1,
                            old_log_prob: lp1,
                            value: v1,
                            reward: outcome.rewards[1],
                            done: outcome.done,
                            advantage: 0.0,
                            ret_target: 0.0,
                        });
                    }

                    if outcome.done {
                        episodes += 1;
                        finalize_trajectory_gae(&mut traj0, 0.0, gamma, lambda);
                        per_elem[e0.index()].append(&mut traj0);

                        if !traj1.is_empty() {
                            finalize_trajectory_gae(&mut traj1, 0.0, gamma, lambda);
                            per_elem[e1.index()].append(&mut traj1);
                        }

                        for s in 0..7 {
                            mode_uses[e0.index()][s] += arena.benders[0].mode_uses[s];
                            if matches!(opp_kind, OpponentKind::Live(_)) {
                                mode_uses[e1.index()][s] += arena.benders[1].mode_uses[s];
                            }
                        }

                        let live_pvp = matches!(opp_kind, OpponentKind::Live(_));
                        match outcome.winner {
                            Some(0) => {
                                wins[e0.index()] += 1;
                                if live_pvp {
                                    losses[e1.index()] += 1;
                                    elo_results.push((e0.index(), e1.index(), 1.0));
                                }
                            }
                            Some(1) => {
                                losses[e0.index()] += 1;
                                if live_pvp {
                                    wins[e1.index()] += 1;
                                    elo_results.push((e0.index(), e1.index(), 0.0));
                                }
                            }
                            _ => {
                                draws[e0.index()] += 1;
                                if live_pvp {
                                    draws[e1.index()] += 1;
                                    elo_results.push((e0.index(), e1.index(), 0.5));
                                }
                            }
                        }

                        // Rotate into a fresh matchup for the next episode
                        e0 = Element::from_index(rng.gen_range(0..Element::COUNT));
                        e1 = Element::from_index(rng.gen_range(0..Element::COUNT));
                        let roll: f32 = rng.gen();
                        opp_kind = if roll < bot_prob {
                            OpponentKind::CurriculumBot(e1)
                        } else if roll < bot_prob + 0.22 && !frozen_history[e1.index()].is_empty() {
                            let h_idx = rng.gen_range(0..frozen_history[e1.index()].len());
                            OpponentKind::Historical(e1, h_idx)
                        } else {
                            OpponentKind::Live(e1)
                        };
                        arena.reset(e0, e1);
                    }
                }

                // Bootstrap remaining truncated trajectories cleanly!
                if !traj0.is_empty() {
                    let next_v0 = frozen_nets[e0.index()].forward(&arena.observe_with_memory(0)).value;
                    finalize_trajectory_gae(&mut traj0, next_v0, gamma, lambda);
                    per_elem[e0.index()].append(&mut traj0);
                }
                if !traj1.is_empty() {
                    let next_v1 = frozen_nets[e1.index()].forward(&arena.observe_with_memory(1)).value;
                    finalize_trajectory_gae(&mut traj1, next_v1, gamma, lambda);
                    per_elem[e1.index()].append(&mut traj1);
                }

                WorkerBatch {
                    per_elem,
                    wins,
                    losses,
                    draws,
                    mode_uses,
                    elo_results,
                    episodes,
                    physics_steps,
                }
            })
            .collect();

        let mut merged: [Vec<Transition>; Element::COUNT] = std::array::from_fn(|_| Vec::new());
        let mut iter_physics_steps = 0u64;
        for wb in worker_outputs {
            self.total_episodes += wb.episodes;
            iter_physics_steps += wb.physics_steps;
            for (e, batch) in wb.per_elem.into_iter().enumerate() {
                self.stats[e].wins += wb.wins[e];
                self.stats[e].losses += wb.losses[e];
                self.stats[e].draws += wb.draws[e];
                for s in 0..7 {
                    self.stats[e].mode_uses[s] += wb.mode_uses[e][s];
                }
                merged[e].extend(batch);
            }
            // Update Elo ratings & PFSP matchup table
            for (a, b, score_a) in wb.elo_results {
                if a == b {
                    continue;
                }
                let ra = self.stats[a].elo;
                let rb = self.stats[b].elo;
                let exp_a = 1.0 / (1.0 + 10.0f32.powf((rb - ra) / 400.0));
                let k = 12.0f32;
                self.stats[a].elo = (ra + k * (score_a - exp_a)).clamp(400.0, 2600.0);
                self.stats[b].elo = (rb + k * ((1.0 - score_a) - (1.0 - exp_a))).clamp(400.0, 2600.0);

                self.matchup_games[a][b] += 1;
                self.matchup_games[b][a] += 1;
                if score_a > 0.75 {
                    self.matchup_wins[a][b] += 1;
                } else if score_a < 0.25 {
                    self.matchup_wins[b][a] += 1;
                }
            }
        }

        self.total_env_steps += iter_physics_steps;

        let cfg = self.ppo_cfg.clone();
        let (lr, ent_coef) = self.current_schedules();

        #[cfg(feature = "gpu")]
        let metrics_per_elem: Vec<(usize, UpdateMetrics, usize)> = if let Some(gpu) = &self.gpu {
            let mut rng = rand::thread_rng();
            (0..Element::COUNT)
                .map(|e| {
                    let count = merged[e].len();
                    let m = ppo_update_gpu(
                        gpu,
                        &mut self.nets[e],
                        &mut self.adams[e],
                        &mut merged[e],
                        &cfg,
                        lr,
                        ent_coef,
                        &mut rng,
                    );
                    (e, m, count)
                })
                .collect()
        } else {
            self.nets
                .par_iter_mut()
                .zip(self.adams.par_iter_mut())
                .zip(merged.par_iter_mut())
                .enumerate()
                .map(|(e, ((net, adam), batch))| {
                    let mut rng = rand::thread_rng();
                    let count = batch.len();
                    let m = ppo_update(net, adam, batch, &cfg, lr, ent_coef, &mut rng);
                    (e, m, count)
                })
                .collect()
        };

        #[cfg(not(feature = "gpu"))]
        let metrics_per_elem: Vec<(usize, UpdateMetrics, usize)> = self
            .nets
            .par_iter_mut()
            .zip(self.adams.par_iter_mut())
            .zip(merged.par_iter_mut())
            .enumerate()
            .map(|(e, ((net, adam), batch))| {
                let mut rng = rand::thread_rng();
                let count = batch.len();
                let m = ppo_update(net, adam, batch, &cfg, lr, ent_coef, &mut rng);
                (e, m, count)
            })
            .collect();

        let mut agg = UpdateMetrics::default();
        let mut active = 0.0f32;
        for (e, m, count) in metrics_per_elem {
            if count > 0 {
                self.stats[e].total_steps += (count * ACTION_REPEAT) as u64;
                self.stats[e].push_history(m.mean_reward);
                agg.policy_loss += m.policy_loss;
                agg.value_loss += m.value_loss;
                agg.entropy += m.entropy;
                agg.mean_reward += m.mean_reward;
                agg.approx_kl += m.approx_kl;
                active += 1.0;
            }
        }
        if active > 0.0 {
            agg.policy_loss /= active;
            agg.value_loss /= active;
            agg.entropy /= active;
            agg.mean_reward /= active;
            agg.approx_kl /= active;
        }
        // Adaptive KL learning-rate controller: brakes on KL spikes to stop catastrophic forgetting!
        if self.ppo_cfg.target_kl > 0.0 && agg.approx_kl.is_finite() {
            if agg.approx_kl > self.ppo_cfg.target_kl * 1.4 {
                self.adaptive_lr = (self.adaptive_lr * 0.88).max(5e-5);
            } else if agg.approx_kl < self.ppo_cfg.target_kl * 0.45 {
                self.adaptive_lr = (self.adaptive_lr * 1.04).min(3.5e-4);
            }
        }

        self.last_metrics = agg.clone();
        agg
    }

    /// Behavioral Cloning (Imitation Learning): collects demonstrations from the 3-Level Sensei Bot
    /// across all 5 elements in parallel and trains every neural network via supervised cross-entropy!
    pub fn pretrain_from_sensei(
        &mut self,
        samples_per_elem: usize,
        epochs: usize,
        level: TeacherLevel,
    ) -> (f32, f32) {
        let samples_per_elem = samples_per_elem.max(256);
        let chunks_per_elem = 4usize;
        let tasks: Vec<(usize, usize, usize)> = (0..Element::COUNT)
            .flat_map(|ei| {
                let base = samples_per_elem / chunks_per_elem;
                let rem = samples_per_elem % chunks_per_elem;
                (0..chunks_per_elem).map(move |c| {
                    (ei, c, base + usize::from(c < rem))
                })
            })
            .collect();

        let partial: Vec<(usize, Vec<BcSample>)> = tasks
            .into_par_iter()
            .map(|(ei, chunk_idx, target_n)| {
                let elem = Element::from_index(ei);
                let mut rng = rand::thread_rng();
                let mut out = Vec::with_capacity(target_n);
                let mut opp_i = (ei + 1 + chunk_idx) % Element::COUNT;
                let mut arena = Arena::new(elem, Element::from_index(opp_i), false);
                while out.len() < target_n {
                    let obs0 = arena.observe_with_memory(0);
                    let w0 = arena.teacher_action(0, level, &mut rng);
                    let ca0 = if arena.should_mirror(0) { w0.mirrored() } else { w0 };
                    out.push(BcSample { obs: obs0, action: ca0 });

                    let w1 = arena.teacher_action(1, level, &mut rng);
                    let res = arena.step_repeated([w0, w1]);
                    if res.done {
                        opp_i = (opp_i + 1) % Element::COUNT;
                        arena.reset(elem, Element::from_index(opp_i));
                    }
                }
                (ei, out)
            })
            .collect();

        let mut datasets: [Vec<BcSample>; Element::COUNT] =
            std::array::from_fn(|_| Vec::with_capacity(samples_per_elem));
        for (ei, mut part) in partial {
            datasets[ei].append(&mut part);
        }

        let results: Vec<(f32, f32)> = self
            .nets
            .par_iter_mut()
            .zip(self.adams.par_iter_mut())
            .zip(datasets.into_par_iter())
            .map(|((net, adam), mut ds)| {
                let mut rng = rand::thread_rng();
                bc_supervised_update(net, adam, &mut ds, 1.5e-3, epochs, 128, &mut rng)
            })
            .collect();

        let n = results.len().max(1) as f32;
        let mean_loss = results.iter().map(|r| r.0).sum::<f32>() / n;
        let mean_acc = results.iter().map(|r| r.1).sum::<f32>() / n;
        (mean_loss, mean_acc)
    }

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
        // Persist Hall-of-Fame historical league snapshots to disk (fixes catastrophic forgetting across restarts!)
        let hof_dir = dir.join("hof");
        if fs::create_dir_all(&hof_dir).is_ok() {
            for elem in Element::ALL {
                let idx = elem.index();
                for (k, snap) in self.history_pool[idx].iter().enumerate() {
                    if let Ok(json) = serde_json::to_string(snap) {
                        let _ = fs::write(hof_dir.join(format!("{}_{}.json", elem.slug(), k)), json);
                    }
                }
            }
        }
        let meta = LeagueMeta {
            matchup_wins: self.matchup_wins,
            matchup_games: self.matchup_games,
        };
        if let Ok(mj) = serde_json::to_string(&meta) {
            let _ = fs::write(dir.join("league_meta.json"), mj);
        }
        Ok(())
    }

    /// Runs a fast parallel round-robin Balance Benchmark across all 10 element pairs!
    pub fn benchmark_balance(&self, games_per_pair: usize) -> BalanceBenchmark {
        let mut pairs = Vec::with_capacity(10);
        for a in 0..Element::COUNT {
            for b in (a + 1)..Element::COUNT {
                pairs.push((a, b));
            }
        }
        let pair_results: Vec<_> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let mut rng = rand::thread_rng();
                let mut wa = 0u64;
                let mut wb = 0u64;
                let mut da = 0.0f32;
                let mut db = 0.0f32;
                let mut ma = [0u64; 7];
                let mut mb = [0u64; 7];
                for g in 0..games_per_pair.max(2) {
                    let swapped = g % 2 == 1;
                    let (i0, i1) = if swapped { (b, a) } else { (a, b) };
                    let mut arena = Arena::new(Element::from_index(i0), Element::from_index(i1), false);
                    loop {
                        let (obs0, obs1) = arena.observe_both_with_memory();
                        let (ca0, _, _, nm0) = self.nets[i0].sample_action_mem(&obs0, &arena.benders[0].mem, &mut rng);
                        let (ca1, _, _, nm1) = self.nets[i1].sample_action_mem(&obs1, &arena.benders[1].mem, &mut rng);
                        arena.benders[0].mem = nm0;
                        arena.benders[1].mem = nm1;
                        let out = arena.step_repeated([arena.unmirror_action(0, ca0), arena.unmirror_action(1, ca1)]);
                        if out.done {
                            if swapped {
                                db += arena.benders[0].damage_dealt;
                                da += arena.benders[1].damage_dealt;
                                for s in 0..7 { mb[s] += arena.benders[0].mode_uses[s]; ma[s] += arena.benders[1].mode_uses[s]; }
                                if out.winner == Some(0) { wb += 1; } else if out.winner == Some(1) { wa += 1; }
                            } else {
                                da += arena.benders[0].damage_dealt;
                                db += arena.benders[1].damage_dealt;
                                for s in 0..7 { ma[s] += arena.benders[0].mode_uses[s]; mb[s] += arena.benders[1].mode_uses[s]; }
                                if out.winner == Some(0) { wa += 1; } else if out.winner == Some(1) { wb += 1; }
                            }
                            break;
                        }
                    }
                }
                (a, b, wa, wb, games_per_pair.max(2) as u64, da, db, ma, mb)
            })
            .collect();

        let mut res = BalanceBenchmark {
            wins: [[0; Element::COUNT]; Element::COUNT],
            games: [[0; Element::COUNT]; Element::COUNT],
            total_dmg: [0.0; Element::COUNT],
            bouts_played: [0; Element::COUNT],
            mode_uses: [[0; 7]; Element::COUNT],
        };
        for (a, b, wa, wb, gp, da, db, ma, mb) in pair_results {
            res.wins[a][b] += wa;
            res.wins[b][a] += wb;
            res.games[a][b] += gp;
            res.games[b][a] += gp;
            res.total_dmg[a] += da;
            res.total_dmg[b] += db;
            res.bouts_played[a] += gp;
            res.bouts_played[b] += gp;
            for s in 0..7 {
                res.mode_uses[a][s] += ma[s];
                res.mode_uses[b][s] += mb[s];
            }
        }
        res
    }

    pub fn load_dir(&mut self, dir: &Path) -> Result<usize, String> {
        let mut loaded = 0;
        let mut skipped_legacy = 0;
        for elem in Element::ALL {
            let path = dir.join(format!("{}.json", elem.slug()));
            if !path.exists() {
                continue;
            }
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("Read error {:?}: {}", path, e))?;
            let saved: SavedBrain = serde_json::from_str(&text)
                .map_err(|e| format!("Parse error {:?}: {}", path, e))?;
            let net = if saved.net.matches_current_arch() {
                saved.net
            } else if let Some(migrated) = saved.net.try_migrate_legacy() {
                eprintln!("[Weight Surgery: migrated {} -> v0.16 Dual-Cursor (100-in GRU -> 60 logits)]", elem.display_title());
                migrated
            } else {
                skipped_legacy += 1;
                continue;
            };
            let idx = elem.index();
            self.adams[idx] = net.new_adam();
            self.nets[idx] = net;
            self.stats[idx] = saved.stats;
            loaded += 1;
        }
        if skipped_legacy > 0 && loaded == 0 {
            return Err(format!(
                "Found {} legacy checkpoint(s) with old network dimensions (pre-v0.12.0); starting fresh v0.12.0 84->192->192 brains.",
                skipped_legacy
            ));
        }
        // Reload persistent Hall-of-Fame historical snapshots if present
        let hof_dir = dir.join("hof");
        if hof_dir.exists() {
            for elem in Element::ALL {
                let idx = elem.index();
                self.history_pool[idx].clear();
                for k in 0..10 {
                    let hp = hof_dir.join(format!("{}_{}.json", elem.slug(), k));
                    if let Ok(text) = fs::read_to_string(&hp) {
                        if let Ok(net) = serde_json::from_str::<ActorCriticNet>(&text) {
                            if net.matches_current_arch() {
                                self.history_pool[idx].push(net);
                            } else if let Some(migrated) = net.try_migrate_legacy() {
                                self.history_pool[idx].push(migrated);
                            }
                        }
                    }
                }
            }
        }
        for e in 0..Element::COUNT {
            self.best_elo[e] = self.stats[e].elo.max(1000.0);
        }
        if let Ok(text) = fs::read_to_string(dir.join("league_meta.json")) {
            if let Ok(meta) = serde_json::from_str::<LeagueMeta>(&text) {
                self.matchup_wins = meta.matchup_wins;
                self.matchup_games = meta.matchup_games;
            }
        }
        self.history_arc = Arc::new(self.history_pool.clone());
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
    mode_uses: [[u64; 7]; Element::COUNT],
    elo_results: Vec<(usize, usize, f32)>,
    episodes: u64,
    physics_steps: u64,
}


#[derive(Clone)]
pub struct RolloutSnapshot {
    pub frozen_elos: [f32; Element::COUNT],
    pub frozen_nets: Arc<[ActorCriticNet; Element::COUNT]>,
    pub frozen_history: Arc<[Vec<ActorCriticNet>; Element::COUNT]>,
    pub matchup_wins: [[u64; Element::COUNT]; Element::COUNT],
    pub matchup_games: [[u64; Element::COUNT]; Element::COUNT],
    pub pfsp_strength: f32,
    pub gamma: f32,
    pub lambda: f32,
    pub total_env_steps: u64,
}

pub struct RolloutPackage {
    worker_outputs: Vec<WorkerBatch>,
}

fn pick_pfsp_from_tables(
    matchup_wins: &[[u64; Element::COUNT]; Element::COUNT],
    matchup_games: &[[u64; Element::COUNT]; Element::COUNT],
    pfsp_strength: f32,
    e0: Element,
    rng: &mut impl Rng,
) -> Element {
    let i = e0.index();
    let mut weights = [0.0f32; Element::COUNT];
    let mut total = 0.0f32;
    for j in 0..Element::COUNT {
        let games = matchup_games[i][j];
        let wr = if games < 4 { 0.5 } else { matchup_wins[i][j] as f32 / games as f32 };
        let mut w = (1.0 - wr).clamp(0.1, 0.95).powf(pfsp_strength.clamp(0.0, 3.0)) + 0.15;
        if j == i { w *= 0.45; }
        weights[j] = w;
        total += w;
    }
    let mut r = rng.gen_range(0.0..total);
    for (j, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return Element::from_index(j);
        }
    }
    Element::from_index(rng.gen_range(0..Element::COUNT))
}
