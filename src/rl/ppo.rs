#[cfg(feature = "gpu")]
use crate::rl::gpu::GpuPpoEngine;
use crate::rl::nn::{softmax_into, ActorCriticNet, AdamState, ACTION_HEADS, TOTAL_LOGITS};
use crate::sim::{Action, NET_IN};
use rand::seq::SliceRandom;
use rand::Rng;

#[derive(Debug, Clone)]
pub struct PpoConfig {
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub lr: f32,
    pub max_grad_norm: f32,
    pub target_kl: f32,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub use_muon: bool,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.020,
            lr: 3e-4,
            max_grad_norm: 0.5,
            target_kl: 0.03,
            epochs: 4,
            minibatch_size: 256,
            use_muon: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Transition {
    pub obs: [f32; NET_IN],
    pub action: Action,
    pub old_log_prob: f32,
    pub value: f32,
    pub reward: f32,
    pub done: bool,
    /// Pre-computed per-trajectory GAE advantage (never corrupted across workers or mirror matches!).
    pub advantage: f32,
    /// Pre-computed per-trajectory lambda-return target.
    pub ret_target: f32,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub mean_reward: f32,
    pub approx_kl: f32,
}

/// Compute exact GAE advantages & returns strictly within a single continuous fighter trajectory,
/// properly bootstrapping `last_value` if truncated at horizon end (or `0.0` if terminal).
pub fn finalize_trajectory_gae(
    traj: &mut [Transition],
    last_value: f32,
    gamma: f32,
    lambda: f32,
) {
    let n = traj.len();
    if n == 0 {
        return;
    }
    let mut gae = 0.0f32;
    for t in (0..n).rev() {
        let non_terminal = if traj[t].done { 0.0 } else { 1.0 };
        let next_v = if traj[t].done {
            0.0
        } else if t + 1 < n {
            traj[t + 1].value
        } else {
            last_value
        };
        let delta = traj[t].reward + gamma * next_v * non_terminal - traj[t].value;
        gae = delta + gamma * lambda * non_terminal * gae;
        traj[t].advantage = gae;
        traj[t].ret_target = gae + traj[t].value;
    }
}

fn normalize_advantages_in_place(transitions: &mut [Transition]) {
    let n = transitions.len().max(1) as f32;
    let mean = transitions.iter().map(|t| t.advantage).sum::<f32>() / n;
    let var = transitions
        .iter()
        .map(|t| (t.advantage - mean) * (t.advantage - mean))
        .sum::<f32>()
        / n;
    let std = var.sqrt() + 1e-8;
    for t in transitions.iter_mut() {
        t.advantage = (t.advantage - mean) / std;
    }
}

/// CPU PPO update (runs in parallel across elements via Rayon).
pub fn ppo_update(
    net: &mut ActorCriticNet,
    adam: &mut AdamState,
    transitions: &mut [Transition],
    cfg: &PpoConfig,
    lr: f32,
    ent_coef: f32,
    rng: &mut impl Rng,
) -> UpdateMetrics {
    let n = transitions.len();
    if n < 8 {
        return UpdateMetrics::default();
    }

    normalize_advantages_in_place(transitions);

    let mean_reward = transitions.iter().map(|t| t.reward).sum::<f32>() / n as f32;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut grads = net.new_grads();

    let mut total_pg_loss = 0.0f32;
    let mut total_vf_loss = 0.0f32;
    let mut total_ent = 0.0f32;
    let mut total_kl = 0.0f32;
    let mut total_samples = 0usize;

    'outer: for _ in 0..cfg.epochs {
        indices.shuffle(rng);

        for chunk in indices.chunks(cfg.minibatch_size) {
            let batch_scale = 1.0 / chunk.len() as f32;
            let mut batch_kl = 0.0f32;

            for &idx in chunk {
                let tr = &transitions[idx];
                let adv = tr.advantage;
                let ret = tr.ret_target;

                let cache = net.forward(&tr.obs);
                let chosen = [
                    tr.action.move_dir,
                    tr.action.jump,
                    tr.action.cursor_angle,
                    tr.action.cursor_range,
                    tr.action.cursor_power,
                    tr.action.bend_mode,
                    tr.action.left_angle,
                    tr.action.left_range,
                    tr.action.left_power,
                    tr.action.left_mode,
                    tr.action.shape_mode,
                ];

                let mut probs = [0.0f32; TOTAL_LOGITS];
                let mut new_log_prob = 0.0f32;
                let mut entropy = 0.0f32;

                let mut offset = 0;
                for (h, &size) in ACTION_HEADS.iter().enumerate() {
                    let slice = &cache.logits[offset..offset + size];
                    let p_slice = &mut probs[offset..offset + size];
                    softmax_into(slice, p_slice);
                    let a = chosen[h].min(size - 1);
                    new_log_prob += p_slice[a].max(1e-8).ln();
                    for &p in p_slice.iter() {
                        if p > 1e-8 {
                            entropy -= p * p.ln();
                        }
                    }
                    offset += size;
                }

                let log_ratio = (new_log_prob - tr.old_log_prob).clamp(-10.0, 10.0);
                let ratio = log_ratio.exp();
                let approx_kl = (ratio - 1.0) - log_ratio;
                batch_kl += approx_kl;

                let surr1 = ratio * adv;
                let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv;
                let pg_loss = -surr1.min(surr2);

                let unclipped_active = if adv >= 0.0 {
                    ratio <= 1.0 + cfg.clip_eps
                } else {
                    ratio >= 1.0 - cfg.clip_eps
                };
                let d_loss_d_logp = if unclipped_active { -ratio * adv } else { 0.0 };

                let mut d_logits = [0.0f32; TOTAL_LOGITS];
                let mut offset = 0;
                for (h, &size) in ACTION_HEADS.iter().enumerate() {
                    let a = chosen[h].min(size - 1);
                    let p_slice = &probs[offset..offset + size];

                    let mut h_ent = 0.0f32;
                    for &p in p_slice {
                        if p > 1e-8 {
                            h_ent -= p * p.ln();
                        }
                    }

                    for j in 0..size {
                        let one_hot = if j == a { 1.0 } else { 0.0 };
                        let d_pg_dz = d_loss_d_logp * (one_hot - p_slice[j]);
                        let log_pj = p_slice[j].max(1e-8).ln();
                        let d_ent_dz = ent_coef * p_slice[j] * (log_pj + h_ent);

                        d_logits[offset + j] = (d_pg_dz + d_ent_dz) * batch_scale;
                    }
                    offset += size;
                }

                // Clipped value loss (matches GPU WGSL shader!)
                let v_err = cache.value - ret;
                let v_clip = tr.value + (cache.value - tr.value).clamp(-cfg.clip_eps * 2.0, cfg.clip_eps * 2.0);
                let v_err_clip = v_clip - ret;
                let vf_unclipped = 0.5 * v_err * v_err;
                let vf_clipped = 0.5 * v_err_clip * v_err_clip;
                let vf_loss = vf_unclipped.max(vf_clipped);

                let d_value = if vf_unclipped >= vf_clipped || (cache.value - tr.value).abs() <= cfg.clip_eps * 2.0 {
                    cfg.vf_coef * v_err * batch_scale
                } else {
                    0.0
                };

                net.backward(&tr.obs, &cache, &d_logits, d_value, &mut grads);

                total_pg_loss += pg_loss;
                total_vf_loss += vf_loss;
                total_ent += entropy;
                total_kl += approx_kl;
                total_samples += 1;
            }

            net.step_optimizer(&mut grads, adam, lr, cfg.max_grad_norm, cfg.use_muon);

            // KL early stopping prevents destructive policy collapse
            if cfg.target_kl > 0.0 && (batch_kl * batch_scale) > cfg.target_kl * 1.5 {
                break 'outer;
            }
        }
    }

    let denom = total_samples.max(1) as f32;
    UpdateMetrics {
        policy_loss: total_pg_loss / denom,
        value_loss: total_vf_loss / denom,
        entropy: total_ent / denom,
        mean_reward,
        approx_kl: total_kl / denom,
    }
}

/// GPU-accelerated PPO update via `wgpu` WGSL compute shaders!
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn ppo_update_gpu(
    gpu: &GpuPpoEngine,
    net: &mut ActorCriticNet,
    adam: &mut AdamState,
    transitions: &mut [Transition],
    cfg: &PpoConfig,
    lr: f32,
    ent_coef: f32,
    rng: &mut impl Rng,
) -> UpdateMetrics {
    let n = transitions.len();
    if n < 8 {
        return UpdateMetrics::default();
    }

    normalize_advantages_in_place(transitions);

    let mean_reward = transitions.iter().map(|t| t.reward).sum::<f32>() / n as f32;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut grads = net.new_grads();

    let mut total_pg_loss = 0.0f32;
    let mut total_vf_loss = 0.0f32;
    let mut total_ent = 0.0f32;
    let mut total_kl = 0.0f32;
    let mut total_samples = 0usize;

    let mb_size = cfg.minibatch_size.min(gpu.max_batch());

    // Ultra-fast GPU-Resident multi-epoch AdamW path: 1 CPU↔GPU sync instead of 16-32!
    if !cfg.use_muon {
        let mut all_chunks: Vec<Vec<usize>> = Vec::with_capacity(cfg.epochs * (n.div_ceil(mb_size)));
        for _ in 0..cfg.epochs {
            indices.shuffle(rng);
            for chunk in indices.chunks(mb_size) {
                all_chunks.push(chunk.to_vec());
            }
        }
        let (pg, vf, ent, kl, denom_i) = gpu.run_ppo_resident(net, adam, transitions, &all_chunks, cfg, lr, ent_coef);
        let denom = denom_i.max(1) as f32;
        return UpdateMetrics {
            policy_loss: pg / denom,
            value_loss: vf / denom,
            entropy: ent / denom,
            mean_reward,
            approx_kl: kl / denom,
        };
    }

    'outer: for _ in 0..cfg.epochs {
        indices.shuffle(rng);

        for chunk in indices.chunks(mb_size) {
            let (pg, vf, ent, kl) = gpu.compute_minibatch_grads(
                net,
                transitions,
                chunk,
                cfg,
                ent_coef,
                &mut grads,
            );
            net.step_optimizer(&mut grads, adam, lr, cfg.max_grad_norm, cfg.use_muon);
            total_pg_loss += pg;
            total_vf_loss += vf;
            total_ent += ent;
            total_kl += kl;
            total_samples += chunk.len();

            if cfg.target_kl > 0.0 && (kl / chunk.len().max(1) as f32) > cfg.target_kl * 1.5 {
                break 'outer;
            }
        }
    }

    let denom = total_samples.max(1) as f32;
    UpdateMetrics {
        policy_loss: total_pg_loss / denom,
        value_loss: total_vf_loss / denom,
        entropy: total_ent / denom,
        mean_reward,
        approx_kl: total_kl / denom,
    }
}

/// Behavioral Cloning (Imitation Learning) supervised training sample from the 3-Level Sensei Bot.
#[derive(Debug, Clone)]
pub struct BcSample {
    pub obs: [f32; NET_IN],
    pub action: Action,
}

/// Supervised cross-entropy Behavioral Cloning update across all 6 factored action heads!
/// Returns `(mean_cross_entropy_loss, bend_mode_accuracy)` so fresh brains start smart in seconds.
pub fn bc_supervised_update(
    net: &mut ActorCriticNet,
    adam: &mut AdamState,
    samples: &mut [BcSample],
    lr: f32,
    epochs: usize,
    batch_size: usize,
    rng: &mut impl Rng,
) -> (f32, f32) {
    let n = samples.len();
    if n < 8 {
        return (0.0, 0.0);
    }
    let mut indices: Vec<usize> = (0..n).collect();
    let mut grads = net.new_grads();
    let mut last_loss = 0.0f32;
    let mut last_acc = 0.0f32;

    for _ in 0..epochs.max(1) {
        indices.shuffle(rng);
        let mut ep_loss = 0.0f32;
        let mut ep_correct = 0usize;

        for chunk in indices.chunks(batch_size.max(32)) {
            let scale = 1.0 / chunk.len() as f32;
            for &idx in chunk {
                let s = &samples[idx];
                let cache = net.forward(&s.obs);
                let targets = [
                    s.action.move_dir,
                    s.action.jump,
                    s.action.cursor_angle,
                    s.action.cursor_range,
                    s.action.cursor_power,
                    s.action.bend_mode,
                    s.action.left_angle,
                    s.action.left_range,
                    s.action.left_power,
                    s.action.left_mode,
                    s.action.shape_mode,
                ];
                let mut d_logits = [0.0f32; TOTAL_LOGITS];
                let mut off = 0usize;
                for (h, &sz) in ACTION_HEADS.iter().enumerate() {
                    let mut probs = [0.0f32; 16];
                    softmax_into(&cache.logits[off..off + sz], &mut probs[..sz]);
                    let t = targets[h].min(sz - 1);
                    ep_loss -= probs[t].max(1e-7).ln();
                    if h == 5 {
                        let pred = (0..sz)
                            .max_by(|&a, &b| probs[a].partial_cmp(&probs[b]).unwrap_or(std::cmp::Ordering::Equal))
                            .unwrap_or(0);
                        if pred == t {
                            ep_correct += 1;
                        }
                    }
                    for j in 0..sz {
                        let one_hot = if j == t { 1.0 } else { 0.0 };
                        d_logits[off + j] = (probs[j] - one_hot) * scale;
                    }
                    off += sz;
                }
                net.backward(&s.obs, &cache, &d_logits, 0.0, &mut grads);
            }
            net.adam_step(&mut grads, adam, lr, 1.0);
        }
        last_loss = ep_loss / n as f32;
        last_acc = ep_correct as f32 / n as f32;
    }

    (last_loss, last_acc)
}
