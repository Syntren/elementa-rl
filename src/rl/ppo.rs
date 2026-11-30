#[cfg(feature = "gpu")]
use crate::rl::gpu::GpuPpoEngine;
use crate::rl::nn::{softmax_into, ActorCriticNet, AdamState, ACTION_HEADS, TOTAL_LOGITS};
use crate::sim::{Action, OBS_DIM};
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
    pub epochs: usize,
    pub minibatch_size: usize,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.015,
            lr: 3e-4,
            max_grad_norm: 0.5,
            epochs: 4,
            minibatch_size: 256,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Transition {
    pub obs: [f32; OBS_DIM],
    pub action: Action,
    pub old_log_prob: f32,
    pub value: f32,
    pub reward: f32,
    pub done: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub mean_reward: f32,
}

pub fn compute_gae(transitions: &[Transition], gamma: f32, lambda: f32) -> (Vec<f32>, Vec<f32>) {
    let n = transitions.len();
    let mut advantages = vec![0.0f32; n];
    let mut returns = vec![0.0f32; n];
    let mut gae = 0.0f32;

    for t in (0..n).rev() {
        let next_non_terminal = if transitions[t].done { 0.0 } else { 1.0 };
        let next_value = if t + 1 < n && !transitions[t].done {
            transitions[t + 1].value
        } else {
            0.0
        };
        let delta = transitions[t].reward + gamma * next_value * next_non_terminal - transitions[t].value;
        gae = delta + gamma * lambda * next_non_terminal * gae;
        advantages[t] = gae;
        returns[t] = gae + transitions[t].value;
    }

    (advantages, returns)
}

fn normalize_advantages(advantages: &mut [f32]) {
    let n = advantages.len().max(1) as f32;
    let mean = advantages.iter().sum::<f32>() / n;
    let var = advantages.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / n;
    let std = var.sqrt() + 1e-8;
    for a in advantages.iter_mut() {
        *a = (*a - mean) / std;
    }
}

/// CPU PPO update (runs in parallel across elements via Rayon).
pub fn ppo_update(
    net: &mut ActorCriticNet,
    adam: &mut AdamState,
    transitions: &[Transition],
    cfg: &PpoConfig,
    rng: &mut impl Rng,
) -> UpdateMetrics {
    let n = transitions.len();
    if n < 8 {
        return UpdateMetrics::default();
    }

    let (mut advantages, returns) = compute_gae(transitions, cfg.gamma, cfg.gae_lambda);
    normalize_advantages(&mut advantages);

    let mean_reward = transitions.iter().map(|t| t.reward).sum::<f32>() / n as f32;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut grads = net.new_grads();

    let mut total_pg_loss = 0.0f32;
    let mut total_vf_loss = 0.0f32;
    let mut total_ent = 0.0f32;
    let mut total_samples = 0usize;

    for _ in 0..cfg.epochs {
        indices.shuffle(rng);

        for chunk in indices.chunks(cfg.minibatch_size) {
            let batch_scale = 1.0 / chunk.len() as f32;

            for &idx in chunk {
                let tr = &transitions[idx];
                let adv = advantages[idx];
                let ret = returns[idx];

                let cache = net.forward(&tr.obs);
                let chosen = [
                    tr.action.move_dir,
                    tr.action.jump,
                    tr.action.cursor_angle,
                    tr.action.cursor_range,
                    tr.action.bend_mode,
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
                        let d_ent_dz = cfg.ent_coef * p_slice[j] * (log_pj + h_ent);

                        d_logits[offset + j] = (d_pg_dz + d_ent_dz) * batch_scale;
                    }
                    offset += size;
                }

                let v_err = cache.value - ret;
                let vf_loss = 0.5 * v_err * v_err;
                let d_value = cfg.vf_coef * v_err * batch_scale;

                net.backward(&tr.obs, &cache, &d_logits, d_value, &mut grads);

                total_pg_loss += pg_loss;
                total_vf_loss += vf_loss;
                total_ent += entropy;
                total_samples += 1;
            }

            net.adam_step(&mut grads, adam, cfg.lr, cfg.max_grad_norm);
        }
    }

    let denom = total_samples.max(1) as f32;
    UpdateMetrics {
        policy_loss: total_pg_loss / denom,
        value_loss: total_vf_loss / denom,
        entropy: total_ent / denom,
        mean_reward,
    }
}

/// GPU-accelerated PPO update via `wgpu` WGSL compute shaders!
#[cfg(feature = "gpu")]
pub fn ppo_update_gpu(
    gpu: &GpuPpoEngine,
    net: &mut ActorCriticNet,
    adam: &mut AdamState,
    transitions: &[Transition],
    cfg: &PpoConfig,
    rng: &mut impl Rng,
) -> UpdateMetrics {
    let n = transitions.len();
    if n < 8 {
        return UpdateMetrics::default();
    }

    let (mut advantages, returns) = compute_gae(transitions, cfg.gamma, cfg.gae_lambda);
    normalize_advantages(&mut advantages);

    let mean_reward = transitions.iter().map(|t| t.reward).sum::<f32>() / n as f32;
    let mut indices: Vec<usize> = (0..n).collect();
    let mut grads = net.new_grads();

    let mut total_pg_loss = 0.0f32;
    let mut total_vf_loss = 0.0f32;
    let mut total_ent = 0.0f32;
    let mut total_samples = 0usize;

    let mb_size = cfg.minibatch_size.min(gpu.max_batch());

    for _ in 0..cfg.epochs {
        indices.shuffle(rng);

        for chunk in indices.chunks(mb_size) {
            let (pg, vf, ent) = gpu.compute_minibatch_grads(
                net,
                transitions,
                chunk,
                &advantages,
                &returns,
                cfg,
                &mut grads,
            );
            net.adam_step(&mut grads, adam, cfg.lr, cfg.max_grad_norm);
            total_pg_loss += pg;
            total_vf_loss += vf;
            total_ent += ent;
            total_samples += chunk.len();
        }
    }

    let denom = total_samples.max(1) as f32;
    UpdateMetrics {
        policy_loss: total_pg_loss / denom,
        value_loss: total_vf_loss / denom,
        entropy: total_ent / denom,
        mean_reward,
    }
}
