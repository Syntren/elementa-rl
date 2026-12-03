#[cfg(feature = "gpu")]
use crate::rl::gpu::GpuPpoEngine;
use crate::rl::nn::{
    pade_tanh_f32x8, softmax_into, ActorCriticNet, AdamState, NetGrads, ACTION_HEADS, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS,
};
use crate::sim::{Action, NET_IN};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rand::seq::SliceRandom;
use rand::Rng;
use std::cell::RefCell;
use wide::f32x8;

struct PpoWorkspace {
    x: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    logits: Vec<f32>,
    vals: Vec<f32>,
    d_logits: Vec<f32>,
    d_val: Vec<f32>,
    dh2: Vec<f32>,
    dh1: Vec<f32>,
    indices: Vec<usize>,
    grads: Option<NetGrads>,
}

impl PpoWorkspace {
    const fn new() -> Self {
        Self {
            x: Vec::new(),
            h1: Vec::new(),
            h2: Vec::new(),
            logits: Vec::new(),
            vals: Vec::new(),
            d_logits: Vec::new(),
            d_val: Vec::new(),
            dh2: Vec::new(),
            dh1: Vec::new(),
            indices: Vec::new(),
            grads: None,
        }
    }
}

thread_local! {
    static PPO_WS: RefCell<PpoWorkspace> = const { RefCell::new(PpoWorkspace::new()) };
}

#[inline]
fn add_bias_and_tanh_rows(mat: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    let chunks = cols / 8;
    let rem_s = chunks * 8;
    for s in 0..rows {
        let row = &mut mat[s * cols..(s + 1) * cols];
        for off in (0..rem_s).step_by(8) {
            let v = f32x8::new(row[off..off + 8].try_into().unwrap())
                + f32x8::new(bias[off..off + 8].try_into().unwrap());
            let t = pade_tanh_f32x8(v);
            row[off..off + 8].copy_from_slice(&t.to_array());
        }
        for i in rem_s..cols {
            row[i] = (row[i] + bias[i]).tanh();
        }
    }
}

#[inline]
fn add_bias_rows(mat: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    let chunks = cols / 8;
    let rem_s = chunks * 8;
    for s in 0..rows {
        let row = &mut mat[s * cols..(s + 1) * cols];
        for off in (0..rem_s).step_by(8) {
            let v = f32x8::new(row[off..off + 8].try_into().unwrap())
                + f32x8::new(bias[off..off + 8].try_into().unwrap());
            row[off..off + 8].copy_from_slice(&v.to_array());
        }
        for i in rem_s..cols {
            row[i] += bias[i];
        }
    }
}

#[inline]
fn dot_critic_rows(h2: &[f32], rows: usize, h2_dim: usize, wc: &[f32], bc: f32, out: &mut [f32]) {
    let chunks = h2_dim / 8;
    let rem_s = chunks * 8;
    for s in 0..rows {
        let row = &h2[s * h2_dim..(s + 1) * h2_dim];
        let mut acc = f32x8::ZERO;
        for off in (0..rem_s).step_by(8) {
            acc += f32x8::new(row[off..off + 8].try_into().unwrap())
                * f32x8::new(wc[off..off + 8].try_into().unwrap());
        }
        let mut sum = bc + acc.reduce_add();
        for i in rem_s..h2_dim {
            sum += row[i] * wc[i];
        }
        out[s] = sum;
    }
}

#[inline]
fn sum_rows_into(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    dst.fill(0.0);
    let chunks = cols / 8;
    let rem_s = chunks * 8;
    for s in 0..rows {
        let row = &src[s * cols..(s + 1) * cols];
        for off in (0..rem_s).step_by(8) {
            let cur = f32x8::new(dst[off..off + 8].try_into().unwrap())
                + f32x8::new(row[off..off + 8].try_into().unwrap());
            dst[off..off + 8].copy_from_slice(&cur.to_array());
        }
        for i in rem_s..cols {
            dst[i] += row[i];
        }
    }
}

#[inline]
fn finish_tanh_bwd_and_bias(
    d_act: &mut [f32],
    act: &[f32],
    rows: usize,
    cols: usize,
    d_val_wc: Option<(&[f32], &[f32])>,
    db_out: &mut [f32],
) {
    db_out.fill(0.0);
    let one = f32x8::splat(1.0);
    let chunks = cols / 8;
    let rem_s = chunks * 8;
    for s in 0..rows {
        let da = &mut d_act[s * cols..(s + 1) * cols];
        let a = &act[s * cols..(s + 1) * cols];
        if let Some((dvals, wc)) = d_val_wc {
            let dv = f32x8::splat(dvals[s]);
            let dv_s = dvals[s];
            for off in (0..rem_s).step_by(8) {
                let mut g = f32x8::new(da[off..off + 8].try_into().unwrap())
                    + dv * f32x8::new(wc[off..off + 8].try_into().unwrap());
                let av = f32x8::new(a[off..off + 8].try_into().unwrap());
                g *= one - av * av;
                da[off..off + 8].copy_from_slice(&g.to_array());
                let db = f32x8::new(db_out[off..off + 8].try_into().unwrap()) + g;
                db_out[off..off + 8].copy_from_slice(&db.to_array());
            }
            for i in rem_s..cols {
                let g = (da[i] + dv_s * wc[i]) * (1.0 - a[i] * a[i]);
                da[i] = g;
                db_out[i] += g;
            }
        } else {
            for off in (0..rem_s).step_by(8) {
                let av = f32x8::new(a[off..off + 8].try_into().unwrap());
                let g = f32x8::new(da[off..off + 8].try_into().unwrap()) * (one - av * av);
                da[off..off + 8].copy_from_slice(&g.to_array());
                let db = f32x8::new(db_out[off..off + 8].try_into().unwrap()) + g;
                db_out[off..off + 8].copy_from_slice(&db.to_array());
            }
            for i in rem_s..cols {
                let g = da[i] * (1.0 - a[i] * a[i]);
                da[i] = g;
                db_out[i] += g;
            }
        }
    }
}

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

/// CPU PPO update (runs in parallel across elements via Rayon) with batched `faer` GEMM + SIMD backprop.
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

    PPO_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        let PpoWorkspace {
            x,
            h1,
            h2,
            logits,
            vals,
            d_logits,
            d_val,
            dh2,
            dh1,
            indices,
            grads: grads_opt,
        } = &mut *ws;

        indices.clear();
        indices.extend(0..n);

        let grads = grads_opt.get_or_insert_with(|| net.new_grads());
        let h1_dim = net.fc1.out_dim;
        let h2_dim = net.fc2.out_dim;
        let lg_dim = net.actor.out_dim;
        debug_assert_eq!(h1_dim, HIDDEN_1);
        debug_assert_eq!(h2_dim, HIDDEN_2);
        debug_assert_eq!(lg_dim, TOTAL_LOGITS);

        let mut total_pg_loss = 0.0f32;
        let mut total_vf_loss = 0.0f32;
        let mut total_ent = 0.0f32;
        let mut total_kl = 0.0f32;
        let mut total_samples = 0usize;

        'outer: for _ in 0..cfg.epochs {
            indices.shuffle(rng);

            for chunk in indices.chunks(cfg.minibatch_size) {
                let m = chunk.len();
                let batch_scale = 1.0 / m as f32;

                x.resize(m * NET_IN, 0.0);
                h1.resize(m * h1_dim, 0.0);
                h2.resize(m * h2_dim, 0.0);
                logits.resize(m * lg_dim, 0.0);
                vals.resize(m, 0.0);
                d_logits.resize(m * lg_dim, 0.0);
                d_val.resize(m, 0.0);
                dh2.resize(m * h2_dim, 0.0);
                dh1.resize(m * h1_dim, 0.0);

                for (s, &idx) in chunk.iter().enumerate() {
                    x[s * NET_IN..(s + 1) * NET_IN].copy_from_slice(&transitions[idx].obs);
                }

                // 1. Batched Forward Pass: X -> H1 -> H2 -> (Logits, Values)
                let x_mat = MatRef::from_row_major_slice(&x[..m * NET_IN], m, NET_IN);
                let w1_mat = MatRef::from_row_major_slice(&net.fc1.w, h1_dim, NET_IN);
                let h1_mut = MatMut::from_row_major_slice_mut(&mut h1[..m * h1_dim], m, h1_dim);
                matmul(h1_mut, Accum::Replace, x_mat, w1_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_and_tanh_rows(&mut h1[..m * h1_dim], m, h1_dim, &net.fc1.b);

                let h1_mat = MatRef::from_row_major_slice(&h1[..m * h1_dim], m, h1_dim);
                let w2_mat = MatRef::from_row_major_slice(&net.fc2.w, h2_dim, h1_dim);
                let h2_mut = MatMut::from_row_major_slice_mut(&mut h2[..m * h2_dim], m, h2_dim);
                matmul(h2_mut, Accum::Replace, h1_mat, w2_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_and_tanh_rows(&mut h2[..m * h2_dim], m, h2_dim, &net.fc2.b);

                let h2_mat = MatRef::from_row_major_slice(&h2[..m * h2_dim], m, h2_dim);
                let wa_mat = MatRef::from_row_major_slice(&net.actor.w, lg_dim, h2_dim);
                let lg_mut = MatMut::from_row_major_slice_mut(&mut logits[..m * lg_dim], m, lg_dim);
                matmul(lg_mut, Accum::Replace, h2_mat, wa_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_rows(&mut logits[..m * lg_dim], m, lg_dim, &net.actor.b);
                dot_critic_rows(&h2[..m * h2_dim], m, h2_dim, &net.critic.w, net.critic.b[0], &mut vals[..m]);

                // 2. Factored PPO Surrogate + Value Clipping Loss
                let mut batch_kl = 0.0f32;
                let mut crit_db = 0.0f32;
                for (s, &idx) in chunk.iter().enumerate() {
                    let tr = &transitions[idx];
                    let adv = tr.advantage;
                    let ret = tr.ret_target;
                    let val = vals[s];
                    let lg_row = &logits[s * lg_dim..(s + 1) * lg_dim];
                    let dl_row = &mut d_logits[s * lg_dim..(s + 1) * lg_dim];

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
                    let mut head_ent = [0.0f32; ACTION_HEADS.len()];
                    let mut new_log_prob = 0.0f32;
                    let mut entropy = 0.0f32;

                    let mut offset = 0usize;
                    for (h, &size) in ACTION_HEADS.iter().enumerate() {
                        let slice = &lg_row[offset..offset + size];
                        let p_slice = &mut probs[offset..offset + size];
                        softmax_into(slice, p_slice);
                        let a = chosen[h].min(size - 1);
                        new_log_prob += p_slice[a].max(1e-8).ln();
                        let mut h_ent = 0.0f32;
                        for &p in p_slice.iter() {
                            if p > 1e-8 {
                                h_ent -= p * p.ln();
                            }
                        }
                        head_ent[h] = h_ent;
                        entropy += h_ent;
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

                    let mut offset = 0usize;
                    for (h, &size) in ACTION_HEADS.iter().enumerate() {
                        let a = chosen[h].min(size - 1);
                        let h_ent = head_ent[h];
                        let p_slice = &probs[offset..offset + size];
                        for j in 0..size {
                            let one_hot = if j == a { 1.0 } else { 0.0 };
                            let pj = p_slice[j];
                            let d_pg_dz = d_loss_d_logp * (one_hot - pj);
                            let d_ent_dz = ent_coef * pj * (pj.max(1e-8).ln() + h_ent);
                            dl_row[offset + j] = (d_pg_dz + d_ent_dz) * batch_scale;
                        }
                        offset += size;
                    }

                    let v_err = val - ret;
                    let v_clip = tr.value + (val - tr.value).clamp(-cfg.clip_eps * 2.0, cfg.clip_eps * 2.0);
                    let v_err_clip = v_clip - ret;
                    let vf_unclipped = 0.5 * v_err * v_err;
                    let vf_clipped = 0.5 * v_err_clip * v_err_clip;
                    let vf_loss = vf_unclipped.max(vf_clipped);

                    let dv = if vf_unclipped >= vf_clipped || (val - tr.value).abs() <= cfg.clip_eps * 2.0 {
                        cfg.vf_coef * v_err * batch_scale
                    } else {
                        0.0
                    };
                    d_val[s] = dv;
                    crit_db += dv;

                    total_pg_loss += pg_loss;
                    total_vf_loss += vf_loss;
                    total_ent += entropy;
                    total_kl += approx_kl;
                    total_samples += 1;
                }

                // 3. Batched Backprop GEMMs
                sum_rows_into(&d_logits[..m * lg_dim], m, lg_dim, &mut grads.actor.db);
                grads.critic.db[0] = crit_db;

                let dl_mat = MatRef::from_row_major_slice(&d_logits[..m * lg_dim], m, lg_dim);
                let dv_mat = MatRef::from_row_major_slice(&d_val[..m], m, 1);

                let dwa_mut = MatMut::from_row_major_slice_mut(&mut grads.actor.dw, lg_dim, h2_dim);
                matmul(dwa_mut, Accum::Replace, dl_mat.transpose(), h2_mat, 1.0f32, Par::Seq);

                let dwc_mut = MatMut::from_row_major_slice_mut(&mut grads.critic.dw, 1, h2_dim);
                matmul(dwc_mut, Accum::Replace, dv_mat.transpose(), h2_mat, 1.0f32, Par::Seq);

                let dh2_mut = MatMut::from_row_major_slice_mut(&mut dh2[..m * h2_dim], m, h2_dim);
                matmul(dh2_mut, Accum::Replace, dl_mat, wa_mat, 1.0f32, Par::Seq);
                finish_tanh_bwd_and_bias(
                    &mut dh2[..m * h2_dim],
                    &h2[..m * h2_dim],
                    m,
                    h2_dim,
                    Some((&d_val[..m], &net.critic.w)),
                    &mut grads.fc2.db,
                );

                let dh2_mat = MatRef::from_row_major_slice(&dh2[..m * h2_dim], m, h2_dim);
                let dw2_mut = MatMut::from_row_major_slice_mut(&mut grads.fc2.dw, h2_dim, h1_dim);
                matmul(dw2_mut, Accum::Replace, dh2_mat.transpose(), h1_mat, 1.0f32, Par::Seq);

                let dh1_mut = MatMut::from_row_major_slice_mut(&mut dh1[..m * h1_dim], m, h1_dim);
                matmul(dh1_mut, Accum::Replace, dh2_mat, w2_mat, 1.0f32, Par::Seq);
                finish_tanh_bwd_and_bias(
                    &mut dh1[..m * h1_dim],
                    &h1[..m * h1_dim],
                    m,
                    h1_dim,
                    None,
                    &mut grads.fc1.db,
                );

                let dh1_mat = MatRef::from_row_major_slice(&dh1[..m * h1_dim], m, h1_dim);
                let dw1_mut = MatMut::from_row_major_slice_mut(&mut grads.fc1.dw, h1_dim, NET_IN);
                matmul(dw1_mut, Accum::Replace, dh1_mat.transpose(), x_mat, 1.0f32, Par::Seq);

                net.step_optimizer(grads, adam, lr, cfg.max_grad_norm, cfg.use_muon);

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
    })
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

/// Supervised cross-entropy Behavioral Cloning update across all 11 factored action heads
/// via batched `faer` GEMM + SIMD backprop (`mean_cross_entropy_loss`, `bend_mode_accuracy`).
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
    PPO_WS.with(|cell| {
        let mut ws = cell.borrow_mut();
        let PpoWorkspace {
            x,
            h1,
            h2,
            logits,
            d_logits,
            dh2,
            dh1,
            indices,
            grads: grads_opt,
            ..
        } = &mut *ws;

        indices.clear();
        indices.extend(0..n);

        let grads = grads_opt.get_or_insert_with(|| net.new_grads());
        let h1_dim = net.fc1.out_dim;
        let h2_dim = net.fc2.out_dim;
        let lg_dim = net.actor.out_dim;
        let bs = batch_size.max(32);

        let mut last_loss = 0.0f32;
        let mut last_acc = 0.0f32;

        for _ in 0..epochs.max(1) {
            indices.shuffle(rng);
            let mut ep_loss = 0.0f32;
            let mut ep_correct = 0usize;

            for chunk in indices.chunks(bs) {
                let m = chunk.len();
                let scale = 1.0 / m as f32;

                x.resize(m * NET_IN, 0.0);
                h1.resize(m * h1_dim, 0.0);
                h2.resize(m * h2_dim, 0.0);
                logits.resize(m * lg_dim, 0.0);
                d_logits.resize(m * lg_dim, 0.0);
                dh2.resize(m * h2_dim, 0.0);
                dh1.resize(m * h1_dim, 0.0);

                for (s, &idx) in chunk.iter().enumerate() {
                    x[s * NET_IN..(s + 1) * NET_IN].copy_from_slice(&samples[idx].obs);
                }

                let x_mat = MatRef::from_row_major_slice(&x[..m * NET_IN], m, NET_IN);
                let w1_mat = MatRef::from_row_major_slice(&net.fc1.w, h1_dim, NET_IN);
                let h1_mut = MatMut::from_row_major_slice_mut(&mut h1[..m * h1_dim], m, h1_dim);
                matmul(h1_mut, Accum::Replace, x_mat, w1_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_and_tanh_rows(&mut h1[..m * h1_dim], m, h1_dim, &net.fc1.b);

                let h1_mat = MatRef::from_row_major_slice(&h1[..m * h1_dim], m, h1_dim);
                let w2_mat = MatRef::from_row_major_slice(&net.fc2.w, h2_dim, h1_dim);
                let h2_mut = MatMut::from_row_major_slice_mut(&mut h2[..m * h2_dim], m, h2_dim);
                matmul(h2_mut, Accum::Replace, h1_mat, w2_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_and_tanh_rows(&mut h2[..m * h2_dim], m, h2_dim, &net.fc2.b);

                let h2_mat = MatRef::from_row_major_slice(&h2[..m * h2_dim], m, h2_dim);
                let wa_mat = MatRef::from_row_major_slice(&net.actor.w, lg_dim, h2_dim);
                let lg_mut = MatMut::from_row_major_slice_mut(&mut logits[..m * lg_dim], m, lg_dim);
                matmul(lg_mut, Accum::Replace, h2_mat, wa_mat.transpose(), 1.0f32, Par::Seq);
                add_bias_rows(&mut logits[..m * lg_dim], m, lg_dim, &net.actor.b);

                for (s_i, &idx) in chunk.iter().enumerate() {
                    let s = &samples[idx];
                    let lg_row = &logits[s_i * lg_dim..(s_i + 1) * lg_dim];
                    let dl_row = &mut d_logits[s_i * lg_dim..(s_i + 1) * lg_dim];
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
                    let mut off = 0usize;
                    for (h, &sz) in ACTION_HEADS.iter().enumerate() {
                        let mut probs = [0.0f32; 16];
                        softmax_into(&lg_row[off..off + sz], &mut probs[..sz]);
                        let t = targets[h].min(sz - 1);
                        ep_loss -= probs[t].max(1e-7).ln();
                        if h == 5 {
                            let mut best_j = 0usize;
                            let mut best_p = probs[0];
                            for j in 1..sz {
                                if probs[j] > best_p {
                                    best_p = probs[j];
                                    best_j = j;
                                }
                            }
                            if best_j == t {
                                ep_correct += 1;
                            }
                        }
                        for j in 0..sz {
                            let one_hot = if j == t { 1.0 } else { 0.0 };
                            dl_row[off + j] = (probs[j] - one_hot) * scale;
                        }
                        off += sz;
                    }
                }

                // Backprop Actor -> FC2 -> FC1 (critic unused in supervised BC)
                grads.critic.dw.fill(0.0);
                grads.critic.db[0] = 0.0;
                sum_rows_into(&d_logits[..m * lg_dim], m, lg_dim, &mut grads.actor.db);

                let dl_mat = MatRef::from_row_major_slice(&d_logits[..m * lg_dim], m, lg_dim);
                let dwa_mut = MatMut::from_row_major_slice_mut(&mut grads.actor.dw, lg_dim, h2_dim);
                matmul(dwa_mut, Accum::Replace, dl_mat.transpose(), h2_mat, 1.0f32, Par::Seq);

                let dh2_mut = MatMut::from_row_major_slice_mut(&mut dh2[..m * h2_dim], m, h2_dim);
                matmul(dh2_mut, Accum::Replace, dl_mat, wa_mat, 1.0f32, Par::Seq);
                finish_tanh_bwd_and_bias(
                    &mut dh2[..m * h2_dim],
                    &h2[..m * h2_dim],
                    m,
                    h2_dim,
                    None,
                    &mut grads.fc2.db,
                );

                let dh2_mat = MatRef::from_row_major_slice(&dh2[..m * h2_dim], m, h2_dim);
                let dw2_mut = MatMut::from_row_major_slice_mut(&mut grads.fc2.dw, h2_dim, h1_dim);
                matmul(dw2_mut, Accum::Replace, dh2_mat.transpose(), h1_mat, 1.0f32, Par::Seq);

                let dh1_mut = MatMut::from_row_major_slice_mut(&mut dh1[..m * h1_dim], m, h1_dim);
                matmul(dh1_mut, Accum::Replace, dh2_mat, w2_mat, 1.0f32, Par::Seq);
                finish_tanh_bwd_and_bias(
                    &mut dh1[..m * h1_dim],
                    &h1[..m * h1_dim],
                    m,
                    h1_dim,
                    None,
                    &mut grads.fc1.db,
                );

                let dh1_mat = MatRef::from_row_major_slice(&dh1[..m * h1_dim], m, h1_dim);
                let dw1_mut = MatMut::from_row_major_slice_mut(&mut grads.fc1.dw, h1_dim, NET_IN);
                matmul(dw1_mut, Accum::Replace, dh1_mat.transpose(), x_mat, 1.0f32, Par::Seq);

                net.adam_step(grads, adam, lr, 1.0);
            }
            last_loss = ep_loss / n as f32;
            last_acc = ep_correct as f32 / n as f32;
        }

        (last_loss, last_acc)
    })
}
