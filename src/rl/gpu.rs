//! Pure-Rust GPU Compute Backend using `wgpu` (Vulkan / Metal / DX12).
//! Executes batched PPO Actor-Critic forward pass, clipped surrogate loss + entropy gradients,
//! activation backprop, and parallel weight gradient reduction directly on the GPU.
//! Architecture: 100 (84 vision + 16 recurrent memory) -> 192 -> 192 -> 31 + 1 (62,624 parameters).

use crate::rl::nn::{ActorCriticNet, AdamState, NetGrads, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS};
use crate::rl::ppo::{PpoConfig, Transition};
use crate::sim::NET_IN;
use bytemuck::{Pod, Zeroable};
use std::cell::RefCell;

struct GpuHostScratch {
    weights: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    obs: Vec<f32>,
    metas: Vec<GpuSampleMeta>,
}

impl GpuHostScratch {
    const fn new() -> Self {
        Self {
            weights: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            obs: Vec::new(),
            metas: Vec::new(),
        }
    }
}

thread_local! {
    static GPU_HOST_SCRATCH: RefCell<GpuHostScratch> = const { RefCell::new(GpuHostScratch::new()) };
}

/// Packed uniform parameters uploaded to WGSL compute shaders.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PpoParams {
    batch_size: u32,
    obs_dim: u32,
    h1_dim: u32,
    h2_dim: u32,
    logits_dim: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    clip_eps: f32,
    vf_coef: f32,
    ent_coef: f32,
    inv_batch: f32,
}

/// Packed per-transition metadata for GPU PPO loss calculation.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSampleMeta {
    act_move: u32,
    act_jump: u32,
    act_angle: u32,
    act_range: u32,
    act_power: u32,
    act_mode: u32,
    act_left_angle: u32,
    act_left_range: u32,
    act_left_power: u32,
    act_left_mode: u32,
    act_shape: u32,
    _pad_shape: u32,
    old_log_prob: f32,
    advantage: f32,
    ret_target: f32,
    old_value: f32,
}

/// Flattened weight layout matching both CPU `ActorCriticNet` and GPU `weights` buffer.
const W1_OFFSET: usize = 0;
const W1_LEN: usize = HIDDEN_1 * NET_IN; // 16128
const B1_OFFSET: usize = W1_OFFSET + W1_LEN; // 16128
const B1_LEN: usize = HIDDEN_1; // 192

const W2_OFFSET: usize = B1_OFFSET + B1_LEN; // 16320
const W2_LEN: usize = HIDDEN_2 * HIDDEN_1; // 36864
const B2_OFFSET: usize = W2_OFFSET + W2_LEN; // 53184
const B2_LEN: usize = HIDDEN_2; // 192

const WA_OFFSET: usize = B2_OFFSET + B2_LEN; // 53376
const WA_LEN: usize = TOTAL_LOGITS * HIDDEN_2; // 5952
const BA_OFFSET: usize = WA_OFFSET + WA_LEN; // 59328
const BA_LEN: usize = TOTAL_LOGITS; // 31

const WC_OFFSET: usize = BA_OFFSET + BA_LEN; // 59359
const WC_LEN: usize = HIDDEN_2; // 192
const BC_OFFSET: usize = WC_OFFSET + WC_LEN; // 59551
const BC_LEN: usize = 1;

pub const TOTAL_PARAMS: usize = BC_OFFSET + BC_LEN; // 59552 floats (~238 KB)

const _: () = assert!(
    NET_IN == 100 && HIDDEN_1 == 192 && HIDDEN_2 == 192 && TOTAL_LOGITS == 60 && TOTAL_PARAMS == 68221
);

const WGSL_SHADER: &str = r#"
struct PpoParams {
    batch_size: u32,
    obs_dim: u32,
    h1_dim: u32,
    h2_dim: u32,
    logits_dim: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    clip_eps: f32,
    vf_coef: f32,
    ent_coef: f32,
    inv_batch: f32,
};

struct SampleMeta {
    act_move: u32,
    act_jump: u32,
    act_angle: u32,
    act_range: u32,
    act_power: u32,
    act_mode: u32,
    act_left_angle: u32,
    act_left_range: u32,
    act_left_power: u32,
    act_left_mode: u32,
    act_shape: u32,
    _pad_shape: u32,
    old_log_prob: f32,
    advantage: f32,
    ret_target: f32,
    old_value: f32,
};

@group(0) @binding(0) var<uniform> params: PpoParams;
@group(0) @binding(1) var<storage, read> obs_buf: array<f32>;
@group(0) @binding(2) var<storage, read> meta_buf: array<SampleMeta>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> h1_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> h2_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> dh1_buf: array<f32>;
@group(0) @binding(7) var<storage, read_write> dh2_buf: array<f32>;
@group(0) @binding(8) var<storage, read_write> dlogits_buf: array<f32>;
@group(0) @binding(9) var<storage, read_write> dval_buf: array<f32>;
@group(0) @binding(10) var<storage, read_write> metrics_buf: array<f32>;
@group(0) @binding(11) var<storage, read_write> grads_out: array<f32>;

const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 19200u;
const W2_OFF: u32 = 19392u;
const B2_OFF: u32 = 56256u;
const WA_OFF: u32 = 56448u;
const BA_OFF: u32 = 67968u;
const WC_OFF: u32 = 68028u;
const BC_OFF: u32 = 68220u;

// Pass 1: 4-wide unrolled Forward + 9-Head Dual-Cursor PPO Loss + Activation Backprop
@compute @workgroup_size(64)
fn forward_and_backprop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.batch_size) {
        return;
    }

    let obs_base = s * 100u;
    let h1_base = s * 192u;
    let h2_base = s * 192u;
    let lg_base = s * 60u;

    // Layer 1: h1 = tanh(W1 * obs + b1) [100 = 25 * 4 unrolled]
    for (var o: u32 = 0u; o < 192u; o = o + 1u) {
        var acc = vec4<f32>(0.0);
        let row = W1_OFF + o * 100u;
        for (var i: u32 = 0u; i < 100u; i = i + 4u) {
            let wv = vec4<f32>(weights[row + i], weights[row + i + 1u], weights[row + i + 2u], weights[row + i + 3u]);
            let xv = vec4<f32>(obs_buf[obs_base + i], obs_buf[obs_base + i + 1u], obs_buf[obs_base + i + 2u], obs_buf[obs_base + i + 3u]);
            acc = fma(wv, xv, acc);
        }
        let sum = weights[B1_OFF + o] + acc.x + acc.y + acc.z + acc.w;
        h1_buf[h1_base + o] = tanh(sum);
    }

    // Layer 2: h2 = tanh(W2 * h1 + b2) [192 = 48 * 4 unrolled]
    for (var o: u32 = 0u; o < 192u; o = o + 1u) {
        var acc = vec4<f32>(0.0);
        let row = W2_OFF + o * 192u;
        for (var i: u32 = 0u; i < 192u; i = i + 4u) {
            let wv = vec4<f32>(weights[row + i], weights[row + i + 1u], weights[row + i + 2u], weights[row + i + 3u]);
            let hv = vec4<f32>(h1_buf[h1_base + i], h1_buf[h1_base + i + 1u], h1_buf[h1_base + i + 2u], h1_buf[h1_base + i + 3u]);
            acc = fma(wv, hv, acc);
        }
        let sum = weights[B2_OFF + o] + acc.x + acc.y + acc.z + acc.w;
        h2_buf[h2_base + o] = tanh(sum);
    }

    // Actor logits (60) & Critic value (1)
    var logits: array<f32, 60>;
    for (var o: u32 = 0u; o < 60u; o = o + 1u) {
        var acc = vec4<f32>(0.0);
        let row = WA_OFF + o * 192u;
        for (var i: u32 = 0u; i < 192u; i = i + 4u) {
            let wv = vec4<f32>(weights[row + i], weights[row + i + 1u], weights[row + i + 2u], weights[row + i + 3u]);
            let hv = vec4<f32>(h2_buf[h2_base + i], h2_buf[h2_base + i + 1u], h2_buf[h2_base + i + 2u], h2_buf[h2_base + i + 3u]);
            acc = fma(wv, hv, acc);
        }
        logits[o] = weights[BA_OFF + o] + acc.x + acc.y + acc.z + acc.w;
    }

    var vacc = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 192u; i = i + 4u) {
        let wv = vec4<f32>(weights[WC_OFF + i], weights[WC_OFF + i + 1u], weights[WC_OFF + i + 2u], weights[WC_OFF + i + 3u]);
        let hv = vec4<f32>(h2_buf[h2_base + i], h2_buf[h2_base + i + 1u], h2_buf[h2_base + i + 2u], h2_buf[h2_base + i + 3u]);
        vacc = fma(wv, hv, vacc);
    }
    let val = weights[BC_OFF] + vacc.x + vacc.y + vacc.z + vacc.w;

    // Factored softmax across 11 heads: [3, 2, 12, 4, 3, 7, 12, 4, 3, 7, 3]
    let sample_meta = meta_buf[s];
    var head_offsets = array<u32, 11>(0u, 3u, 5u, 17u, 21u, 24u, 31u, 43u, 47u, 50u, 57u);
    var head_sizes = array<u32, 11>(3u, 2u, 12u, 4u, 3u, 7u, 12u, 4u, 3u, 7u, 3u);
    var chosen = array<u32, 11>(
        sample_meta.act_move,
        sample_meta.act_jump,
        sample_meta.act_angle,
        sample_meta.act_range,
        sample_meta.act_power,
        sample_meta.act_mode,
        sample_meta.act_left_angle,
        sample_meta.act_left_range,
        sample_meta.act_left_power,
        sample_meta.act_left_mode,
        sample_meta.act_shape
    );

    var probs: array<f32, 60>;
    var head_ent: array<f32, 11>;
    var new_log_prob: f32 = 0.0;
    var total_ent: f32 = 0.0;

    for (var h: u32 = 0u; h < 11u; h = h + 1u) {
        let off = head_offsets[h];
        let sz = head_sizes[h];
        var max_l: f32 = -1e20;
        for (var j: u32 = 0u; j < sz; j = j + 1u) {
            max_l = max(max_l, logits[off + j]);
        }
        var sum_e: f32 = 0.0;
        for (var j: u32 = 0u; j < sz; j = j + 1u) {
            let e = exp(logits[off + j] - max_l);
            probs[off + j] = e;
            sum_e = sum_e + e;
        }
        let inv_s = 1.0 / max(sum_e, 1e-12);
        var ent_h: f32 = 0.0;
        for (var j: u32 = 0u; j < sz; j = j + 1u) {
            let p = probs[off + j] * inv_s;
            probs[off + j] = p;
            if (p > 1e-8) {
                ent_h = ent_h - p * log(p);
            }
        }
        head_ent[h] = ent_h;
        total_ent = total_ent + ent_h;
        let a = min(chosen[h], sz - 1u);
        new_log_prob = new_log_prob + log(max(probs[off + a], 1e-8));
    }

    let adv = sample_meta.advantage;
    let log_ratio = clamp(new_log_prob - sample_meta.old_log_prob, -10.0, 10.0);
    let ratio = exp(log_ratio);
    let approx_kl = (ratio - 1.0) - log_ratio;
    let surr1 = ratio * adv;
    let surr2 = clamp(ratio, 1.0 - params.clip_eps, 1.0 + params.clip_eps) * adv;
    let pg_loss = -min(surr1, surr2);

    var d_loss_d_logp: f32 = 0.0;
    if ((adv >= 0.0 && ratio <= 1.0 + params.clip_eps) || (adv < 0.0 && ratio >= 1.0 - params.clip_eps)) {
        d_loss_d_logp = -ratio * adv;
    }

    for (var h: u32 = 0u; h < 11u; h = h + 1u) {
        let off = head_offsets[h];
        let sz = head_sizes[h];
        let a = min(chosen[h], sz - 1u);
        let ent_h = head_ent[h];
        for (var j: u32 = 0u; j < sz; j = j + 1u) {
            let one_hot = select(0.0, 1.0, j == a);
            let p = probs[off + j];
            let d_pg = d_loss_d_logp * (one_hot - p);
            let d_ent = params.ent_coef * p * (log(max(p, 1e-8)) + ent_h);
            dlogits_buf[lg_base + off + j] = (d_pg + d_ent) * params.inv_batch;
        }
    }

    let v_err = val - sample_meta.ret_target;
    let v_clipped = sample_meta.old_value + clamp(val - sample_meta.old_value, -params.clip_eps * 2.0, params.clip_eps * 2.0);
    let v_err_clip = v_clipped - sample_meta.ret_target;
    let vf_loss_unclipped = 0.5 * v_err * v_err;
    let vf_loss_clipped = 0.5 * v_err_clip * v_err_clip;
    let vf_loss = max(vf_loss_unclipped, vf_loss_clipped);

    var d_val: f32 = 0.0;
    if (vf_loss_unclipped >= vf_loss_clipped || abs(val - sample_meta.old_value) <= params.clip_eps * 2.0) {
        d_val = params.vf_coef * v_err * params.inv_batch;
    }
    dval_buf[s] = d_val;

    metrics_buf[s * 4u + 0u] = pg_loss;
    metrics_buf[s * 4u + 1u] = vf_loss;
    metrics_buf[s * 4u + 2u] = total_ent;
    metrics_buf[s * 4u + 3u] = approx_kl;

    // Backprop to h2
    for (var i: u32 = 0u; i < 192u; i = i + 1u) {
        var g = weights[WC_OFF + i] * d_val;
        for (var o: u32 = 0u; o < 60u; o = o + 1u) {
            g = fma(weights[WA_OFF + o * 192u + i], dlogits_buf[lg_base + o], g);
        }
        let h2v = h2_buf[h2_base + i];
        dh2_buf[h2_base + i] = g * (1.0 - h2v * h2v);
    }

    // Backprop to h1 (4-wide unrolled)
    for (var i: u32 = 0u; i < 192u; i = i + 1u) {
        var g: f32 = 0.0;
        for (var o: u32 = 0u; o < 192u; o = o + 4u) {
            g = fma(weights[W2_OFF + o * 192u + i], dh2_buf[h2_base + o], g);
            g = fma(weights[W2_OFF + (o + 1u) * 192u + i], dh2_buf[h2_base + o + 1u], g);
            g = fma(weights[W2_OFF + (o + 2u) * 192u + i], dh2_buf[h2_base + o + 2u], g);
            g = fma(weights[W2_OFF + (o + 3u) * 192u + i], dh2_buf[h2_base + o + 3u], g);
        }
        let h1v = h1_buf[h1_base + i];
        dh1_buf[h1_base + i] = g * (1.0 - h1v * h1v);
    }
}

// Pass 2: Parallel Gradient Reduction across the entire minibatch (4x sample-unrolled for ILP)
@compute @workgroup_size(64)
fn reduce_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= 68221u) {
        return;
    }

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    let B = params.batch_size;
    let B4 = (B / 4u) * 4u;

    if (p < B1_OFF) {
        let o = p / 100u;
        let i = p % 100u;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = fma(dh1_buf[s * 192u + o], obs_buf[s * 100u + i], acc0);
            acc1 = fma(dh1_buf[(s + 1u) * 192u + o], obs_buf[(s + 1u) * 100u + i], acc1);
            acc2 = fma(dh1_buf[(s + 2u) * 192u + o], obs_buf[(s + 2u) * 100u + i], acc2);
            acc3 = fma(dh1_buf[(s + 3u) * 192u + o], obs_buf[(s + 3u) * 100u + i], acc3);
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = fma(dh1_buf[s * 192u + o], obs_buf[s * 100u + i], acc0);
        }
    } else if (p < W2_OFF) {
        let o = p - B1_OFF;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = acc0 + dh1_buf[s * 192u + o];
            acc1 = acc1 + dh1_buf[(s + 1u) * 192u + o];
            acc2 = acc2 + dh1_buf[(s + 2u) * 192u + o];
            acc3 = acc3 + dh1_buf[(s + 3u) * 192u + o];
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = acc0 + dh1_buf[s * 192u + o];
        }
    } else if (p < B2_OFF) {
        let local_p = p - W2_OFF;
        let o = local_p / 192u;
        let i = local_p % 192u;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = fma(dh2_buf[s * 192u + o], h1_buf[s * 192u + i], acc0);
            acc1 = fma(dh2_buf[(s + 1u) * 192u + o], h1_buf[(s + 1u) * 192u + i], acc1);
            acc2 = fma(dh2_buf[(s + 2u) * 192u + o], h1_buf[(s + 2u) * 192u + i], acc2);
            acc3 = fma(dh2_buf[(s + 3u) * 192u + o], h1_buf[(s + 3u) * 192u + i], acc3);
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = fma(dh2_buf[s * 192u + o], h1_buf[s * 192u + i], acc0);
        }
    } else if (p < WA_OFF) {
        let o = p - B2_OFF;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = acc0 + dh2_buf[s * 192u + o];
            acc1 = acc1 + dh2_buf[(s + 1u) * 192u + o];
            acc2 = acc2 + dh2_buf[(s + 2u) * 192u + o];
            acc3 = acc3 + dh2_buf[(s + 3u) * 192u + o];
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = acc0 + dh2_buf[s * 192u + o];
        }
    } else if (p < BA_OFF) {
        let local_p = p - WA_OFF;
        let o = local_p / 192u;
        let i = local_p % 192u;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = fma(dlogits_buf[s * 60u + o], h2_buf[s * 192u + i], acc0);
            acc1 = fma(dlogits_buf[(s + 1u) * 60u + o], h2_buf[(s + 1u) * 192u + i], acc1);
            acc2 = fma(dlogits_buf[(s + 2u) * 60u + o], h2_buf[(s + 2u) * 192u + i], acc2);
            acc3 = fma(dlogits_buf[(s + 3u) * 60u + o], h2_buf[(s + 3u) * 192u + i], acc3);
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = fma(dlogits_buf[s * 60u + o], h2_buf[s * 192u + i], acc0);
        }
    } else if (p < WC_OFF) {
        let o = p - BA_OFF;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = acc0 + dlogits_buf[s * 60u + o];
            acc1 = acc1 + dlogits_buf[(s + 1u) * 60u + o];
            acc2 = acc2 + dlogits_buf[(s + 2u) * 60u + o];
            acc3 = acc3 + dlogits_buf[(s + 3u) * 60u + o];
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = acc0 + dlogits_buf[s * 60u + o];
        }
    } else if (p < BC_OFF) {
        let i = p - WC_OFF;
        for (var s: u32 = 0u; s < B4; s = s + 4u) {
            acc0 = fma(dval_buf[s], h2_buf[s * 192u + i], acc0);
            acc1 = fma(dval_buf[s + 1u], h2_buf[(s + 1u) * 192u + i], acc1);
            acc2 = fma(dval_buf[s + 2u], h2_buf[(s + 2u) * 192u + i], acc2);
            acc3 = fma(dval_buf[s + 3u], h2_buf[(s + 3u) * 192u + i], acc3);
        }
        for (var s: u32 = B4; s < B; s = s + 1u) {
            acc0 = fma(dval_buf[s], h2_buf[s * 192u + i], acc0);
        }
    } else {
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc0 = acc0 + dval_buf[s];
        }
    }

    grads_out[p] = (acc0 + acc1) + (acc2 + acc3);
}
"#;


/// Uniform parameters for GPU-resident AdamW weight update shader (eliminates per-minibatch CPU↔GPU stalls!).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdamParams {
    total_params: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    weight_decay: f32,
    grad_clip: f32,
}

const WGSL_ADAM_SHADER: &str = r#"
struct AdamParams {
    total_params: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    weight_decay: f32,
    grad_clip: f32,
};

@group(0) @binding(0) var<uniform> ap: AdamParams;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read> grads: array<f32>;
@group(0) @binding(3) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> adam_v: array<f32>;

@compute @workgroup_size(64)
fn adam_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= ap.total_params) {
        return;
    }
    let g = clamp(grads[p], -ap.grad_clip, ap.grad_clip);
    let m = ap.beta1 * adam_m[p] + (1.0 - ap.beta1) * g;
    let v = ap.beta2 * adam_v[p] + (1.0 - ap.beta2) * g * g;
    adam_m[p] = m;
    adam_v[p] = v;
    let m_hat = m / ap.bc1;
    let v_hat = v / ap.bc2;
    let w = weights[p];
    weights[p] = w - ap.lr * (m_hat / (sqrt(v_hat) + ap.eps) + ap.weight_decay * w);
}
"#;

pub struct GpuPpoEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fwd_pipeline: wgpu::ComputePipeline,
    red_pipeline: wgpu::ComputePipeline,
    adam_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub adapter_name: String,
    pub backend_name: String,
    pub is_integrated: bool,
    max_batch: usize,
    // Reusable GPU buffers
    params_buf: wgpu::Buffer,
    obs_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _h1_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _h2_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _dh1_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _dh2_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _dlogits_buf: wgpu::Buffer,
    #[allow(dead_code)]
    _dval_buf: wgpu::Buffer,
    metrics_buf: wgpu::Buffer,
    grads_buf: wgpu::Buffer,
    grads_staging: wgpu::Buffer,
    metrics_staging: wgpu::Buffer,
    adam_params_buf: wgpu::Buffer,
    adam_m_buf: wgpu::Buffer,
    adam_v_buf: wgpu::Buffer,
    weights_staging: wgpu::Buffer,
    adam_m_staging: wgpu::Buffer,
    adam_v_staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    adam_bind_group: wgpu::BindGroup,
}

impl GpuPpoEngine {
    /// Try to initialize a hardware GPU compute engine via `wgpu` (Vulkan / Metal / DX12).
    pub fn try_new(max_batch: usize) -> Result<Self, String> {
        pollster::block_on(Self::try_new_async(max_batch))
    }

    async fn try_new_async(max_batch: usize) -> Result<Self, String> {
        let max_batch = max_batch.max(64);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No hardware GPU adapter found (Vulkan/Metal/DX12)".to_string())?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!("Only software adapter '{}' found; skipping GPU", info.name));
        }

        let adapter_limits = adapter.limits();
        const REQUIRED_STORAGE_BUFFERS: u32 = 11;
        if adapter_limits.max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS {
            return Err(format!(
                "GPU adapter '{}' only supports {} storage buffers per shader stage (need {})",
                info.name,
                adapter_limits.max_storage_buffers_per_shader_stage,
                REQUIRED_STORAGE_BUFFERS
            ));
        }
        let mut required_limits = wgpu::Limits::downlevel_defaults();
        required_limits.max_storage_buffers_per_shader_stage = REQUIRED_STORAGE_BUFFERS;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("ElementaRL GPU PPO Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to open GPU device: {}", e))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PPO Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SHADER.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PPO BGL"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(9, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(10, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(11, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("PPO Pipeline Layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let fwd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("PPO Forward+Backprop Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: "forward_and_backprop",
            compilation_options: Default::default(),
            cache: None,
        });

        let red_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("PPO Gradient Reduce Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: "reduce_gradients",
            compilation_options: Default::default(),
            cache: None,
        });

        let adam_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU-Resident AdamW Shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ADAM_SHADER.into()),
        });
        let adam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AdamW BGL"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let adam_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("AdamW Layout"),
            bind_group_layouts: &[&adam_bgl],
            push_constant_ranges: &[],
        });
        let adam_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GPU-Resident AdamW Pipeline"),
            layout: Some(&adam_layout),
            module: &adam_shader,
            entry_point: "adam_update",
            compilation_options: Default::default(),
            cache: None,
        });

        let mk_buf = |label: &str, bytes: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };

        let rw_stor = wgpu::BufferUsages::STORAGE;
        let ro_stor = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let params_buf = mk_buf("params", std::mem::size_of::<PpoParams>(), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let obs_buf = mk_buf("obs", max_batch * NET_IN * 4, ro_stor);
        let meta_buf = mk_buf("meta", max_batch * std::mem::size_of::<GpuSampleMeta>(), ro_stor);
        let weights_buf = mk_buf("weights", TOTAL_PARAMS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let h1_buf = mk_buf("h1", max_batch * HIDDEN_1 * 4, rw_stor);
        let h2_buf = mk_buf("h2", max_batch * HIDDEN_2 * 4, rw_stor);
        let dh1_buf = mk_buf("dh1", max_batch * HIDDEN_1 * 4, rw_stor);
        let dh2_buf = mk_buf("dh2", max_batch * HIDDEN_2 * 4, rw_stor);
        let dlogits_buf = mk_buf("dlogits", max_batch * TOTAL_LOGITS * 4, rw_stor);
        let dval_buf = mk_buf("dval", max_batch * 4, rw_stor);
        let metrics_buf = mk_buf("metrics", max_batch * 4 * 4, rw_stor | wgpu::BufferUsages::COPY_SRC);
        let grads_buf = mk_buf("grads", TOTAL_PARAMS * 4, rw_stor | wgpu::BufferUsages::COPY_SRC);

        let grads_staging = mk_buf("grads_staging", TOTAL_PARAMS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let metrics_staging = mk_buf("metrics_staging", max_batch * 4 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let adam_params_buf = mk_buf("adam_params", std::mem::size_of::<AdamParams>(), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let adam_m_buf = mk_buf("adam_m", TOTAL_PARAMS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let adam_v_buf = mk_buf("adam_v", TOTAL_PARAMS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let weights_staging = mk_buf("weights_staging", TOTAL_PARAMS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let adam_m_staging = mk_buf("adam_m_staging", TOTAL_PARAMS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let adam_v_staging = mk_buf("adam_v_staging", TOTAL_PARAMS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

        let adam_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("AdamW BindGroup"),
            layout: &adam_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: adam_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: grads_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: adam_m_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: adam_v_buf.as_entire_binding() },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("PPO BindGroup"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: obs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: h1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: h2_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dh1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: dh2_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: dlogits_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: dval_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: metrics_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: grads_buf.as_entire_binding() },
            ],
        });

        Ok(Self {
            device,
            queue,
            fwd_pipeline,
            red_pipeline,
            adam_pipeline,
            bgl,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            is_integrated: info.device_type == wgpu::DeviceType::IntegratedGpu,
            max_batch,
            params_buf,
            obs_buf,
            meta_buf,
            weights_buf,
            _h1_buf: h1_buf,
            _h2_buf: h2_buf,
            _dh1_buf: dh1_buf,
            _dh2_buf: dh2_buf,
            _dlogits_buf: dlogits_buf,
            _dval_buf: dval_buf,
            metrics_buf,
            grads_buf,
            grads_staging,
            metrics_staging,
            adam_params_buf,
            adam_m_buf,
            adam_v_buf,
            weights_staging,
            adam_m_staging,
            adam_v_staging,
            bind_group,
            adam_bind_group,
        })
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Execute one PPO minibatch forward + loss + backprop + gradient reduction on the GPU.
    /// Returns `(sum_pg_loss, sum_vf_loss, sum_entropy, sum_approx_kl)` and writes exact gradients into `grads`.

    /// GPU-RESIDENT MULTI-EPOCH PPO + ADAMW (v0.15.0):
    /// Uploads weights & Adam state ONCE, executes ALL minibatches across ALL epochs directly in VRAM
    /// via `forward_and_backprop -> reduce_gradients -> adam_update` with ZERO intermediate CPU↔GPU stalls,
    /// and performs ONE single `map_async` readback at the end!
    #[allow(clippy::too_many_arguments)]
    pub fn run_ppo_resident(
        &self,
        net: &mut ActorCriticNet,
        adam: &mut AdamState,
        transitions: &[Transition],
        minibatches: &[Vec<usize>],
        cfg: &PpoConfig,
        lr: f32,
        ent_coef: f32,
    ) -> (f32, f32, f32, f32, usize) {
        if minibatches.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0);
        }
        GPU_HOST_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let GpuHostScratch {
                weights: weights_flat,
                m: m_flat,
                v: v_flat,
                obs: obs_flat,
                metas,
            } = &mut *sc;

            pack_weights_into(net, weights_flat);
            pack_adam_into(adam, m_flat, v_flat);
            self.queue.write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(weights_flat));
            self.queue.write_buffer(&self.adam_m_buf, 0, bytemuck::cast_slice(m_flat));
            self.queue.write_buffer(&self.adam_v_buf, 0, bytemuck::cast_slice(v_flat));

            let mut last_b = 0usize;
            let mut total_samples = 0usize;

            for chunk in minibatches {
                let b = chunk.len().min(self.max_batch);
                if b == 0 { continue; }
                last_b = b;
                total_samples += b;
                obs_flat.clear();
                metas.clear();
                for &idx in &chunk[..b] {
                    let tr = &transitions[idx];
                    obs_flat.extend_from_slice(&tr.obs);
                    metas.push(GpuSampleMeta {
                        act_move: tr.action.move_dir as u32,
                        act_jump: tr.action.jump as u32,
                        act_angle: tr.action.cursor_angle as u32,
                        act_range: tr.action.cursor_range as u32,
                        act_power: tr.action.cursor_power as u32,
                        act_mode: tr.action.bend_mode as u32,
                        act_left_angle: tr.action.left_angle as u32,
                        act_left_range: tr.action.left_range as u32,
                        act_left_power: tr.action.left_power as u32,
                        act_left_mode: tr.action.left_mode as u32,
                        act_shape: tr.action.shape_mode as u32,
                        _pad_shape: 0,
                        old_log_prob: tr.old_log_prob,
                        advantage: tr.advantage,
                        ret_target: tr.ret_target,
                        old_value: tr.value,
                    });
                }
                adam.step += 1;
                let t = adam.step as f32;
                let beta1 = 0.9f32;
                let beta2 = 0.999f32;
                let params = PpoParams {
                    batch_size: b as u32,
                    obs_dim: NET_IN as u32,
                    h1_dim: HIDDEN_1 as u32,
                    h2_dim: HIDDEN_2 as u32,
                    logits_dim: TOTAL_LOGITS as u32,
                    _pad0: 0, _pad1: 0, _pad2: 0,
                    clip_eps: cfg.clip_eps,
                    vf_coef: cfg.vf_coef,
                    ent_coef,
                    inv_batch: 1.0 / b as f32,
                };
                let ap = AdamParams {
                    total_params: TOTAL_PARAMS as u32,
                    _pad0: 0, _pad1: 0, _pad2: 0,
                    lr,
                    beta1,
                    beta2,
                    eps: 1e-5,
                    bc1: 1.0 - beta1.powf(t),
                    bc2: 1.0 - beta2.powf(t),
                    weight_decay: 1e-4,
                    grad_clip: cfg.max_grad_norm.max(0.5),
                };
                self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
                self.queue.write_buffer(&self.adam_params_buf, 0, bytemuck::bytes_of(&ap));
                self.queue.write_buffer(&self.obs_buf, 0, bytemuck::cast_slice(obs_flat));
                self.queue.write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(metas));

                let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GPU-Resident PPO Step"),
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("GPU-Resident PPO+Adam Pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_bind_group(0, &self.bind_group, &[]);
                    cpass.set_pipeline(&self.fwd_pipeline);
                    cpass.dispatch_workgroups((b as u32).div_ceil(64), 1, 1);
                    cpass.set_pipeline(&self.red_pipeline);
                    cpass.dispatch_workgroups((TOTAL_PARAMS as u32).div_ceil(64), 1, 1);
                    cpass.set_bind_group(0, &self.adam_bind_group, &[]);
                    cpass.set_pipeline(&self.adam_pipeline);
                    cpass.dispatch_workgroups((TOTAL_PARAMS as u32).div_ceil(64), 1, 1);
                }
                self.queue.submit(Some(encoder.finish()));
            }

            // ONE single readback at the end of ALL PPO epochs!
            let p_bytes = (TOTAL_PARAMS * 4) as u64;
            let m_bytes = (last_b.max(1) * 4 * 4) as u64;
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GPU-Resident Readback"),
            });
            enc.copy_buffer_to_buffer(&self.weights_buf, 0, &self.weights_staging, 0, p_bytes);
            enc.copy_buffer_to_buffer(&self.adam_m_buf, 0, &self.adam_m_staging, 0, p_bytes);
            enc.copy_buffer_to_buffer(&self.adam_v_buf, 0, &self.adam_v_staging, 0, p_bytes);
            enc.copy_buffer_to_buffer(&self.metrics_buf, 0, &self.metrics_staging, 0, m_bytes);
            self.queue.submit(Some(enc.finish()));

            let ws = self.weights_staging.slice(0..p_bytes);
            let ms = self.adam_m_staging.slice(0..p_bytes);
            let vs = self.adam_v_staging.slice(0..p_bytes);
            let mets = self.metrics_staging.slice(0..m_bytes);
            let (tx1, rx1) = std::sync::mpsc::channel();
            let (tx2, rx2) = std::sync::mpsc::channel();
            let (tx3, rx3) = std::sync::mpsc::channel();
            let (tx4, rx4) = std::sync::mpsc::channel();
            ws.map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
            ms.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
            vs.map_async(wgpu::MapMode::Read, move |r| { let _ = tx3.send(r); });
            mets.map_async(wgpu::MapMode::Read, move |r| { let _ = tx4.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            let _ = rx1.recv();
            let _ = rx2.recv();
            let _ = rx3.recv();
            let _ = rx4.recv();

            {
                let wv = ws.get_mapped_range();
                unpack_weights(bytemuck::cast_slice(&wv), net);
            }
            self.weights_staging.unmap();
            {
                let mv = ms.get_mapped_range();
                let vv = vs.get_mapped_range();
                unpack_adam(bytemuck::cast_slice(&mv), bytemuck::cast_slice(&vv), adam);
            }
            self.adam_m_staging.unmap();
            self.adam_v_staging.unmap();

            let (mut sum_pg, mut sum_vf, mut sum_ent, mut sum_kl) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            {
                let met_v = mets.get_mapped_range();
                let mf: &[f32] = bytemuck::cast_slice(&met_v);
                for s in 0..last_b {
                    sum_pg += mf[s * 4];
                    sum_vf += mf[s * 4 + 1];
                    sum_ent += mf[s * 4 + 2];
                    sum_kl += mf[s * 4 + 3];
                }
            }
            self.metrics_staging.unmap();
            let _ = total_samples;
            (sum_pg, sum_vf, sum_ent, sum_kl, last_b.max(1))
        })
    }

    pub fn compute_minibatch_grads(
        &self,
        net: &ActorCriticNet,
        transitions: &[Transition],
        indices: &[usize],
        cfg: &PpoConfig,
        ent_coef: f32,
        grads: &mut NetGrads,
    ) -> (f32, f32, f32, f32) {
        let b = indices.len().min(self.max_batch);
        if b == 0 {
            return (0.0, 0.0, 0.0, 0.0);
        }

        GPU_HOST_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let GpuHostScratch {
                weights: weights_flat,
                obs: obs_flat,
                metas,
                ..
            } = &mut *sc;

            obs_flat.clear();
            metas.clear();
            for &idx in &indices[..b] {
                let tr = &transitions[idx];
                obs_flat.extend_from_slice(&tr.obs);
                metas.push(GpuSampleMeta {
                    act_move: tr.action.move_dir as u32,
                    act_jump: tr.action.jump as u32,
                    act_angle: tr.action.cursor_angle as u32,
                    act_range: tr.action.cursor_range as u32,
                    act_power: tr.action.cursor_power as u32,
                    act_mode: tr.action.bend_mode as u32,
                    act_left_angle: tr.action.left_angle as u32,
                    act_left_range: tr.action.left_range as u32,
                    act_left_power: tr.action.left_power as u32,
                    act_left_mode: tr.action.left_mode as u32,
                    act_shape: tr.action.shape_mode as u32,
                    _pad_shape: 0,
                    old_log_prob: tr.old_log_prob,
                    advantage: tr.advantage,
                    ret_target: tr.ret_target,
                    old_value: tr.value,
                });
            }

            pack_weights_into(net, weights_flat);
            let params = PpoParams {
                batch_size: b as u32,
                obs_dim: NET_IN as u32,
                h1_dim: HIDDEN_1 as u32,
                h2_dim: HIDDEN_2 as u32,
                logits_dim: TOTAL_LOGITS as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                clip_eps: cfg.clip_eps,
                vf_coef: cfg.vf_coef,
                ent_coef,
                inv_batch: 1.0 / b as f32,
            };

            self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
            self.queue.write_buffer(&self.obs_buf, 0, bytemuck::cast_slice(obs_flat));
            self.queue.write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(metas));
            self.queue.write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(weights_flat));

            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("PPO GPU Minibatch Encoder"),
            });

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("PPO Compute Pass"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, &self.bind_group, &[]);
                cpass.set_pipeline(&self.fwd_pipeline);
                cpass.dispatch_workgroups((b as u32).div_ceil(64), 1, 1);

                cpass.set_pipeline(&self.red_pipeline);
                cpass.dispatch_workgroups((TOTAL_PARAMS as u32).div_ceil(64), 1, 1);
            }

            let grad_bytes = (TOTAL_PARAMS * 4) as u64;
            let metric_bytes = (b * 4 * 4) as u64;
            encoder.copy_buffer_to_buffer(&self.grads_buf, 0, &self.grads_staging, 0, grad_bytes);
            encoder.copy_buffer_to_buffer(&self.metrics_buf, 0, &self.metrics_staging, 0, metric_bytes);

            self.queue.submit(Some(encoder.finish()));

            let g_slice = self.grads_staging.slice(0..grad_bytes);
            let m_slice = self.metrics_staging.slice(0..metric_bytes);

            let (tx1, rx1) = std::sync::mpsc::channel();
            let (tx2, rx2) = std::sync::mpsc::channel();
            g_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
            m_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });

            self.device.poll(wgpu::Maintain::Wait);
            let _ = rx1.recv();
            let _ = rx2.recv();

            {
                let g_view = g_slice.get_mapped_range();
                let g_floats: &[f32] = bytemuck::cast_slice(&g_view);
                unpack_grads(g_floats, grads);
            }
            self.grads_staging.unmap();

            let (mut sum_pg, mut sum_vf, mut sum_ent, mut sum_kl) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            {
                let m_view = m_slice.get_mapped_range();
                let m_floats: &[f32] = bytemuck::cast_slice(&m_view);
                for s in 0..b {
                    sum_pg += m_floats[s * 4];
                    sum_vf += m_floats[s * 4 + 1];
                    sum_ent += m_floats[s * 4 + 2];
                    sum_kl += m_floats[s * 4 + 3];
                }
            }
            self.metrics_staging.unmap();

            let _ = &self.bgl;
            (sum_pg, sum_vf, sum_ent, sum_kl)
        })
    }
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pack_weights_into(net: &ActorCriticNet, out: &mut Vec<f32>) {
    out.clear();
    out.extend_from_slice(&net.fc1.w);
    out.extend_from_slice(&net.fc1.b);
    out.extend_from_slice(&net.fc2.w);
    out.extend_from_slice(&net.fc2.b);
    out.extend_from_slice(&net.actor.w);
    out.extend_from_slice(&net.actor.b);
    out.extend_from_slice(&net.critic.w);
    out.extend_from_slice(&net.critic.b);
    debug_assert_eq!(out.len(), TOTAL_PARAMS);
}

fn unpack_grads(flat: &[f32], grads: &mut NetGrads) {
    grads.fc1.dw.copy_from_slice(&flat[W1_OFFSET..W1_OFFSET + W1_LEN]);
    grads.fc1.db.copy_from_slice(&flat[B1_OFFSET..B1_OFFSET + B1_LEN]);
    grads.fc2.dw.copy_from_slice(&flat[W2_OFFSET..W2_OFFSET + W2_LEN]);
    grads.fc2.db.copy_from_slice(&flat[B2_OFFSET..B2_OFFSET + B2_LEN]);
    grads.actor.dw.copy_from_slice(&flat[WA_OFFSET..WA_OFFSET + WA_LEN]);
    grads.actor.db.copy_from_slice(&flat[BA_OFFSET..BA_OFFSET + BA_LEN]);
    grads.critic.dw.copy_from_slice(&flat[WC_OFFSET..WC_OFFSET + WC_LEN]);
    grads.critic.db.copy_from_slice(&flat[BC_OFFSET..BC_OFFSET + BC_LEN]);
}

fn unpack_weights(flat: &[f32], net: &mut ActorCriticNet) {
    net.fc1.w.copy_from_slice(&flat[W1_OFFSET..W1_OFFSET + W1_LEN]);
    net.fc1.b.copy_from_slice(&flat[B1_OFFSET..B1_OFFSET + B1_LEN]);
    net.fc2.w.copy_from_slice(&flat[W2_OFFSET..W2_OFFSET + W2_LEN]);
    net.fc2.b.copy_from_slice(&flat[B2_OFFSET..B2_OFFSET + B2_LEN]);
    net.actor.w.copy_from_slice(&flat[WA_OFFSET..WA_OFFSET + WA_LEN]);
    net.actor.b.copy_from_slice(&flat[BA_OFFSET..BA_OFFSET + BA_LEN]);
    net.critic.w.copy_from_slice(&flat[WC_OFFSET..WC_OFFSET + WC_LEN]);
    net.critic.b.copy_from_slice(&flat[BC_OFFSET..BC_OFFSET + BC_LEN]);
}

fn pack_adam_into(adam: &AdamState, m: &mut Vec<f32>, v: &mut Vec<f32>) {
    m.clear();
    v.clear();
    for (lm, lv) in [
        (&adam.fc1.mw, &adam.fc1.vw), (&adam.fc1.mb, &adam.fc1.vb),
        (&adam.fc2.mw, &adam.fc2.vw), (&adam.fc2.mb, &adam.fc2.vb),
        (&adam.actor.mw, &adam.actor.vw), (&adam.actor.mb, &adam.actor.vb),
        (&adam.critic.mw, &adam.critic.vw), (&adam.critic.mb, &adam.critic.vb),
    ] {
        m.extend_from_slice(lm);
        v.extend_from_slice(lv);
    }
}

fn unpack_adam(m: &[f32], v: &[f32], adam: &mut AdamState) {
    adam.fc1.mw.copy_from_slice(&m[W1_OFFSET..W1_OFFSET + W1_LEN]);
    adam.fc1.mb.copy_from_slice(&m[B1_OFFSET..B1_OFFSET + B1_LEN]);
    adam.fc2.mw.copy_from_slice(&m[W2_OFFSET..W2_OFFSET + W2_LEN]);
    adam.fc2.mb.copy_from_slice(&m[B2_OFFSET..B2_OFFSET + B2_LEN]);
    adam.actor.mw.copy_from_slice(&m[WA_OFFSET..WA_OFFSET + WA_LEN]);
    adam.actor.mb.copy_from_slice(&m[BA_OFFSET..BA_OFFSET + BA_LEN]);
    adam.critic.mw.copy_from_slice(&m[WC_OFFSET..WC_OFFSET + WC_LEN]);
    adam.critic.mb.copy_from_slice(&m[BC_OFFSET..BC_OFFSET + BC_LEN]);

    adam.fc1.vw.copy_from_slice(&v[W1_OFFSET..W1_OFFSET + W1_LEN]);
    adam.fc1.vb.copy_from_slice(&v[B1_OFFSET..B1_OFFSET + B1_LEN]);
    adam.fc2.vw.copy_from_slice(&v[W2_OFFSET..W2_OFFSET + W2_LEN]);
    adam.fc2.vb.copy_from_slice(&v[B2_OFFSET..B2_OFFSET + B2_LEN]);
    adam.actor.vw.copy_from_slice(&v[WA_OFFSET..WA_OFFSET + WA_LEN]);
    adam.actor.vb.copy_from_slice(&v[BA_OFFSET..BA_OFFSET + BA_LEN]);
    adam.critic.vw.copy_from_slice(&v[WC_OFFSET..WC_OFFSET + WC_LEN]);
    adam.critic.vb.copy_from_slice(&v[BC_OFFSET..BC_OFFSET + BC_LEN]);
}
