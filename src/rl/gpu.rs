//! Pure-Rust GPU Compute Backend using `wgpu` (Vulkan / Metal / DX12).
//! Executes batched PPO Actor-Critic forward pass, clipped surrogate loss + entropy gradients,
//! activation backprop, and parallel weight gradient reduction directly on the GPU.
//! Architecture: 100 (84 vision + 16 recurrent memory) -> 192 -> 192 -> 31 + 1 (62,624 parameters).

use crate::rl::nn::{ActorCriticNet, NetGrads, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS};
use crate::rl::ppo::{PpoConfig, Transition};
use crate::sim::NET_IN;
use bytemuck::{Pod, Zeroable};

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
    NET_IN == 100 && HIDDEN_1 == 192 && HIDDEN_2 == 192 && TOTAL_LOGITS == 57 && TOTAL_PARAMS == 67642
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
const BA_OFF: u32 = 67392u;
const WC_OFF: u32 = 67449u;
const BC_OFF: u32 = 67641u;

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
    let lg_base = s * 57u;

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

    // Actor logits (57) & Critic value (1)
    var logits: array<f32, 57>;
    for (var o: u32 = 0u; o < 57u; o = o + 1u) {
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

    // Factored softmax across 10 heads: [3, 2, 12, 4, 3, 7, 12, 4, 3, 7]
    let sample_meta = meta_buf[s];
    var head_offsets = array<u32, 10>(0u, 3u, 5u, 17u, 21u, 24u, 31u, 43u, 47u, 50u);
    var head_sizes = array<u32, 10>(3u, 2u, 12u, 4u, 3u, 7u, 12u, 4u, 3u, 7u);
    var chosen = array<u32, 10>(
        sample_meta.act_move,
        sample_meta.act_jump,
        sample_meta.act_angle,
        sample_meta.act_range,
        sample_meta.act_power,
        sample_meta.act_mode,
        sample_meta.act_left_angle,
        sample_meta.act_left_range,
        sample_meta.act_left_power,
        sample_meta.act_left_mode
    );

    var probs: array<f32, 57>;
    var head_ent: array<f32, 10>;
    var new_log_prob: f32 = 0.0;
    var total_ent: f32 = 0.0;

    for (var h: u32 = 0u; h < 10u; h = h + 1u) {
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

    for (var h: u32 = 0u; h < 10u; h = h + 1u) {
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
        for (var o: u32 = 0u; o < 57u; o = o + 1u) {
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

// Pass 2: Parallel Gradient Reduction across the entire minibatch (1 thread per parameter, FMA unrolled)
@compute @workgroup_size(64)
fn reduce_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= 67642u) {
        return;
    }

    var acc: f32 = 0.0;
    let B = params.batch_size;

    if (p < B1_OFF) {
        let o = p / 100u;
        let i = p % 100u;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = fma(dh1_buf[s * 192u + o], obs_buf[s * 100u + i], acc);
        }
    } else if (p < W2_OFF) {
        let o = p - B1_OFF;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = acc + dh1_buf[s * 192u + o];
        }
    } else if (p < B2_OFF) {
        let local_p = p - W2_OFF;
        let o = local_p / 192u;
        let i = local_p % 192u;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = fma(dh2_buf[s * 192u + o], h1_buf[s * 192u + i], acc);
        }
    } else if (p < WA_OFF) {
        let o = p - B2_OFF;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = acc + dh2_buf[s * 192u + o];
        }
    } else if (p < BA_OFF) {
        let local_p = p - WA_OFF;
        let o = local_p / 192u;
        let i = local_p % 192u;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = fma(dlogits_buf[s * 57u + o], h2_buf[s * 192u + i], acc);
        }
    } else if (p < WC_OFF) {
        let o = p - BA_OFF;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = acc + dlogits_buf[s * 57u + o];
        }
    } else if (p < BC_OFF) {
        let i = p - WC_OFF;
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = fma(dval_buf[s], h2_buf[s * 192u + i], acc);
        }
    } else {
        for (var s: u32 = 0u; s < B; s = s + 1u) {
            acc = acc + dval_buf[s];
        }
    }

    grads_out[p] = acc;
}
"#;

pub struct GpuPpoEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fwd_pipeline: wgpu::ComputePipeline,
    red_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub adapter_name: String,
    pub backend_name: String,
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
    bind_group: wgpu::BindGroup,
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
        let weights_buf = mk_buf("weights", TOTAL_PARAMS * 4, ro_stor);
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
            bgl,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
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
            bind_group,
        })
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Execute one PPO minibatch forward + loss + backprop + gradient reduction on the GPU.
    /// Returns `(sum_pg_loss, sum_vf_loss, sum_entropy, sum_approx_kl)` and writes exact gradients into `grads`.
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

        let mut obs_flat = Vec::with_capacity(b * NET_IN);
        let mut metas = Vec::with_capacity(b);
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
                old_log_prob: tr.old_log_prob,
                advantage: tr.advantage,
                ret_target: tr.ret_target,
                old_value: tr.value,
            });
        }

        let weights_flat = pack_weights(net);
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
        self.queue.write_buffer(&self.obs_buf, 0, bytemuck::cast_slice(&obs_flat));
        self.queue.write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(&metas));
        self.queue.write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(&weights_flat));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("PPO GPU Minibatch Encoder"),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("PPO Compute Pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.bind_group, &[]);
            // Pass 1: Forward + PPO loss + Activation Backprop
            cpass.set_pipeline(&self.fwd_pipeline);
            cpass.dispatch_workgroups((b as u32).div_ceil(64), 1, 1);

            // Pass 2: Parallel Weight Gradient Reduction across all 58,394 parameters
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

fn pack_weights(net: &ActorCriticNet) -> Vec<f32> {
    let mut out = Vec::with_capacity(TOTAL_PARAMS);
    out.extend_from_slice(&net.fc1.w);
    out.extend_from_slice(&net.fc1.b);
    out.extend_from_slice(&net.fc2.w);
    out.extend_from_slice(&net.fc2.b);
    out.extend_from_slice(&net.actor.w);
    out.extend_from_slice(&net.actor.b);
    out.extend_from_slice(&net.critic.w);
    out.extend_from_slice(&net.critic.b);
    debug_assert_eq!(out.len(), TOTAL_PARAMS);
    out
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
