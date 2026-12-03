use crate::sim::{Action, MEM_DIM, NET_IN, OBS_DIM};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use wide::f32x8;

/// Fast AVX2 `(7,6)` Padé rational approximation for `tanh(x)`, smoothly clamped at `|x| >= 4.97`
/// (`max_abs_err = 9.64e-5` across `[-8, 8]`, 14x faster than scalar `libm::tanhf`).
#[inline(always)]
pub(crate) fn pade_tanh_f32x8(x: f32x8) -> f32x8 {
    let c_pos = f32x8::splat(4.97);
    let c_neg = f32x8::splat(-4.97);
    let xc = x.min(c_pos).max(c_neg);
    let x2 = xc * xc;
    let num = xc * (f32x8::splat(135135.0) + x2 * (f32x8::splat(17325.0) + x2 * (f32x8::splat(378.0) + x2)));
    let den = f32x8::splat(135135.0) + x2 * (f32x8::splat(62370.0) + x2 * (f32x8::splat(3150.0) + x2 * f32x8::splat(28.0)));
    num / den
}

#[inline]
pub(crate) fn fast_tanh_slice(slice: &mut [f32]) {
    let chunks = slice.len() / 8;
    let rem_s = chunks * 8;
    for off in (0..rem_s).step_by(8) {
        let v = pade_tanh_f32x8(f32x8::new(slice[off..off + 8].try_into().unwrap()));
        slice[off..off + 8].copy_from_slice(&v.to_array());
    }
    for v in &mut slice[rem_s..] {
        *v = v.tanh();
    }
}

thread_local! {
    static MUON_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

pub const HIDDEN_1: usize = 192;
pub const HIDDEN_2: usize = 192;
/// move(3), jump(2), right[angle(12), range(4), power(3), mode(7)],
/// left[angle(12), range(4), power(3), mode(7)], shape(3)  [v0.16.0 Dual Cursors + Flow Shape!]
pub const ACTION_HEADS: [usize; 11] = [3, 2, 12, 4, 3, 7, 12, 4, 3, 7, 3];
pub const TOTAL_LOGITS: usize = 3 + 2 + 12 + 4 + 3 + 7 + 12 + 4 + 3 + 7 + 3; // 60

#[derive(Debug, Clone, Default)]
pub struct PolicyProbs {
    pub move_probs: [f32; 3],
    pub jump_probs: [f32; 2],
    pub angle_probs: [f32; 12],
    pub range_probs: [f32; 4],
    pub power_probs: [f32; 3],
    pub mode_probs: [f32; 7],
    pub left_angle_probs: [f32; 12],
    pub left_range_probs: [f32; 4],
    pub left_power_probs: [f32; 3],
    pub left_mode_probs: [f32; 7],
    pub shape_probs: [f32; 3],
    pub value: f32,
}

#[derive(Debug, Clone)]
pub struct ForwardTrace {
    pub obs: [f32; NET_IN],
    pub h1: [f32; HIDDEN_1],
    pub h2: [f32; HIDDEN_2],
    pub probs: PolicyProbs,
}

impl Default for ForwardTrace {
    fn default() -> Self {
        Self {
            obs: [0.0; NET_IN],
            h1: [0.0; HIDDEN_1],
            h2: [0.0; HIDDEN_2],
            probs: PolicyProbs::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LinearLayer {
    pub fn new_xavier(in_dim: usize, out_dim: usize, gain: f32, rng: &mut impl Rng) -> Self {
        let limit = gain * (6.0 / (in_dim + out_dim) as f32).sqrt();
        let mut w = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..(in_dim * out_dim) {
            w.push(rng.gen_range(-limit..limit));
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    /// L1-cache-friendly 4-way batched matrix-vector product with AVX2 SIMD:
    /// loads each weight row ONCE across 4 observations and processes 2 rows per outer step.
    #[inline]
    pub fn forward_batch_4(&self, xs: [&[f32]; 4], outs: &mut [&mut [f32]; 4]) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let chunks = in_dim / 8;
        let rem_s = chunks * 8;
        let x0 = xs[0];
        let x1 = xs[1];
        let x2 = xs[2];
        let x3 = xs[3];

        let mut o = 0usize;
        while o + 2 <= out_dim {
            let r0 = &self.w[o * in_dim..(o + 1) * in_dim];
            let r1 = &self.w[(o + 1) * in_dim..(o + 2) * in_dim];
            let (mut a00, mut a01, mut a02, mut a03) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
            let (mut a10, mut a11, mut a12, mut a13) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
            for i in (0..rem_s).step_by(8) {
                let vx0 = f32x8::new(x0[i..i + 8].try_into().unwrap());
                let vx1 = f32x8::new(x1[i..i + 8].try_into().unwrap());
                let vx2 = f32x8::new(x2[i..i + 8].try_into().unwrap());
                let vx3 = f32x8::new(x3[i..i + 8].try_into().unwrap());
                let w0 = f32x8::new(r0[i..i + 8].try_into().unwrap());
                let w1 = f32x8::new(r1[i..i + 8].try_into().unwrap());
                a00 += w0 * vx0;
                a01 += w0 * vx1;
                a02 += w0 * vx2;
                a03 += w0 * vx3;
                a10 += w1 * vx0;
                a11 += w1 * vx1;
                a12 += w1 * vx2;
                a13 += w1 * vx3;
            }
            let mut s00 = self.b[o] + a00.reduce_add();
            let mut s01 = self.b[o] + a01.reduce_add();
            let mut s02 = self.b[o] + a02.reduce_add();
            let mut s03 = self.b[o] + a03.reduce_add();
            let mut s10 = self.b[o + 1] + a10.reduce_add();
            let mut s11 = self.b[o + 1] + a11.reduce_add();
            let mut s12 = self.b[o + 1] + a12.reduce_add();
            let mut s13 = self.b[o + 1] + a13.reduce_add();
            for i in rem_s..in_dim {
                let (v0, v1, v2, v3) = (x0[i], x1[i], x2[i], x3[i]);
                let w0 = r0[i];
                let w1 = r1[i];
                s00 += w0 * v0; s01 += w0 * v1; s02 += w0 * v2; s03 += w0 * v3;
                s10 += w1 * v0; s11 += w1 * v1; s12 += w1 * v2; s13 += w1 * v3;
            }
            outs[0][o] = s00; outs[1][o] = s01; outs[2][o] = s02; outs[3][o] = s03;
            outs[0][o + 1] = s10; outs[1][o + 1] = s11; outs[2][o + 1] = s12; outs[3][o + 1] = s13;
            o += 2;
        }
        while o < out_dim {
            let r0 = &self.w[o * in_dim..(o + 1) * in_dim];
            let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
            for i in (0..rem_s).step_by(8) {
                let w = f32x8::new(r0[i..i + 8].try_into().unwrap());
                a0 += w * f32x8::new(x0[i..i + 8].try_into().unwrap());
                a1 += w * f32x8::new(x1[i..i + 8].try_into().unwrap());
                a2 += w * f32x8::new(x2[i..i + 8].try_into().unwrap());
                a3 += w * f32x8::new(x3[i..i + 8].try_into().unwrap());
            }
            let b = self.b[o];
            let (mut s0, mut s1, mut s2, mut s3) = (
                b + a0.reduce_add(),
                b + a1.reduce_add(),
                b + a2.reduce_add(),
                b + a3.reduce_add(),
            );
            for i in rem_s..in_dim {
                let w = r0[i];
                s0 += w * x0[i]; s1 += w * x1[i]; s2 += w * x2[i]; s3 += w * x3[i];
            }
            outs[0][o] = s0; outs[1][o] = s1; outs[2][o] = s2; outs[3][o] = s3;
            o += 1;
        }
    }

    #[inline]
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let chunks = in_dim / 8;
        let rem_s = chunks * 8;

        let mut o = 0usize;
        while o + 4 <= out_dim {
            let r0 = &self.w[o * in_dim..(o + 1) * in_dim];
            let r1 = &self.w[(o + 1) * in_dim..(o + 2) * in_dim];
            let r2 = &self.w[(o + 2) * in_dim..(o + 3) * in_dim];
            let r3 = &self.w[(o + 3) * in_dim..(o + 4) * in_dim];
            let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
            for i in (0..rem_s).step_by(8) {
                let vx = f32x8::new(x[i..i + 8].try_into().unwrap());
                a0 += f32x8::new(r0[i..i + 8].try_into().unwrap()) * vx;
                a1 += f32x8::new(r1[i..i + 8].try_into().unwrap()) * vx;
                a2 += f32x8::new(r2[i..i + 8].try_into().unwrap()) * vx;
                a3 += f32x8::new(r3[i..i + 8].try_into().unwrap()) * vx;
            }
            let mut s0 = self.b[o] + a0.reduce_add();
            let mut s1 = self.b[o + 1] + a1.reduce_add();
            let mut s2 = self.b[o + 2] + a2.reduce_add();
            let mut s3 = self.b[o + 3] + a3.reduce_add();
            for i in rem_s..in_dim {
                let xi = x[i];
                s0 += r0[i] * xi;
                s1 += r1[i] * xi;
                s2 += r2[i] * xi;
                s3 += r3[i] * xi;
            }
            out[o] = s0;
            out[o + 1] = s1;
            out[o + 2] = s2;
            out[o + 3] = s3;
            o += 4;
        }
        while o < out_dim {
            let row = &self.w[o * in_dim..(o + 1) * in_dim];
            let mut acc = f32x8::ZERO;
            for i in (0..rem_s).step_by(8) {
                acc += f32x8::new(row[i..i + 8].try_into().unwrap())
                    * f32x8::new(x[i..i + 8].try_into().unwrap());
            }
            let mut sum = self.b[o] + acc.reduce_add();
            for i in rem_s..in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
            o += 1;
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerGrads {
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
}

impl LayerGrads {
    pub fn zeros(layer: &LinearLayer) -> Self {
        Self {
            dw: vec![0.0; layer.w.len()],
            db: vec![0.0; layer.b.len()],
        }
    }

    pub fn zero_out(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct AdamLayerState {
    pub mw: Vec<f32>,
    pub vw: Vec<f32>,
    pub mb: Vec<f32>,
    pub vb: Vec<f32>,
}

impl AdamLayerState {
    pub fn zeros(layer: &LinearLayer) -> Self {
        Self {
            mw: vec![0.0; layer.w.len()],
            vw: vec![0.0; layer.w.len()],
            mb: vec![0.0; layer.b.len()],
            vb: vec![0.0; layer.b.len()],
        }
    }
}

#[derive(Debug, Clone)]
pub struct NetGrads {
    pub fc1: LayerGrads,
    pub fc2: LayerGrads,
    pub actor: LayerGrads,
    pub critic: LayerGrads,
}

#[derive(Debug, Clone)]
pub struct AdamState {
    pub step: u64,
    pub fc1: AdamLayerState,
    pub fc2: AdamLayerState,
    pub actor: AdamLayerState,
    pub critic: AdamLayerState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorCriticNet {
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
    pub actor: LinearLayer,
    pub critic: LinearLayer,
}

#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub h1: [f32; HIDDEN_1],
    pub h2: [f32; HIDDEN_2],
    pub logits: [f32; TOTAL_LOGITS],
    pub value: f32,
}

impl ActorCriticNet {
    pub fn new(rng: &mut impl Rng) -> Self {
        Self {
            fc1: LinearLayer::new_xavier(NET_IN, HIDDEN_1, 1.414, rng),
            fc2: LinearLayer::new_xavier(HIDDEN_1, HIDDEN_2, 1.414, rng),
            actor: LinearLayer::new_xavier(HIDDEN_2, TOTAL_LOGITS, 0.05, rng),
            critic: LinearLayer::new_xavier(HIDDEN_2, 1, 1.0, rng),
        }
    }

    pub fn matches_current_arch(&self) -> bool {
        self.fc1.in_dim == NET_IN
            && self.fc1.out_dim == HIDDEN_1
            && self.fc2.in_dim == HIDDEN_1
            && self.fc2.out_dim == HIDDEN_2
            && self.actor.in_dim == HIDDEN_2
            && self.actor.out_dim == TOTAL_LOGITS
            && self.critic.in_dim == HIDDEN_2
            && self.critic.out_dim == 1
    }


    /// Automatic Weight Surgery: losslessly migrates trained v0.7/v0.8 (`84->25/31`) OR
    /// v0.9–v0.12 (`100->31`) checkpoints into v0.13 Dual-Cursor (`100 -> 192 -> 192 -> 51 + 1`)!
    pub fn try_migrate_legacy(&self) -> Option<Self> {
        if (self.fc1.in_dim != OBS_DIM && self.fc1.in_dim != NET_IN)
            || self.fc1.out_dim != HIDDEN_1
            || self.fc2.in_dim != HIDDEN_1
            || self.fc2.out_dim != HIDDEN_2
            || self.actor.in_dim != HIDDEN_2
            || (self.actor.out_dim != 25 && self.actor.out_dim != 31 && self.actor.out_dim != 51 && self.actor.out_dim != 57 && self.actor.out_dim != TOTAL_LOGITS)
            || self.critic.in_dim != HIDDEN_2
            || self.critic.out_dim != 1
        {
            return None;
        }
        let mut rng = rand::thread_rng();

        let new_fc1 = if self.fc1.in_dim == NET_IN {
            self.fc1.clone()
        } else {
            let mut new_fc1_w = vec![0.0f32; HIDDEN_1 * NET_IN];
            for o in 0..HIDDEN_1 {
                let src_off = o * OBS_DIM;
                let dst_off = o * NET_IN;
                new_fc1_w[dst_off..dst_off + OBS_DIM].copy_from_slice(&self.fc1.w[src_off..src_off + OBS_DIM]);
                for m in 0..MEM_DIM {
                    new_fc1_w[dst_off + OBS_DIM + m] = rng.gen_range(-0.015..0.015);
                }
            }
            LinearLayer { in_dim: NET_IN, out_dim: HIDDEN_1, w: new_fc1_w, b: self.fc1.b.clone() }
        };

        let new_actor = if self.actor.out_dim == TOTAL_LOGITS {
            self.actor.clone()
        } else {
            let mut new_w = vec![0.0f32; TOTAL_LOGITS * HIDDEN_2];
            let mut new_b = vec![0.0f32; TOTAL_LOGITS];
            let copy_row = |old_row: usize, new_row: usize, dst_w: &mut [f32], dst_b: &mut [f32]| {
                let src_off = old_row * HIDDEN_2;
                let dst_off = new_row * HIDDEN_2;
                dst_w[dst_off..dst_off + HIDDEN_2].copy_from_slice(&self.actor.w[src_off..src_off + HIDDEN_2]);
                dst_b[new_row] = self.actor.b[old_row];
            };
            if self.actor.out_dim == 57 {
                for r in 0..57 {
                    copy_row(r, r, &mut new_w, &mut new_b);
                }
            } else if self.actor.out_dim == 31 || self.actor.out_dim == 51 {
                for r in 0..31 {
                    copy_row(r, r, &mut new_w, &mut new_b);
                }
            } else {
                // v0.7 25-logit migration -> 0..31
                for r in 0..17 { copy_row(r, r, &mut new_w, &mut new_b); }
                copy_row(17, 17, &mut new_w, &mut new_b);
                copy_row(17, 18, &mut new_w, &mut new_b);
                copy_row(18, 19, &mut new_w, &mut new_b);
                copy_row(18, 20, &mut new_w, &mut new_b);
                for r in 21..24 {
                    let off = r * HIDDEN_2;
                    for i in 0..HIDDEN_2 { new_w[off + i] = rng.gen_range(-0.015..0.015); }
                }
                for m in 0..6 { copy_row(19 + m, 24 + m, &mut new_w, &mut new_b); }
                let off = 30 * HIDDEN_2;
                for i in 0..HIDDEN_2 { new_w[off + i] = rng.gen_range(-0.015..0.015); }
            }
            let init_start = if self.actor.out_dim == 57 { 57 } else { 31 };
            for r in init_start..TOTAL_LOGITS {
                let off = r * HIDDEN_2;
                for i in 0..HIDDEN_2 {
                    new_w[off + i] = rng.gen_range(-0.012..0.012);
                }
            }
            if init_start <= 50 {
                new_b[50] = -0.05;
            }
            LinearLayer { in_dim: HIDDEN_2, out_dim: TOTAL_LOGITS, w: new_w, b: new_b }
        };

        Some(Self {
            fc1: new_fc1,
            fc2: self.fc2.clone(),
            actor: new_actor,
            critic: self.critic.clone(),
        })
    }

    /// GRU-style gated recurrent memory update from hidden layer 2 (`h2`)!
    #[inline]
    pub fn update_memory(prev_mem: &[f32; MEM_DIM], h2: &[f32; HIDDEN_2]) -> [f32; MEM_DIM] {
        let mut next = [0.0f32; MEM_DIM];
        let one = f32x8::splat(1.0);
        let neg_one = f32x8::splat(-1.0);
        for off in [0usize, 8] {
            let cand = f32x8::new(h2[off..off + 8].try_into().unwrap());
            let prev = f32x8::new(prev_mem[off..off + 8].try_into().unwrap());
            let z = f32x8::new(h2[MEM_DIM + off..MEM_DIM + off + 8].try_into().unwrap());
            let gate = one / (one + (-z).exp());
            let updated = (gate * prev + (one - gate) * cand).min(one).max(neg_one);
            next[off..off + 8].copy_from_slice(&updated.to_array());
        }
        next
    }

    /// Sample action AND return updated 16-dim gated recurrent memory state!
    pub fn sample_action_mem(
        &self,
        obs: &[f32; NET_IN],
        prev_mem: &[f32; MEM_DIM],
        rng: &mut impl Rng,
    ) -> (Action, f32, f32, [f32; MEM_DIM]) {
        let cache = self.forward(obs);
        let (m, lp0) = sample_categorical(&cache.logits[0..3], rng);
        let (j, lp1) = sample_categorical(&cache.logits[3..5], rng);
        let (ang, lp2) = sample_categorical(&cache.logits[5..17], rng);
        let (rng_i, lp3) = sample_categorical(&cache.logits[17..21], rng);
        let (pwr_i, lp4) = sample_categorical(&cache.logits[21..24], rng);
        let (mode, lp5) = sample_categorical(&cache.logits[24..31], rng);
        let (lang, lp6) = sample_categorical(&cache.logits[31..43], rng);
        let (lrng, lp7) = sample_categorical(&cache.logits[43..47], rng);
        let (lpwr, lp8) = sample_categorical(&cache.logits[47..50], rng);
        let (lmode, lp9) = sample_categorical(&cache.logits[50..57], rng);
        let (shp, lp10) = sample_categorical(&cache.logits[57..60], rng);
        let next_mem = Self::update_memory(prev_mem, &cache.h2);
        (
            Action {
                move_dir: m,
                jump: j,
                cursor_angle: ang,
                cursor_range: rng_i,
                cursor_power: pwr_i,
                bend_mode: mode,
                left_angle: lang,
                left_range: lrng,
                left_power: lpwr,
                left_mode: lmode,
                shape_mode: shp,
            },
            lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6 + lp7 + lp8 + lp9 + lp10,
            cache.value,
            next_mem,
        )
    }

    /// Sample action, update recurrent memory, AND capture the full `ForwardTrace` in ONE pass
    /// (avoids duplicate forward + softmax calls in live GUI Arena/Brain Inspector!).
    pub fn sample_action_mem_with_trace(
        &self,
        obs: &[f32; NET_IN],
        prev_mem: &[f32; MEM_DIM],
        rng: &mut impl Rng,
    ) -> (Action, f32, f32, [f32; MEM_DIM], ForwardTrace) {
        let cache = self.forward(obs);
        let mut probs = PolicyProbs {
            value: cache.value,
            ..Default::default()
        };
        softmax_into(&cache.logits[0..3], &mut probs.move_probs);
        softmax_into(&cache.logits[3..5], &mut probs.jump_probs);
        softmax_into(&cache.logits[5..17], &mut probs.angle_probs);
        softmax_into(&cache.logits[17..21], &mut probs.range_probs);
        softmax_into(&cache.logits[21..24], &mut probs.power_probs);
        softmax_into(&cache.logits[24..31], &mut probs.mode_probs);
        softmax_into(&cache.logits[31..43], &mut probs.left_angle_probs);
        softmax_into(&cache.logits[43..47], &mut probs.left_range_probs);
        softmax_into(&cache.logits[47..50], &mut probs.left_power_probs);
        softmax_into(&cache.logits[50..57], &mut probs.left_mode_probs);
        softmax_into(&cache.logits[57..60], &mut probs.shape_probs);

        let (m, lp0) = sample_from_probs(&probs.move_probs, rng);
        let (j, lp1) = sample_from_probs(&probs.jump_probs, rng);
        let (ang, lp2) = sample_from_probs(&probs.angle_probs, rng);
        let (rng_i, lp3) = sample_from_probs(&probs.range_probs, rng);
        let (pwr_i, lp4) = sample_from_probs(&probs.power_probs, rng);
        let (mode, lp5) = sample_from_probs(&probs.mode_probs, rng);
        let (lang, lp6) = sample_from_probs(&probs.left_angle_probs, rng);
        let (lrng, lp7) = sample_from_probs(&probs.left_range_probs, rng);
        let (lpwr, lp8) = sample_from_probs(&probs.left_power_probs, rng);
        let (lmode, lp9) = sample_from_probs(&probs.left_mode_probs, rng);
        let (shp, lp10) = sample_from_probs(&probs.shape_probs, rng);
        let next_mem = Self::update_memory(prev_mem, &cache.h2);

        let action = Action {
            move_dir: m,
            jump: j,
            cursor_angle: ang,
            cursor_range: rng_i,
            cursor_power: pwr_i,
            bend_mode: mode,
            left_angle: lang,
            left_range: lrng,
            left_power: lpwr,
            left_mode: lmode,
            shape_mode: shp,
        };
        let trace = ForwardTrace {
            obs: *obs,
            h1: cache.h1,
            h2: cache.h2,
            probs,
        };
        (
            action,
            lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6 + lp7 + lp8 + lp9 + lp10,
            cache.value,
            next_mem,
            trace,
        )
    }

    pub fn new_grads(&self) -> NetGrads {
        NetGrads {
            fc1: LayerGrads::zeros(&self.fc1),
            fc2: LayerGrads::zeros(&self.fc2),
            actor: LayerGrads::zeros(&self.actor),
            critic: LayerGrads::zeros(&self.critic),
        }
    }

    pub fn new_adam(&self) -> AdamState {
        AdamState {
            step: 0,
            fc1: AdamLayerState::zeros(&self.fc1),
            fc2: AdamLayerState::zeros(&self.fc2),
            actor: AdamLayerState::zeros(&self.actor),
            critic: AdamLayerState::zeros(&self.critic),
        }
    }

    /// 4-way batched Actor-Critic forward pass (4x higher weight reuse in L1 cache during parallel rollouts!).
    pub fn forward_batch_4(&self, obs: [&[f32; NET_IN]; 4]) -> [ForwardCache; 4] {
        let mut h1 = [[0.0f32; HIDDEN_1]; 4];
        {
            let [h1_0, h1_1, h1_2, h1_3] = &mut h1;
            self.fc1.forward_batch_4(
                [&obs[0][..], &obs[1][..], &obs[2][..], &obs[3][..]],
                &mut [&mut h1_0[..], &mut h1_1[..], &mut h1_2[..], &mut h1_3[..]],
            );
        }
        for row in &mut h1 {
            fast_tanh_slice(row);
        }
        let mut h2 = [[0.0f32; HIDDEN_2]; 4];
        {
            let [h2_0, h2_1, h2_2, h2_3] = &mut h2;
            self.fc2.forward_batch_4(
                [&h1[0][..], &h1[1][..], &h1[2][..], &h1[3][..]],
                &mut [&mut h2_0[..], &mut h2_1[..], &mut h2_2[..], &mut h2_3[..]],
            );
        }
        for row in &mut h2 {
            fast_tanh_slice(row);
        }
        let mut logits = [[0.0f32; TOTAL_LOGITS]; 4];
        {
            let [l0, l1, l2, l3] = &mut logits;
            self.actor.forward_batch_4(
                [&h2[0][..], &h2[1][..], &h2[2][..], &h2[3][..]],
                &mut [&mut l0[..], &mut l1[..], &mut l2[..], &mut l3[..]],
            );
        }
        let mut vals = [[0.0f32; 1]; 4];
        {
            let [v0, v1, v2, v3] = &mut vals;
            self.critic.forward_batch_4(
                [&h2[0][..], &h2[1][..], &h2[2][..], &h2[3][..]],
                &mut [&mut v0[..], &mut v1[..], &mut v2[..], &mut v3[..]],
            );
        }
        std::array::from_fn(|k| ForwardCache {
            h1: h1[k],
            h2: h2[k],
            logits: logits[k],
            value: vals[k][0],
        })
    }

    /// Sample actions & update GRU memory for a batch of 4 environments in one cache-friendly pass!
    pub fn sample_action_mem_batch_4(
        &self,
        obs: [&[f32; NET_IN]; 4],
        prev_mems: [&[f32; MEM_DIM]; 4],
        rng: &mut impl Rng,
    ) -> [(Action, f32, f32, [f32; MEM_DIM]); 4] {
        let caches = self.forward_batch_4(obs);
        std::array::from_fn(|k| {
            let cache = &caches[k];
            let (m, lp0) = sample_categorical(&cache.logits[0..3], rng);
            let (j, lp1) = sample_categorical(&cache.logits[3..5], rng);
            let (ang, lp2) = sample_categorical(&cache.logits[5..17], rng);
            let (rng_i, lp3) = sample_categorical(&cache.logits[17..21], rng);
            let (pwr_i, lp4) = sample_categorical(&cache.logits[21..24], rng);
            let (mode, lp5) = sample_categorical(&cache.logits[24..31], rng);
            let (lang, lp6) = sample_categorical(&cache.logits[31..43], rng);
            let (lrng, lp7) = sample_categorical(&cache.logits[43..47], rng);
            let (lpwr, lp8) = sample_categorical(&cache.logits[47..50], rng);
            let (lmode, lp9) = sample_categorical(&cache.logits[50..57], rng);
            let (shp, lp10) = sample_categorical(&cache.logits[57..60], rng);
            let next_mem = Self::update_memory(prev_mems[k], &cache.h2);
            (
                Action {
                    move_dir: m,
                    jump: j,
                    cursor_angle: ang,
                    cursor_range: rng_i,
                    cursor_power: pwr_i,
                    bend_mode: mode,
                    left_angle: lang,
                    left_range: lrng,
                    left_power: lpwr,
                    left_mode: lmode,
                    shape_mode: shp,
                },
                lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6 + lp7 + lp8 + lp9 + lp10,
                cache.value,
                next_mem,
            )
        })
    }

    pub fn forward(&self, obs: &[f32; NET_IN]) -> ForwardCache {
        let mut h1 = [0.0f32; HIDDEN_1];
        self.fc1.forward(obs, &mut h1);
        fast_tanh_slice(&mut h1);

        let mut h2 = [0.0f32; HIDDEN_2];
        self.fc2.forward(&h1, &mut h2);
        fast_tanh_slice(&mut h2);

        let mut logits = [0.0f32; TOTAL_LOGITS];
        self.actor.forward(&h2, &mut logits);

        let mut val = [0.0f32; 1];
        self.critic.forward(&h2, &mut val);

        ForwardCache {
            h1,
            h2,
            logits,
            value: val[0],
        }
    }

    pub fn sample_action(&self, obs: &[f32; NET_IN], rng: &mut impl Rng) -> (Action, f32, f32) {
        let cache = self.forward(obs);
        let (m, lp0) = sample_categorical(&cache.logits[0..3], rng);
        let (j, lp1) = sample_categorical(&cache.logits[3..5], rng);
        let (ang, lp2) = sample_categorical(&cache.logits[5..17], rng);
        let (rng_i, lp3) = sample_categorical(&cache.logits[17..21], rng);
        let (pwr_i, lp4) = sample_categorical(&cache.logits[21..24], rng);
        let (mode, lp5) = sample_categorical(&cache.logits[24..31], rng);
        let (lang, lp6) = sample_categorical(&cache.logits[31..43], rng);
        let (lrng, lp7) = sample_categorical(&cache.logits[43..47], rng);
        let (lpwr, lp8) = sample_categorical(&cache.logits[47..50], rng);
        let (lmode, lp9) = sample_categorical(&cache.logits[50..57], rng);
        let (shp, lp10) = sample_categorical(&cache.logits[57..60], rng);

        (
            Action {
                move_dir: m,
                jump: j,
                cursor_angle: ang,
                cursor_range: rng_i,
                cursor_power: pwr_i,
                bend_mode: mode,
                left_angle: lang,
                left_range: lrng,
                left_power: lpwr,
                left_mode: lmode,
                shape_mode: shp,
            },
            lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6 + lp7 + lp8 + lp9 + lp10,
            cache.value,
        )
    }

    /// Low-temperature / greedy action selection for crisp tournament play.
    pub fn greedy_action(&self, obs: &[f32; NET_IN]) -> Action {
        let cache = self.forward(obs);
        Action {
            move_dir: argmax(&cache.logits[0..3]),
            jump: argmax(&cache.logits[3..5]),
            cursor_angle: argmax(&cache.logits[5..17]),
            cursor_range: argmax(&cache.logits[17..21]),
            cursor_power: argmax(&cache.logits[21..24]),
            bend_mode: argmax(&cache.logits[24..31]),
            left_angle: argmax(&cache.logits[31..43]),
            left_range: argmax(&cache.logits[43..47]),
            left_power: argmax(&cache.logits[47..50]),
            left_mode: argmax(&cache.logits[50..57]),
            shape_mode: argmax(&cache.logits[57..60]),
        }
    }

    pub fn forward_trace(&self, obs: &[f32; NET_IN]) -> ForwardTrace {
        let cache = self.forward(obs);
        let mut probs = PolicyProbs {
            value: cache.value,
            ..Default::default()
        };
        softmax_into(&cache.logits[0..3], &mut probs.move_probs);
        softmax_into(&cache.logits[3..5], &mut probs.jump_probs);
        softmax_into(&cache.logits[5..17], &mut probs.angle_probs);
        softmax_into(&cache.logits[17..21], &mut probs.range_probs);
        softmax_into(&cache.logits[21..24], &mut probs.power_probs);
        softmax_into(&cache.logits[24..31], &mut probs.mode_probs);
        softmax_into(&cache.logits[31..43], &mut probs.left_angle_probs);
        softmax_into(&cache.logits[43..47], &mut probs.left_range_probs);
        softmax_into(&cache.logits[47..50], &mut probs.left_power_probs);
        softmax_into(&cache.logits[50..57], &mut probs.left_mode_probs);
        softmax_into(&cache.logits[57..60], &mut probs.shape_probs);
        ForwardTrace {
            obs: *obs,
            h1: cache.h1,
            h2: cache.h2,
            probs,
        }
    }

    pub fn action_probs(&self, obs: &[f32; NET_IN]) -> PolicyProbs {
        let cache = self.forward(obs);
        let mut p = PolicyProbs {
            value: cache.value,
            ..Default::default()
        };
        softmax_into(&cache.logits[0..3], &mut p.move_probs);
        softmax_into(&cache.logits[3..5], &mut p.jump_probs);
        softmax_into(&cache.logits[5..17], &mut p.angle_probs);
        softmax_into(&cache.logits[17..21], &mut p.range_probs);
        softmax_into(&cache.logits[21..24], &mut p.power_probs);
        softmax_into(&cache.logits[24..31], &mut p.mode_probs);
        softmax_into(&cache.logits[31..43], &mut p.left_angle_probs);
        softmax_into(&cache.logits[43..47], &mut p.left_range_probs);
        softmax_into(&cache.logits[47..50], &mut p.left_power_probs);
        softmax_into(&cache.logits[50..57], &mut p.left_mode_probs);
        softmax_into(&cache.logits[57..60], &mut p.shape_probs);
        p
    }

    pub fn backward(
        &self,
        obs: &[f32; NET_IN],
        cache: &ForwardCache,
        d_logits: &[f32; TOTAL_LOGITS],
        d_value: f32,
        grads: &mut NetGrads,
    ) {
        let mut dh2 = [0.0f32; HIDDEN_2];

        for o in 0..TOTAL_LOGITS {
            let g = d_logits[o];
            grads.actor.db[o] += g;
            let row_start = o * HIDDEN_2;
            for i in 0..HIDDEN_2 {
                grads.actor.dw[row_start + i] += g * cache.h2[i];
                dh2[i] += self.actor.w[row_start + i] * g;
            }
        }

        grads.critic.db[0] += d_value;
        for i in 0..HIDDEN_2 {
            grads.critic.dw[i] += d_value * cache.h2[i];
            dh2[i] += self.critic.w[i] * d_value;
        }

        for i in 0..HIDDEN_2 {
            dh2[i] *= 1.0 - cache.h2[i] * cache.h2[i];
        }

        let mut dh1 = [0.0f32; HIDDEN_1];
        for o in 0..HIDDEN_2 {
            let g = dh2[o];
            grads.fc2.db[o] += g;
            let row_start = o * HIDDEN_1;
            for i in 0..HIDDEN_1 {
                grads.fc2.dw[row_start + i] += g * cache.h1[i];
                dh1[i] += self.fc2.w[row_start + i] * g;
            }
        }

        for i in 0..HIDDEN_1 {
            dh1[i] *= 1.0 - cache.h1[i] * cache.h1[i];
        }

        for o in 0..HIDDEN_1 {
            let g = dh1[o];
            grads.fc1.db[o] += g;
            let row_start = o * NET_IN;
            for i in 0..NET_IN {
                grads.fc1.dw[row_start + i] += g * obs[i];
            }
        }
    }

    pub fn adam_step(&mut self, grads: &mut NetGrads, adam: &mut AdamState, lr: f32, max_grad_norm: f32) {
        self.step_optimizer(grads, adam, lr, max_grad_norm, false);
    }

    /// Unified optimizer step: supports AdamW OR Muon-style Newton-Schulz orthogonalized 2D momentum on hidden layers!
    pub fn step_optimizer(&mut self, grads: &mut NetGrads, adam: &mut AdamState, lr: f32, max_grad_norm: f32, use_muon: bool) {
        let mut acc = f32x8::ZERO;
        let mut tail_sq = 0.0f32;
        for g in [
            &grads.fc1.dw,
            &grads.fc1.db,
            &grads.fc2.dw,
            &grads.fc2.db,
            &grads.actor.dw,
            &grads.actor.db,
            &grads.critic.dw,
            &grads.critic.db,
        ] {
            let chunks = g.len() / 8;
            let rem_s = chunks * 8;
            for off in (0..rem_s).step_by(8) {
                let v = f32x8::new(g[off..off + 8].try_into().unwrap());
                acc += v * v;
            }
            for &v in &g[rem_s..] {
                tail_sq += v * v;
            }
        }
        let norm_sq = tail_sq + acc.reduce_add();
        let norm = norm_sq.sqrt();
        let scale = if norm > max_grad_norm && norm > 1e-8 {
            max_grad_norm / norm
        } else {
            1.0
        };

        adam.step += 1;
        let t = adam.step as f32;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-5f32;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);

        if use_muon {
            apply_muon_2d(&mut self.fc1, &grads.fc1, &mut adam.fc1, lr, scale, beta1, beta2, eps, bc1, bc2);
            apply_muon_2d(&mut self.fc2, &grads.fc2, &mut adam.fc2, lr, scale, beta1, beta2, eps, bc1, bc2);
        } else {
            apply_adam(&mut self.fc1, &grads.fc1, &mut adam.fc1, lr, scale, beta1, beta2, eps, bc1, bc2);
            apply_adam(&mut self.fc2, &grads.fc2, &mut adam.fc2, lr, scale, beta1, beta2, eps, bc1, bc2);
        }
        apply_adam(&mut self.actor, &grads.actor, &mut adam.actor, lr, scale, beta1, beta2, eps, bc1, bc2);
        apply_adam(&mut self.critic, &grads.critic, &mut adam.critic, lr, scale, beta1, beta2, eps, bc1, bc2);

        grads.fc1.zero_out();
        grads.fc2.zero_out();
        grads.actor.zero_out();
        grads.critic.zero_out();
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_adam(
    layer: &mut LinearLayer,
    grad: &LayerGrads,
    state: &mut AdamLayerState,
    lr: f32,
    scale: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let weight_decay = 1e-4_f32;
    let scale_v = f32x8::splat(scale);
    let b1_v = f32x8::splat(beta1);
    let b1c_v = f32x8::splat(1.0 - beta1);
    let b2_v = f32x8::splat(beta2);
    let b2c_v = f32x8::splat(1.0 - beta2);
    let inv_bc1_v = f32x8::splat(1.0 / bc1);
    let inv_bc2_v = f32x8::splat(1.0 / bc2);
    let eps_v = f32x8::splat(eps);
    let lr_v = f32x8::splat(lr);
    let wd_v = f32x8::splat(weight_decay);

    let nw = layer.w.len();
    let rem_w = (nw / 8) * 8;
    for off in (0..rem_w).step_by(8) {
        let g = f32x8::new(grad.dw[off..off + 8].try_into().unwrap()) * scale_v;
        let m = b1_v * f32x8::new(state.mw[off..off + 8].try_into().unwrap()) + b1c_v * g;
        let v = b2_v * f32x8::new(state.vw[off..off + 8].try_into().unwrap()) + b2c_v * g * g;
        state.mw[off..off + 8].copy_from_slice(&m.to_array());
        state.vw[off..off + 8].copy_from_slice(&v.to_array());
        let w = f32x8::new(layer.w[off..off + 8].try_into().unwrap());
        let m_hat = m * inv_bc1_v;
        let v_hat = v * inv_bc2_v;
        let w_new = w - lr_v * (m_hat / (v_hat.sqrt() + eps_v) + wd_v * w);
        layer.w[off..off + 8].copy_from_slice(&w_new.to_array());
    }
    let inv_bc1 = 1.0 / bc1;
    let inv_bc2 = 1.0 / bc2;
    for i in rem_w..nw {
        let g = grad.dw[i] * scale;
        state.mw[i] = beta1 * state.mw[i] + (1.0 - beta1) * g;
        state.vw[i] = beta2 * state.vw[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mw[i] * inv_bc1;
        let v_hat = state.vw[i] * inv_bc2;
        layer.w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * layer.w[i]);
    }
    let nb = layer.b.len();
    let rem_b = (nb / 8) * 8;
    for off in (0..rem_b).step_by(8) {
        let g = f32x8::new(grad.db[off..off + 8].try_into().unwrap()) * scale_v;
        let m = b1_v * f32x8::new(state.mb[off..off + 8].try_into().unwrap()) + b1c_v * g;
        let v = b2_v * f32x8::new(state.vb[off..off + 8].try_into().unwrap()) + b2c_v * g * g;
        state.mb[off..off + 8].copy_from_slice(&m.to_array());
        state.vb[off..off + 8].copy_from_slice(&v.to_array());
        let b = f32x8::new(layer.b[off..off + 8].try_into().unwrap());
        let m_hat = m * inv_bc1_v;
        let v_hat = v * inv_bc2_v;
        let b_new = b - lr_v * m_hat / (v_hat.sqrt() + eps_v);
        layer.b[off..off + 8].copy_from_slice(&b_new.to_array());
    }
    for i in rem_b..nb {
        let g = grad.db[i] * scale;
        state.mb[i] = beta1 * state.mb[i] + (1.0 - beta1) * g;
        state.vb[i] = beta2 * state.vb[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mb[i] * inv_bc1;
        let v_hat = state.vb[i] * inv_bc2;
        layer.b[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Muon-style Newton-Schulz orthogonalized 2D momentum update for hidden weight matrices (biases stay AdamW).
/// Zero heap allocations and uses AVX2/AVX-512 `faer` GEMM for Gram + orthogonalization.
#[allow(clippy::too_many_arguments)]
fn apply_muon_2d(
    layer: &mut LinearLayer,
    grad: &LayerGrads,
    state: &mut AdamLayerState,
    lr: f32,
    scale: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let rows = layer.out_dim;
    let cols = layer.in_dim;
    let n = rows * cols;
    let mu = 0.92_f32;
    let rem_n = (n / 8) * 8;
    let scale_v = f32x8::splat(scale);
    let mu_v = f32x8::splat(mu);
    let mut acc_norm = f32x8::ZERO;
    for off in (0..rem_n).step_by(8) {
        let g = f32x8::new(grad.dw[off..off + 8].try_into().unwrap()) * scale_v;
        let mw = mu_v * f32x8::new(state.mw[off..off + 8].try_into().unwrap()) + g;
        let v = g + mu_v * mw;
        state.mw[off..off + 8].copy_from_slice(&mw.to_array());
        state.vw[off..off + 8].copy_from_slice(&v.to_array());
        acc_norm += v * v;
    }
    let mut norm_sq = acc_norm.reduce_add();
    for i in rem_n..n {
        let g = grad.dw[i] * scale;
        state.mw[i] = mu * state.mw[i] + g;
        let v = g + mu * state.mw[i];
        state.vw[i] = v;
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-7 {
        let inv_n = 1.0 / norm;
        let inv_n_v = f32x8::splat(inv_n);
        for off in (0..rem_n).step_by(8) {
            let v = f32x8::new(state.vw[off..off + 8].try_into().unwrap()) * inv_n_v;
            state.vw[off..off + 8].copy_from_slice(&v.to_array());
        }
        for i in rem_n..n {
            state.vw[i] *= inv_n;
        }
        // Newton-Schulz orthogonalization via zero-alloc `faer` GEMM: X <- 1.5*X - 0.5*X*(X^T X)
        MUON_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (gram, x_next) = &mut *sc;
            gram.resize(cols * cols, 0.0);
            x_next.resize(n, 0.0);
            let x_ref = faer::MatRef::from_row_major_slice(&state.vw[..n], rows, cols);
            let gram_mut = faer::MatMut::from_row_major_slice_mut(&mut gram[..cols * cols], cols, cols);
            faer::linalg::matmul::matmul(
                gram_mut,
                faer::Accum::Replace,
                x_ref.transpose(),
                x_ref,
                1.0f32,
                faer::Par::Seq,
            );
            let s15 = f32x8::splat(1.5);
            for off in (0..rem_n).step_by(8) {
                let v = f32x8::new(state.vw[off..off + 8].try_into().unwrap()) * s15;
                x_next[off..off + 8].copy_from_slice(&v.to_array());
            }
            for i in rem_n..n {
                x_next[i] = 1.5 * state.vw[i];
            }
            let gram_ref = faer::MatRef::from_row_major_slice(&gram[..cols * cols], cols, cols);
            let x_next_mut = faer::MatMut::from_row_major_slice_mut(&mut x_next[..n], rows, cols);
            faer::linalg::matmul::matmul(
                x_next_mut,
                faer::Accum::Add,
                x_ref,
                gram_ref,
                -0.5f32,
                faer::Par::Seq,
            );
            state.vw[..n].copy_from_slice(&x_next[..n]);
        });
        let muon_lr = lr * 2.2 * (rows as f32 / cols as f32).sqrt().max(1.0);
        let wd_lr = lr * 1e-4_f32;
        let mlr_v = f32x8::splat(muon_lr);
        let wdl_v = f32x8::splat(wd_lr);
        for off in (0..rem_n).step_by(8) {
            let w = f32x8::new(layer.w[off..off + 8].try_into().unwrap());
            let x = f32x8::new(state.vw[off..off + 8].try_into().unwrap());
            let w_new = w - (mlr_v * x + wdl_v * w);
            layer.w[off..off + 8].copy_from_slice(&w_new.to_array());
        }
        for i in rem_n..n {
            layer.w[i] -= muon_lr * state.vw[i] + wd_lr * layer.w[i];
        }
    }
    let inv_bc1 = 1.0 / bc1;
    let inv_bc2 = 1.0 / bc2;
    for i in 0..layer.b.len() {
        let g = grad.db[i] * scale;
        state.mb[i] = beta1 * state.mb[i] + (1.0 - beta1) * g;
        state.vb[i] = beta2 * state.vb[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mb[i] * inv_bc1;
        let v_hat = state.vb[i] * inv_bc2;
        layer.b[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

pub fn softmax_into(logits: &[f32], out: &mut [f32]) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (i, &l) in logits.iter().enumerate() {
        let e = (l - max_l).exp();
        out[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in out.iter_mut() {
        *v *= inv;
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn sample_from_probs(probs: &[f32], rng: &mut impl Rng) -> (usize, f32) {
    let n = probs.len();
    let mut r: f32 = rng.gen();
    let mut chosen = n - 1;
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            chosen = i;
            break;
        }
    }
    let lp = probs[chosen].max(1e-8).ln();
    (chosen, lp)
}

fn sample_categorical(logits: &[f32], rng: &mut impl Rng) -> (usize, f32) {
    let mut probs = [0.0f32; 12];
    let n = logits.len();
    softmax_into(logits, &mut probs[..n]);
    sample_from_probs(&probs[..n], rng)
}
