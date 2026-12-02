use crate::sim::{Action, MEM_DIM, NET_IN, OBS_DIM};
use rand::Rng;
use serde::{Deserialize, Serialize};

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

    /// L1-cache-friendly 4-way batched matrix-vector product: loads each weight row ONCE for 4 observations!
    #[inline]
    pub fn forward_batch_4(&self, xs: [&[f32]; 4], outs: &mut [&mut [f32]; 4]) {
        let in_dim = self.in_dim;
        for o in 0..self.out_dim {
            let row = &self.w[o * in_dim..(o + 1) * in_dim];
            let b = self.b[o];
            let (mut a0, mut a1, mut a2, mut a3) = (b, b, b, b);
            for i in 0..in_dim {
                let w = row[i];
                a0 += w * xs[0][i];
                a1 += w * xs[1][i];
                a2 += w * xs[2][i];
                a3 += w * xs[3][i];
            }
            outs[0][o] = a0;
            outs[1][o] = a1;
            outs[2][o] = a2;
            outs[3][o] = a3;
        }
    }

    #[inline]
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let in_dim = self.in_dim;
        let chunks = in_dim / 4;
        let rem_start = chunks * 4;
        for o in 0..self.out_dim {
            let row = &self.w[o * in_dim..(o + 1) * in_dim];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut idx = 0;
            for _ in 0..chunks {
                s0 += row[idx] * x[idx];
                s1 += row[idx + 1] * x[idx + 1];
                s2 += row[idx + 2] * x[idx + 2];
                s3 += row[idx + 3] * x[idx + 3];
                idx += 4;
            }
            let mut sum = self.b[o] + (s0 + s1) + (s2 + s3);
            for i in rem_start..in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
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
        for m in 0..MEM_DIM {
            let cand = h2[m];
            let gate = 1.0 / (1.0 + (-h2[MEM_DIM + m]).exp()); // sigmoid update gate in (0, 1)
            next[m] = (gate * prev_mem[m] + (1.0 - gate) * cand).clamp(-1.0, 1.0);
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
            for v in row.iter_mut() { *v = v.tanh(); }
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
            for v in row.iter_mut() { *v = v.tanh(); }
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
        for v in &mut h1 {
            *v = v.tanh();
        }

        let mut h2 = [0.0f32; HIDDEN_2];
        self.fc2.forward(&h1, &mut h2);
        for v in &mut h2 {
            *v = v.tanh();
        }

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
        let mut norm_sq = 0.0f32;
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
            for &v in g {
                norm_sq += v * v;
            }
        }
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
    for i in 0..layer.w.len() {
        let g = grad.dw[i] * scale;
        state.mw[i] = beta1 * state.mw[i] + (1.0 - beta1) * g;
        state.vw[i] = beta2 * state.vw[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mw[i] / bc1;
        let v_hat = state.vw[i] / bc2;
        // AdamW decoupled weight decay keeps tanh neurons plastic over 100M+ steps
        layer.w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * layer.w[i]);
    }
    for i in 0..layer.b.len() {
        let g = grad.db[i] * scale;
        state.mb[i] = beta1 * state.mb[i] + (1.0 - beta1) * g;
        state.vb[i] = beta2 * state.vb[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mb[i] / bc1;
        let v_hat = state.vb[i] / bc2;
        layer.b[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}


/// Muon-style Newton-Schulz orthogonalized 2D momentum update for hidden weight matrices (biases stay AdamW).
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
    let mut norm_sq = 0.0f32;
    for i in 0..n {
        let g = grad.dw[i] * scale;
        state.mw[i] = mu * state.mw[i] + g;
        let v = g + mu * state.mw[i]; // Nesterov momentum
        state.vw[i] = v; // scratch buffer for orthogonalized X
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-7 {
        let inv_n = 1.0 / norm;
        for i in 0..n {
            state.vw[i] *= inv_n;
        }
        // 2-step Newton-Schulz orthogonalization: X <- 1.5*X - 0.5*X*(X^T X)
        let mut gram = vec![0.0f32; cols * cols];
        let mut x_next = vec![0.0f32; n];
        for _ in 0..1 {
            gram.fill(0.0);
            for r in 0..rows {
                let row = &state.vw[r * cols..(r + 1) * cols];
                for c1 in 0..cols {
                    let a = row[c1];
                    let g_off = c1 * cols;
                    for c2 in 0..cols {
                        gram[g_off + c2] += a * row[c2];
                    }
                }
            }
            for r in 0..rows {
                let x_row = &state.vw[r * cols..(r + 1) * cols];
                let out_row = &mut x_next[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    let mut xg = 0.0f32;
                    for k in 0..cols {
                        xg += x_row[k] * gram[k * cols + c];
                    }
                    out_row[c] = 1.5 * x_row[c] - 0.5 * xg;
                }
            }
            state.vw.copy_from_slice(&x_next);
        }
        let muon_lr = lr * 2.2 * (rows as f32 / cols as f32).sqrt().max(1.0);
        let wd = 1e-4_f32;
        for i in 0..n {
            layer.w[i] -= muon_lr * state.vw[i] + lr * wd * layer.w[i];
        }
    }
    // Biases updated with standard AdamW
    for i in 0..layer.b.len() {
        let g = grad.db[i] * scale;
        state.mb[i] = beta1 * state.mb[i] + (1.0 - beta1) * g;
        state.vb[i] = beta2 * state.vb[i] + (1.0 - beta2) * g * g;
        let m_hat = state.mb[i] / bc1;
        let v_hat = state.vb[i] / bc2;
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

fn sample_categorical(logits: &[f32], rng: &mut impl Rng) -> (usize, f32) {
    let mut probs = [0.0f32; 12];
    let n = logits.len();
    softmax_into(logits, &mut probs[..n]);
    let mut r: f32 = rng.gen();
    let mut chosen = n - 1;
    for i in 0..n {
        r -= probs[i];
        if r <= 0.0 {
            chosen = i;
            break;
        }
    }
    let lp = probs[chosen].max(1e-8).ln();
    (chosen, lp)
}
