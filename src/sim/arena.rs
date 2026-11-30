use crate::sim::elements::Element;
use crate::sim::physics::{
    angle_index_to_dir, mirror_angle_index, range_index_to_dist, Vec2, ACTION_REPEAT, BENDER_H,
    BENDER_W, DT, FLOOR_Y, GRAVITY, MAX_EPISODE_STEPS, STAGE_LEFT, STAGE_RIGHT, TERRAIN_COLS,
    TERRAIN_COL_W, WIND_CELL, WIND_COLS, WIND_ROWS, WORLD_H, WORLD_W,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

/// 56-dim canonical observation vector (always mirrored so opponent is in +X direction!).
pub const OBS_DIM: usize = 56;

fn surface_at_depth(terrain_depth: &[f32; TERRAIN_COLS], x: f32) -> Option<f32> {
    if x < STAGE_LEFT || x > STAGE_RIGHT {
        return None;
    }
    let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
    let d = terrain_depth[col];
    if d >= 145.0 { None } else { Some(FLOOR_Y + d) }
}

const MAX_PARTICLES: usize = 260;
const MAX_EARTH_BLOCKS: usize = 16;

/// Factored multi-discrete action matching the video's movement + bending cursor + bend mode.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Action {
    /// 0 = Left (or Retreat in canonical), 1 = Idle, 2 = Right (or Advance in canonical)
    pub move_dir: usize,
    /// 0 = No jump, 1 = Jump
    pub jump: usize,
    /// 0..12 target cursor angle (every 30 deg; 0=E, 3=Up, 6=W, 9=Down)
    pub cursor_angle: usize,
    /// 0 = Near (64px: riding/shield/close), 1 = Far (170px: throwing/vortex/sniping)
    pub cursor_range: usize,
    /// 0..6 element-specific bend mode (0 = Rest)
    pub bend_mode: usize,
}

impl Action {
    /// Mirror horizontal movement & cursor angle across the Y axis.
    #[inline]
    pub fn mirrored(self) -> Self {
        let move_dir = match self.move_dir {
            0 => 2,
            2 => 0,
            other => other,
        };
        Self {
            move_dir,
            jump: self.jump,
            cursor_angle: mirror_angle_index(self.cursor_angle),
            cursor_range: self.cursor_range,
            bend_mode: self.bend_mode,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CursorDir {
    None,
    Push, // > > > O
    Pull, // < < < O
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParticleKind {
    Water,
    Ice,
    Fire,
    BlueFire,
    AirWave,
    Steam,
}

#[derive(Debug, Clone)]
pub struct ElemParticle {
    pub owner: usize,
    pub kind: ParticleKind,
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
    pub ttl: f32,
    pub electrified: f32,
    /// Physical temperature in °C: Water ~20, Ice ~-25, Fire ~380, BlueFire ~750, Steam ~120
    pub temp: f32,
    /// Local SPH fluid density (used for water pressure & metaball cohesion)
    pub density: f32,
}

impl ElemParticle {
    pub fn new(
        owner: usize,
        kind: ParticleKind,
        pos: Vec2,
        vel: Vec2,
        radius: f32,
        ttl: f32,
    ) -> Self {
        let temp = match kind {
            ParticleKind::Water => 20.0,
            ParticleKind::Ice => -25.0,
            ParticleKind::Fire => 380.0,
            ParticleKind::BlueFire => 750.0,
            ParticleKind::AirWave => 20.0,
            ParticleKind::Steam => 125.0,
        };
        Self {
            owner,
            kind,
            pos,
            vel,
            radius,
            ttl,
            electrified: 0.0,
            temp,
            density: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EarthBlock {
    pub owner: usize,
    pub pos: Vec2,
    pub vel: Vec2,
    pub w: f32,
    pub h: f32,
    pub angle: f32,
    pub ang_vel: f32,
    pub hp: f32,
    pub heat: f32, // 0.0 = brown earth, 1.0 = superheated glowing orange -> shatters
    pub ttl: f32,
}

impl EarthBlock {
    #[inline]
    pub fn mass(&self) -> f32 {
        (self.w * self.h / 1200.0).clamp(0.45, 4.5)
    }
}

#[derive(Debug, Clone)]
pub struct LightningBolt {
    pub points: Vec<Vec2>,
    pub life: f32,
}

#[derive(Debug, Clone)]
pub struct AirVortex {
    pub owner: usize,
    pub pos: Vec2,
    pub pull: bool,
    pub radius: f32,
    pub ttl: f32,
}

#[derive(Debug, Clone)]
pub struct FloatingText {
    pub pos: Vec2,
    pub text: String,
    pub color: [u8; 3],
    pub life: f32,
}

#[derive(Debug, Clone)]
pub struct Bender {
    pub element: Element,
    pub pos: Vec2, // Center of rectangular bender
    pub vel: Vec2,
    pub hp: f32,
    pub max_hp: f32,
    pub chi: f32,
    pub facing: f32,
    pub cursor_pos: Vec2,
    pub cursor_dir: CursorDir,
    pub on_ground: bool,
    pub riding_element: bool,
    pub stuck_ice: f32,    // Ice stuck to body makes bender heavier (0..8)
    pub shield_timer: f32, // Avian / Aaizen circular Air Shield
    pub avatar_state: f32, // >0 when Aaizen enters Avatar State (<35% HP)
    pub avatar_used: bool,
    pub hit_cooldown: f32,
    pub ko_timer: f32, // >0 when knocked out (greyscale tumble!)
    pub ko_angle: f32,
    pub mode_uses: [u64; 6],
    pub damage_dealt: f32,
    pub offstage_ko: bool,
}

impl Bender {
    pub fn new(element: Element, pos: Vec2, facing: f32) -> Self {
        let max_hp = element.max_hp();
        Self {
            element,
            pos,
            vel: Vec2::ZERO,
            hp: max_hp,
            max_hp,
            chi: 100.0,
            facing,
            cursor_pos: pos + Vec2::new(facing * 90.0, 0.0),
            cursor_dir: CursorDir::None,
            on_ground: false,
            riding_element: false,
            stuck_ice: 0.0,
            shield_timer: 0.0,
            avatar_state: 0.0,
            avatar_used: false,
            hit_cooldown: 0.0,
            ko_timer: 0.0,
            ko_angle: 0.0,
            mode_uses: [0; 6],
            damage_dealt: 0.0,
            offstage_ko: false,
        }
    }

    pub fn is_alive(&self) -> bool {
        self.hp > 0.0 && !self.offstage_ko
    }

    #[inline]
    pub fn foot_y(&self) -> f32 {
        self.pos.y + BENDER_H * 0.5
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepOutcome {
    pub rewards: [f32; 2],
    pub done: bool,
    pub winner: Option<usize>,
}

/// 2D Eulerian gas/wind velocity field for physically simulated Air & thermal convection.
#[derive(Debug, Clone)]
pub struct WindField {
    pub vel: Vec<Vec2>,
    scratch: Vec<Vec2>,
}

impl WindField {
    pub fn new() -> Self {
        let n = WIND_COLS * WIND_ROWS;
        Self {
            vel: vec![Vec2::ZERO; n],
            scratch: vec![Vec2::ZERO; n],
        }
    }

    pub fn clear(&mut self) {
        self.vel.fill(Vec2::ZERO);
    }

    #[inline]
    fn idx(cx: usize, cy: usize) -> usize {
        cy * WIND_COLS + cx
    }

    /// Inject a gas velocity impulse within a radial footprint.
    pub fn add_impulse(&mut self, pos: Vec2, impulse: Vec2, radius: f32) {
        let min_x = ((pos.x - radius) / WIND_CELL).floor().max(0.0) as usize;
        let max_x = (((pos.x + radius) / WIND_CELL).ceil() as usize).min(WIND_COLS - 1);
        let min_y = ((pos.y - radius) / WIND_CELL).floor().max(0.0) as usize;
        let max_y = (((pos.y + radius) / WIND_CELL).ceil() as usize).min(WIND_ROWS - 1);
        let r2 = radius * radius;
        for cy in min_y..=max_y {
            let wy = (cy as f32 + 0.5) * WIND_CELL;
            for cx in min_x..=max_x {
                let wx = (cx as f32 + 0.5) * WIND_CELL;
                let dx = wx - pos.x;
                let dy = wy - pos.y;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let falloff = 1.0 - (d2 / r2).sqrt();
                    let cell = &mut self.vel[Self::idx(cx, cy)];
                    cell.x = (cell.x + impulse.x * falloff).clamp(-700.0, 700.0);
                    cell.y = (cell.y + impulse.y * falloff).clamp(-700.0, 700.0);
                }
            }
        }
    }

    /// Bilinearly sample gas velocity at world position `pos`.
    #[inline]
    pub fn sample(&self, pos: Vec2) -> Vec2 {
        let gx = (pos.x / WIND_CELL - 0.5).clamp(0.0, (WIND_COLS - 1) as f32);
        let gy = (pos.y / WIND_CELL - 0.5).clamp(0.0, (WIND_ROWS - 1) as f32);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(WIND_COLS - 1);
        let y1 = (y0 + 1).min(WIND_ROWS - 1);
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;

        let v00 = self.vel[Self::idx(x0, y0)];
        let v10 = self.vel[Self::idx(x1, y0)];
        let v01 = self.vel[Self::idx(x0, y1)];
        let v11 = self.vel[Self::idx(x1, y1)];

        let vx0 = v00.x + (v10.x - v00.x) * tx;
        let vx1 = v01.x + (v11.x - v01.x) * tx;
        let vy0 = v00.y + (v10.y - v00.y) * tx;
        let vy1 = v01.y + (v11.y - v01.y) * tx;

        Vec2::new(vx0 + (vx1 - vx0) * ty, vy0 + (vy1 - vy0) * ty)
    }

    /// Diffuse + dissipate gas momentum across neighboring cells (fast 4-neighbor Laplacian).
    pub fn step(&mut self) {
        let diff = 0.18f32;
        let decay = 0.935f32;
        for cy in 0..WIND_ROWS {
            let ym = cy.saturating_sub(1);
            let yp = (cy + 1).min(WIND_ROWS - 1);
            for cx in 0..WIND_COLS {
                let xm = cx.saturating_sub(1);
                let xp = (cx + 1).min(WIND_COLS - 1);
                let c = self.vel[Self::idx(cx, cy)];
                let avg_x = 0.25
                    * (self.vel[Self::idx(xm, cy)].x
                        + self.vel[Self::idx(xp, cy)].x
                        + self.vel[Self::idx(cx, ym)].x
                        + self.vel[Self::idx(cx, yp)].x);
                let avg_y = 0.25
                    * (self.vel[Self::idx(xm, cy)].y
                        + self.vel[Self::idx(xp, cy)].y
                        + self.vel[Self::idx(cx, ym)].y
                        + self.vel[Self::idx(cx, yp)].y);
                let nx = (c.x + (avg_x - c.x) * diff) * decay;
                let ny = (c.y + (avg_y - c.y) * diff) * decay;
                self.scratch[Self::idx(cx, cy)] = if nx * nx + ny * ny < 4.0 {
                    Vec2::ZERO
                } else {
                    Vec2::new(nx, ny)
                };
            }
        }
        std::mem::swap(&mut self.vel, &mut self.scratch);
    }
}

impl Default for WindField {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct Arena {
    pub benders: [Bender; 2],
    /// Vertical excavation depth per terrain column (`0.0` = untouched grass, `>=145.0` = open pit).
    pub terrain_depth: [f32; TERRAIN_COLS],
    pub wind: WindField,
    pub particles: Vec<ElemParticle>,
    pub blocks: Vec<EarthBlock>,
    pub bolts: Vec<LightningBolt>,
    pub vortices: Vec<AirVortex>,
    pub floating_texts: Vec<FloatingText>,
    pub step_count: u32,
    pub visual_fx: bool,
}

impl Arena {
    pub fn new(e0: Element, e1: Element, visual_fx: bool) -> Self {
        Self {
            benders: [
                Bender::new(e0, Vec2::new(STAGE_LEFT + 150.0, FLOOR_Y - BENDER_H * 0.5), 1.0),
                Bender::new(e1, Vec2::new(STAGE_RIGHT - 150.0, FLOOR_Y - BENDER_H * 0.5), -1.0),
            ],
            terrain_depth: [0.0; TERRAIN_COLS],
            wind: WindField::new(),
            particles: Vec::with_capacity(MAX_PARTICLES),
            blocks: Vec::with_capacity(MAX_EARTH_BLOCKS),
            bolts: Vec::with_capacity(4),
            vortices: Vec::with_capacity(4),
            floating_texts: Vec::with_capacity(32),
            step_count: 0,
            visual_fx,
        }
    }

    pub fn reset(&mut self, e0: Element, e1: Element) {
        self.benders[0] = Bender::new(e0, Vec2::new(STAGE_LEFT + 150.0, FLOOR_Y - BENDER_H * 0.5), 1.0);
        self.benders[1] = Bender::new(e1, Vec2::new(STAGE_RIGHT - 150.0, FLOOR_Y - BENDER_H * 0.5), -1.0);
        self.terrain_depth = [0.0; TERRAIN_COLS];
        self.wind.clear();
        self.particles.clear();
        self.blocks.clear();
        self.bolts.clear();
        self.vortices.clear();
        self.floating_texts.clear();
        self.step_count = 0;
    }

    #[inline]
    pub fn terrain_surface_at(&self, x: f32) -> Option<f32> {
        surface_at_depth(&self.terrain_depth, x)
    }

    #[inline]
    pub fn should_mirror(&self, agent_idx: usize) -> bool {
        self.benders[1 - agent_idx].pos.x < self.benders[agent_idx].pos.x
    }

    #[inline]
    pub fn unmirror_action(&self, agent_idx: usize, action: Action) -> Action {
        if self.should_mirror(agent_idx) {
            action.mirrored()
        } else {
            action
        }
    }

    /// Build 56-dim canonical observation vector for fighter `agent_idx` (0 or 1).
    pub fn observe(&self, agent_idx: usize) -> [f32; OBS_DIM] {
        let me = &self.benders[agent_idx];
        let opp = &self.benders[1 - agent_idx];
        let mirror = self.should_mirror(agent_idx);
        let sx = if mirror { -1.0f32 } else { 1.0f32 };

        let mx = if mirror { WORLD_W - me.pos.x } else { me.pos.x };
        let ox = if mirror { WORLD_W - opp.pos.x } else { opp.pos.x };

        let mut obs = [0.0f32; OBS_DIM];
        let mut k = 0;

        // 1. Self state (18)
        obs[k] = (mx / WORLD_W) * 2.0 - 1.0; k += 1;
        obs[k] = (me.pos.y / WORLD_H) * 2.0 - 1.0; k += 1;
        obs[k] = (me.vel.x * sx / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (me.vel.y / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = me.hp / me.max_hp; k += 1;
        obs[k] = me.chi / 100.0; k += 1;
        obs[k] = if me.on_ground || me.riding_element { 1.0 } else { -1.0 }; k += 1;
        obs[k] = if me.riding_element { 1.0 } else { 0.0 }; k += 1;
        obs[k] = (me.stuck_ice / 8.0).clamp(0.0, 1.0); k += 1;
        obs[k] = if me.shield_timer > 0.0 { 1.0 } else { 0.0 }; k += 1;
        obs[k] = if me.avatar_state > 0.0 { 1.0 } else { 0.0 }; k += 1;
        obs[k] = ((mx - STAGE_LEFT) / 500.0).clamp(-0.6, 2.0); k += 1;
        obs[k] = ((STAGE_RIGHT - mx) / 500.0).clamp(-0.6, 2.0); k += 1;
        obs[k + me.element.index()] = 1.0;
        k += Element::COUNT;

        // 2. Opponent relative kinematics & state (16)
        let rel_x = ox - mx;
        let rel_y = opp.pos.y - me.pos.y;
        let dist = (rel_x * rel_x + rel_y * rel_y).sqrt().max(1.0);
        obs[k] = (rel_x / WORLD_W).clamp(-1.5, 1.5); k += 1;
        obs[k] = (rel_y / WORLD_H).clamp(-1.5, 1.5); k += 1;
        obs[k] = rel_x / dist; k += 1;
        obs[k] = rel_y / dist; k += 1;
        obs[k] = (dist / 800.0).clamp(0.0, 1.5); k += 1;
        obs[k] = (opp.vel.x * sx / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (opp.vel.y / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = opp.hp / opp.max_hp; k += 1;
        obs[k] = opp.chi / 100.0; k += 1;
        obs[k] = if opp.on_ground || opp.riding_element { 1.0 } else { -1.0 }; k += 1;
        obs[k] = (opp.stuck_ice / 8.0).clamp(0.0, 1.0); k += 1;
        obs[k + opp.element.index()] = 1.0;
        k += Element::COUNT;

        // 3. Local Terrain / Pit Awareness & Wind at self (5)
        let depth_norm = |wx: f32| -> f32 {
            if wx < STAGE_LEFT || wx > STAGE_RIGHT {
                1.0
            } else {
                let col = (((wx - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                (self.terrain_depth[col] / 145.0).clamp(0.0, 1.0)
            }
        };
        obs[k] = depth_norm(me.pos.x); k += 1;
        obs[k] = depth_norm(me.pos.x + 48.0 * sx); k += 1;
        obs[k] = depth_norm(me.pos.x - 48.0 * sx); k += 1;
        let local_wind = self.wind.sample(me.pos);
        obs[k] = (local_wind.x * sx / 400.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (local_wind.y / 400.0).clamp(-1.5, 1.5); k += 1;

        // 4. Nearby elemental matter awareness (3)
        let mut near_water = 0.0f32;
        let mut near_fire = 0.0f32;
        for p in &self.particles {
            if (p.pos - me.pos).len_sq() < 220.0 * 220.0 {
                match p.kind {
                    ParticleKind::Water | ParticleKind::Ice => near_water += 1.0,
                    ParticleKind::Fire | ParticleKind::BlueFire => near_fire += 1.0,
                    _ => {}
                }
            }
        }
        obs[k] = (near_water / 16.0).clamp(0.0, 1.0); k += 1;
        obs[k] = (near_fire / 16.0).clamp(0.0, 1.0); k += 1;
        let near_blk_cnt = self.blocks.iter().filter(|b| (b.pos - me.pos).len_sq() < 240.0 * 240.0).count();
        obs[k] = (near_blk_cnt as f32 / 4.0).clamp(0.0, 1.0); k += 1;

        // 5. Nearest 2 EarthBlocks (6)
        let mut near_blocks: Vec<(f32, &EarthBlock)> = self
            .blocks
            .iter()
            .map(|b| ((b.pos - me.pos).len_sq(), b))
            .collect();
        near_blocks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for i in 0..2 {
            if let Some((_, b)) = near_blocks.get(i) {
                obs[k] = (((b.pos.x - me.pos.x) * sx) / WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((b.pos.y - me.pos.y) / WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (b.vel.x * sx / 600.0).clamp(-1.5, 1.5);
            }
            k += 3;
        }

        // 6. Nearest 2 hostile particles (8)
        let mut hostile: Vec<(f32, &ElemParticle)> = self
            .particles
            .iter()
            .filter(|p| p.owner != agent_idx && p.kind != ParticleKind::Steam)
            .map(|p| ((p.pos - me.pos).len_sq(), p))
            .collect();
        hostile.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for i in 0..2 {
            if let Some((_, p)) = hostile.get(i) {
                obs[k] = (((p.pos.x - me.pos.x) * sx) / WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((p.pos.y - me.pos.y) / WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (p.vel.x * sx / 700.0).clamp(-1.5, 1.5);
                obs[k + 3] = (p.vel.y / 700.0).clamp(-1.5, 1.5);
            }
            k += 4;
        }

        debug_assert_eq!(k, OBS_DIM);
        obs
    }

    pub fn step_repeated(&mut self, actions: [Action; 2]) -> StepOutcome {
        let mut total_rewards = [0.0f32; 2];
        let mut final_out = StepOutcome {
            rewards: [0.0, 0.0],
            done: false,
            winner: None,
        };
        for _ in 0..ACTION_REPEAT {
            let out = self.step(actions);
            total_rewards[0] += out.rewards[0];
            total_rewards[1] += out.rewards[1];
            final_out = out;
            if out.done {
                break;
            }
        }
        final_out.rewards = total_rewards;
        final_out
    }

    /// Smart heuristic opponent used during early curriculum training.
    pub fn scripted_bot_action(&self, idx: usize, rng: &mut impl Rng) -> Action {
        let me = &self.benders[idx];
        let opp = &self.benders[1 - idx];
        let delta = opp.pos - me.pos;
        let dist = delta.len().max(1.0);

        let mut move_dir = if me.pos.x < STAGE_LEFT + 85.0 {
            2
        } else if me.pos.x > STAGE_RIGHT - 85.0 {
            0
        } else if dist > 310.0 {
            if delta.x >= 0.0 { 2 } else { 0 }
        } else if dist < 110.0 {
            if delta.x >= 0.0 { 0 } else { 2 }
        } else if rng.gen_bool(0.35) {
            rng.gen_range(0..3)
        } else {
            1
        };

        let offstage = me.pos.x < STAGE_LEFT + 20.0 || me.pos.x > STAGE_RIGHT - 20.0;
        let pit_ahead = self.terrain_surface_at(me.pos.x + if move_dir == 2 { 45.0 } else { -45.0 }).is_none();
        let jump = if offstage || pit_ahead || (opp.pos.y < me.pos.y - 70.0 && rng.gen_bool(0.25)) {
            1
        } else {
            0
        };
        if offstage {
            move_dir = if me.pos.x < WORLD_W * 0.5 { 2 } else { 0 };
        }

        let aim_vec = Vec2::new(delta.x + opp.vel.x * 0.18, delta.y + opp.vel.y * 0.12 - 10.0);
        let deg = (-aim_vec.y.atan2(aim_vec.x).to_degrees()).rem_euclid(360.0);
        let cursor_angle = ((deg + 15.0) / 30.0).floor() as usize % 12;
        let cursor_range = if dist < 140.0 { 0 } else { 1 };

        let incoming = self.particles.iter().any(|p| {
            p.owner != idx && p.kind != ParticleKind::Steam && (p.pos - me.pos).len() < 115.0
        });

        let bend_mode = if me.chi < 14.0 {
            0
        } else if incoming && matches!(me.element, Element::Air | Element::Avatar) {
            4
        } else {
            match me.element {
                Element::Water => {
                    if dist < 240.0 && rng.gen_bool(0.35) { 3 } else if rng.gen_bool(0.22) { 5 } else { 1 }
                }
                Element::Earth => {
                    if dist < 210.0 && rng.gen_bool(0.28) { 4 } else if rng.gen_bool(0.38) { 3 } else { 1 }
                }
                Element::Fire => {
                    if me.chi > 35.0 && dist < 400.0 && rng.gen_bool(0.18) { 4 }
                    else if rng.gen_bool(0.35) { 3 }
                    else { 1 }
                }
                Element::Air => {
                    if dist < 220.0 { 3 } else if rng.gen_bool(0.22) { 5 } else { 1 }
                }
                Element::Avatar => {
                    if me.chi > 32.0 && dist < 380.0 && rng.gen_bool(0.2) { 5 }
                    else { rng.gen_range(1..=4) }
                }
            }
        };

        Action {
            move_dir,
            jump,
            cursor_angle,
            cursor_range,
            bend_mode,
        }
    }

    pub fn step(&mut self, actions: [Action; 2]) -> StepOutcome {
        self.step_count += 1;
        let mut rewards = [-0.0008f32, -0.0008f32];

        // 1. Bender movement, Avatar State, chi regen, cursor update, and bending execution
        for i in 0..2 {
            let act = actions[i];
            let opp_pos = self.benders[1 - i].pos;

            {
                let b = &mut self.benders[i];
                b.shield_timer = (b.shield_timer - DT).max(0.0);
                b.hit_cooldown = (b.hit_cooldown - DT).max(0.0);
                b.stuck_ice = (b.stuck_ice - 0.55 * DT).max(0.0);
                b.avatar_state = (b.avatar_state - DT).max(0.0);
                b.cursor_dir = CursorDir::None;

                if b.element == Element::Avatar && !b.avatar_used && b.hp > 0.0 && b.hp <= b.max_hp * 0.35 {
                    b.avatar_used = true;
                    b.avatar_state = 7.0;
                    b.chi = 100.0;
                }

                let base_regen = if act.bend_mode == 0 { 30.0 } else { 12.5 };
                let regen = if b.avatar_state > 0.0 { base_regen * 1.4 } else { base_regen };
                b.chi = (b.chi + regen * DT).min(100.0);

                let dir = angle_index_to_dir(act.cursor_angle);
                let dist = range_index_to_dist(act.cursor_range);
                b.cursor_pos = b.pos + dir * dist;
                if dir.x.abs() > 0.12 {
                    b.facing = dir.x.signum();
                } else {
                    b.facing = if opp_pos.x >= b.pos.x { 1.0 } else { -1.0 };
                }

                let weight_slow = (1.0 - b.stuck_ice * 0.085).clamp(0.35, 1.0);
                let avatar_boost = if b.avatar_state > 0.0 { 1.12 } else { 1.0 };
                let speed = b.element.move_speed() * weight_slow * avatar_boost;
                let target_vx = match act.move_dir {
                    0 => -speed,
                    2 => speed,
                    _ => 0.0,
                };
                let accel = if b.on_ground || b.riding_element { 14.5 } else { 6.0 };
                b.vel.x += (target_vx - b.vel.x) * (accel * DT).min(1.0);

                if act.jump == 1 && (b.on_ground || b.riding_element) {
                    b.vel.y = -b.element.jump_speed() * weight_slow * avatar_boost;
                    b.on_ground = false;
                    b.riding_element = false;
                }
            }

            let mode = act.bend_mode % 6;
            self.benders[i].mode_uses[mode] += 1;
            if mode > 0 {
                let my_pos = self.benders[i].pos;
                let to_opp = (opp_pos - my_pos).normalized();
                let aim_dir = angle_index_to_dir(act.cursor_angle);
                if to_opp.dot(aim_dir) > 0.65 && (opp_pos - my_pos).len() < 620.0 {
                    rewards[i] += 0.0025;
                }

                let extra_dmg = self.execute_bending(i, mode, act.cursor_range);
                if extra_dmg > 0.0 {
                    rewards[i] += extra_dmg * 0.10;
                    rewards[1 - i] -= extra_dmg * 0.07;
                }
            }

            // Stage control & anti-suicide shaping
            let x = self.benders[i].pos.x;
            let y = self.benders[i].pos.y;
            if x > STAGE_LEFT + 50.0 && x < STAGE_RIGHT - 50.0 {
                rewards[i] += 0.0012;
            } else {
                let toward_center = if x < STAGE_LEFT + 50.0 { 1.0 } else { -1.0 };
                if self.benders[i].vel.x * toward_center > 40.0 || self.benders[i].riding_element {
                    rewards[i] += 0.006;
                } else if y > FLOOR_Y - 10.0 {
                    rewards[i] -= 0.012;
                }
            }
            let dist = (opp_pos - self.benders[i].pos).len();
            if dist < 440.0 {
                rewards[i] += 0.0008;
            }
        }

        // 2. Step 2D Eulerian Gas/Wind Field & Vortices
        self.update_vortices();
        self.wind.step();

        // 3. Update elemental particles (SPH fluid water + gas coupling + thermal phase changes)
        self.update_particles(&mut rewards);

        // 4. Update rigid Earth blocks (gravity, block-block collisions, seismic slam, riding, impact)
        self.update_blocks(&mut rewards);

        // 5. Integrate bender physics
        self.integrate_benders(&mut rewards);

        // 6. Update visual-only bolts & floating damage numbers
        for bolt in &mut self.bolts {
            bolt.life -= DT;
        }
        self.bolts.retain(|b| b.life > 0.0);

        if self.visual_fx {
            for ft in &mut self.floating_texts {
                ft.life -= DT;
                ft.pos.y -= 34.0 * DT;
            }
            self.floating_texts.retain(|t| t.life > 0.0);
        }

        // 7. Check win condition (KO or knocked off stage!)
        let alive0 = self.benders[0].is_alive();
        let alive1 = self.benders[1].is_alive();
        let timeout = self.step_count >= MAX_EPISODE_STEPS;

        let (done, winner) = if !alive0 && !alive1 {
            (true, None)
        } else if !alive0 {
            let bonus = if self.benders[0].offstage_ko { 1.0 } else { 0.0 };
            rewards[1] += 5.0 + bonus;
            rewards[0] -= 5.0 + bonus;
            self.benders[0].ko_timer = 1.0;
            self.benders[0].ko_angle = if self.benders[0].vel.x >= 0.0 { 1.38 } else { -1.38 };
            (true, Some(1))
        } else if !alive1 {
            let bonus = if self.benders[1].offstage_ko { 1.0 } else { 0.0 };
            rewards[0] += 5.0 + bonus;
            rewards[1] -= 5.0 + bonus;
            self.benders[1].ko_timer = 1.0;
            self.benders[1].ko_angle = if self.benders[1].vel.x >= 0.0 { 1.38 } else { -1.38 };
            (true, Some(0))
        } else if timeout {
            let r0 = self.benders[0].hp / self.benders[0].max_hp;
            let r1 = self.benders[1].hp / self.benders[1].max_hp;
            if (r0 - r1).abs() > 0.03 {
                let w = if r0 > r1 { 0 } else { 1 };
                rewards[w] += 2.0;
                rewards[1 - w] -= 2.0;
                (true, Some(w))
            } else {
                (true, None)
            }
        } else {
            (false, None)
        };

        StepOutcome {
            rewards,
            done,
            winner,
        }
    }

    fn execute_bending(&mut self, caster: usize, mode: usize, range: usize) -> f32 {
        let elem = self.benders[caster].element;
        let pos = self.benders[caster].pos;
        let cursor = self.benders[caster].cursor_pos;
        let dir = (cursor - pos).normalized();
        let avatar_mult = if self.benders[caster].avatar_state > 0.0 { 1.2 } else { 1.0 };
        let mut instant_dmg = 0.0;

        match (elem, mode) {
            // === WINTER (WATER — SPH Liquid + Glacial Ice) ===
            (Element::Water, 1) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * 500.0, 5, 8.0, 8.5);
                self.push_particles(caster, &[ParticleKind::Water], pos, dir, 195.0, 550.0);
            }
            (Element::Water, 2) => {
                if !self.spend_chi(caster, 1.9) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                let water_count = self.count_nearby_particles(&[ParticleKind::Water], pos, 230.0);
                if water_count < 18 && self.spend_chi(caster, 1.6) {
                    self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 4, 8.5, 9.0);
                }
                self.pull_particles(&[ParticleKind::Water], cursor, 290.0, 22.0, false);
            }
            (Element::Water, 3) => {
                if !self.spend_chi(caster, 5.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let mut converted = 0;
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Water && (p.pos - cursor).len() < 175.0 {
                        p.kind = ParticleKind::Ice;
                        p.temp = -30.0;
                        p.owner = caster;
                        p.vel = dir * 560.0 + Vec2::new(0.0, -25.0);
                        p.ttl = p.ttl.max(4.2);
                        converted += 1;
                    }
                }
                if converted < 3 {
                    self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * 540.0, 3, 8.5, 4.2);
                }
            }
            (Element::Water, 4) => {
                if !self.spend_chi(caster, 2.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Ice && (p.pos - pos).len() < 300.0 {
                        p.kind = ParticleKind::Water;
                        p.temp = 20.0;
                        p.owner = caster;
                        p.ttl = 8.5;
                    }
                }
                self.pull_particles(&[ParticleKind::Water], cursor, 270.0, 18.0, false);
            }
            (Element::Water, 5) => {
                if !self.spend_chi(caster, 5.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 270.0, 740.0);
            }

            // === EVEREST (EARTH — Heavy Rigid Blocks & Walls) ===
            (Element::Earth, 1) => {
                if !self.spend_chi(caster, 7.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                if !self.carve_earth_block(caster, carve_x, 50.0, 42.0, 52.0, dir * 540.0 + Vec2::new(0.0, -140.0)) {
                    self.hurl_blocks(caster, pos, dir, 260.0, 620.0);
                }
            }
            (Element::Earth, 2) => {
                if !self.spend_chi(caster, 2.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                let near_blocks = self.blocks.iter().filter(|b| (b.pos - pos).len() < 200.0).count();
                if near_blocks == 0 && self.spend_chi(caster, 4.0) {
                    let carve_x = self.safe_carve_x(pos.x, pos.x + self.benders[caster].facing * 44.0, self.benders[caster].facing);
                    self.carve_earth_block(caster, carve_x, 52.0, 40.0, 44.0, Vec2::new(0.0, -200.0));
                }
                for b in &mut self.blocks {
                    if (b.pos - cursor).len() < 280.0 {
                        let to_c = cursor - b.pos;
                        b.vel += (to_c * 15.0 - b.vel * 5.0) * DT;
                        b.vel.y -= GRAVITY * DT * 0.95;
                        b.owner = caster;
                    }
                }
            }
            (Element::Earth, 3) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                if !self.carve_earth_block(caster, carve_x, 28.0, 24.0, 24.0, dir * 680.0 + Vec2::new(0.0, -95.0)) {
                    self.hurl_blocks(caster, pos, dir, 250.0, 680.0);
                }
            }
            (Element::Earth, 4) => {
                if !self.spend_chi(caster, 11.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let spawn_x = cursor.x.clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
                self.carve_earth_block(caster, spawn_x, 54.0, 92.0, 92.0, Vec2::new(dir.x * 165.0, -360.0));
            }
            (Element::Earth, 5) => {
                if !self.spend_chi(caster, 5.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.hurl_blocks(caster, pos, dir, 300.0, 720.0);
            }

            // === FENIX (FIRE — Continuous Flames, Swirling Fireball, Blue Fire, Lightning) ===
            (Element::Fire, 1) => {
                if !self.spend_chi(caster, 3.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::Fire, pos + dir * 24.0, dir * 560.0, 4, 8.5, 1.9);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 185.0, 600.0);
                self.wind.add_impulse(pos + dir * 45.0, dir * 75.0 + Vec2::new(0.0, -40.0), 85.0);
            }
            (Element::Fire, 2) => {
                if !self.spend_chi(caster, 2.8) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.spawn_particle_cluster(caster, ParticleKind::Fire, pos + dir * 26.0, dir * 180.0, 3, 9.0, 3.0);
                self.pull_particles(&[ParticleKind::Fire, ParticleKind::BlueFire], cursor, 260.0, 17.5, true);
            }
            (Element::Fire, 3) => {
                if !self.spend_chi(caster, 5.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::BlueFire, pos + dir * 24.0, dir * 690.0, 3, 8.5, 1.85);
                self.wind.add_impulse(pos + dir * 55.0, dir * 110.0 + Vec2::new(0.0, -50.0), 90.0);
            }
            (Element::Fire, 4) => {
                if !self.spend_chi(caster, 20.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                instant_dmg += self.cast_lightning(caster, pos, dir);
            }
            (Element::Fire, 5) => {
                if !self.spend_chi(caster, 4.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 280.0, 760.0);
                self.wind.add_impulse(pos + dir * 65.0, dir * 170.0, 120.0);
            }

            // === AVIAN (AIR — Curved Crescent Waves, Fan Gusts, Swirling Shield, 6-Arm Vortex) ===
            (Element::Air, 1) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_air_crescent(caster, pos + dir * 28.0, dir, 5, 0.52, 620.0, 11.0, 0.68);
                self.wind.add_impulse(pos + dir * 70.0, dir * 260.0, 135.0);
                self.deflect_nearby_elements(caster, pos + dir * 40.0, dir, 165.0, 520.0);
            }
            (Element::Air, 2) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.spawn_air_crescent(caster, cursor, dir * -1.0, 4, 0.45, 420.0, 10.0, 0.55);
                self.wind.add_impulse(cursor, dir * -280.0, 160.0);
                let opp = 1 - caster;
                if (self.benders[opp].pos - cursor).len() < 195.0 {
                    let kb = dir * (-200.0 * self.benders[opp].element.knockback_scale());
                    self.benders[opp].vel += kb;
                }
                self.deflect_nearby_elements(caster, cursor, dir * -1.0, 200.0, 420.0);
            }
            (Element::Air, 3) => {
                if !self.spend_chi(caster, 7.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_air_crescent(caster, pos + dir * 26.0, dir, 7, 0.78, 540.0, 12.5, 0.78);
                self.wind.add_impulse(pos + dir * 90.0, dir * 340.0, 175.0);
                self.deflect_nearby_elements(caster, pos + dir * 50.0, dir, 210.0, 600.0);
                // Air-jump recoil when blasting downward!
                if dir.y > 0.55 {
                    self.benders[caster].vel.y = (self.benders[caster].vel.y - 200.0).max(-540.0);
                }
            }
            (Element::Air, 4) => {
                if !self.spend_chi(caster, 4.8) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.benders[caster].shield_timer = 0.52;
                self.wind.add_impulse(pos, Vec2::new(0.0, -110.0), 100.0);
            }
            (Element::Air, 5) => {
                if !self.spend_chi(caster, 11.0) { return 0.0; }
                let pull = range == 0;
                self.benders[caster].cursor_dir = if pull { CursorDir::Pull } else { CursorDir::Push };
                self.vortices.push(AirVortex {
                    owner: caster,
                    pos: cursor,
                    pull,
                    radius: 112.0,
                    ttl: 1.75,
                });
                if self.vortices.len() > 4 {
                    self.vortices.remove(0);
                }
            }

            // === AAIZEN (THE AVATAR — ALL 4 ELEMENTS + AVATAR STATE) ===
            (Element::Avatar, 1) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let kind = if range == 1 || self.benders[caster].avatar_state > 0.0 {
                    ParticleKind::BlueFire
                } else {
                    ParticleKind::Fire
                };
                self.spawn_particle_cluster(caster, kind, pos + dir * 24.0, dir * (600.0 * avatar_mult), 3, 8.5, 1.9);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 195.0, 620.0 * avatar_mult);
            }
            (Element::Avatar, 2) => {
                if !self.spend_chi(caster, 3.6) { return 0.0; }
                if range == 0 {
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    if self.count_nearby_particles(&[ParticleKind::Water], pos, 200.0) < 14 {
                        self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 4, 8.0, 8.0);
                    }
                    self.pull_particles(&[ParticleKind::Water], cursor, 260.0, 20.0, false);
                } else {
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * (550.0 * avatar_mult), 4, 8.0, 7.5);
                    self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 210.0, 620.0 * avatar_mult);
                }
            }
            (Element::Avatar, 3) => {
                if !self.spend_chi(caster, 8.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                if !self.carve_earth_block(caster, carve_x, 48.0, 40.0, 48.0, dir * (550.0 * avatar_mult) + Vec2::new(0.0, -135.0)) {
                    self.hurl_blocks(caster, pos, dir, 250.0, 640.0 * avatar_mult);
                }
            }
            (Element::Avatar, 4) => {
                if !self.spend_chi(caster, 4.8) { return 0.0; }
                if range == 0 {
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    self.benders[caster].shield_timer = 0.50;
                } else {
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_air_crescent(caster, pos + dir * 28.0, dir, 5, 0.55, 620.0 * avatar_mult, 11.5, 0.70);
                    self.wind.add_impulse(pos + dir * 75.0, dir * (280.0 * avatar_mult), 145.0);
                    self.deflect_nearby_elements(caster, pos + dir * 45.0, dir, 175.0, 540.0 * avatar_mult);
                }
            }
            (Element::Avatar, 5) => {
                if range == 0 {
                    if !self.spend_chi(caster, 5.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * (560.0 * avatar_mult), 3, 8.5, 4.0);
                } else {
                    if !self.spend_chi(caster, 20.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    instant_dmg += self.cast_lightning(caster, pos, dir);
                }
            }
            _ => {}
        }

        instant_dmg
    }

    /// Prevent Everest / Aaizen from excavating a pit directly beneath their own feet when throwing.
    #[inline]
    fn safe_carve_x(&self, caster_x: f32, target_x: f32, dir_x: f32) -> f32 {
        let mut x = target_x;
        if (x - caster_x).abs() < 34.0 {
            let push = if dir_x.abs() > 0.1 { dir_x.signum() } else { 1.0 };
            x = caster_x + push * 44.0;
        }
        x.clamp(STAGE_LEFT + 26.0, STAGE_RIGHT - 26.0)
    }

    fn spend_chi(&mut self, caster: usize, cost: f32) -> bool {
        let eff_cost = if self.benders[caster].avatar_state > 0.0 {
            cost * 0.80
        } else {
            cost
        };
        if self.benders[caster].chi >= eff_cost {
            self.benders[caster].chi -= eff_cost;
            true
        } else {
            false
        }
    }

    fn count_nearby_particles(&self, kinds: &[ParticleKind], center: Vec2, radius: f32) -> usize {
        let r2 = radius * radius;
        self.particles
            .iter()
            .filter(|p| kinds.contains(&p.kind) && (p.pos - center).len_sq() <= r2)
            .count()
    }

    /// Spawn a curved vertical crescent wall/fan of AirWave particles (matching the video's iconic air arcs!).
    #[allow(clippy::too_many_arguments)]
    fn spawn_air_crescent(
        &mut self,
        owner: usize,
        origin: Vec2,
        dir: Vec2,
        count: usize,
        spread_rad: f32,
        speed: f32,
        radius: f32,
        ttl: f32,
    ) {
        let base_ang = dir.y.atan2(dir.x);
        let perp = Vec2::new(-dir.y, dir.x);
        let n = count.max(1);
        for i in 0..n {
            let t = if n == 1 { 0.0 } else { (i as f32 / (n - 1) as f32) * 2.0 - 1.0 };
            let ang = base_ang + t * spread_rad;
            let d = Vec2::new(ang.cos(), ang.sin());
            let offset = perp * (t * 22.0) - dir * (t * t * 10.0);
            self.particles.push(ElemParticle::new(
                owner,
                ParticleKind::AirWave,
                origin + offset,
                d * speed,
                radius,
                ttl,
            ));
        }
        if self.particles.len() > MAX_PARTICLES {
            let excess = self.particles.len() - MAX_PARTICLES;
            self.particles.drain(0..excess);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_particle_cluster(
        &mut self,
        owner: usize,
        kind: ParticleKind,
        origin: Vec2,
        base_vel: Vec2,
        count: usize,
        radius: f32,
        ttl: f32,
    ) {
        let mut rng = rand::thread_rng();
        for _ in 0..count {
            let jitter = Vec2::new(rng.gen_range(-10.0..10.0), rng.gen_range(-10.0..10.0));
            let v_jit = Vec2::new(rng.gen_range(-42.0..42.0), rng.gen_range(-42.0..42.0));
            self.particles.push(ElemParticle::new(
                owner,
                kind,
                origin + jitter,
                base_vel + v_jit,
                radius,
                ttl,
            ));
        }
        if self.particles.len() > MAX_PARTICLES {
            let excess = self.particles.len() - MAX_PARTICLES;
            self.particles.drain(0..excess);
        }
    }

    fn push_particles(&mut self, caster: usize, kinds: &[ParticleKind], origin: Vec2, dir: Vec2, radius: f32, speed: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if kinds.contains(&p.kind) && (p.pos - origin).len_sq() <= r2 {
                p.owner = caster;
                p.vel = dir * speed + Vec2::new(0.0, -32.0);
            }
        }
    }

    fn pull_particles(&mut self, kinds: &[ParticleKind], target: Vec2, radius: f32, strength: f32, swirl: bool) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if kinds.contains(&p.kind) && (p.pos - target).len_sq() <= r2 {
                let to_t = target - p.pos;
                let mut acc = to_t * strength - p.vel * 5.5;
                if swirl {
                    // Tangential swirl makes gathered Fire form a giant spinning fireball!
                    let tang = Vec2::new(-to_t.y, to_t.x).normalized() * 320.0;
                    acc += tang;
                }
                p.vel += acc * DT;
            }
        }
    }

    fn carve_earth_block(&mut self, owner: usize, target_x: f32, w: f32, h: f32, dig_depth: f32, vel: Vec2) -> bool {
        let x = target_x.clamp(STAGE_LEFT + 22.0, STAGE_RIGHT - 22.0);
        let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
        if self.terrain_depth[col] >= 130.0 {
            return false;
        }
        let spawn_y = FLOOR_Y + self.terrain_depth[col] - h * 0.5 - 4.0;
        self.terrain_depth[col] = (self.terrain_depth[col] + dig_depth).min(150.0);

        self.blocks.push(EarthBlock {
            owner,
            pos: Vec2::new(STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W, spawn_y),
            vel,
            w,
            h,
            angle: 0.0,
            ang_vel: vel.x * 0.005,
            hp: (w * h * 0.036).max(26.0),
            heat: 0.0,
            ttl: 14.0,
        });
        if self.blocks.len() > MAX_EARTH_BLOCKS {
            self.blocks.remove(0);
        }
        true
    }

    fn hurl_blocks(&mut self, caster: usize, origin: Vec2, dir: Vec2, radius: f32, speed: f32) {
        let r2 = radius * radius;
        for b in &mut self.blocks {
            if (b.pos - origin).len_sq() <= r2 {
                b.owner = caster;
                b.vel = dir * speed + Vec2::new(0.0, -90.0);
                b.ang_vel = dir.x * 4.5;
            }
        }
    }

    fn cast_lightning(&mut self, caster: usize, origin: Vec2, dir: Vec2) -> f32 {
        let mut rng = rand::thread_rng();
        let mut pts = Vec::with_capacity(9);
        let mut cur = origin + dir * 20.0;
        pts.push(cur);

        let opp = 1 - caster;
        let opp_pos = self.benders[opp].pos;
        let mut hit_opp = false;
        let mut hit_water = false;

        for step in 1..=8 {
            let perp = Vec2::new(-dir.y, dir.x);
            let jag = if step == 8 { 0.0 } else { rng.gen_range(-20.0..20.0) };
            cur = origin + dir * (step as f32 * 54.0) + perp * jag;
            pts.push(cur);

            if (cur - opp_pos).len() < 44.0 {
                hit_opp = true;
            }
            for p in &mut self.particles {
                if p.kind == ParticleKind::Water && (p.pos - cur).len() < 54.0 {
                    p.electrified = 0.7;
                    hit_water = true;
                }
            }
        }

        if hit_water {
            let mut water_zapped_opp = false;
            for p in &mut self.particles {
                if p.kind == ParticleKind::Water {
                    p.electrified = 0.7;
                    if (p.pos - opp_pos).len() < 70.0 {
                        water_zapped_opp = true;
                    }
                }
            }
            if water_zapped_opp {
                hit_opp = true;
            }
        }

        if self.visual_fx {
            self.bolts.push(LightningBolt {
                points: pts,
                life: 0.26,
            });
        }

        if hit_opp {
            let dmg = if hit_water { 27.0 } else { 17.0 };
            self.deal_damage(caster, opp, dmg, dir * 210.0 + Vec2::new(0.0, -110.0), [255, 235, 59]);
            dmg
        } else {
            0.0
        }
    }

    /// Deflect enemy projectiles and push blocks (without double-stacking bender knockback).
    fn deflect_nearby_elements(&mut self, caster: usize, origin: Vec2, dir: Vec2, radius: f32, strength: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if !matches!(p.kind, ParticleKind::Steam | ParticleKind::AirWave)
                && (p.pos - origin).len_sq() <= r2
            {
                p.vel = p.vel * 0.35 + dir * (strength * 0.95);
                if p.owner != caster {
                    p.owner = caster;
                }
            }
        }
        for b in &mut self.blocks {
            if (b.pos - origin).len_sq() <= r2 {
                let inv_m = 1.0 / b.mass();
                b.vel += dir * (strength * 0.42 * inv_m);
                b.ang_vel += dir.x * 2.0 * inv_m;
                b.owner = caster;
            }
        }
    }

    fn update_vortices(&mut self) {
        for v in &mut self.vortices {
            v.ttl -= DT;
            let sign = if v.pull { 1.0 } else { -1.0 };
            let swirl_dir = if v.pull { Vec2::new(0.0, -110.0) } else { Vec2::new(0.0, -160.0) };
            self.wind.add_impulse(v.pos, swirl_dir, v.radius);

            let opp = 1 - v.owner;
            let diff = v.pos - self.benders[opp].pos;
            let dist = diff.len();
            if dist < v.radius && dist > 4.0 {
                let n = diff.normalized();
                let kb_scale = self.benders[opp].element.knockback_scale();
                let tang = Vec2::new(-n.y, n.x) * 140.0;
                self.benders[opp].vel += (n * (340.0 * sign) + tang + Vec2::new(0.0, -120.0)) * (DT * kb_scale);
            }
            for p in &mut self.particles {
                let d = v.pos - p.pos;
                let l = d.len();
                if l < v.radius && l > 2.0 {
                    let n = d * (1.0 / l);
                    let tang = Vec2::new(-n.y, n.x) * 320.0;
                    p.vel += (n * (740.0 * sign) + tang) * DT;
                }
            }
            for b in &mut self.blocks {
                let d = v.pos - b.pos;
                let l = d.len();
                if l < v.radius && l > 2.0 {
                    let n = d * (1.0 / l);
                    b.vel += n * (380.0 * sign * DT / b.mass());
                }
            }
        }
        self.vortices.retain(|v| v.ttl > 0.0);
    }

    fn update_particles(&mut self, rewards: &mut [f32; 2]) {
        let len = self.particles.len();
        let mut alive = vec![true; len];

        // --- PASS A: SPH Fluid Physics for Water (Pressure, Cohesion, XSPH Viscosity) ---
        let mut water_indices: Vec<usize> = Vec::with_capacity(96);
        for (i, p) in self.particles.iter().enumerate() {
            if p.kind == ParticleKind::Water {
                water_indices.push(i);
            }
        }

        let wn = water_indices.len();
        if wn >= 2 {
            let h = 30.0f32;
            let h2 = h * h;
            let mut densities = vec![1.0f32; wn];

            for a in 0..wn {
                let pa = self.particles[water_indices[a]].pos;
                for b in (a + 1)..wn {
                    let d2 = (pa - self.particles[water_indices[b]].pos).len_sq();
                    if d2 < h2 {
                        let q = 1.0 - d2.sqrt() / h;
                        let w = q * q;
                        densities[a] += w;
                        densities[b] += w;
                    }
                }
            }

            let rest_density = 1.65f32;
            let stiffness = 1050.0f32;
            let cohesion = 165.0f32;
            let viscosity = 0.11f32;

            for a in 0..wn {
                self.particles[water_indices[a]].density = densities[a];
            }

            for a in 0..wn {
                let ia = water_indices[a];
                let pa = self.particles[ia].pos;
                let va = self.particles[ia].vel;
                let press_a = (densities[a] - rest_density).max(0.0);

                for b in (a + 1)..wn {
                    let ib = water_indices[b];
                    let diff = pa - self.particles[ib].pos;
                    let d2 = diff.len_sq();
                    if d2 < h2 && d2 > 0.25 {
                        let d = d2.sqrt();
                        let dir = diff * (1.0 / d);
                        let q = 1.0 - d / h;

                        let press_b = (densities[b] - rest_density).max(0.0);
                        let p_force = (press_a + press_b) * 0.5 * stiffness * q
                            + if d < 14.0 { (14.0 - d) * 34.0 } else { 0.0 };
                        let c_force = if d > 15.0 { -cohesion * q * (1.0 - q) } else { 0.0 };
                        let total_f = (p_force + c_force) * DT;

                        let dv = self.particles[ib].vel - va;
                        let visc_impulse = dv * (viscosity * q);

                        self.particles[ia].vel += dir * total_f + visc_impulse;
                        self.particles[ib].vel += dir * (-total_f) - visc_impulse;
                    }
                }
            }
        }

        // --- PASS B: Integrate kinematics, 2D WindField, Terrain & Solid-Block collisions ---
        for i in 0..len {
            let wind_v = self.wind.sample(self.particles[i].pos);
            let p = &mut self.particles[i];
            p.ttl -= DT;
            p.electrified = (p.electrified - DT).max(0.0);

            match p.kind {
                ParticleKind::Water => {
                    p.vel.y += GRAVITY * 0.92 * DT;
                    p.vel += (wind_v - p.vel) * (0.85 * DT);
                    p.vel.x *= 0.996;
                    p.temp += (20.0 - p.temp) * (0.20 * DT);
                    if p.temp <= -4.0 {
                        p.kind = ParticleKind::Ice;
                    } else if p.temp >= 100.0 {
                        p.kind = ParticleKind::Steam;
                        p.ttl = 0.7;
                    }
                }
                ParticleKind::Ice => {
                    p.vel.y += GRAVITY * 0.85 * DT;
                    p.vel += wind_v * (0.40 * DT);
                    p.temp += (15.0 - p.temp) * (0.06 * DT);
                    if p.temp >= 5.0 {
                        p.kind = ParticleKind::Water;
                        p.ttl = p.ttl.max(6.0);
                    }
                }
                ParticleKind::Fire | ParticleKind::BlueFire => {
                    let buoy = if p.kind == ParticleKind::BlueFire { 165.0 } else { 130.0 };
                    p.vel.y -= buoy * DT;
                    p.vel += wind_v * (1.5 * DT);
                    p.vel = p.vel * 0.985;
                }
                ParticleKind::AirWave => {
                    p.radius = (p.radius + 10.0 * DT).min(20.0);
                    p.vel = p.vel * 0.962;
                }
                ParticleKind::Steam => {
                    p.vel.y -= 170.0 * DT;
                    p.vel += wind_v * (2.0 * DT);
                    p.vel.x *= 0.96;
                }
            }

            if p.kind == ParticleKind::AirWave {
                let ppos = p.pos;
                let pvel = p.vel;
                self.wind.add_impulse(ppos, pvel * 0.14, 52.0);
            } else if matches!(p.kind, ParticleKind::Fire | ParticleKind::BlueFire) && i % 4 == 0 {
                let ppos = p.pos;
                self.wind.add_impulse(ppos, Vec2::new(0.0, -26.0), 46.0);
            }

            let p = &mut self.particles[i];
            p.pos += p.vel * DT;

            if p.ttl <= 0.0 || p.pos.x < -80.0 || p.pos.x > WORLD_W + 80.0 || p.pos.y > WORLD_H + 80.0 || p.pos.y < -120.0 {
                alive[i] = false;
                continue;
            }

            // Terrain floor collision (Water pools smoothly & splashes!)
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, p.pos.x) {
                if p.pos.y + p.radius >= surf_y {
                    p.pos.y = surf_y - p.radius;
                    match p.kind {
                        ParticleKind::Water => {
                            if p.vel.y > 140.0 {
                                let splash = p.vel.y * 0.24;
                                p.vel.x += if i % 2 == 0 { splash } else { -splash };
                            }
                            p.vel.y = -p.vel.y * 0.06;
                            p.vel.x *= 0.95;
                        }
                        ParticleKind::Ice => {
                            p.vel.y = -p.vel.y * 0.18;
                            p.vel.x *= 0.90;
                        }
                        ParticleKind::Fire | ParticleKind::BlueFire => {
                            p.vel.y = -32.0;
                            p.vel.x *= 0.85;
                        }
                        _ => {
                            p.vel.y = 0.0;
                        }
                    }
                }
            }

            if p.kind == ParticleKind::Steam {
                continue;
            }

            let p_owner = p.owner;
            let p_pos = p.pos;
            let p_vel = p.vel;
            let p_kind = p.kind;
            let p_rad = p.radius;

            let target = 1 - p_owner;
            let t_pos = self.benders[target].pos;

            // Air Shield repulsion around opponent
            if self.benders[target].shield_timer > 0.0 && (p_pos - t_pos).len() < 56.0 {
                let out_dir = (p_pos - t_pos).normalized();
                self.particles[i].vel = out_dir * 520.0;
                self.particles[i].owner = target;
                rewards[target] += 0.12;
                continue;
            }

            // EarthBlocks physically block ALL enemy projectiles (Fire, Water, Ice, AND AirWave!)
            let mut hit_block = false;
            for blk in &mut self.blocks {
                let dx = p_pos.x - blk.pos.x;
                let dy = p_pos.y - blk.pos.y;
                if dx.abs() < blk.w * 0.5 + p_rad && dy.abs() < blk.h * 0.5 + p_rad {
                    match p_kind {
                        ParticleKind::Fire | ParticleKind::BlueFire => {
                            blk.heat += if p_kind == ParticleKind::BlueFire { 0.15 } else { 0.085 };
                            blk.hp -= if p_kind == ParticleKind::BlueFire { 6.0 } else { 3.5 };
                            if blk.heat >= 1.0 || blk.hp <= 0.0 {
                                rewards[p_owner] += 0.15;
                            }
                            hit_block = true;
                            break;
                        }
                        ParticleKind::Water => {
                            if dx.abs() / blk.w > dy.abs() / blk.h {
                                self.particles[i].vel.x = dx.signum() * self.particles[i].vel.x.abs().max(85.0) * 0.55;
                            } else {
                                self.particles[i].vel.y = dy.signum() * self.particles[i].vel.y.abs().max(55.0) * 0.35;
                            }
                            blk.vel += p_vel * (0.014 / blk.mass());
                            blk.heat = (blk.heat - 0.05).max(0.0);
                            break;
                        }
                        ParticleKind::Ice => {
                            blk.hp -= 3.5;
                            blk.vel += p_vel * (0.028 / blk.mass());
                            hit_block = true;
                            break;
                        }
                        ParticleKind::AirWave => {
                            // AirWave is blocked by solid earth wall & transfers momentum!
                            blk.vel += p_vel * (0.065 / blk.mass());
                            blk.ang_vel += p_vel.x * 0.002 / blk.mass();
                            hit_block = true;
                            break;
                        }
                        ParticleKind::Steam => {}
                    }
                }
            }
            if hit_block {
                alive[i] = false;
                continue;
            }

            // Hit opponent bender
            if (p_pos.x - t_pos.x).abs() < BENDER_W * 0.5 + p_rad
                && (p_pos.y - t_pos.y).abs() < BENDER_H * 0.5 + p_rad
            {
                let speed = p_vel.len();
                let (dmg, kb, color, extra_reward) = match p_kind {
                    ParticleKind::Water => {
                        let d = (2.4 + speed * 0.011).clamp(2.4, 9.5);
                        (d, p_vel.normalized() * 130.0, [52, 152, 245], 0.0)
                    }
                    ParticleKind::Ice => {
                        self.benders[target].stuck_ice = (self.benders[target].stuck_ice + 1.15).min(8.0);
                        let d = (4.6 + speed * 0.015).clamp(4.6, 14.0);
                        (d, p_vel.normalized() * 160.0, [144, 224, 255], 0.14)
                    }
                    ParticleKind::Fire => {
                        (3.6, p_vel.normalized() * 80.0, [255, 138, 43], 0.0)
                    }
                    ParticleKind::BlueFire => {
                        (5.4, p_vel.normalized() * 110.0, [64, 196, 255], 0.04)
                    }
                    ParticleKind::AirWave => {
                        // Balanced video-accurate Air: low HP chip (1.8), crisp knockback!
                        (1.8, p_vel.normalized() * 175.0 + Vec2::new(0.0, -45.0), [224, 247, 250], 0.04)
                    }
                    ParticleKind::Steam => (0.0, Vec2::ZERO, [200, 200, 200], 0.0),
                };
                if dmg > 0.0 {
                    self.deal_damage(p_owner, target, dmg, kb, color);
                    rewards[p_owner] += dmg * 0.10 + extra_reward;
                    rewards[target] -= dmg * 0.07;
                }
                alive[i] = false;
            }
        }

        // --- PASS C: Pairwise Thermal & Elemental Interactions ---
        for i in 0..len {
            if !alive[i] { continue; }
            let ki = self.particles[i].kind;
            if !matches!(ki, ParticleKind::Fire | ParticleKind::BlueFire) {
                continue;
            }
            let pi = self.particles[i].pos;
            for j in 0..len {
                if !alive[j] || i == j { continue; }
                let kj = self.particles[j].kind;
                if matches!(kj, ParticleKind::Water | ParticleKind::Ice) {
                    if (pi - self.particles[j].pos).len_sq() < 26.0 * 26.0 {
                        self.particles[i].kind = ParticleKind::Steam;
                        self.particles[i].temp = 120.0;
                        self.particles[i].vel = Vec2::new(0.0, -75.0);
                        self.particles[i].ttl = 0.7;
                        if kj == ParticleKind::Ice {
                            self.particles[j].kind = ParticleKind::Water;
                            self.particles[j].temp = 25.0;
                            self.particles[j].ttl = 7.5;
                        } else {
                            self.particles[j].kind = ParticleKind::Steam;
                            self.particles[j].temp = 120.0;
                            self.particles[j].vel = Vec2::new(0.0, -65.0);
                            self.particles[j].ttl = 0.7;
                        }
                        break;
                    }
                }
            }
        }

        let mut idx = 0;
        self.particles.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
    }

    fn update_blocks(&mut self, rewards: &mut [f32; 2]) {
        let mut debris_to_spawn: Vec<EarthBlock> = Vec::new();
        let len = self.blocks.len();
        let mut alive = vec![true; len];

        for i in 0..len {
            let wind_v = self.wind.sample(self.blocks[i].pos);
            let inv_m = 1.0 / self.blocks[i].mass();
            let b = &mut self.blocks[i];
            b.ttl -= DT;
            b.vel.y += GRAVITY * DT;
            b.vel += wind_v * (0.24 * inv_m * DT);
            b.vel.x *= 0.992;
            b.pos += b.vel * DT;
            b.angle += b.ang_vel * DT;
            b.ang_vel *= 0.96;

            if b.ttl <= 0.0 || b.pos.y > WORLD_H + 120.0 || b.pos.x < -120.0 || b.pos.x > WORLD_W + 120.0 {
                alive[i] = false;
                continue;
            }

            if b.heat >= 1.0 || b.hp <= 0.0 {
                alive[i] = false;
                if b.w > 30.0 {
                    for s in [-1.0f32, 1.0] {
                        debris_to_spawn.push(EarthBlock {
                            owner: b.owner,
                            pos: b.pos + Vec2::new(s * 12.0, -6.0),
                            vel: Vec2::new(s * 175.0, -190.0),
                            w: 22.0,
                            h: 20.0,
                            angle: s * 0.3,
                            ang_vel: s * 4.5,
                            hp: 16.0,
                            heat: 0.75,
                            ttl: 3.5,
                        });
                    }
                }
                continue;
            }

            // Floor landing + seismic slam
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, b.pos.x) {
                if b.pos.y + b.h * 0.5 >= surf_y {
                    let impact_vy = b.vel.y;
                    let blk_pos = b.pos;
                    let blk_owner = b.owner;
                    let blk_mass = b.mass();

                    b.pos.y = surf_y - b.h * 0.5;
                    b.vel.y = -b.vel.y * 0.16;
                    if b.vel.y.abs() < 25.0 {
                        b.vel.y = 0.0;
                    }
                    b.vel.x *= 0.82;
                    // Settle angle smoothly toward nearest 90-degree multiple
                    let snap = (b.angle / std::f32::consts::FRAC_PI_2).round() * std::f32::consts::FRAC_PI_2;
                    b.angle += (snap - b.angle) * 0.18;
                    b.ang_vel *= 0.7;

                    if impact_vy > 280.0 && blk_mass >= 1.2 {
                        let opp = 1 - blk_owner;
                        let dx = self.benders[opp].pos.x - blk_pos.x;
                        if self.benders[opp].on_ground && dx.abs() < 120.0 {
                            self.benders[opp].vel.y -= 170.0;
                            self.benders[opp].vel.x += dx.signum() * 125.0;
                            self.benders[opp].on_ground = false;
                        }
                    }
                }
            }

            // Air Shield deflects incoming EarthBlocks!
            let owner = self.blocks[i].owner;
            let target = 1 - owner;
            let t_pos = self.benders[target].pos;
            let b_pos = self.blocks[i].pos;
            let b_vel = self.blocks[i].vel;
            let b_w = self.blocks[i].w;
            let b_h = self.blocks[i].h;
            let speed = b_vel.len();

            if self.benders[target].shield_timer > 0.0 && (b_pos - t_pos).len() < 64.0 {
                let out_dir = (b_pos - t_pos).normalized();
                self.blocks[i].vel = out_dir * (360.0 / self.blocks[i].mass());
                self.blocks[i].owner = target;
                rewards[target] += 0.14;
                continue;
            }

            // Crushing impact damage on opponent bender
            if speed > 115.0
                && (b_pos.x - t_pos.x).abs() < (b_w + BENDER_W) * 0.50
                && (b_pos.y - t_pos.y).abs() < (b_h + BENDER_H) * 0.50
            {
                let mass_factor = (b_w * b_h / 1600.0).clamp(0.55, 2.2);
                let dmg = (speed * 0.045 * mass_factor).clamp(10.0, 44.0);
                let kb = b_vel.normalized() * (220.0 * mass_factor) + Vec2::new(0.0, -120.0);
                self.deal_damage(owner, target, dmg, kb, [188, 150, 110]);
                rewards[owner] += dmg * 0.10;
                rewards[target] -= dmg * 0.07;
                self.blocks[i].vel = self.blocks[i].vel * 0.32;
                self.blocks[i].hp -= 10.0;
            }
        }

        // Rigid block-block momentum transfer
        for i in 0..len {
            if !alive[i] { continue; }
            for j in (i + 1)..len {
                if !alive[j] { continue; }
                let dx = self.blocks[j].pos.x - self.blocks[i].pos.x;
                let dy = self.blocks[j].pos.y - self.blocks[i].pos.y;
                let min_x = (self.blocks[i].w + self.blocks[j].w) * 0.48;
                let min_y = (self.blocks[i].h + self.blocks[j].h) * 0.48;
                if dx.abs() < min_x && dy.abs() < min_y {
                    let n = Vec2::new(dx, dy).normalized();
                    let rel_v = self.blocks[j].vel - self.blocks[i].vel;
                    let sep = rel_v.dot(n);
                    if sep < 0.0 {
                        let mi = self.blocks[i].mass();
                        let mj = self.blocks[j].mass();
                        let imp = -1.35 * sep / (1.0 / mi + 1.0 / mj);
                        self.blocks[i].vel += n * (-imp / mi);
                        self.blocks[j].vel += n * (imp / mj);
                        self.blocks[i].ang_vel += n.y * 1.5;
                        self.blocks[j].ang_vel -= n.y * 1.5;
                        self.blocks[i].hp -= 3.5;
                        self.blocks[j].hp -= 3.5;
                    }
                }
            }
        }

        let mut idx = 0;
        self.blocks.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
        for d in debris_to_spawn {
            if self.blocks.len() < MAX_EARTH_BLOCKS {
                self.blocks.push(d);
            }
        }
    }

    fn integrate_benders(&mut self, rewards: &mut [f32; 2]) {
        for i in 0..2 {
            let prev_foot = self.benders[i].foot_y();
            let extra_ice_grav = self.benders[i].stuck_ice * 140.0;

            let wind_v = self.wind.sample(self.benders[i].pos);
            let wind_scale = if self.benders[i].element == Element::Air {
                0.28
            } else {
                0.45 * self.benders[i].element.knockback_scale()
            };
            self.benders[i].vel += wind_v * (wind_scale * DT);

            self.benders[i].vel.y += (GRAVITY + extra_ice_grav) * DT;
            self.benders[i].vel.x = self.benders[i].vel.x.clamp(-760.0, 760.0);
            self.benders[i].vel.y = self.benders[i].vel.y.clamp(-780.0, 860.0);
            self.benders[i].pos += self.benders[i].vel * DT;
            self.benders[i].on_ground = false;
            self.benders[i].riding_element = false;

            // 1. Water-cloud / fluid wave riding!
            let bx = self.benders[i].pos.x;
            let foot = self.benders[i].foot_y();
            let mut support_n = 0;
            let mut avg_vy = 0.0f32;
            let mut avg_vx = 0.0f32;
            for p in &self.particles {
                if p.kind == ParticleKind::Water
                    && (p.pos.x - bx).abs() < 40.0
                    && p.pos.y >= foot - 14.0
                    && p.pos.y <= foot + 40.0
                {
                    support_n += 1;
                    avg_vx += p.vel.x;
                    avg_vy += p.vel.y;
                }
            }
            if support_n >= 3 {
                let n = support_n as f32;
                let target_vy = (avg_vy / n).clamp(-360.0, 40.0);
                if self.benders[i].vel.y > target_vy {
                    self.benders[i].vel.y = target_vy;
                }
                self.benders[i].vel.x += (avg_vx / n - self.benders[i].vel.x) * 4.5 * DT;
                self.benders[i].riding_element = true;
            }

            // 2. Earth-block riding!
            for blk in &self.blocks {
                let top = blk.pos.y - blk.h * 0.5;
                if (bx - blk.pos.x).abs() < (blk.w + BENDER_W) * 0.48
                    && self.benders[i].vel.y >= blk.vel.y - 30.0
                    && prev_foot <= top + 18.0
                    && self.benders[i].foot_y() >= top
                {
                    self.benders[i].pos.y = top - BENDER_H * 0.5;
                    self.benders[i].vel.y = blk.vel.y.min(0.0);
                    self.benders[i].vel.x += (blk.vel.x - self.benders[i].vel.x) * 5.0 * DT;
                    self.benders[i].on_ground = true;
                    self.benders[i].riding_element = true;
                }
            }

            // 3. Stage terrain collision
            if let Some(surf_y) = self.terrain_surface_at(self.benders[i].pos.x) {
                if self.benders[i].foot_y() >= surf_y && prev_foot <= surf_y + 24.0 {
                    self.benders[i].pos.y = surf_y - BENDER_H * 0.5;
                    self.benders[i].vel.y = 0.0;
                    self.benders[i].on_ground = true;
                }
            }

            if self.benders[i].pos.y < 36.0 {
                self.benders[i].pos.y = 36.0;
                self.benders[i].vel.y = self.benders[i].vel.y.max(0.0);
            }

            // 4. Ring-out check
            if self.benders[i].pos.y > WORLD_H + 35.0
                || self.benders[i].pos.x < -70.0
                || self.benders[i].pos.x > WORLD_W + 70.0
            {
                self.benders[i].offstage_ko = true;
                self.benders[i].hp = 0.0;
                rewards[i] -= 1.2;
                rewards[1 - i] += 1.2;
            }
        }
    }

    fn deal_damage(&mut self, attacker: usize, victim: usize, dmg: f32, kb: Vec2, color: [u8; 3]) {
        let v = &mut self.benders[victim];
        if !v.is_alive() {
            return;
        }
        v.hp = (v.hp - dmg).max(0.0);
        let kb_scale = v.element.knockback_scale();
        v.vel += kb * kb_scale;
        self.benders[attacker].damage_dealt += dmg;

        if self.visual_fx && dmg >= 1.5 {
            let pos = self.benders[victim].pos + Vec2::new(0.0, -34.0);
            self.floating_texts.push(FloatingText {
                pos,
                text: format!("{:.0}", dmg),
                color,
                life: 0.72,
            });
            if self.floating_texts.len() > 28 {
                self.floating_texts.remove(0);
            }
        }
    }
}
