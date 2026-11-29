use crate::sim::elements::Element;
use crate::sim::physics::{
    angle_index_to_dir, range_index_to_dist, Vec2, BENDER_H, BENDER_W, DT, FLOOR_Y, GRAVITY,
    MAX_EPISODE_STEPS, STAGE_LEFT, STAGE_RIGHT, TERRAIN_COLS, TERRAIN_COL_W, WORLD_H, WORLD_W,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const OBS_DIM: usize = 44;

fn surface_at_depth(terrain_depth: &[f32; TERRAIN_COLS], x: f32) -> Option<f32> {
    if x < STAGE_LEFT || x > STAGE_RIGHT {
        return None;
    }
    let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
    let d = terrain_depth[col];
    if d >= 145.0 { None } else { Some(FLOOR_Y + d) }
}

const MAX_PARTICLES: usize = 180;
const MAX_EARTH_BLOCKS: usize = 14;

/// Factored multi-discrete action matching the video's movement + bending cursor + bend mode.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Action {
    /// 0 = Left, 1 = Idle, 2 = Right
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
    pub stuck_ice: f32,     // Ice stuck to body makes bender heavier (0..8)
    pub shield_timer: f32,  // Avian / Aaizen circular Air Shield
    pub hit_cooldown: f32,  // Brief i-frame for multi-particle damage aggregation
    pub ko_timer: f32,      // >0 when knocked out (greyscale tumble!)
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

#[derive(Debug, Clone)]
pub struct Arena {
    pub benders: [Bender; 2],
    /// Vertical excavation depth per terrain column (`0.0` = untouched grass, `>=140.0` = open pit).
    pub terrain_depth: [f32; TERRAIN_COLS],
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
                Bender::new(e0, Vec2::new(STAGE_LEFT + 130.0, FLOOR_Y - BENDER_H * 0.5), 1.0),
                Bender::new(e1, Vec2::new(STAGE_RIGHT - 130.0, FLOOR_Y - BENDER_H * 0.5), -1.0),
            ],
            terrain_depth: [0.0; TERRAIN_COLS],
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
        self.benders[0] = Bender::new(e0, Vec2::new(STAGE_LEFT + 130.0, FLOOR_Y - BENDER_H * 0.5), 1.0);
        self.benders[1] = Bender::new(e1, Vec2::new(STAGE_RIGHT - 130.0, FLOOR_Y - BENDER_H * 0.5), -1.0);
        self.terrain_depth = [0.0; TERRAIN_COLS];
        self.particles.clear();
        self.blocks.clear();
        self.bolts.clear();
        self.vortices.clear();
        self.floating_texts.clear();
        self.step_count = 0;
    }

    /// Surface Y of terrain at world X, or `None` if off-stage or dug completely through.
    #[inline]
    pub fn terrain_surface_at(&self, x: f32) -> Option<f32> {
        if x < STAGE_LEFT || x > STAGE_RIGHT {
            return None;
        }
        let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
        let d = self.terrain_depth[col];
        if d >= 145.0 {
            None
        } else {
            Some(FLOOR_Y + d)
        }
    }

    /// Build 44-dim normalized observation vector for fighter `agent_idx` (0 or 1).
    pub fn observe(&self, agent_idx: usize) -> [f32; OBS_DIM] {
        let me = &self.benders[agent_idx];
        let opp = &self.benders[1 - agent_idx];
        let mut obs = [0.0f32; OBS_DIM];
        let mut k = 0;

        // Self (17)
        obs[k] = (me.pos.x / WORLD_W) * 2.0 - 1.0; k += 1;
        obs[k] = (me.pos.y / WORLD_H) * 2.0 - 1.0; k += 1;
        obs[k] = (me.vel.x / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (me.vel.y / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = me.hp / me.max_hp; k += 1;
        obs[k] = me.chi / 100.0; k += 1;
        obs[k] = if me.on_ground || me.riding_element { 1.0 } else { -1.0 }; k += 1;
        obs[k] = me.facing; k += 1;
        obs[k] = (me.stuck_ice / 8.0).clamp(0.0, 1.0); k += 1;
        obs[k] = if me.shield_timer > 0.0 { 1.0 } else { 0.0 }; k += 1;
        obs[k] = ((me.pos.x - STAGE_LEFT) / 500.0).clamp(-0.5, 2.0); k += 1;
        obs[k] = ((STAGE_RIGHT - me.pos.x) / 500.0).clamp(-0.5, 2.0); k += 1;
        obs[k + me.element.index()] = 1.0;
        k += Element::COUNT;

        // Opponent (13)
        obs[k] = (opp.pos.x - me.pos.x) / WORLD_W; k += 1;
        obs[k] = (opp.pos.y - me.pos.y) / WORLD_H; k += 1;
        obs[k] = (opp.vel.x / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (opp.vel.y / 500.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = opp.hp / opp.max_hp; k += 1;
        obs[k] = opp.chi / 100.0; k += 1;
        obs[k] = if opp.on_ground || opp.riding_element { 1.0 } else { -1.0 }; k += 1;
        obs[k] = (opp.stuck_ice / 8.0).clamp(0.0, 1.0); k += 1;
        obs[k + opp.element.index()] = 1.0;
        k += Element::COUNT;

        // Nearest 2 EarthBlocks (6)
        let mut near_blocks: Vec<(f32, &EarthBlock)> = self
            .blocks
            .iter()
            .map(|b| ((b.pos - me.pos).len_sq(), b))
            .collect();
        near_blocks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for i in 0..2 {
            if let Some((_, b)) = near_blocks.get(i) {
                obs[k] = ((b.pos.x - me.pos.x) / WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((b.pos.y - me.pos.y) / WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (b.vel.x / 600.0).clamp(-1.5, 1.5);
            }
            k += 3;
        }

        // Nearest 2 hostile particles (8)
        let mut hostile: Vec<(f32, &ElemParticle)> = self
            .particles
            .iter()
            .filter(|p| p.owner != agent_idx && p.kind != ParticleKind::Steam)
            .map(|p| ((p.pos - me.pos).len_sq(), p))
            .collect();
        hostile.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for i in 0..2 {
            if let Some((_, p)) = hostile.get(i) {
                obs[k] = ((p.pos.x - me.pos.x) / WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((p.pos.y - me.pos.y) / WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (p.vel.x / 700.0).clamp(-1.5, 1.5);
                obs[k + 3] = (p.vel.y / 700.0).clamp(-1.5, 1.5);
            }
            k += 4;
        }

        debug_assert_eq!(k, OBS_DIM);
        obs
    }

    pub fn step(&mut self, actions: [Action; 2]) -> StepOutcome {
        self.step_count += 1;
        let mut rewards = [-0.001f32, -0.001f32];

        // 1. Bender movement, chi regen, cursor update, and bending execution
        for i in 0..2 {
            let act = actions[i];
            let opp_pos = self.benders[1 - i].pos;

            {
                let b = &mut self.benders[i];
                b.shield_timer = (b.shield_timer - DT).max(0.0);
                b.hit_cooldown = (b.hit_cooldown - DT).max(0.0);
                b.stuck_ice = (b.stuck_ice - 0.65 * DT).max(0.0);
                b.cursor_dir = CursorDir::None;

                // Chi replenishes over time (faster when resting in bend_mode == 0)
                let regen = if act.bend_mode == 0 { 28.0 } else { 11.0 };
                b.chi = (b.chi + regen * DT).min(100.0);

                let dir = angle_index_to_dir(act.cursor_angle);
                let dist = range_index_to_dist(act.cursor_range);
                b.cursor_pos = b.pos + dir * dist;
                if dir.x.abs() > 0.12 {
                    b.facing = dir.x.signum();
                } else {
                    b.facing = if opp_pos.x >= b.pos.x { 1.0 } else { -1.0 };
                }

                // Weight penalty from stuck ice (exact mechanic from video!)
                let weight_slow = (1.0 - b.stuck_ice * 0.085).clamp(0.35, 1.0);
                let speed = b.element.move_speed() * weight_slow;
                let target_vx = match act.move_dir {
                    0 => -speed,
                    2 => speed,
                    _ => 0.0,
                };
                let accel = if b.on_ground || b.riding_element { 14.0 } else { 5.5 };
                b.vel.x += (target_vx - b.vel.x) * (accel * DT).min(1.0);

                if act.jump == 1 && (b.on_ground || b.riding_element) {
                    b.vel.y = -b.element.jump_speed() * weight_slow;
                    b.on_ground = false;
                    b.riding_element = false;
                }
            }

            let mode = act.bend_mode % 6;
            self.benders[i].mode_uses[mode] += 1;
            if mode > 0 {
                let extra_dmg = self.execute_bending(i, mode, act.cursor_range);
                if extra_dmg > 0.0 {
                    rewards[i] += extra_dmg * 0.085;
                    rewards[1 - i] -= extra_dmg * 0.055;
                }
            }

            // Slight shaping for staying on stage & engaging opponent
            let x = self.benders[i].pos.x;
            if x > STAGE_LEFT + 40.0 && x < STAGE_RIGHT - 40.0 {
                rewards[i] += 0.0005;
            }
            if (opp_pos - self.benders[i].pos).len() < 520.0 {
                rewards[i] += 0.0004;
            }
        }

        // 2. Update vortices (push/pull benders, particles, and blocks)
        self.update_vortices();

        // 3. Update elemental particles + elemental interactions (Fire+Water->Steam, Fire+Ice->Melt, Fire+Earth->Heat/Break)
        self.update_particles(&mut rewards);

        // 4. Update rigid Earth blocks (gravity, riding, impact damage)
        self.update_blocks(&mut rewards);

        // 5. Integrate bender physics (including water-cloud riding, stuck-ice gravity, stage & ledge ring-out!)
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
            rewards[1] += 4.0;
            rewards[0] -= 4.0;
            self.benders[0].ko_timer = 1.0;
            (true, Some(1))
        } else if !alive1 {
            rewards[0] += 4.0;
            rewards[1] -= 4.0;
            self.benders[1].ko_timer = 1.0;
            (true, Some(0))
        } else if timeout {
            let r0 = self.benders[0].hp / self.benders[0].max_hp;
            let r1 = self.benders[1].hp / self.benders[1].max_hp;
            if (r0 - r1).abs() > 0.03 {
                let w = if r0 > r1 { 0 } else { 1 };
                rewards[w] += 1.5;
                rewards[1 - w] -= 1.5;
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
        let mut instant_dmg = 0.0;

        match (elem, mode) {
            // === WINTER (WATER) ===
            // 1: Pull water from pouch & throw in target direction (> > > O)
            (Element::Water, 1) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * 520.0, 3, 7.5, 4.5);
                self.push_particles(caster, &[ParticleKind::Water], pos, dir, 175.0, 560.0);
            }
            // 2: Draw water to target location (< < < O) — holding under feet lets Winter RIDE water!
            (Element::Water, 2) => {
                if !self.spend_chi(caster, 2.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                // If little water nearby, pull a little from pouch first
                let water_count = self.count_nearby_particles(&[ParticleKind::Water], pos, 200.0);
                if water_count < 8 && self.spend_chi(caster, 2.0) {
                    self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 2, 8.0, 5.5);
                }
                self.pull_particles(&[ParticleKind::Water], cursor, 260.0, 18.0);
            }
            // 3: Turn Water -> Ice OR create Ice directly from pouch
            (Element::Water, 3) => {
                if !self.spend_chi(caster, 5.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let mut converted = 0;
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Water && (p.pos - cursor).len() < 150.0 {
                        p.kind = ParticleKind::Ice;
                        p.owner = caster;
                        p.vel = dir * 560.0;
                        p.ttl = p.ttl.max(3.2);
                        converted += 1;
                    }
                }
                if converted < 2 {
                    self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * 540.0, 2, 8.0, 3.8);
                }
            }
            // 4: Turn Ice -> Water
            (Element::Water, 4) => {
                if !self.spend_chi(caster, 2.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Ice && (p.pos - pos).len() < 260.0 {
                        p.kind = ParticleKind::Water;
                        p.owner = caster;
                        p.ttl = 5.0;
                    }
                }
                self.pull_particles(&[ParticleKind::Water], cursor, 240.0, 14.0);
            }
            // 5: Launch ALL gathered water/ice violently toward cursor (> > > O)
            (Element::Water, 5) => {
                if !self.spend_chi(caster, 6.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 240.0, 740.0);
            }

            // === EVEREST (EARTH) ===
            // 1: Pull medium earth block from terrain & throw (> > > O)
            (Element::Earth, 1) => {
                if !self.spend_chi(caster, 11.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if self.carve_earth_block(caster, cursor.x, 48.0, 40.0, 56.0, dir * 500.0 + Vec2::new(0.0, -140.0)) {
                    // carved successfully
                } else {
                    self.hurl_blocks(caster, pos, dir, 220.0, 560.0);
                }
            }
            // 2: Draw earth blocks toward cursor (< < < O) — holding under feet lets Everest RIDE earth!
            (Element::Earth, 2) => {
                if !self.spend_chi(caster, 2.8) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                let near_blocks = self.blocks.iter().filter(|b| (b.pos - pos).len() < 180.0).count();
                if near_blocks == 0 && self.spend_chi(caster, 6.0) {
                    self.carve_earth_block(caster, pos.x, 50.0, 38.0, 48.0, Vec2::new(0.0, -180.0));
                }
                for b in &mut self.blocks {
                    if (b.pos - cursor).len() < 260.0 {
                        let to_c = cursor - b.pos;
                        b.vel += (to_c * 14.0 - b.vel * 5.0) * DT;
                        b.vel.y -= GRAVITY * DT * 0.92; // telekinetic levitation
                        b.owner = caster;
                    }
                }
            }
            // 3: Small rapid earth chunks (> > > O)
            (Element::Earth, 3) => {
                if !self.spend_chi(caster, 6.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.carve_earth_block(caster, cursor.x, 26.0, 22.0, 26.0, dir * 640.0 + Vec2::new(0.0, -90.0));
            }
            // 4: Large earth column from terrain (can lift opponent!)
            (Element::Earth, 4) => {
                if !self.spend_chi(caster, 16.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let spawn_x = cursor.x.clamp(STAGE_LEFT + 24.0, STAGE_RIGHT - 24.0);
                self.carve_earth_block(caster, spawn_x, 52.0, 90.0, 96.0, Vec2::new(dir.x * 160.0, -340.0));
            }
            // 5: Telekinetically hurl ALL nearby earth blocks toward cursor (> > > O)
            (Element::Earth, 5) => {
                if !self.spend_chi(caster, 7.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.hurl_blocks(caster, pos, dir, 270.0, 680.0);
            }

            // === FENIX (FIRE) ===
            // 1: Generate & throw orange fire stream (> > > O)
            (Element::Fire, 1) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::Fire, pos + dir * 24.0, dir * 560.0, 3, 8.0, 1.8);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 180.0, 600.0);
            }
            // 2: Gather / pull fire into a giant swirling Fireball (< < < O)
            (Element::Fire, 2) => {
                if !self.spend_chi(caster, 3.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.spawn_particle_cluster(caster, ParticleKind::Fire, pos + dir * 26.0, dir * 180.0, 2, 8.5, 2.6);
                self.pull_particles(&[ParticleKind::Fire, ParticleKind::BlueFire], cursor, 260.0, 16.0);
            }
            // 3: Powerful Blue Fire (> > > O)
            (Element::Fire, 3) => {
                if !self.spend_chi(caster, 6.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::BlueFire, pos + dir * 24.0, dir * 680.0, 2, 8.0, 1.7);
            }
            // 4: Lightning shockwave (travels through water!)
            (Element::Fire, 4) => {
                if !self.spend_chi(caster, 24.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                instant_dmg += self.cast_lightning(caster, pos, dir);
            }
            // 5: Throw gathered Fireball at opponent (> > > O)
            (Element::Fire, 5) => {
                if !self.spend_chi(caster, 5.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 270.0, 760.0);
            }

            // === AVIAN (AIR) ===
            // 1: Air Blast (> > > O) — deflects fire/water/ice/earth & knocks back opponent
            (Element::Air, 1) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::AirWave, pos + dir * 26.0, dir * 640.0, 3, 14.0, 0.75);
                self.apply_air_impulse(caster, pos, dir, 190.0, 560.0);
            }
            // 2: Reverse Air Pull (< < < O) — sucks opponent & elements inward
            (Element::Air, 2) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.apply_air_impulse(caster, cursor, dir * -1.0, 220.0, 440.0);
            }
            // 3: Wide Gust of Air (> > > O)
            (Element::Air, 3) => {
                if !self.spend_chi(caster, 7.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.spawn_particle_cluster(caster, ParticleKind::AirWave, pos + dir * 24.0, dir * 540.0, 5, 17.0, 0.85);
                self.apply_air_impulse(caster, pos, dir, 240.0, 680.0);
            }
            // 4: Protective Air Shield around Avian
            (Element::Air, 4) => {
                if !self.spend_chi(caster, 5.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.benders[caster].shield_timer = 0.45;
            }
            // 5: Air Vortex at cursor (near = pull vortex, far = push vortex)
            (Element::Air, 5) => {
                if !self.spend_chi(caster, 12.0) { return 0.0; }
                let pull = range == 0;
                self.benders[caster].cursor_dir = if pull { CursorDir::Pull } else { CursorDir::Push };
                self.vortices.push(AirVortex {
                    owner: caster,
                    pos: cursor,
                    pull,
                    radius: 105.0,
                    ttl: 1.6,
                });
                if self.vortices.len() > 4 {
                    self.vortices.remove(0);
                }
            }

            // === AAIZEN (THE AVATAR — ALL 4 ELEMENTS!) ===
            // 1: Fire / Blue Fire stream
            (Element::Avatar, 1) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let kind = if range == 1 { ParticleKind::BlueFire } else { ParticleKind::Fire };
                self.spawn_particle_cluster(caster, kind, pos + dir * 24.0, dir * 610.0, 3, 8.0, 1.8);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 190.0, 620.0);
            }
            // 2: Waterbend (near = draw water under feet to ride/shield, far = launch water wave!)
            (Element::Avatar, 2) => {
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                if range == 0 {
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    if self.count_nearby_particles(&[ParticleKind::Water], pos, 180.0) < 8 {
                        self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 3, 8.0, 5.0);
                    }
                    self.pull_particles(&[ParticleKind::Water], cursor, 240.0, 18.0);
                } else {
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * 560.0, 3, 8.0, 4.2);
                    self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 200.0, 620.0);
                }
            }
            // 3: Earthbend (carve medium block & hurl)
            (Element::Avatar, 3) => {
                if !self.spend_chi(caster, 10.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if !self.carve_earth_block(caster, cursor.x, 46.0, 40.0, 52.0, dir * 540.0 + Vec2::new(0.0, -130.0)) {
                    self.hurl_blocks(caster, pos, dir, 240.0, 620.0);
                }
            }
            // 4: Airbend (near = Air Shield, far = Air Blast deflection!)
            (Element::Avatar, 4) => {
                if !self.spend_chi(caster, 5.0) { return 0.0; }
                if range == 0 {
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    self.benders[caster].shield_timer = 0.45;
                } else {
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::AirWave, pos + dir * 26.0, dir * 650.0, 3, 15.0, 0.78);
                    self.apply_air_impulse(caster, pos, dir, 200.0, 580.0);
                }
            }
            // 5: Ice Freeze (near) or Lightning (far)
            (Element::Avatar, 5) => {
                if range == 0 {
                    if !self.spend_chi(caster, 5.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * 560.0, 3, 8.0, 3.8);
                } else {
                    if !self.spend_chi(caster, 22.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    instant_dmg += self.cast_lightning(caster, pos, dir);
                }
            }
            _ => {}
        }

        instant_dmg
    }

    fn spend_chi(&mut self, caster: usize, cost: f32) -> bool {
        if self.benders[caster].chi >= cost {
            self.benders[caster].chi -= cost;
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
            let jitter = Vec2::new(rng.gen_range(-12.0..12.0), rng.gen_range(-12.0..12.0));
            let v_jit = Vec2::new(rng.gen_range(-55.0..55.0), rng.gen_range(-55.0..55.0));
            self.particles.push(ElemParticle {
                owner,
                kind,
                pos: origin + jitter,
                vel: base_vel + v_jit,
                radius,
                ttl,
                electrified: 0.0,
            });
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
                p.vel = dir * speed + Vec2::new(0.0, -35.0);
            }
        }
    }

    fn pull_particles(&mut self, kinds: &[ParticleKind], target: Vec2, radius: f32, strength: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if kinds.contains(&p.kind) && (p.pos - target).len_sq() <= r2 {
                let to_t = target - p.pos;
                p.vel += (to_t * strength - p.vel * 6.0) * DT;
            }
        }
    }

    fn carve_earth_block(&mut self, owner: usize, target_x: f32, w: f32, h: f32, dig_depth: f32, vel: Vec2) -> bool {
        let x = target_x.clamp(STAGE_LEFT + 22.0, STAGE_RIGHT - 22.0);
        let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
        if self.terrain_depth[col] >= 130.0 {
            return false; // Already excavated completely through!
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
            ang_vel: vel.x * 0.004,
            hp: (w * h * 0.03).max(20.0),
            heat: 0.0,
            ttl: 12.0,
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
                b.ang_vel = dir.x * 4.0;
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
            cur = origin + dir * (step as f32 * 52.0) + perp * jag;
            pts.push(cur);

            if (cur - opp_pos).len() < 42.0 {
                hit_opp = true;
            }
            for p in &mut self.particles {
                if p.kind == ParticleKind::Water && (p.pos - cur).len() < 48.0 {
                    p.electrified = 0.55;
                    hit_water = true;
                }
            }
        }

        // Lightning conducts through connected water puddles!
        if hit_water {
            let mut water_zapped_opp = false;
            for p in &mut self.particles {
                if p.kind == ParticleKind::Water {
                    p.electrified = 0.55;
                    if (p.pos - opp_pos).len() < 64.0 {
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
                life: 0.24,
            });
        }

        if hit_opp {
            let dmg = if hit_water { 26.0 } else { 17.0 };
            self.deal_damage(caster, opp, dmg, dir * 240.0 + Vec2::new(0.0, -120.0), [255, 235, 59]);
            dmg
        } else {
            0.0
        }
    }

    fn apply_air_impulse(&mut self, caster: usize, origin: Vec2, dir: Vec2, radius: f32, strength: f32) {
        let r2 = radius * radius;
        // Push/pull opponent
        let opp = 1 - caster;
        if (self.benders[opp].pos - origin).len_sq() <= r2 {
            self.benders[opp].vel += dir * (strength * 0.55) + Vec2::new(0.0, -55.0);
        }
        // Deflect all enemy particles (Fire, Water, Ice)
        for p in &mut self.particles {
            if p.kind != ParticleKind::Steam && (p.pos - origin).len_sq() <= r2 {
                p.vel += dir * (strength * 0.95);
                if p.owner != caster {
                    p.owner = caster;
                }
            }
        }
        // Deflect EarthBlocks
        for b in &mut self.blocks {
            if (b.pos - origin).len_sq() <= r2 {
                b.vel += dir * (strength * 0.5);
                b.owner = caster;
            }
        }
    }

    fn update_vortices(&mut self) {
        for v in &mut self.vortices {
            v.ttl -= DT;
            let opp = 1 - v.owner;
            let diff = v.pos - self.benders[opp].pos;
            let dist = diff.len();
            if dist < v.radius && dist > 4.0 {
                let sign = if v.pull { 1.0 } else { -1.0 };
                self.benders[opp].vel += diff.normalized() * (520.0 * sign * DT) + Vec2::new(0.0, -180.0 * DT);
            }
            for p in &mut self.particles {
                let d = v.pos - p.pos;
                if d.len() < v.radius {
                    let sign = if v.pull { 1.0 } else { -1.0 };
                    p.vel += d.normalized() * (750.0 * sign * DT);
                }
            }
            for b in &mut self.blocks {
                let d = v.pos - b.pos;
                if d.len() < v.radius {
                    let sign = if v.pull { 1.0 } else { -1.0 };
                    b.vel += d.normalized() * (460.0 * sign * DT);
                }
            }
        }
        self.vortices.retain(|v| v.ttl > 0.0);
    }

    fn update_particles(&mut self, rewards: &mut [f32; 2]) {
        let len = self.particles.len();
        let mut alive = vec![true; len];

        for i in 0..len {
            let p = &mut self.particles[i];
            p.ttl -= DT;
            p.electrified = (p.electrified - DT).max(0.0);

            match p.kind {
                ParticleKind::Water => {
                    p.vel.y += GRAVITY * 0.85 * DT;
                    p.vel.x *= 0.992;
                }
                ParticleKind::Ice => {
                    p.vel.y += GRAVITY * 0.72 * DT;
                }
                ParticleKind::Fire | ParticleKind::BlueFire => {
                    p.vel.y -= 130.0 * DT; // buoyant flame rises slightly
                    p.vel = p.vel * 0.985;
                }
                ParticleKind::AirWave => {
                    p.vel = p.vel * 0.97;
                }
                ParticleKind::Steam => {
                    p.vel.y -= 160.0 * DT;
                    p.vel.x *= 0.95;
                }
            }
            p.pos += p.vel * DT;

            if p.ttl <= 0.0 || p.pos.x < -80.0 || p.pos.x > WORLD_W + 80.0 || p.pos.y > WORLD_H + 80.0 || p.pos.y < -120.0 {
                alive[i] = false;
                continue;
            }

            // Terrain floor collision (Water flows along the grass floor & falls into holes!)
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, p.pos.x) {
                if p.pos.y + p.radius >= surf_y {
                    p.pos.y = surf_y - p.radius;
                    match p.kind {
                        ParticleKind::Water => {
                            p.vel.y = 0.0;
                            p.vel.x *= 0.92;
                        }
                        ParticleKind::Ice => {
                            p.vel.y = -p.vel.y * 0.2;
                            p.vel.x *= 0.80;
                        }
                        ParticleKind::Fire | ParticleKind::BlueFire => {
                            p.vel.y = -30.0;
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

            // Air Shield repulsion around either bender!
            let p_owner = p.owner;
            let p_pos = p.pos;
            let p_vel = p.vel;
            let p_kind = p.kind;
            let p_rad = p.radius;

            let target = 1 - p_owner;
            let t_pos = self.benders[target].pos;

            if self.benders[target].shield_timer > 0.0 && (p_pos - t_pos).len() < 54.0 {
                let out_dir = (p_pos - t_pos).normalized();
                self.particles[i].vel = out_dir * 520.0;
                self.particles[i].owner = target;
                rewards[target] += 0.06;
                continue;
            }

            // Fire + EarthBlock -> heats Earth (glows orange) and shatters it!
            if matches!(p_kind, ParticleKind::Fire | ParticleKind::BlueFire) {
                let mut hit_block = false;
                for blk in &mut self.blocks {
                    if (p_pos.x - blk.pos.x).abs() < blk.w * 0.5 + p_rad
                        && (p_pos.y - blk.pos.y).abs() < blk.h * 0.5 + p_rad
                    {
                        blk.heat += if p_kind == ParticleKind::BlueFire { 0.14 } else { 0.08 };
                        blk.hp -= if p_kind == ParticleKind::BlueFire { 6.0 } else { 3.5 };
                        hit_block = true;
                        break;
                    }
                }
                if hit_block {
                    alive[i] = false;
                    continue;
                }
            }

            // Hit opponent bender
            if (p_pos.x - t_pos.x).abs() < BENDER_W * 0.5 + p_rad
                && (p_pos.y - t_pos.y).abs() < BENDER_H * 0.5 + p_rad
            {
                let speed = p_vel.len();
                let (dmg, kb, color) = match p_kind {
                    ParticleKind::Water => {
                        let d = (2.2 + speed * 0.012).clamp(2.0, 12.0);
                        (d, p_vel.normalized() * 135.0, [52, 152, 245])
                    }
                    ParticleKind::Ice => {
                        // Ice sticks to opponent & makes them heavier!
                        self.benders[target].stuck_ice = (self.benders[target].stuck_ice + 1.25).min(8.0);
                        let d = (4.5 + speed * 0.018).clamp(4.0, 18.0);
                        (d, p_vel.normalized() * 175.0, [144, 224, 255])
                    }
                    ParticleKind::Fire => {
                        (4.2, p_vel.normalized() * 90.0, [255, 138, 43])
                    }
                    ParticleKind::BlueFire => {
                        (6.5, p_vel.normalized() * 125.0, [64, 196, 255])
                    }
                    ParticleKind::AirWave => {
                        (2.5, p_vel.normalized() * 290.0 + Vec2::new(0.0, -75.0), [224, 247, 250])
                    }
                    ParticleKind::Steam => (0.0, Vec2::ZERO, [200, 200, 200]),
                };
                if dmg > 0.0 {
                    self.deal_damage(p_owner, target, dmg, kb, color);
                    rewards[p_owner] += dmg * 0.085;
                    rewards[target] -= dmg * 0.055;
                }
                alive[i] = false;
            }
        }

        // Pairwise elemental interactions (Fire + Water -> Steam, Fire + Ice -> Melts into Water)
        // Bounded O(N^2) with N <= 180 is <16k cheap float checks (< 20 microseconds in release!)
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
                    if (pi - self.particles[j].pos).len_sq() < 24.0 * 24.0 {
                        // Fire turns into rising Steam
                        self.particles[i].kind = ParticleKind::Steam;
                        self.particles[i].vel = Vec2::new(0.0, -65.0);
                        self.particles[i].ttl = 0.65;
                        if kj == ParticleKind::Ice {
                            // Fire melts Ice into Water!
                            self.particles[j].kind = ParticleKind::Water;
                            self.particles[j].ttl = 4.0;
                        } else {
                            // Water evaporates into Steam!
                            self.particles[j].kind = ParticleKind::Steam;
                            self.particles[j].vel = Vec2::new(0.0, -55.0);
                            self.particles[j].ttl = 0.65;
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
            let b = &mut self.blocks[i];
            b.ttl -= DT;
            b.vel.y += GRAVITY * DT;
            b.vel.x *= 0.992;
            b.pos += b.vel * DT;
            b.angle += b.ang_vel * DT;
            b.ang_vel *= 0.95;

            if b.ttl <= 0.0 || b.pos.y > WORLD_H + 120.0 || b.pos.x < -120.0 || b.pos.x > WORLD_W + 120.0 {
                alive[i] = false;
                continue;
            }

            // Superheated by Fire -> shatter into 2 small hot chunks!
            if b.heat >= 1.0 || b.hp <= 0.0 {
                alive[i] = false;
                if b.w > 30.0 {
                    for s in [-1.0f32, 1.0] {
                        debris_to_spawn.push(EarthBlock {
                            owner: b.owner,
                            pos: b.pos + Vec2::new(s * 12.0, -6.0),
                            vel: Vec2::new(s * 160.0, -180.0),
                            w: 22.0,
                            h: 20.0,
                            angle: 0.0,
                            ang_vel: s * 4.0,
                            hp: 15.0,
                            heat: 0.7,
                            ttl: 3.0,
                        });
                    }
                }
                continue;
            }

            // Floor landing
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, b.pos.x) {
                if b.pos.y + b.h * 0.5 >= surf_y {
                    b.pos.y = surf_y - b.h * 0.5;
                    b.vel.y = -b.vel.y * 0.15;
                    if b.vel.y.abs() < 25.0 {
                        b.vel.y = 0.0;
                    }
                    b.vel.x *= 0.80;
                    b.angle *= 0.75;
                }
            }

            // Impact damage on opponent bender
            let owner = b.owner;
            let target = 1 - owner;
            let t_pos = self.benders[target].pos;
            let speed = b.vel.len();
            if speed > 140.0
                && (b.pos.x - t_pos.x).abs() < (b.w + BENDER_W) * 0.48
                && (b.pos.y - t_pos.y).abs() < (b.h + BENDER_H) * 0.48
            {
                let mass_factor = (b.w * b.h / 1800.0).clamp(0.5, 2.2);
                let dmg = (speed * 0.042 * mass_factor).clamp(8.0, 52.0);
                let kb = b.vel.normalized() * (240.0 * mass_factor) + Vec2::new(0.0, -130.0);
                self.deal_damage(owner, target, dmg, kb, [188, 150, 110]);
                rewards[owner] += dmg * 0.085;
                rewards[target] -= dmg * 0.055;
                self.blocks[i].vel = self.blocks[i].vel * 0.35;
                self.blocks[i].hp -= 12.0;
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
            let extra_ice_grav = self.benders[i].stuck_ice * 135.0;

            self.benders[i].vel.y += (GRAVITY + extra_ice_grav) * DT;
            self.benders[i].vel.x = self.benders[i].vel.x.clamp(-760.0, 760.0);
            self.benders[i].vel.y = self.benders[i].vel.y.clamp(-780.0, 860.0);
            self.benders[i].pos += self.benders[i].vel * DT;
            self.benders[i].on_ground = false;
            self.benders[i].riding_element = false;

            // 1. Water-cloud riding! (If >= 3 water particles are directly under feet, support bender!)
            let bx = self.benders[i].pos.x;
            let foot = self.benders[i].foot_y();
            let mut support_n = 0;
            let mut avg_vy = 0.0f32;
            let mut avg_vx = 0.0f32;
            for p in &self.particles {
                if p.kind == ParticleKind::Water
                    && (p.pos.x - bx).abs() < 36.0
                    && p.pos.y >= foot - 14.0
                    && p.pos.y <= foot + 36.0
                {
                    support_n += 1;
                    avg_vx += p.vel.x;
                    avg_vy += p.vel.y;
                }
            }
            if support_n >= 3 {
                let n = support_n as f32;
                let target_vy = (avg_vy / n).clamp(-340.0, 40.0);
                if self.benders[i].vel.y > target_vy {
                    self.benders[i].vel.y = target_vy;
                }
                self.benders[i].vel.x += (avg_vx / n - self.benders[i].vel.x) * 4.0 * DT;
                self.benders[i].riding_element = true;
            }

            // 2. Earth-block riding! (Standing on top of rising/floating EarthBlocks)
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

            // 3. Stage terrain collision (with open left/right ledges and dug holes!)
            if let Some(surf_y) = self.terrain_surface_at(self.benders[i].pos.x) {
                if self.benders[i].foot_y() >= surf_y && prev_foot <= surf_y + 24.0 {
                    self.benders[i].pos.y = surf_y - BENDER_H * 0.5;
                    self.benders[i].vel.y = 0.0;
                    self.benders[i].on_ground = true;
                }
            }

            // Soft ceiling
            if self.benders[i].pos.y < 36.0 {
                self.benders[i].pos.y = 36.0;
                self.benders[i].vel.y = self.benders[i].vel.y.max(0.0);
            }

            // 4. Ring-out check (fell off left/right ledge or through a dug pit!)
            if self.benders[i].pos.y > WORLD_H + 35.0
                || self.benders[i].pos.x < -70.0
                || self.benders[i].pos.x > WORLD_W + 70.0
            {
                self.benders[i].offstage_ko = true;
                self.benders[i].hp = 0.0;
                rewards[i] -= 1.0;
                rewards[1 - i] += 1.0;
            }
        }
    }

    fn deal_damage(&mut self, attacker: usize, target: usize, dmg: f32, kb: Vec2, color: [u8; 3]) {
        self.benders[target].hp = (self.benders[target].hp - dmg).max(0.0);
        self.benders[attacker].damage_dealt += dmg;
        self.benders[target].vel += kb;

        if self.visual_fx && dmg >= 2.0 {
            self.floating_texts.push(FloatingText {
                pos: self.benders[target].pos - Vec2::new(0.0, BENDER_H * 0.65),
                text: format!("{:.0}", dmg.round()),
                color,
                life: 0.72,
            });
        }
    }
}
