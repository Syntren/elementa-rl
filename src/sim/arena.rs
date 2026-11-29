use crate::sim::elements::Element;
use crate::sim::physics::{aim_index_to_dir, Rect, Vec2, DT, FLOOR_Y, GRAVITY, MAX_EPISODE_STEPS, WORLD_H, WORLD_W};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const OBS_DIM: usize = 38;
pub const BENDER_RADIUS: f32 = 22.0;

/// Factored discrete action output from a policy network (or human player).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Action {
    /// 0 = Left, 1 = Idle, 2 = Right
    pub move_dir: usize,
    /// 0 = No jump, 1 = Jump
    pub jump: usize,
    /// 0..8 compass direction (0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE)
    pub aim: usize,
    /// 0 = None, 1..=4 = Ability slot 0..3
    pub ability: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectileKind {
    Fireball,
    FlameWave,
    HydroBolt,
    IceLance,
    EarthBoulder,
    AirGust,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Projectile {
    pub owner: usize,
    pub kind: ProjectileKind,
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
    pub damage: f32,
    pub knockback: f32,
    pub gravity_scale: f32,
    pub ttl: f32,
    pub deflected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EarthPillar {
    pub owner: usize,
    pub rect: Rect,
    pub target_height: f32,
    pub current_height: f32,
    pub hp: f32,
    pub ttl: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tornado {
    pub owner: usize,
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
    pub ttl: f32,
}

#[derive(Debug, Clone)]
pub struct Particle {
    pub pos: Vec2,
    pub vel: Vec2,
    pub color: [u8; 3],
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
}

#[derive(Debug, Clone)]
pub struct FloatingText {
    pub pos: Vec2,
    pub text: String,
    pub color: [u8; 3],
    pub life: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bender {
    pub element: Element,
    pub pos: Vec2,
    pub vel: Vec2,
    pub hp: f32,
    pub max_hp: f32,
    pub chi: f32,
    pub facing: f32,
    pub aim_dir: Vec2,
    pub on_ground: bool,
    pub cooldowns: [f32; 4],
    pub shield_timer: f32,
    pub slow_timer: f32,
    pub burn_timer: f32,
    pub avatar_state_timer: f32,
    pub avatar_state_used: bool,
    pub ability_uses: [u64; 4],
    pub damage_dealt: f32,
    pub deflections: u32,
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
            aim_dir: Vec2::new(facing, 0.0),
            on_ground: false,
            cooldowns: [0.0; 4],
            shield_timer: 0.0,
            slow_timer: 0.0,
            burn_timer: 0.0,
            avatar_state_timer: 0.0,
            avatar_state_used: false,
            ability_uses: [0; 4],
            damage_dealt: 0.0,
            deflections: 0,
        }
    }

    pub fn is_alive(&self) -> bool {
        self.hp > 0.0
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
    pub platforms: Vec<Rect>,
    pub projectiles: Vec<Projectile>,
    pub pillars: Vec<EarthPillar>,
    pub tornadoes: Vec<Tornado>,
    pub particles: Vec<Particle>,
    pub floating_texts: Vec<FloatingText>,
    pub step_count: u32,
    pub visual_fx: bool,
}

impl Arena {
    pub fn new(e0: Element, e1: Element, visual_fx: bool) -> Self {
        let platforms = vec![
            // Left elevated stone platform
            Rect::new(150.0, 445.0, 230.0, 20.0),
            // Right elevated stone platform
            Rect::new(WORLD_W - 380.0, 445.0, 230.0, 20.0),
            // Center high shrine platform
            Rect::new(WORLD_W * 0.5 - 125.0, 310.0, 250.0, 18.0),
        ];

        Self {
            benders: [
                Bender::new(e0, Vec2::new(260.0, FLOOR_Y - BENDER_RADIUS), 1.0),
                Bender::new(e1, Vec2::new(WORLD_W - 260.0, FLOOR_Y - BENDER_RADIUS), -1.0),
            ],
            platforms,
            projectiles: Vec::with_capacity(64),
            pillars: Vec::with_capacity(12),
            tornadoes: Vec::with_capacity(6),
            particles: Vec::with_capacity(256),
            floating_texts: Vec::with_capacity(32),
            step_count: 0,
            visual_fx,
        }
    }

    pub fn reset(&mut self, e0: Element, e1: Element) {
        self.benders[0] = Bender::new(e0, Vec2::new(260.0, FLOOR_Y - BENDER_RADIUS), 1.0);
        self.benders[1] = Bender::new(e1, Vec2::new(WORLD_W - 260.0, FLOOR_Y - BENDER_RADIUS), -1.0);
        self.projectiles.clear();
        self.pillars.clear();
        self.tornadoes.clear();
        self.particles.clear();
        self.floating_texts.clear();
        self.step_count = 0;
    }

    /// Build normalized observation vector for fighter `agent_idx` (0 or 1).
    pub fn observe(&self, agent_idx: usize) -> [f32; OBS_DIM] {
        let me = &self.benders[agent_idx];
        let opp = &self.benders[1 - agent_idx];
        let mut obs = [0.0f32; OBS_DIM];
        let mut k = 0;

        // Self (18)
        obs[k] = (me.pos.x / WORLD_W) * 2.0 - 1.0; k += 1;
        obs[k] = (me.pos.y / WORLD_H) * 2.0 - 1.0; k += 1;
        obs[k] = (me.vel.x / 600.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (me.vel.y / 600.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = me.hp / me.max_hp; k += 1;
        obs[k] = me.chi / 100.0; k += 1;
        obs[k] = if me.on_ground { 1.0 } else { -1.0 }; k += 1;
        obs[k] = me.facing; k += 1;
        for c in 0..4 {
            obs[k] = (me.cooldowns[c] / 2.0).clamp(0.0, 1.0);
            k += 1;
        }
        obs[k] = if me.avatar_state_timer > 0.0 { 1.0 } else { 0.0 }; k += 1;
        obs[k + me.element.index()] = 1.0;
        k += Element::COUNT;

        // Opponent (12)
        obs[k] = (opp.pos.x - me.pos.x) / WORLD_W; k += 1;
        obs[k] = (opp.pos.y - me.pos.y) / WORLD_H; k += 1;
        obs[k] = (opp.vel.x / 600.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = (opp.vel.y / 600.0).clamp(-1.5, 1.5); k += 1;
        obs[k] = opp.hp / opp.max_hp; k += 1;
        obs[k] = opp.chi / 100.0; k += 1;
        obs[k] = if opp.on_ground { 1.0 } else { -1.0 }; k += 1;
        obs[k + opp.element.index()] = 1.0;
        k += Element::COUNT;

        // Nearest 2 hostile projectiles (8)
        let mut hostile: Vec<(f32, &Projectile)> = self
            .projectiles
            .iter()
            .filter(|p| p.owner != agent_idx)
            .map(|p| ((p.pos - me.pos).len_sq(), p))
            .collect();
        hostile.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        for idx in 0..2 {
            if let Some((_, p)) = hostile.get(idx) {
                obs[k] = ((p.pos.x - me.pos.x) / WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((p.pos.y - me.pos.y) / WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (p.vel.x / 900.0).clamp(-1.5, 1.5);
                obs[k + 3] = (p.vel.y / 900.0).clamp(-1.5, 1.5);
            }
            k += 4;
        }
        debug_assert_eq!(k, OBS_DIM);
        obs
    }

    /// Advance the arena by one physics tick (1/60 s).
    pub fn step(&mut self, actions: [Action; 2]) -> StepOutcome {
        self.step_count += 1;
        let mut rewards = [-0.0012f32, -0.0012f32]; // slight anti-stall penalty

        // 1. Update timers, chi regen, burn DoT, Avatar State trigger, movement & abilities
        for i in 0..2 {
            let act = actions[i];
            let opp_pos = self.benders[1 - i].pos;

            // Update timers
            {
                let b = &mut self.benders[i];
                for cd in &mut b.cooldowns {
                    *cd = (*cd - DT).max(0.0);
                }
                b.shield_timer = (b.shield_timer - DT).max(0.0);
                b.slow_timer = (b.slow_timer - DT).max(0.0);
                if b.avatar_state_timer > 0.0 {
                    b.avatar_state_timer = (b.avatar_state_timer - DT).max(0.0);
                }

                // Avatar State auto-awakens below 38% HP once per round
                if b.element == Element::Avatar
                    && !b.avatar_state_used
                    && b.hp > 0.0
                    && b.hp <= b.max_hp * 0.38
                {
                    b.avatar_state_used = true;
                    b.avatar_state_timer = 5.0;
                    b.chi = 100.0;
                    if self.visual_fx {
                        self.floating_texts.push(FloatingText {
                            pos: Vec2::new(b.pos.x, b.pos.y - 42.0),
                            text: "AVATAR STATE!".to_string(),
                            color: [0, 229, 255],
                            life: 1.4,
                        });
                    }
                }

                // Burn damage over time
                if b.burn_timer > 0.0 {
                    b.burn_timer = (b.burn_timer - DT).max(0.0);
                    let burn_dmg = 4.5 * DT;
                    b.hp = (b.hp - burn_dmg).max(0.0);
                    rewards[i] -= burn_dmg * 0.04;
                    rewards[1 - i] += burn_dmg * 0.06;
                }

                // Chi regeneration (boosted in Avatar State)
                let chi_regen = if b.avatar_state_timer > 0.0 { 38.0 } else { 22.0 };
                b.chi = (b.chi + chi_regen * DT).min(100.0);

                // Aim direction
                b.aim_dir = aim_index_to_dir(act.aim);
                if b.aim_dir.x.abs() > 0.1 {
                    b.facing = b.aim_dir.x.signum();
                } else {
                    b.facing = if opp_pos.x >= b.pos.x { 1.0 } else { -1.0 };
                }

                // Horizontal movement
                let slow_mult = if b.slow_timer > 0.0 { 0.58 } else { 1.0 };
                let avatar_mult = if b.avatar_state_timer > 0.0 { 1.25 } else { 1.0 };
                let speed = b.element.move_speed() * slow_mult * avatar_mult;
                let target_vx = match act.move_dir {
                    0 => -speed,
                    2 => speed,
                    _ => 0.0,
                };
                let accel = if b.on_ground { 16.0 } else { 6.5 };
                b.vel.x += (target_vx - b.vel.x) * (accel * DT).min(1.0);

                // Jump
                if act.jump == 1 && b.on_ground {
                    b.vel.y = -b.element.jump_speed() * avatar_mult;
                    b.on_ground = false;
                }
            }

            // Ability execution (slot 1..=4 maps to index 0..=3)
            if act.ability >= 1 && act.ability <= 4 {
                let slot = act.ability - 1;
                let (deflect_bonus, slam_dmg) = self.try_cast_ability(i, slot);
                if deflect_bonus > 0.0 {
                    rewards[i] += deflect_bonus;
                }
                if slam_dmg > 0.0 {
                    rewards[i] += slam_dmg * 0.08;
                    rewards[1 - i] -= slam_dmg * 0.05;
                }
            }

            // Gentle engagement shaping: tiny reward for facing/closing medium distance
            let dist = (opp_pos - self.benders[i].pos).len();
            if dist < 480.0 {
                rewards[i] += 0.0004;
            }
        }

        // 2. Update Earth Pillars (rising animation & launching benders standing on top!)
        self.update_pillars();

        // 3. Update Tornadoes (swirling pull/lift forces)
        self.update_tornadoes(&mut rewards);

        // 4. Integrate bender physics & collisions
        self.integrate_benders();

        // 5. Integrate projectiles, collisions with pillars/shields/benders
        self.update_projectiles(&mut rewards);

        // 6. Visual FX updates (only when enabled)
        if self.visual_fx {
            self.update_fx();
        }

        // 7. Check terminal condition
        let alive0 = self.benders[0].is_alive();
        let alive1 = self.benders[1].is_alive();
        let timeout = self.step_count >= MAX_EPISODE_STEPS;

        let (done, winner) = if !alive0 && !alive1 {
            (true, None)
        } else if !alive0 {
            rewards[1] += 3.5;
            rewards[0] -= 3.5;
            (true, Some(1))
        } else if !alive1 {
            rewards[0] += 3.5;
            rewards[1] -= 3.5;
            (true, Some(0))
        } else if timeout {
            // Tiebreaker by remaining HP ratio
            let r0 = self.benders[0].hp / self.benders[0].max_hp;
            let r1 = self.benders[1].hp / self.benders[1].max_hp;
            if (r0 - r1).abs() > 0.02 {
                let w = if r0 > r1 { 0 } else { 1 };
                rewards[w] += 1.2;
                rewards[1 - w] -= 1.2;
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

    fn try_cast_ability(&mut self, caster: usize, slot: usize) -> (f32, f32) {
        let elem = self.benders[caster].element;
        if elem != Element::Avatar && slot >= 3 {
            return (0.0, 0.0);
        }
        let cost = elem.ability_chi_cost(slot);
        let cd = elem.ability_cooldown(slot);
        if self.benders[caster].cooldowns[slot] > 0.0 || self.benders[caster].chi < cost {
            return (0.0, 0.0);
        }

        let in_avatar_state = self.benders[caster].avatar_state_timer > 0.0;
        let power = if in_avatar_state { 1.32 } else { 1.0 };
        let cd_scale = if in_avatar_state { 0.72 } else { 1.0 };

        self.benders[caster].chi -= cost;
        self.benders[caster].cooldowns[slot] = cd * cd_scale;
        self.benders[caster].ability_uses[slot] += 1;

        let pos = self.benders[caster].pos;
        let aim = self.benders[caster].aim_dir.normalized();
        let mut deflect_reward = 0.0;
        let mut instant_dmg = 0.0;

        match (elem, slot) {
            // FIRE 0 & AVATAR 0: Fireball
            (Element::Fire, 0) | (Element::Avatar, 0) => {
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::Fireball,
                    pos: pos + aim * (BENDER_RADIUS + 8.0),
                    vel: aim * 720.0,
                    radius: 10.0,
                    damage: 11.5 * power,
                    knockback: 230.0 * power,
                    gravity_scale: 0.05,
                    ttl: 1.6,
                    deflected: false,
                });
                // Small recoil
                self.benders[caster].vel += aim * -55.0;
                self.spawn_burst(pos + aim * 18.0, [255, 110, 40], 6);
            }
            // FIRE 1: Flame Wave (3-spread)
            (Element::Fire, 1) => {
                for angle_deg in [-14.0f32, 0.0, 14.0] {
                    let rad = angle_deg.to_radians();
                    let dir = Vec2::new(
                        aim.x * rad.cos() - aim.y * rad.sin(),
                        aim.x * rad.sin() + aim.y * rad.cos(),
                    );
                    self.projectiles.push(Projectile {
                        owner: caster,
                        kind: ProjectileKind::FlameWave,
                        pos: pos + dir * (BENDER_RADIUS + 6.0),
                        vel: dir * 560.0,
                        radius: 11.0,
                        damage: 7.5 * power,
                        knockback: 180.0 * power,
                        gravity_scale: 0.0,
                        ttl: 0.72,
                        deflected: false,
                    });
                }
                self.benders[caster].vel += aim * -120.0;
                self.spawn_burst(pos + aim * 20.0, [255, 180, 30], 10);
            }
            // FIRE 2: Fire Jet (directional burst dash)
            (Element::Fire, 2) => {
                self.benders[caster].vel = aim * 580.0;
                self.benders[caster].on_ground = false;
                // Leave a trailing ember projectile behind
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::Fireball,
                    pos: pos - aim * 16.0,
                    vel: aim * -240.0,
                    radius: 12.0,
                    damage: 8.0 * power,
                    knockback: 170.0,
                    gravity_scale: 0.0,
                    ttl: 0.45,
                    deflected: false,
                });
                self.spawn_burst(pos, [255, 87, 34], 12);
            }
            // WATER 0 & AVATAR 1: Hydro Stream (strong Newtonian recoil — enables flying!)
            (Element::Water, 0) | (Element::Avatar, 1) => {
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::HydroBolt,
                    pos: pos + aim * (BENDER_RADIUS + 6.0),
                    vel: aim * 670.0,
                    radius: 8.5,
                    damage: 6.8 * power,
                    knockback: 195.0 * power,
                    gravity_scale: 0.25,
                    ttl: 1.4,
                    deflected: false,
                });
                // Strong Newtonian recoil impulse: aiming down lifts Waterbenders into the air!
                self.benders[caster].vel += aim * -235.0;
                if aim.y > 0.35 {
                    self.benders[caster].on_ground = false;
                }
                self.spawn_burst(pos + aim * 16.0, [79, 195, 247], 5);
            }
            // WATER 1: Ice Lance (fast piercing shard that slows)
            (Element::Water, 1) => {
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::IceLance,
                    pos: pos + aim * (BENDER_RADIUS + 8.0),
                    vel: aim * 860.0,
                    radius: 7.5,
                    damage: 14.0 * power,
                    knockback: 210.0 * power,
                    gravity_scale: 0.04,
                    ttl: 1.5,
                    deflected: false,
                });
                self.benders[caster].vel += aim * -110.0;
                self.spawn_burst(pos + aim * 18.0, [179, 229, 252], 8);
            }
            // WATER 2: Water Barrier (absorbs hits + heals slightly + pushes nearby)
            (Element::Water, 2) => {
                self.benders[caster].shield_timer = 0.85;
                let heal = 5.0 * power;
                let max_hp = self.benders[caster].max_hp;
                self.benders[caster].hp = (self.benders[caster].hp + heal).min(max_hp);
                // Push opponent if very close
                let opp_idx = 1 - caster;
                let diff = self.benders[opp_idx].pos - pos;
                if diff.len() < 130.0 {
                    self.benders[opp_idx].vel += diff.normalized() * 380.0;
                }
                self.spawn_burst(pos, [41, 182, 246], 12);
            }
            // EARTH 0: Boulder Toss (heavy arcing rock)
            (Element::Earth, 0) => {
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::EarthBoulder,
                    pos: pos + aim * (BENDER_RADIUS + 12.0),
                    vel: aim * 580.0 + Vec2::new(0.0, -70.0),
                    radius: 15.0,
                    damage: 17.5 * power,
                    knockback: 380.0 * power,
                    gravity_scale: 0.65,
                    ttl: 2.2,
                    deflected: false,
                });
                self.benders[caster].vel += aim * -140.0;
                self.spawn_burst(pos + aim * 18.0, [141, 110, 99], 8);
            }
            // EARTH 1 & AVATAR 2: Earth Pillar (erupts physically; aiming down launches self skyward!)
            (Element::Earth, 1) | (Element::Avatar, 2) => {
                let spawn_x = if aim.y > 0.4 {
                    // Underfoot launch pillar!
                    pos.x
                } else {
                    (pos.x + aim.x * 95.0).clamp(40.0, WORLD_W - 40.0)
                };
                let pillar_w = 46.0;
                let target_h = 115.0 * power;
                self.pillars.push(EarthPillar {
                    owner: caster,
                    rect: Rect::new(spawn_x - pillar_w * 0.5, FLOOR_Y - 12.0, pillar_w, 12.0),
                    target_height: target_h,
                    current_height: 12.0,
                    hp: 45.0 * power,
                    ttl: 5.5,
                });
                // Cap active pillars to keep arena clean
                if self.pillars.len() > 8 {
                    self.pillars.remove(0);
                }
                // Immediate upward impulse if caster is right above their own underfoot pillar
                if (pos.x - spawn_x).abs() < 42.0 && pos.y > FLOOR_Y - 150.0 {
                    self.benders[caster].vel.y = -690.0 * power;
                    self.benders[caster].vel.x += aim.x * 160.0;
                    self.benders[caster].on_ground = false;
                }
                self.spawn_burst(Vec2::new(spawn_x, FLOOR_Y - 10.0), [161, 136, 127], 12);
            }
            // EARTH 2: Seismic Slam (ground shockwave)
            (Element::Earth, 2) => {
                let opp_idx = 1 - caster;
                let diff = self.benders[opp_idx].pos - pos;
                let dist = diff.len();
                if dist < 240.0 {
                    let falloff = (1.0 - dist / 240.0).max(0.25);
                    let dmg = 16.0 * power * falloff;
                    self.benders[opp_idx].hp = (self.benders[opp_idx].hp - dmg).max(0.0);
                    self.benders[caster].damage_dealt += dmg;
                    self.benders[opp_idx].vel += Vec2::new(diff.x.signum() * 340.0 * falloff, -460.0 * falloff);
                    self.benders[opp_idx].on_ground = false;
                    instant_dmg += dmg;
                    if self.visual_fx {
                        self.floating_texts.push(FloatingText {
                            pos: self.benders[opp_idx].pos - Vec2::new(0.0, 28.0),
                            text: format!("-{:.0}", dmg),
                            color: [188, 170, 164],
                            life: 0.75,
                        });
                    }
                }
                self.spawn_burst(Vec2::new(pos.x, pos.y + BENDER_RADIUS), [141, 110, 99], 16);
            }
            // AIR 0 & AVATAR 3: Air Gust (deflects enemy projectiles + big knockback)
            (Element::Air, 0) | (Element::Avatar, 3) => {
                self.projectiles.push(Projectile {
                    owner: caster,
                    kind: ProjectileKind::AirGust,
                    pos: pos + aim * (BENDER_RADIUS + 10.0),
                    vel: aim * 680.0,
                    radius: 18.0,
                    damage: 7.5 * power,
                    knockback: 460.0 * power,
                    gravity_scale: 0.0,
                    ttl: 0.62,
                    deflected: false,
                });
                // Immediate close-range projectile deflection cone
                for p in &mut self.projectiles {
                    if p.owner != caster {
                        let to_p = p.pos - pos;
                        if to_p.len() < 125.0 && to_p.normalized().dot(aim) > 0.2 {
                            p.owner = caster;
                            p.vel = aim * (p.vel.len().max(650.0) * 1.15);
                            p.deflected = true;
                            p.ttl = 1.4;
                            self.benders[caster].deflections += 1;
                            deflect_reward += 0.22;
                        }
                    }
                }
                self.benders[caster].vel += aim * -90.0;
                self.spawn_burst(pos + aim * 20.0, [224, 247, 250], 9);
            }
            // AIR 1: Air Scooter / Agile Dash
            (Element::Air, 1) => {
                self.benders[caster].vel = aim * 540.0;
                self.benders[caster].on_ground = false;
                self.spawn_burst(pos, [178, 235, 242], 10);
            }
            // AIR 2: Tornado Vortex
            (Element::Air, 2) => {
                self.tornadoes.push(Tornado {
                    owner: caster,
                    pos: pos + aim * 45.0,
                    vel: Vec2::new(aim.x * 165.0, 0.0),
                    radius: 68.0,
                    ttl: 3.4,
                });
                if self.tornadoes.len() > 4 {
                    self.tornadoes.remove(0);
                }
                self.spawn_burst(pos + aim * 45.0, [128, 222, 234], 12);
            }
            _ => {}
        }

        (deflect_reward, instant_dmg)
    }

    fn update_pillars(&mut self) {
        for p in &mut self.pillars {
            p.ttl -= DT;
            if p.current_height < p.target_height {
                let rise = 580.0 * DT;
                p.current_height = (p.current_height + rise).min(p.target_height);
                p.rect.h = p.current_height;
                p.rect.y = FLOOR_Y - p.current_height;

                // Launch any bender caught above the rising pillar!
                for b in &mut self.benders {
                    if b.pos.x + BENDER_RADIUS > p.rect.left()
                        && b.pos.x - BENDER_RADIUS < p.rect.right()
                        && b.pos.y + BENDER_RADIUS >= p.rect.top() - 8.0
                        && b.pos.y < p.rect.bottom()
                    {
                        b.pos.y = p.rect.top() - BENDER_RADIUS;
                        b.vel.y = b.vel.y.min(-520.0);
                        b.on_ground = false;
                    }
                }
            }
        }
        self.pillars.retain(|p| p.ttl > 0.0 && p.hp > 0.0);
    }

    fn update_tornadoes(&mut self, rewards: &mut [f32; 2]) {
        for t in &mut self.tornadoes {
            t.ttl -= DT;
            t.pos += t.vel * DT;
            t.pos.x = t.pos.x.clamp(50.0, WORLD_W - 50.0);

            let opp = 1 - t.owner;
            let diff = t.pos - self.benders[opp].pos;
            let dist = diff.len();
            if dist < t.radius + BENDER_RADIUS {
                let pull = diff.normalized() * 420.0 * DT;
                self.benders[opp].vel += pull + Vec2::new(0.0, -780.0 * DT);
                self.benders[opp].on_ground = false;
                let tick_dmg = 7.0 * DT;
                self.benders[opp].hp = (self.benders[opp].hp - tick_dmg).max(0.0);
                self.benders[t.owner].damage_dealt += tick_dmg;
                rewards[t.owner] += tick_dmg * 0.08;
                rewards[opp] -= tick_dmg * 0.05;
            }
        }
        self.tornadoes.retain(|t| t.ttl > 0.0);
    }

    fn integrate_benders(&mut self) {
        for b in &mut self.benders {
            let prev_bottom = b.pos.y + BENDER_RADIUS;
            b.vel.y += GRAVITY * DT;
            b.vel.x = b.vel.x.clamp(-850.0, 850.0);
            b.vel.y = b.vel.y.clamp(-900.0, 950.0);
            b.pos += b.vel * DT;
            b.on_ground = false;

            // Floor collision
            if b.pos.y + BENDER_RADIUS >= FLOOR_Y {
                b.pos.y = FLOOR_Y - BENDER_RADIUS;
                b.vel.y = 0.0;
                b.on_ground = true;
            }
            // Ceiling collision
            if b.pos.y - BENDER_RADIUS < 12.0 {
                b.pos.y = 12.0 + BENDER_RADIUS;
                b.vel.y = b.vel.y.max(0.0);
            }
            // Arena side walls
            if b.pos.x - BENDER_RADIUS < 16.0 {
                b.pos.x = 16.0 + BENDER_RADIUS;
                b.vel.x = b.vel.x.abs() * 0.35;
            } else if b.pos.x + BENDER_RADIUS > WORLD_W - 16.0 {
                b.pos.x = WORLD_W - 16.0 - BENDER_RADIUS;
                b.vel.x = -b.vel.x.abs() * 0.35;
            }

            // One-way platform landing
            if b.vel.y >= 0.0 {
                for plat in &self.platforms {
                    if b.pos.x + BENDER_RADIUS * 0.6 > plat.left()
                        && b.pos.x - BENDER_RADIUS * 0.6 < plat.right()
                        && prev_bottom <= plat.top() + 8.0
                        && b.pos.y + BENDER_RADIUS >= plat.top()
                    {
                        b.pos.y = plat.top() - BENDER_RADIUS;
                        b.vel.y = 0.0;
                        b.on_ground = true;
                    }
                }
            }

            // Solid Earth Pillar collisions
            for pillar in &self.pillars {
                let r = pillar.rect;
                if b.pos.x + BENDER_RADIUS > r.left() && b.pos.x - BENDER_RADIUS < r.right() {
                    // Landing on top of pillar
                    if b.vel.y >= 0.0
                        && prev_bottom <= r.top() + 14.0
                        && b.pos.y + BENDER_RADIUS >= r.top()
                    {
                        b.pos.y = r.top() - BENDER_RADIUS;
                        b.vel.y = 0.0;
                        b.on_ground = true;
                    } else if b.pos.y + BENDER_RADIUS > r.top() + 10.0 && b.pos.y - BENDER_RADIUS < r.bottom() {
                        // Side push-out
                        if b.pos.x < r.center().x {
                            b.pos.x = r.left() - BENDER_RADIUS;
                            b.vel.x = b.vel.x.min(0.0);
                        } else {
                            b.pos.x = r.right() + BENDER_RADIUS;
                            b.vel.x = b.vel.x.max(0.0);
                        }
                    }
                }
            }
        }
    }

    fn update_projectiles(&mut self, rewards: &mut [f32; 2]) {
        let mut alive = vec![true; self.projectiles.len()];

        for idx in 0..self.projectiles.len() {
            let p = &mut self.projectiles[idx];
            p.ttl -= DT;
            p.vel.y += GRAVITY * p.gravity_scale * DT;
            p.pos += p.vel * DT;

            if p.ttl <= 0.0
                || p.pos.x < 0.0
                || p.pos.x > WORLD_W
                || p.pos.y < 0.0
                || p.pos.y > FLOOR_Y
            {
                alive[idx] = false;
                continue;
            }

            // Pillar collision (Earth pillars block hostile projectiles!)
            let mut hit_pillar = false;
            for pillar in &mut self.pillars {
                if pillar.rect.intersects_circle(p.pos, p.radius) {
                    pillar.hp -= p.damage;
                    if pillar.owner != p.owner {
                        rewards[pillar.owner] += 0.12;
                    }
                    hit_pillar = true;
                    break;
                }
            }
            if hit_pillar {
                alive[idx] = false;
                if self.visual_fx {
                    let pos = p.pos;
                    self.spawn_burst(pos, [161, 136, 127], 6);
                }
                continue;
            }

            // Target bender collision
            let target = 1 - p.owner;
            let b_pos = self.benders[target].pos;
            if (p.pos - b_pos).len() <= p.radius + BENDER_RADIUS {
                let owner = p.owner;
                let kind = p.kind;
                let kb_dir = p.vel.normalized();
                let mut dmg = p.damage;
                let kb = p.knockback;

                // Water barrier reduces damage & rewards defender
                if self.benders[target].shield_timer > 0.0 {
                    dmg *= 0.30;
                    rewards[target] += 0.14;
                }

                self.benders[target].hp = (self.benders[target].hp - dmg).max(0.0);
                self.benders[owner].damage_dealt += dmg;
                self.benders[target].vel += kb_dir * kb + Vec2::new(0.0, -90.0);
                self.benders[target].on_ground = false;

                // Elemental status effects
                match kind {
                    ProjectileKind::Fireball | ProjectileKind::FlameWave => {
                        self.benders[target].burn_timer = 1.6;
                    }
                    ProjectileKind::IceLance => {
                        self.benders[target].slow_timer = 2.0;
                    }
                    _ => {}
                }

                rewards[owner] += dmg * 0.085;
                rewards[target] -= dmg * 0.055;

                if self.visual_fx {
                    let color = self.benders[owner].element.primary_rgb();
                    self.spawn_burst(b_pos, color, 10);
                    self.floating_texts.push(FloatingText {
                        pos: Vec2::new(b_pos.x, b_pos.y - 26.0),
                        text: format!("-{:.0}", dmg),
                        color,
                        life: 0.65,
                    });
                }

                alive[idx] = false;
            }
        }

        let mut i = 0;
        self.projectiles.retain(|_| {
            let keep = alive[i];
            i += 1;
            keep
        });
    }

    fn spawn_burst(&mut self, pos: Vec2, color: [u8; 3], count: usize) {
        if !self.visual_fx {
            return;
        }
        let mut rng = rand::thread_rng();
        for _ in 0..count {
            let angle = rng.gen_range(0.0..std::f32::consts::TAU);
            let speed = rng.gen_range(60.0..260.0);
            let life = rng.gen_range(0.18..0.45);
            self.particles.push(Particle {
                pos,
                vel: Vec2::new(angle.cos() * speed, angle.sin() * speed),
                color,
                radius: rng.gen_range(2.5..5.5),
                life,
                max_life: life,
            });
        }
        if self.particles.len() > 360 {
            let excess = self.particles.len() - 360;
            self.particles.drain(0..excess);
        }
    }

    fn update_fx(&mut self) {
        for p in &mut self.particles {
            p.life -= DT;
            p.pos += p.vel * DT;
            p.vel = p.vel * 0.94;
        }
        self.particles.retain(|p| p.life > 0.0);

        for t in &mut self.floating_texts {
            t.life -= DT;
            t.pos.y -= 36.0 * DT;
        }
        self.floating_texts.retain(|t| t.life > 0.0);
    }
}
