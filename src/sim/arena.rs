use crate::sim::elements::Element;
use crate::sim::physics::{
    angle_index_to_dir, mirror_angle_index, power_index_to_scale, range_index_to_dist, Vec2, ACTION_REPEAT, BENDER_H,
    BENDER_W, DT, FLOOR_Y, GRAVITY, MAX_DIG_DEPTH, MAX_EPISODE_STEPS, STAGE_LEFT, STAGE_RIGHT, TERRAIN_COLS,
    TERRAIN_COL_W, WIND_CELL, WIND_COLS, WIND_ROWS, WORLD_H, WORLD_W,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use wide::f32x8;

struct SimScratch {
    cell_cnt: Vec<u16>,
    cell_off: Vec<u16>,
    cell_cur: Vec<u16>,
    soa_px: Vec<f32>,
    soa_py: Vec<f32>,
    soa_vx: Vec<f32>,
    soa_vy: Vec<f32>,
    soa_dens: Vec<f32>,
    soa_rad: Vec<f32>,
    soa_orig: Vec<u16>,
    soa_meta: Vec<u8>,
    part_alive: Vec<bool>,
    water_tmp: Vec<(u16, u16)>,
    air_tmp: Vec<(u16, u16)>,
    shard_tmp: Vec<(u16, u16)>,
    pass_c_tmp: Vec<(u16, u16)>,
    ice_shard_spawn: Vec<ElemParticle>,
    debris_scratch: Vec<EarthBlock>,
    wind_vx: Vec<f32>,
    wind_vy: Vec<f32>,
}

impl SimScratch {
    fn new() -> Self {
        let wn = WIND_COLS * WIND_ROWS;
        Self {
            cell_cnt: vec![0; GRID_CELLS],
            cell_off: vec![0; GRID_CELLS + 1],
            cell_cur: vec![0; GRID_CELLS],
            soa_px: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_py: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_vx: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_vy: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_dens: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_rad: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_orig: Vec::with_capacity(MAX_PARTICLES + 64),
            soa_meta: Vec::with_capacity(MAX_PARTICLES + 64),
            part_alive: Vec::with_capacity(MAX_PARTICLES + 64),
            water_tmp: Vec::with_capacity(128),
            air_tmp: Vec::with_capacity(96),
            shard_tmp: Vec::with_capacity(128),
            pass_c_tmp: Vec::with_capacity(MAX_PARTICLES + 64),
            ice_shard_spawn: Vec::with_capacity(64),
            debris_scratch: Vec::with_capacity(MAX_EARTH_BLOCKS),
            wind_vx: vec![0.0; wn],
            wind_vy: vec![0.0; wn],
        }
    }
}

thread_local! {
    static SIM_SCRATCH: RefCell<SimScratch> = RefCell::new(SimScratch::new());
}

static ARENA_SEED_CTR: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

#[inline(always)]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline(always)]
fn next_f32_01(state: &mut u64) -> f32 {
    // 24 mantissa bits in [0, 1)
    ((next_u64(state) >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[inline(always)]
fn next_f32_range(state: &mut u64, lo: f32, hi: f32) -> f32 {
    lo + next_f32_01(state) * (hi - lo)
}

/// 56-dim canonical observation vector (always mirrored so opponent is in +X direction!).
pub const OBS_DIM: usize = 84;
pub const MEM_DIM: usize = 16;
pub const NET_IN: usize = OBS_DIM + MEM_DIM;

#[inline]
fn append_ice_shards(
    out: &mut Vec<ElemParticle>,
    owner: usize,
    pos: Vec2,
    base_vel: Vec2,
    out_dir: Vec2,
    count: usize,
    speed: f32,
    seed: usize,
) {
    let dir = if out_dir.len_sq() > 1e-4 { out_dir.normalized() } else { Vec2::new(0.0, -1.0) };
    let perp = Vec2::new(-dir.y, dir.x);
    let mid = (count as f32 - 1.0) * 0.5;
    for k in 0..count {
        let spread = (k as f32 - mid) * 0.44 + (((seed.wrapping_add(k * 7)) % 5) as f32 * 0.06 - 0.12);
        let spray = (dir + perp * spread).normalized();
        let spd = speed * (0.82 + 0.14 * (k % 3) as f32);
        let mut shard = ElemParticle::new(
            owner,
            ParticleKind::IceShard,
            pos + spray * 7.0,
            base_vel * 0.42 + spray * spd + Vec2::new(0.0, -40.0),
            6.0,
            3.2,
        );
        shard.temp = -16.0;
        out.push(shard);
    }
}

const INV_TERRAIN_COL_W: f32 = 1.0 / TERRAIN_COL_W;
const INV_WIND_CELL: f32 = 1.0 / WIND_CELL;

#[inline(always)]
fn surface_at_depth(terrain_depth: &[f32; TERRAIN_COLS], x: f32) -> Option<f32> {
    if x < STAGE_LEFT || x > STAGE_RIGHT {
        return None;
    }
    let col = (((x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
    let d = terrain_depth[col].min(MAX_DIG_DEPTH);
    Some(FLOOR_Y + d)
}

const MAX_PARTICLES: usize = 340;
const MAX_EARTH_BLOCKS: usize = 16;
const MAX_SUSTAINED_PER_BENDER: u16 = 16;
const MAX_VFX_SPARKS: usize = 140;

/// Factored multi-discrete action matching movement + bending cursor + bend mode.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Action {
    /// 0 = Left (or Retreat in canonical), 1 = Idle, 2 = Right (or Advance in canonical)
    pub move_dir: usize,
    /// 0 = No jump, 1 = Jump
    pub jump: usize,
    /// 0..12 right-hand cursor angle (every 30 deg; 0=E, 3=Up, 6=W, 9=Down)
    pub cursor_angle: usize,
    /// 0..4 right-hand cursor distance (0=48px, 1=96px, 2=155px, 3=225px)
    pub cursor_range: usize,
    /// 0..3 cursor magnetism / push power (0=0.65x Precise, 1=1.0x Normal, 2=1.65x Overdrive)
    pub cursor_power: usize,
    /// 0..7 right-hand element-specific bend mode (0 = Rest, 6 = Continuous Stream / Combustion)
    pub bend_mode: usize,
    /// 0..12 left-hand (off-hand) cursor angle (v0.13.0 Dual Cursors!)
    #[serde(default)]
    pub left_angle: usize,
    /// 0..4 left-hand cursor distance
    #[serde(default)]
    pub left_range: usize,
    /// 0..3 left-hand cursor magnetism / push power (0=0.65x Precise, 1=1.0x Normal, 2=1.65x Overdrive)
    #[serde(default)]
    pub left_power: usize,
    /// 0..7 left-hand full element-specific bend mode (identical 7 modes as right hand!)
    #[serde(default)]
    pub left_mode: usize,
    /// 0..3 Flow Shape Modifier (0=Lance narrow/fast, 1=Wall wide shield/ramp, 2=Ring spinning orbit)
    #[serde(default)]
    pub shape_mode: usize,
}

impl Action {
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
            cursor_power: self.cursor_power,
            bend_mode: self.bend_mode,
            left_angle: mirror_angle_index(self.left_angle),
            left_range: self.left_range,
            left_power: self.left_power,
            left_mode: self.left_mode,
            shape_mode: self.shape_mode,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CursorDir {
    None,
    Push, // > > > O
    Pull, // < < < O (Cursor Magnetism!)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MapBiome {
    MountainIsland,
    LakeValley,
    VolcanicCrater,
    AirTemple,
}

impl MapBiome {
    pub const ALL: [MapBiome; 4] = [
        MapBiome::MountainIsland,
        MapBiome::LakeValley,
        MapBiome::VolcanicCrater,
        MapBiome::AirTemple,
    ];
    pub fn label(self) -> &'static str {
        match self {
            MapBiome::MountainIsland => "Mountain",
            MapBiome::LakeValley => "Lake Valley",
            MapBiome::VolcanicCrater => "Volcano",
            MapBiome::AirTemple => "Air Temple",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weather {
    Clear,
    Rain,
    Snow,
    Storm,
}

impl Weather {
    pub const ALL: [Weather; 4] = [Weather::Clear, Weather::Rain, Weather::Snow, Weather::Storm];
    pub fn label(self) -> &'static str {
        match self {
            Weather::Clear => "Clear",
            Weather::Rain => "Rain",
            Weather::Snow => "Snow",
            Weather::Storm => "Storm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TeacherLevel {
    Novice = 1,
    Tactician = 2,
    Grandmaster = 3,
}

impl TeacherLevel {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => TeacherLevel::Novice,
            2 => TeacherLevel::Tactician,
            _ => TeacherLevel::Grandmaster,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BattleMode {
    Duel1v1,
    Team2v2,
    FreeForAll4,
    Boss3v1,
    KingOfTheHill,
    Sandbox,
}

impl BattleMode {
    pub const ALL: [BattleMode; 6] = [
        BattleMode::Duel1v1,
        BattleMode::Team2v2,
        BattleMode::FreeForAll4,
        BattleMode::Boss3v1,
        BattleMode::KingOfTheHill,
        BattleMode::Sandbox,
    ];
    pub fn label(self) -> &'static str {
        match self {
            BattleMode::Duel1v1 => "1v1",
            BattleMode::Team2v2 => "2v2",
            BattleMode::FreeForAll4 => "FFA 4",
            BattleMode::Boss3v1 => "Boss 3v1",
            BattleMode::KingOfTheHill => "KotH",
            BattleMode::Sandbox => "Sandbox",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfxEvent {
    Fire,
    Water,
    Earth,
    Air,
    Lightning,
    Explosion,
}

#[derive(Debug, Clone, Copy)]
pub struct StaticPlatform {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParticleKind {
    Water,
    Ice,
    IceShard,
    Fire,
    BlueFire,
    AirWave,
    EarthShard,
    Steam,
    Mud,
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
    /// Local SPH fluid density
    pub density: f32,
    /// >0 when physically magnetized into a breakable orbiting shield ring around `owner`!
    pub shield_orbit: f32,
    /// Orbit phase angle (radians) for smooth physical shielding rings
    pub orbit_angle: f32,
    pub is_scythe: bool,
    /// True while held alive inside an active Fire Sustain magnetic field (pauses ttl decay)
    pub sustained: bool,
    /// Structural / thermal stress accumulated on brittle solids (e.g. Ice) before fracturing
    pub stress: f32,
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
            ParticleKind::IceShard => -18.0,
            ParticleKind::Fire => 380.0,
            ParticleKind::BlueFire => 750.0,
            ParticleKind::AirWave => 20.0,
            ParticleKind::EarthShard => 25.0,
            ParticleKind::Steam => 125.0,
            ParticleKind::Mud => 18.0,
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
            shield_orbit: 0.0,
            orbit_angle: 0.0,
            is_scythe: false,
            sustained: false,
            stress: 0.0,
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
    pub max_hp: f32,
    pub heat: f32,
    pub ttl: f32,
    pub is_ice: bool,
    /// Water moisture soaked into this EarthBlock (Waterbenders can extract Water from wet blocks!)
    pub wet: f32,
    /// Quenched molten rock (Water + heat > 0.70): 2x HP, immune to regular Fire melting!
    pub is_obsidian: bool,
    /// Compressed high-density basalt/metal boulder: 1.65x mass, high thermal & BlueFire resistance!
    pub is_basalt: bool,
}

impl EarthBlock {
    #[inline]
    pub fn mass(&self) -> f32 {
        let base = (self.w * self.h / 1200.0).clamp(0.45, 7.5);
        if self.is_basalt { base * 1.65 } else { base }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        owner: usize,
        pos: Vec2,
        vel: Vec2,
        w: f32,
        h: f32,
        hp: f32,
        is_ice: bool,
        is_basalt: bool,
    ) -> Self {
        Self {
            owner,
            pos,
            vel,
            w,
            h,
            angle: 0.0,
            ang_vel: vel.x * 0.005,
            hp,
            max_hp: hp,
            heat: 0.0,
            ttl: if is_ice { 8.5 } else { 14.0 },
            is_ice,
            wet: 0.0,
            is_obsidian: false,
            is_basalt,
        }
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
    pub on_fire: bool,
}
#[derive(Debug, Clone)]
pub struct FireMine {
    pub owner: usize,
    pub pos: Vec2,
    pub ttl: f32,
}

#[derive(Debug, Clone)]
pub struct MistCloud {
    pub owner: usize,
    pub pos: Vec2,
    pub radius: f32,
    pub ttl: f32,
}

/// Electrified Steam Cloud formed when Lightning strikes dense Steam (v0.15.0)!
#[derive(Debug, Clone)]
pub struct StormCloud {
    pub owner: usize,
    pub pos: Vec2,
    pub radius: f32,
    pub ttl: f32,
    pub strike_cd: f32,
}

#[derive(Debug, Clone)]
pub struct SolarBeam {
    pub start: Vec2,
    pub end: Vec2,
    pub life: f32,
}


#[derive(Debug, Clone)]
pub struct FloatingText {
    pub pos: Vec2,
    pub text: String,
    pub color: [u8; 3],
    pub life: f32,
}

/// Purely visual VFX spark/ember/droplet/dust particle (only populated when `visual_fx == true`).
#[derive(Debug, Clone)]
pub struct VfxSpark {
    pub pos: Vec2,
    pub vel: Vec2,
    pub color: [u8; 3],
    pub size: f32,
    pub life: f32,
    pub max_life: f32,
    pub gravity_scale: f32,
}

/// Visual convergence/shockwave pulse emitted when clustered `EarthShard`s fuse into an `EarthBlock`.
#[derive(Debug, Clone, Copy)]
pub struct EarthFusionFx {
    pub pos: Vec2,
    pub radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub is_basalt: bool,
    pub shard_count: u16,
}

#[derive(Debug, Clone)]
pub struct Bender {
    pub element: Element,
    pub team: usize,
    pub pos: Vec2,
    pub vel: Vec2,
    pub hp: f32,
    pub max_hp: f32,
    pub chi: f32,
    pub facing: f32,
    pub cursor_pos: Vec2,
    pub cursor_dir: CursorDir,
    pub cursor_power: f32,
    /// Left-hand (second) cursor for full symmetrical dual-hand bending (v0.13.0)
    pub cursor2_pos: Vec2,
    pub cursor2_dir: CursorDir,
    pub cursor2_power: f32,
    pub left_mode_active: usize,
    /// Cursor Flick / Gesture velocity (v0.16.0)
    pub prev_cursor_pos: Vec2,
    pub cursor_vel: Vec2,
    pub prev_cursor2_pos: Vec2,
    pub cursor2_vel: Vec2,
    /// Flow Shape Modifier (0=Lance, 1=Wall, 2=Ring)
    pub shape_mode: usize,
    /// Cooldown between Dual-Hand Compressed Synergy casts
    pub synergy_cd: f32,
    /// Wet status timer (1.5x Lightning damage, 0.6x regular Fire damage)
    pub wet_timer: f32,
    pub on_ground: bool,
    /// True specifically when standing on solid arena terrain or a stone/basalt/obsidian `EarthBlock`.
    pub earth_grounded: bool,
    pub riding_element: bool,
    pub stuck_ice: f32,
    pub burn_timer: f32,
    pub on_ice: bool,
    pub stuck_mud: f32,
    pub crystal_armor: f32,
    pub meteor_slam: bool,
    pub burrow_timer: f32,
    pub dash_iframes: f32,
    pub scooter_timer: f32,
    pub mem: [f32; MEM_DIM],
    /// Derived >0 when bender has >=3 active physical orbiting shield particles (no fake invincibility!)
    pub shield_timer: f32,
    pub avatar_state: f32,
    pub avatar_used: bool,
    pub hit_cooldown: f32,
    pub ko_timer: f32,
    pub ko_angle: f32,
    pub mode_uses: [u64; 7],
    pub damage_dealt: f32,
    pub offstage_ko: bool,
    /// True while actively sustaining a Fire magnetic containment field
    pub fire_sustain_active: bool,
    pub fire_sustain_pos: Vec2,
    pub fire_sustain_radius: f32,
    pub fire_sustain_vel: Vec2,
    pub fire_compressing: bool,
    pub fire_compress_charge: f32,
    pub fire_sustain_count: u16,
    /// True while actively sustaining an Air aerodynamic containment vortex
    pub air_sustain_active: bool,
    pub air_sustain_pos: Vec2,
    pub air_sustain_radius: f32,
    pub air_sustain_vel: Vec2,
    pub air_sustain_count: u16,
    /// True while pulling Earth shards/blocks with Mode 2 magnetism
    pub earth_sustain_active: bool,
    pub earth_sustain_pos: Vec2,
    pub earth_sustain_radius: f32,
    pub earth_cluster_count: u16,
    pub seismic_spike_cd: f32,
}

impl Bender {
    pub fn new(element: Element, pos: Vec2, facing: f32) -> Self {
        let max_hp = element.max_hp();
        Self {
            element,
            team: 0,
            pos,
            vel: Vec2::ZERO,
            hp: max_hp,
            max_hp,
            chi: 100.0,
            facing,
            cursor_pos: pos + Vec2::new(facing * 90.0, 0.0),
            cursor_dir: CursorDir::None,
            cursor_power: 1.0,
            cursor2_pos: pos + Vec2::new(-facing * 64.0, -14.0),
            cursor2_dir: CursorDir::None,
            cursor2_power: 1.0,
            left_mode_active: 0,
            prev_cursor_pos: pos + Vec2::new(facing * 90.0, 0.0),
            cursor_vel: Vec2::ZERO,
            prev_cursor2_pos: pos + Vec2::new(-facing * 64.0, -14.0),
            cursor2_vel: Vec2::ZERO,
            shape_mode: 0,
            synergy_cd: 0.0,
            wet_timer: 0.0,
            on_ground: false,
            earth_grounded: false,
            riding_element: false,
            stuck_ice: 0.0,
            burn_timer: 0.0,
            on_ice: false,
            stuck_mud: 0.0,
            crystal_armor: 0.0,
            meteor_slam: false,
            burrow_timer: 0.0,
            dash_iframes: 0.0,
            scooter_timer: 0.0,
            mem: [0.0; MEM_DIM],
            shield_timer: 0.0,
            avatar_state: 0.0,
            avatar_used: false,
            hit_cooldown: 0.0,
            ko_timer: 0.0,
            ko_angle: 0.0,
            mode_uses: [0; 7],
            damage_dealt: 0.0,
            offstage_ko: false,
            fire_sustain_active: false,
            fire_sustain_pos: pos + Vec2::new(facing * 90.0, 0.0),
            fire_sustain_radius: 105.0,
            fire_sustain_vel: Vec2::ZERO,
            fire_compressing: false,
            fire_compress_charge: 0.0,
            fire_sustain_count: 0,
            air_sustain_active: false,
            air_sustain_pos: pos + Vec2::new(facing * 90.0, 0.0),
            air_sustain_radius: 112.0,
            air_sustain_vel: Vec2::ZERO,
            air_sustain_count: 0,
            earth_sustain_active: false,
            earth_sustain_pos: pos + Vec2::new(facing * 90.0, 0.0),
            earth_sustain_radius: 84.0,
            earth_cluster_count: 0,
            seismic_spike_cd: 0.0,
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

const GRID_CELL: f32 = 60.0;
const GRID_W: usize = 34;
const GRID_H: usize = 20;
const GRID_CELLS: usize = GRID_W * GRID_H; // 680

/// 2D Eulerian gas/wind velocity field (SoA layout + AVX2 SIMD + lazy alloc + inactive fast-path).
#[derive(Debug, Clone)]
pub struct WindField {
    vx: Vec<f32>,
    vy: Vec<f32>,
    active: bool,
}

impl WindField {
    pub fn new() -> Self {
        Self {
            vx: Vec::new(),
            vy: Vec::new(),
            active: false,
        }
    }

    pub fn clear(&mut self) {
        if self.active {
            self.vx.fill(0.0);
            self.vy.fill(0.0);
            self.active = false;
        }
    }

    #[inline(always)]
    fn idx(cx: usize, cy: usize) -> usize {
        cy * WIND_COLS + cx
    }

    pub fn add_impulse(&mut self, pos: Vec2, impulse: Vec2, radius: f32) {
        if impulse.len_sq() < 1e-6 {
            return;
        }
        if self.vx.is_empty() {
            let n = WIND_COLS * WIND_ROWS;
            self.vx.resize(n, 0.0);
            self.vy.resize(n, 0.0);
        }
        let min_x_i = ((pos.x - radius) * INV_WIND_CELL).floor().max(0.0) as i32;
        let max_x_i = (((pos.x + radius) * INV_WIND_CELL).ceil() as i32).min(WIND_COLS as i32 - 1);
        let min_y_i = ((pos.y - radius) * INV_WIND_CELL).floor().max(0.0) as i32;
        let max_y_i = (((pos.y + radius) * INV_WIND_CELL).ceil() as i32).min(WIND_ROWS as i32 - 1);
        if min_x_i > max_x_i || min_y_i > max_y_i {
            return;
        }
        let r2 = radius * radius;
        let inv_r2 = 1.0 / r2.max(1.0);
        for cy in min_y_i as usize..=max_y_i as usize {
            let wy = (cy as f32 + 0.5) * WIND_CELL;
            let dy = wy - pos.y;
            let dy2 = dy * dy;
            let row = cy * WIND_COLS;
            for cx in min_x_i as usize..=max_x_i as usize {
                let wx = (cx as f32 + 0.5) * WIND_CELL;
                let dx = wx - pos.x;
                let d2 = dx * dx + dy2;
                if d2 < r2 {
                    let falloff = 1.0 - (d2 * inv_r2).sqrt();
                    let i = row + cx;
                    self.vx[i] = (self.vx[i] + impulse.x * falloff).clamp(-700.0, 700.0);
                    self.vy[i] = (self.vy[i] + impulse.y * falloff).clamp(-700.0, 700.0);
                    self.active = true;
                }
            }
        }
    }

    #[inline]
    pub fn sample(&self, pos: Vec2) -> Vec2 {
        if !self.active {
            return Vec2::ZERO;
        }
        let gx = (pos.x * INV_WIND_CELL - 0.5).clamp(0.0, (WIND_COLS - 1) as f32);
        let gy = (pos.y * INV_WIND_CELL - 0.5).clamp(0.0, (WIND_ROWS - 1) as f32);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(WIND_COLS - 1);
        let y1 = (y0 + 1).min(WIND_ROWS - 1);
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;

        let i00 = Self::idx(x0, y0);
        let i10 = Self::idx(x1, y0);
        let i01 = Self::idx(x0, y1);
        let i11 = Self::idx(x1, y1);

        let vx0 = self.vx[i00] + (self.vx[i10] - self.vx[i00]) * tx;
        let vx1 = self.vx[i01] + (self.vx[i11] - self.vx[i01]) * tx;
        let vy0 = self.vy[i00] + (self.vy[i10] - self.vy[i00]) * tx;
        let vy1 = self.vy[i01] + (self.vy[i11] - self.vy[i01]) * tx;

        Vec2::new(vx0 + (vx1 - vx0) * ty, vy0 + (vy1 - vy0) * ty)
    }

    pub fn step(&mut self) {
        if !self.active || self.vx.is_empty() {
            return;
        }
        SIM_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let wn = WIND_COLS * WIND_ROWS;
            if sc.wind_vx.len() != wn {
                sc.wind_vx.resize(wn, 0.0);
                sc.wind_vy.resize(wn, 0.0);
            }
            let diff = 0.18f32;
            let decay = 0.935f32;
            let q_v = f32x8::splat(0.25);
            let diff_v = f32x8::splat(diff);
            let decay_v = f32x8::splat(decay);
            let thresh_v = f32x8::splat(4.0);
            let zero_v = f32x8::ZERO;
            let mut max_e2_v = f32x8::ZERO;
            let mut border_active = false;

            let vx = &self.vx;
            let vy = &self.vy;
            let sc_mut = &mut *sc;
            let svx = &mut sc_mut.wind_vx;
            let svy = &mut sc_mut.wind_vy;

            for cy in 0..WIND_ROWS {
                let row_m = cy.saturating_sub(1) * WIND_COLS;
                let row_c = cy * WIND_COLS;
                let row_p = (cy + 1).min(WIND_ROWS - 1) * WIND_COLS;

                // Left boundary col 0
                {
                    let i = row_c;
                    let avg_x = 0.25 * (vx[i] + vx[i + 1] + vx[row_m] + vx[row_p]);
                    let avg_y = 0.25 * (vy[i] + vy[i + 1] + vy[row_m] + vy[row_p]);
                    let nx = (vx[i] + (avg_x - vx[i]) * diff) * decay;
                    let ny = (vy[i] + (avg_y - vy[i]) * diff) * decay;
                    let e2 = nx * nx + ny * ny;
                    if e2 < 4.0 {
                        svx[i] = 0.0;
                        svy[i] = 0.0;
                    } else {
                        svx[i] = nx;
                        svy[i] = ny;
                        border_active = true;
                    }
                }

                // Interior 40 columns in 5 x 8-wide SIMD chunks: [1..9, 9..17, 17..25, 25..33, 33..41]
                for cx in [1usize, 9, 17, 25, 33] {
                    let c_vx = f32x8::new(vx[row_c + cx..row_c + cx + 8].try_into().unwrap());
                    let xm_vx = f32x8::new(vx[row_c + cx - 1..row_c + cx + 7].try_into().unwrap());
                    let xp_vx = f32x8::new(vx[row_c + cx + 1..row_c + cx + 9].try_into().unwrap());
                    let ym_vx = f32x8::new(vx[row_m + cx..row_m + cx + 8].try_into().unwrap());
                    let yp_vx = f32x8::new(vx[row_p + cx..row_p + cx + 8].try_into().unwrap());
                    let avg_x = q_v * (xm_vx + xp_vx + ym_vx + yp_vx);
                    let nx = (c_vx + (avg_x - c_vx) * diff_v) * decay_v;

                    let c_vy = f32x8::new(vy[row_c + cx..row_c + cx + 8].try_into().unwrap());
                    let xm_vy = f32x8::new(vy[row_c + cx - 1..row_c + cx + 7].try_into().unwrap());
                    let xp_vy = f32x8::new(vy[row_c + cx + 1..row_c + cx + 9].try_into().unwrap());
                    let ym_vy = f32x8::new(vy[row_m + cx..row_m + cx + 8].try_into().unwrap());
                    let yp_vy = f32x8::new(vy[row_p + cx..row_p + cx + 8].try_into().unwrap());
                    let avg_y = q_v * (xm_vy + xp_vy + ym_vy + yp_vy);
                    let ny = (c_vy + (avg_y - c_vy) * diff_v) * decay_v;

                    let e2 = nx * nx + ny * ny;
                    max_e2_v = max_e2_v.max(e2);
                    let zero_mask = e2.simd_lt(thresh_v);
                    let ox = zero_mask.select(zero_v, nx);
                    let oy = zero_mask.select(zero_v, ny);
                    svx[row_c + cx..row_c + cx + 8].copy_from_slice(&ox.to_array());
                    svy[row_c + cx..row_c + cx + 8].copy_from_slice(&oy.to_array());
                }

                // Right tail cols 41..48
                for cx in 41..WIND_COLS {
                    let xm = cx - 1;
                    let xp = (cx + 1).min(WIND_COLS - 1);
                    let i = row_c + cx;
                    let avg_x = 0.25 * (vx[row_c + xm] + vx[row_c + xp] + vx[row_m + cx] + vx[row_p + cx]);
                    let avg_y = 0.25 * (vy[row_c + xm] + vy[row_c + xp] + vy[row_m + cx] + vy[row_p + cx]);
                    let nx = (vx[i] + (avg_x - vx[i]) * diff) * decay;
                    let ny = (vy[i] + (avg_y - vy[i]) * diff) * decay;
                    let e2 = nx * nx + ny * ny;
                    if e2 < 4.0 {
                        svx[i] = 0.0;
                        svy[i] = 0.0;
                    } else {
                        svx[i] = nx;
                        svy[i] = ny;
                        border_active = true;
                    }
                }
            }
            std::mem::swap(&mut self.vx, &mut sc_mut.wind_vx);
            std::mem::swap(&mut self.vy, &mut sc_mut.wind_vy);
            self.active = border_active || max_e2_v.to_array().into_iter().any(|v| v >= 4.0);
        });
    }
}

impl Default for WindField {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CraterStyle {
    Thermal,
    Hydraulic,
    Kinetic,
    LightningShock,
}

#[derive(Debug, Clone)]
pub struct Arena {
    pub benders: Vec<Bender>,
    pub terrain_depth: [f32; TERRAIN_COLS],
    pub surface_scorch: [f32; TERRAIN_COLS],
    pub surface_frost: [f32; TERRAIN_COLS],
    /// Wetness of each terrain column (0..1); Waterbenders can extract Water straight out of wet ground!
    pub surface_wet: [f32; TERRAIN_COLS],
    /// Smoldering ember intensity along crater rims/floors (0..1), fades gradually over time.
    pub crater_glow: [f32; TERRAIN_COLS],
    pub biome: MapBiome,
    pub weather: Weather,
    pub battle_mode: BattleMode,
    pub platforms: Vec<StaticPlatform>,
    pub wind: WindField,
    pub particles: Vec<ElemParticle>,
    pub blocks: Vec<EarthBlock>,
    pub bolts: Vec<LightningBolt>,
    pub vortices: Vec<AirVortex>,
    pub fire_mines: Vec<FireMine>,
    pub mist_clouds: Vec<MistCloud>,
    pub storm_clouds: Vec<StormCloud>,
    pub solar_beams: Vec<SolarBeam>,
    pub floating_texts: Vec<FloatingText>,
    pub vfx: Vec<VfxSpark>,
    pub earth_fusions: Vec<EarthFusionFx>,
    pub sfx_events: Vec<SfxEvent>,
    pub screen_shake: f32,
    pub step_count: u32,
    pub visual_fx: bool,
    rng_state: u64,
}

impl Arena {
    pub fn new(e0: Element, e1: Element, visual_fx: bool) -> Self {
        let seed = ARENA_SEED_CTR.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed) | 1;
        let mut a = Self {
            benders: Vec::with_capacity(4),
            terrain_depth: [0.0; TERRAIN_COLS],
            surface_scorch: [0.0; TERRAIN_COLS],
            surface_frost: [0.0; TERRAIN_COLS],
            surface_wet: [0.0; TERRAIN_COLS],
            crater_glow: [0.0; TERRAIN_COLS],
            biome: MapBiome::MountainIsland,
            weather: Weather::Clear,
            battle_mode: BattleMode::Duel1v1,
            platforms: Vec::new(),
            wind: WindField::new(),
            particles: Vec::with_capacity(MAX_PARTICLES),
            blocks: Vec::with_capacity(MAX_EARTH_BLOCKS),
            bolts: Vec::with_capacity(4),
            vortices: Vec::with_capacity(4),
            fire_mines: Vec::with_capacity(6),
            mist_clouds: Vec::with_capacity(4),
            storm_clouds: Vec::with_capacity(4),
            solar_beams: Vec::with_capacity(4),
            floating_texts: Vec::with_capacity(32),
            vfx: Vec::with_capacity(if visual_fx { MAX_VFX_SPARKS } else { 0 }),
            earth_fusions: Vec::with_capacity(if visual_fx { 8 } else { 0 }),
            sfx_events: Vec::with_capacity(16),
            screen_shake: 0.0,
            step_count: 0,
            visual_fx,
            rng_state: seed,
        };
        a.reset(e0, e1);
        a
    }

    /// Deterministic heavy-combat fixture (~280 particles, shields, blocks, vortices, wind, dual cursors)
    /// used consistently by Criterion and CLI performance benchmarks.
    pub fn heavy_combat_fixture(visual_fx: bool) -> Self {
        let mut a = Self::new(Element::Water, Element::Fire, visual_fx);
        a.benders[0].pos = Vec2::new(760.0, FLOOR_Y - BENDER_H * 0.5);
        a.benders[1].pos = Vec2::new(1160.0, FLOOR_Y - BENDER_H * 0.5);

        for i in 0..80 {
            let cluster = if i < 40 { 790.0 } else { 1120.0 };
            let x = cluster + ((i % 10) as f32 - 4.5) * 14.0;
            let y = FLOOR_Y - 12.0 - ((i / 10) % 4) as f32 * 14.0;
            let mut p = ElemParticle::new(
                if i < 40 { 0 } else { 1 },
                ParticleKind::Water,
                Vec2::new(x, y),
                Vec2::new(((i % 5) as f32 - 2.0) * 45.0, -30.0),
                8.2,
                12.0,
            );
            if i < 6 {
                p.owner = 0;
                p.shield_orbit = 2.5;
                p.orbit_angle = i as f32 * 1.047;
            }
            a.particles.push(p);
        }
        for i in 0..40 {
            let x = 840.0 + (i as f32) * 7.5;
            let y = 640.0 + ((i % 5) as f32 - 2.0) * 22.0;
            a.particles.push(ElemParticle::new(
                i % 2,
                ParticleKind::AirWave,
                Vec2::new(x, y),
                Vec2::new(if i % 2 == 0 { 220.0 } else { -220.0 }, -15.0),
                9.5,
                2.0,
            ));
        }
        for i in 0..40 {
            let x = 780.0 + (i as f32) * 9.5;
            let y = FLOOR_Y - 18.0 - (i % 4) as f32 * 16.0;
            let mut p = ElemParticle::new(
                i % 2,
                ParticleKind::EarthShard,
                Vec2::new(x, y),
                Vec2::new(((i % 7) as f32 - 3.0) * 50.0, -60.0),
                7.8,
                9999.0,
            );
            if i < 6 {
                p.owner = 1;
                p.shield_orbit = 2.5;
                p.orbit_angle = i as f32 * 1.047;
            }
            a.particles.push(p);
        }
        for i in 0..40 {
            let x = 820.0 + (i as f32) * 8.0;
            let y = 680.0 + (i % 4) as f32 * 18.0;
            a.particles.push(ElemParticle::new(
                1,
                ParticleKind::Fire,
                Vec2::new(x, y),
                Vec2::new(-180.0, -40.0),
                8.8,
                2.5,
            ));
        }
        for i in 0..20 {
            let x = 880.0 + (i as f32) * 10.0;
            let y = 660.0 + (i % 3) as f32 * 18.0;
            let mut p = ElemParticle::new(
                1,
                ParticleKind::BlueFire,
                Vec2::new(x, y),
                Vec2::new(-210.0, -25.0),
                9.0,
                2.5,
            );
            if i < 5 {
                p.shield_orbit = 2.4;
                p.orbit_angle = i as f32 * 1.256;
            }
            a.particles.push(p);
        }
        for i in 0..20 {
            a.particles.push(ElemParticle::new(
                0,
                ParticleKind::Ice,
                Vec2::new(810.0 + i as f32 * 15.0, 710.0 + (i % 3) as f32 * 12.0),
                Vec2::new(160.0, -10.0),
                8.4,
                4.5,
            ));
        }
        for i in 0..24 {
            a.particles.push(ElemParticle::new(
                i % 2,
                ParticleKind::Steam,
                Vec2::new(830.0 + i as f32 * 12.0, 560.0 + (i % 4) as f32 * 14.0),
                Vec2::new(0.0, -40.0),
                12.0,
                4.0,
            ));
        }
        for i in 0..16 {
            a.particles.push(ElemParticle::new(
                0,
                ParticleKind::Mud,
                Vec2::new(870.0 + i as f32 * 12.0, FLOOR_Y - 12.0),
                Vec2::ZERO,
                8.4,
                5.0,
            ));
        }
        for i in 0..10 {
            a.blocks.push(EarthBlock {
                owner: i % 2,
                pos: Vec2::new(720.0 + i as f32 * 52.0, FLOOR_Y - 32.0 - (i % 3) as f32 * 45.0),
                vel: Vec2::new(((i % 3) as f32 - 1.0) * 85.0, -20.0),
                w: 44.0,
                h: 44.0,
                angle: ((i % 5) as f32 - 2.0) * 0.14,
                ang_vel: 0.4,
                hp: 55.0,
                max_hp: 55.0,
                heat: if i % 3 == 0 { 0.65 } else { 0.0 },
                ttl: 12.0,
                is_ice: i == 9,
                wet: if i % 2 == 0 { 0.5 } else { 0.0 },
                is_obsidian: false,
                is_basalt: false,
            });
        }
        a.vortices.push(AirVortex {
            owner: 0,
            pos: Vec2::new(920.0, 660.0),
            pull: true,
            radius: 120.0,
            ttl: 3.0,
            on_fire: true,
        });
        a.vortices.push(AirVortex {
            owner: 1,
            pos: Vec2::new(1020.0, 660.0),
            pull: false,
            radius: 115.0,
            ttl: 3.0,
            on_fire: false,
        });
        a.storm_clouds.push(StormCloud {
            owner: 1,
            pos: Vec2::new(960.0, 480.0),
            radius: 135.0,
            ttl: 6.0,
            strike_cd: 0.8,
        });
        a.mist_clouds.push(MistCloud {
            owner: 0,
            pos: Vec2::new(950.0, 690.0),
            radius: 140.0,
            ttl: 3.5,
        });
        a.fire_mines.push(FireMine {
            owner: 1,
            pos: Vec2::new(900.0, FLOOR_Y - 16.0),
            ttl: 6.0,
        });
        a.wind.add_impulse(Vec2::new(960.0, 680.0), Vec2::new(260.0, -90.0), 220.0);
        if visual_fx {
            a.bolts.push(LightningBolt {
                points: vec![
                    Vec2::new(960.0, 480.0),
                    Vec2::new(940.0, 610.0),
                    Vec2::new(975.0, 740.0),
                ],
                life: 0.25,
            });
            for k in 0..32 {
                a.vfx.push(VfxSpark {
                    pos: Vec2::new(860.0 + k as f32 * 6.0, 700.0),
                    vel: Vec2::new(((k % 5) as f32 - 2.0) * 40.0, -60.0),
                    color: [255, 180, 64],
                    size: 3.5,
                    life: 0.35,
                    max_life: 0.35,
                    gravity_scale: 0.45,
                });
            }
        }
        a
    }

    /// Dual-cursor heavy-combat actions matching `heavy_combat_fixture`.
    pub fn heavy_combat_actions() -> [Action; 2] {
        [
            Action {
                move_dir: 2,
                jump: 0,
                cursor_angle: 0,
                cursor_range: 1,
                cursor_power: 2,
                bend_mode: 2,
                left_angle: 1,
                left_range: 2,
                left_power: 1,
                left_mode: 1,
                shape_mode: 2,
            },
            Action {
                move_dir: 0,
                jump: 0,
                cursor_angle: 6,
                cursor_range: 1,
                cursor_power: 2,
                bend_mode: 1,
                left_angle: 5,
                left_range: 2,
                left_power: 1,
                left_mode: 2,
                shape_mode: 2,
            },
        ]
    }

    /// Rich deterministic v0.18.0 combat fixture exercising sustain fields, Basalt boulders, brittle Ice, craters & hydrodynamics.
    pub fn v018_heavy_fixture(visual_fx: bool) -> Self {
        let mut a = Self::heavy_combat_fixture(visual_fx);
        a.benders[0].element = Element::Air;
        a.benders[0].air_sustain_active = true;
        a.benders[0].air_sustain_pos = a.benders[0].pos + Vec2::new(110.0, -30.0);
        a.benders[0].air_sustain_radius = 100.0;
        a.benders[1].fire_sustain_active = true;
        a.benders[1].fire_sustain_pos = a.benders[1].pos + Vec2::new(-100.0, -25.0);
        a.benders[1].fire_sustain_radius = 105.0;
        a.benders[1].fire_compress_charge = 0.65;
        a.weather = Weather::Storm;
        let mut basalt = EarthBlock::new(0, Vec2::new(910.0, FLOOR_Y - 62.0), Vec2::new(-90.0, -30.0), 86.0, 72.0, 520.0, false, true);
        basalt.hp = 210.0;
        a.blocks.push(basalt);
        a.carve_crater(960.0, 1.45, 110.0, CraterStyle::Thermal);
        a
    }

    /// Dual-cursor actions exercising v0.18.0 Air Sustain + Fire Blue Compression + Earth/Water stress.
    pub fn v018_heavy_actions() -> [Action; 2] {
        [
            Action {
                move_dir: 2,
                jump: 0,
                cursor_angle: 0,
                cursor_range: 1,
                cursor_power: 2,
                bend_mode: 2,
                left_angle: 11,
                left_range: 2,
                left_power: 1,
                left_mode: 1,
                shape_mode: 2,
            },
            Action {
                move_dir: 0,
                jump: 0,
                cursor_angle: 6,
                cursor_range: 1,
                cursor_power: 2,
                bend_mode: 2,
                left_angle: 5,
                left_range: 2,
                left_power: 1,
                left_mode: 5,
                shape_mode: 2,
            },
        ]
    }

    pub fn setup_biome(&mut self) {
        self.terrain_depth = [0.0; TERRAIN_COLS];
        self.surface_scorch = [0.0; TERRAIN_COLS];
        self.surface_frost = [0.0; TERRAIN_COLS];
        self.surface_wet = [0.0; TERRAIN_COLS];
        self.crater_glow = [0.0; TERRAIN_COLS];
        self.platforms.clear();

        match self.biome {
            MapBiome::MountainIsland => {}
            MapBiome::LakeValley => {
                // Carved central lake basin pre-filled with real SPH water!
                for col in 13..26 {
                    let dist_c = ((col as f32) - 19.0).abs();
                    self.terrain_depth[col] = (70.0 - dist_c * 6.5).clamp(24.0, 70.0);
                }
                for i in 0..34 {
                    let x = STAGE_LEFT + (14.0 + (i as f32) * 0.34) * TERRAIN_COL_W;
                    let y = FLOOR_Y + 26.0 + ((i % 3) as f32) * 10.0;
                    self.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(x, y), Vec2::ZERO, 8.2, 40.0));
                }
            }
            MapBiome::VolcanicCrater => {
                // Scorched volcanic rim + magma glow at bottom ledges
                for col in 0..TERRAIN_COLS {
                    if col < 4 || col >= TERRAIN_COLS - 4 {
                        self.terrain_depth[col] = 28.0;
                        self.surface_scorch[col] = 0.9;
                    } else if (16..23).contains(&col) {
                        self.surface_scorch[col] = 0.55;
                    }
                }
            }
            MapBiome::AirTemple => {
                // Floating stone sky platforms at multiple heights for vertical bending!
                self.platforms.push(StaticPlatform { x: 420.0, y: 650.0, w: 230.0, h: 20.0 });
                self.platforms.push(StaticPlatform { x: 1270.0, y: 650.0, w: 230.0, h: 20.0 });
                self.platforms.push(StaticPlatform { x: 830.0, y: 510.0, w: 260.0, h: 22.0 });
            }
        }
    }

    pub fn reset(&mut self, e0: Element, e1: Element) {
        self.battle_mode = BattleMode::Duel1v1;
        let mut b0 = Bender::new(e0, Vec2::new(560.0, FLOOR_Y - BENDER_H * 0.5), 1.0);
        let mut b1 = Bender::new(e1, Vec2::new(1360.0, FLOOR_Y - BENDER_H * 0.5), -1.0);
        b0.team = 0;
        b1.team = 1;
        self.benders.clear();
        self.benders.push(b0);
        self.benders.push(b1);
        self.wind.clear();
        self.particles.clear();
        self.blocks.clear();
        self.bolts.clear();
        self.vortices.clear();
        self.fire_mines.clear();
        self.mist_clouds.clear();
        self.storm_clouds.clear();
        self.solar_beams.clear();
        self.floating_texts.clear();
        self.vfx.clear();
        self.earth_fusions.clear();
        self.sfx_events.clear();
        self.screen_shake = 0.0;
        self.step_count = 0;
        self.setup_biome();
    }

    /// Reset arena for 2v2 Team Battle or 4-Element Free-For-All!
    pub fn reset_multi(&mut self, mode: BattleMode, elems: [Element; 4]) {
        self.battle_mode = mode;
        let xs = [380.0f32, 740.0, 1180.0, 1540.0];
        let teams = match mode {
            BattleMode::Team2v2 => [0usize, 0, 1, 1],
            BattleMode::Boss3v1 => [0usize, 0, 0, 1],
            _ => [0usize, 1, 2, 3],
        };
        self.benders.clear();
        for i in 0..4 {
            let mut b = Bender::new(elems[i], Vec2::new(xs[i], FLOOR_Y - BENDER_H * 0.5), if i < 2 { 1.0 } else { -1.0 });
            b.team = teams[i];
            if mode == BattleMode::Boss3v1 && i == 3 {
                // Raid Boss Aaizen: 240 HP!
                b.max_hp = 240.0;
                b.hp = 240.0;
            }
            self.benders.push(b);
        }
        self.wind.clear();
        self.particles.clear();
        self.blocks.clear();
        self.bolts.clear();
        self.vortices.clear();
        self.fire_mines.clear();
        self.mist_clouds.clear();
        self.storm_clouds.clear();
        self.solar_beams.clear();
        self.floating_texts.clear();
        self.vfx.clear();
        self.earth_fusions.clear();
        self.sfx_events.clear();
        self.screen_shake = 0.0;
        self.step_count = 0;
        self.setup_biome();
    }

    #[inline]
    pub fn push_sfx(&mut self, ev: SfxEvent) {
        if self.visual_fx && self.sfx_events.len() < 12 {
            self.sfx_events.push(ev);
        }
    }

    #[inline]
    pub fn nearest_enemy(&self, idx: usize) -> usize {
        if self.benders.len() == 2 {
            return 1 - idx;
        }
        let my_team = self.benders[idx].team;
        let my_pos = self.benders[idx].pos;
        let mut best = (idx + 1) % self.benders.len();
        let mut best_d2 = f32::INFINITY;
        for (j, b) in self.benders.iter().enumerate() {
            if j != idx && b.team != my_team && b.is_alive() {
                let d2 = (b.pos - my_pos).len_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = j;
                }
            }
        }
        best
    }

    #[inline]
    pub fn terrain_surface_at(&self, x: f32) -> Option<f32> {
        surface_at_depth(&self.terrain_depth, x)
    }

    #[inline]
    pub fn should_mirror(&self, agent_idx: usize) -> bool {
        let opp = self.nearest_enemy(agent_idx);
        self.benders[opp].pos.x < self.benders[agent_idx].pos.x
    }

    #[inline]
    pub fn unmirror_action(&self, agent_idx: usize, action: Action) -> Action {
        if self.should_mirror(agent_idx) {
            action.mirrored()
        } else {
            action
        }
    }

    #[inline(always)]
    fn build_obs_into(
        &self,
        agent_idx: usize,
        opp_idx: usize,
        self_orbit: f32,
        opp_orbit: f32,
        near_water: f32,
        near_fire: f32,
        near_earth_shards: f32,
        own_sum_x: f32,
        own_sum_y: f32,
        own_sum_vx: f32,
        own_sum_vy: f32,
        own_cnt: f32,
        near_blk_cnt: usize,
        top_blk: [(f32, usize); 2],
        top_p: [(f32, usize); 3],
        best_vortex: Option<usize>,
        in_enemy_mist: bool,
        steam_cloud_cnt: usize,
        obs: &mut [f32; OBS_DIM],
    ) {
        const INV_WORLD_W: f32 = 1.0 / WORLD_W;
        const INV_WORLD_H: f32 = 1.0 / WORLD_H;
        const INV_500: f32 = 1.0 / 500.0;
        const INV_600: f32 = 1.0 / 600.0;
        const INV_700: f32 = 1.0 / 700.0;
        const INV_200: f32 = 1.0 / 200.0;
        const INV_145: f32 = 1.0 / 145.0;
        const INV_COL_W: f32 = INV_TERRAIN_COL_W;

        let me = &self.benders[agent_idx];
        let opp = &self.benders[opp_idx];
        let mirror = opp.pos.x < me.pos.x;
        let sx = if mirror { -1.0f32 } else { 1.0f32 };

        let mx = if mirror { WORLD_W - me.pos.x } else { me.pos.x };
        let ox = if mirror { WORLD_W - opp.pos.x } else { opp.pos.x };

        let mut k = 0;

        // 1. Self state (18)
        obs[k] = (mx * INV_WORLD_W) * 2.0 - 1.0; k += 1;
        obs[k] = (me.pos.y * INV_WORLD_H) * 2.0 - 1.0; k += 1;
        obs[k] = (me.vel.x * sx * INV_500).clamp(-1.5, 1.5); k += 1;
        obs[k] = (me.vel.y * INV_500).clamp(-1.5, 1.5); k += 1;
        obs[k] = me.hp / me.max_hp; k += 1;
        obs[k] = me.chi * 0.01; k += 1;
        obs[k] = if me.on_ground { 1.0 } else { -1.0 }; k += 1;
        obs[k] = if me.riding_element { 1.0 } else { 0.0 }; k += 1;
        obs[k] = (me.stuck_ice * 0.125).clamp(0.0, 1.0); k += 1;
        obs[k] = (self_orbit * (1.0 / 6.0)).clamp(0.0, 1.0); k += 1;
        let self_sustain = (if me.fire_sustain_active { 0.4 } else { 0.0 } + me.fire_compress_charge * 0.6).clamp(0.0, 1.0);
        obs[k] = self_sustain.max(if me.avatar_state > 0.0 { 1.0 } else { 0.0 }); k += 1;
        obs[k] = ((mx - STAGE_LEFT) * INV_500).clamp(-0.6, 2.0); k += 1;
        obs[k] = ((STAGE_RIGHT - mx) * INV_500).clamp(-0.6, 2.0); k += 1;
        obs[k + me.element.index()] = 1.0;
        k += Element::COUNT;

        // 2. Opponent full tactical state (21)
        let rel_x = ox - mx;
        let rel_y = opp.pos.y - me.pos.y;
        let dist = (rel_x * rel_x + rel_y * rel_y).sqrt().max(1.0);
        let inv_dist = 1.0 / dist;
        obs[k] = (rel_x * INV_WORLD_W).clamp(-1.5, 1.5); k += 1;
        obs[k] = (rel_y * INV_WORLD_H).clamp(-1.5, 1.5); k += 1;
        obs[k] = rel_x * inv_dist; k += 1;
        obs[k] = rel_y * inv_dist; k += 1;
        obs[k] = (dist * (1.0 / 800.0)).clamp(0.0, 1.5); k += 1;
        obs[k] = (opp.vel.x * sx * INV_500).clamp(-1.5, 1.5); k += 1;
        obs[k] = (opp.vel.y * INV_500).clamp(-1.5, 1.5); k += 1;
        obs[k] = opp.hp / opp.max_hp; k += 1;
        obs[k] = opp.chi * 0.01; k += 1;
        obs[k] = if opp.on_ground || opp.riding_element { 1.0 } else { -1.0 }; k += 1;
        obs[k] = (opp.stuck_ice * 0.125).clamp(0.0, 1.0); k += 1;
        obs[k] = (opp_orbit * (1.0 / 6.0)).clamp(0.0, 1.0); k += 1;
        let opp_sustain = (if opp.fire_sustain_active { 0.4 } else { 0.0 } + opp.fire_compress_charge * 0.6).clamp(0.0, 1.0);
        obs[k] = opp_sustain.max(if opp.avatar_state > 0.0 { 1.0 } else { 0.0 }); k += 1;
        obs[k] = (((opp.cursor_pos.x - opp.pos.x) * sx) * INV_200).clamp(-1.5, 1.5); k += 1;
        obs[k] = ((opp.cursor_pos.y - opp.pos.y) * INV_200).clamp(-1.5, 1.5); k += 1;
        obs[k] = match opp.cursor_dir {
            CursorDir::Push => 1.0,
            CursorDir::Pull => -1.0,
            CursorDir::None => 0.0,
        }; k += 1;
        obs[k + opp.element.index()] = 1.0;
        k += Element::COUNT;

        // 3. Terrain / Pit Probes (4) & Local Gas Wind (2) = 6
        #[inline(always)]
        fn depth_norm_inner(depth: &[f32; TERRAIN_COLS], wx: f32) -> f32 {
            if wx < STAGE_LEFT || wx > STAGE_RIGHT {
                1.0
            } else {
                let col = (((wx - STAGE_LEFT) * INV_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                (depth[col] * INV_145).clamp(0.0, 1.0)
            }
        }
        obs[k] = depth_norm_inner(&self.terrain_depth, me.pos.x); k += 1;
        obs[k] = depth_norm_inner(&self.terrain_depth, me.pos.x + 48.0 * sx); k += 1;
        obs[k] = depth_norm_inner(&self.terrain_depth, me.pos.x + 96.0 * sx); k += 1;
        obs[k] = depth_norm_inner(&self.terrain_depth, me.pos.x - 48.0 * sx); k += 1;
        let local_wind = self.wind.sample(me.pos);
        obs[k] = (local_wind.x * sx * (1.0 / 400.0)).clamp(-1.5, 1.5); k += 1;
        obs[k] = (local_wind.y * (1.0 / 400.0)).clamp(-1.5, 1.5); k += 1;

        // 4. Own Elemental Matter Centroid & Nearby Density (7)
        obs[k] = (near_water * 0.0625).clamp(0.0, 1.0); k += 1;
        obs[k] = (near_fire * 0.0625).clamp(0.0, 1.0); k += 1;
        obs[k] = ((near_blk_cnt as f32 + near_earth_shards * 0.25) * 0.25).clamp(0.0, 1.0); k += 1;
        if own_cnt > 0.5 {
            let inv_own = 1.0 / own_cnt;
            obs[k] = (own_sum_x * inv_own * sx * INV_WORLD_W).clamp(-1.5, 1.5);
            obs[k + 1] = (own_sum_y * inv_own * INV_WORLD_H).clamp(-1.5, 1.5);
            obs[k + 2] = (own_sum_vx * inv_own * sx * INV_600).clamp(-1.5, 1.5);
            obs[k + 3] = (own_sum_vy * inv_own * INV_600).clamp(-1.5, 1.5);
        }
        k += 4;

        // 5. Nearest 2 EarthBlocks
        for &(_, bi) in &top_blk {
            if bi != usize::MAX {
                let b = &self.blocks[bi];
                obs[k] = (((b.pos.x - me.pos.x) * sx) * INV_WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((b.pos.y - me.pos.y) * INV_WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (b.vel.x * sx * INV_600).clamp(-1.5, 1.5);
                obs[k + 3] = (b.vel.y * INV_600).clamp(-1.5, 1.5);
                obs[k + 4] = if b.owner != agent_idx { 1.0 } else { -1.0 };
            }
            k += 5;
        }

        // 6. Nearest 3 hostile particles
        for &(_, pi) in &top_p {
            if pi != usize::MAX {
                let p = &self.particles[pi];
                obs[k] = (((p.pos.x - me.pos.x) * sx) * INV_WORLD_W).clamp(-1.5, 1.5);
                obs[k + 1] = ((p.pos.y - me.pos.y) * INV_WORLD_H).clamp(-1.5, 1.5);
                obs[k + 2] = (p.vel.x * sx * INV_700).clamp(-1.5, 1.5);
                obs[k + 3] = (p.vel.y * INV_700).clamp(-1.5, 1.5);
                obs[k + 4] = match p.kind {
                    ParticleKind::Water => -1.0,
                    ParticleKind::Ice => -0.6,
                    ParticleKind::IceShard => -0.5,
                    ParticleKind::EarthShard => -0.2,
                    ParticleKind::AirWave => 0.2,
                    ParticleKind::Fire => 0.6,
                    ParticleKind::BlueFire => 1.0,
                    ParticleKind::Steam => 0.0,
                    ParticleKind::Mud => -0.4,
                };
                obs[k + 5] = if p.shield_orbit > 0.0 { 1.0 } else { 0.0 };
            }
            k += 6;
        }

        // 7. Nearest Active AirVortex (4)
        if let Some(vi) = best_vortex {
            let v = &self.vortices[vi];
            obs[k] = 1.0;
            obs[k + 1] = (((v.pos.x - me.pos.x) * sx) * INV_WORLD_W).clamp(-1.5, 1.5);
            obs[k + 2] = ((v.pos.y - me.pos.y) * INV_WORLD_H).clamp(-1.5, 1.5);
            obs[k + 3] = if v.pull { 1.0 } else { -1.0 };
        }
        k += 4;

        debug_assert_eq!(k, OBS_DIM);
        if in_enemy_mist || steam_cloud_cnt >= 3 {
            let amp = if in_enemy_mist { 0.22 } else { 0.16 };
            let phase = (self.step_count as f32 * 0.73 + agent_idx as f32).sin() * amp;
            for idx_m in [18usize, 19, 20, 21, 31, 32, 62, 63, 68, 69] {
                obs[idx_m] = (obs[idx_m] + phase).clamp(-1.5, 1.5);
            }
        }
    }

    /// Build 84-dim full tactical canonical observation vector for fighter `agent_idx` (0 or 1).
    /// Agents see opponent shield, opponent cursor & Push/Pull cast direction, own elemental matter
    /// centroid/velocity, 2 EarthBlocks (full 2D vel + ownership), 3 hostile projectiles (with element
    /// type & orbit-shield flag), nearest AirVortex, and 4 terrain/pit depth probes!
    #[inline]
    fn observe_into(&self, agent_idx: usize, out: &mut [f32; OBS_DIM]) {
        let opp_idx = self.nearest_enemy(agent_idx);
        let me_pos = self.benders[agent_idx].pos;
        let opp_pos = self.benders[opp_idx].pos;

        let mut self_orbit = 0.0f32;
        let mut opp_orbit = 0.0f32;
        let mut near_water = 0.0f32;
        let mut near_fire = 0.0f32;
        let mut near_earth_shards = 0.0f32;
        let mut own_sum_x = 0.0f32;
        let mut own_sum_y = 0.0f32;
        let mut own_sum_vx = 0.0f32;
        let mut own_sum_vy = 0.0f32;
        let mut own_cnt = 0.0f32;
        let mut top_p: [(f32, usize); 3] = [(f32::INFINITY, usize::MAX); 3];
        let mut steam_cloud_cnt = 0usize;

        for (pi, p) in self.particles.iter().enumerate() {
            let dx_m = p.pos.x - me_pos.x;
            let dy_m = p.pos.y - me_pos.y;
            let d2_m = dx_m * dx_m + dy_m * dy_m;
            if p.kind == ParticleKind::Steam {
                if steam_cloud_cnt < 3 {
                    if d2_m < 125.0 * 125.0 {
                        steam_cloud_cnt += 1;
                    } else {
                        let dx_o = p.pos.x - opp_pos.x;
                        let dy_o = p.pos.y - opp_pos.y;
                        if dx_o * dx_o + dy_o * dy_o < 125.0 * 125.0 {
                            steam_cloud_cnt += 1;
                        }
                    }
                }
                continue;
            }
            let is_shield = p.shield_orbit > 0.0;
            if is_shield {
                if p.owner == agent_idx {
                    self_orbit += 1.0;
                } else {
                    opp_orbit += 1.0;
                }
            }
            if d2_m < 260.0 * 260.0 {
                match p.kind {
                    ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard => near_water += 1.0,
                    ParticleKind::Fire | ParticleKind::BlueFire => near_fire += 1.0,
                    ParticleKind::EarthShard => near_earth_shards += 1.0,
                    _ => {}
                }
            }
            if p.owner == agent_idx {
                if !is_shield {
                    own_sum_x += dx_m;
                    own_sum_y += dy_m;
                    own_sum_vx += p.vel.x;
                    own_sum_vy += p.vel.y;
                    own_cnt += 1.0;
                }
            } else if d2_m < top_p[2].0 {
                if d2_m < top_p[0].0 {
                    top_p[2] = top_p[1];
                    top_p[1] = top_p[0];
                    top_p[0] = (d2_m, pi);
                } else if d2_m < top_p[1].0 {
                    top_p[2] = top_p[1];
                    top_p[1] = (d2_m, pi);
                } else {
                    top_p[2] = (d2_m, pi);
                }
            }
        }

        let mut near_blk_cnt = 0usize;
        let mut top_blk: [(f32, usize); 2] = [(f32::INFINITY, usize::MAX); 2];
        for (bi, b) in self.blocks.iter().enumerate() {
            let d2 = (b.pos - me_pos).len_sq();
            if d2 < 260.0 * 260.0 {
                near_blk_cnt += 1;
            }
            if d2 < top_blk[1].0 {
                if d2 < top_blk[0].0 {
                    top_blk[1] = top_blk[0];
                    top_blk[0] = (d2, bi);
                } else {
                    top_blk[1] = (d2, bi);
                }
            }
        }

        let mut best_vortex = None;
        let mut best_v_d2 = f32::INFINITY;
        for (vi, v) in self.vortices.iter().enumerate() {
            let d2 = (v.pos - me_pos).len_sq();
            if d2 < best_v_d2 {
                best_v_d2 = d2;
                best_vortex = Some(vi);
            }
        }

        let in_enemy_mist = self
            .mist_clouds
            .iter()
            .any(|m| m.owner != agent_idx && (m.pos - me_pos).len_sq() < m.radius * m.radius);

        self.build_obs_into(
            agent_idx,
            opp_idx,
            self_orbit,
            opp_orbit,
            near_water,
            near_fire,
            near_earth_shards,
            own_sum_x,
            own_sum_y,
            own_sum_vx,
            own_sum_vy,
            own_cnt,
            near_blk_cnt,
            top_blk,
            top_p,
            best_vortex,
            in_enemy_mist,
            steam_cloud_cnt,
            out,
        );
    }

    pub fn observe(&self, agent_idx: usize) -> [f32; OBS_DIM] {
        let mut obs = [0.0f32; OBS_DIM];
        self.observe_into(agent_idx, &mut obs);
        obs
    }

    /// Full 100-dim input `[84 tactical vision | 16 gated recurrent memory]` for v0.9 networks!
    pub fn observe_with_memory(&self, agent_idx: usize) -> [f32; NET_IN] {
        let mut full = [0.0f32; NET_IN];
        self.observe_into(agent_idx, (&mut full[..OBS_DIM]).try_into().unwrap());
        full[OBS_DIM..].copy_from_slice(&self.benders[agent_idx].mem);
        full
    }

    /// Fused dual-agent 100-dim observations for 1v1 duels: scans particles, blocks, vortices,
    /// and mist clouds ONCE for both fighters instead of 2×N times.
    pub fn observe_both_with_memory(&self) -> ([f32; NET_IN], [f32; NET_IN]) {
        if self.benders.len() != 2 || self.benders[0].team == self.benders[1].team {
            return (self.observe_with_memory(0), self.observe_with_memory(1));
        }
        let p0 = self.benders[0].pos;
        let p1 = self.benders[1].pos;

        let mut orbit = [0.0f32; 2];
        let mut near_water = [0.0f32; 2];
        let mut near_fire = [0.0f32; 2];
        let mut near_shards = [0.0f32; 2];
        let mut own_sum_x = [0.0f32; 2];
        let mut own_sum_y = [0.0f32; 2];
        let mut own_sum_vx = [0.0f32; 2];
        let mut own_sum_vy = [0.0f32; 2];
        let mut own_cnt = [0.0f32; 2];
        let mut top_p0: [(f32, usize); 3] = [(f32::INFINITY, usize::MAX); 3];
        let mut top_p1: [(f32, usize); 3] = [(f32::INFINITY, usize::MAX); 3];
        let mut steam_cnt = 0usize;

        for (pi, p) in self.particles.iter().enumerate() {
            let dx0 = p.pos.x - p0.x;
            let dy0 = p.pos.y - p0.y;
            let d2_0 = dx0 * dx0 + dy0 * dy0;
            let dx1 = p.pos.x - p1.x;
            let dy1 = p.pos.y - p1.y;
            let d2_1 = dx1 * dx1 + dy1 * dy1;
            if p.kind == ParticleKind::Steam {
                if steam_cnt < 3 && (d2_0 < 125.0 * 125.0 || d2_1 < 125.0 * 125.0) {
                    steam_cnt += 1;
                }
                continue;
            }
            let owner = p.owner;
            let is_shield = p.shield_orbit > 0.0;
            if is_shield {
                if owner == 0 {
                    orbit[0] += 1.0;
                } else {
                    orbit[1] += 1.0;
                }
            }
            let near0 = d2_0 < 260.0 * 260.0;
            let near1 = d2_1 < 260.0 * 260.0;
            if near0 || near1 {
                match p.kind {
                    ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard => {
                        if near0 { near_water[0] += 1.0; }
                        if near1 { near_water[1] += 1.0; }
                    }
                    ParticleKind::Fire | ParticleKind::BlueFire => {
                        if near0 { near_fire[0] += 1.0; }
                        if near1 { near_fire[1] += 1.0; }
                    }
                    ParticleKind::EarthShard => {
                        if near0 { near_shards[0] += 1.0; }
                        if near1 { near_shards[1] += 1.0; }
                    }
                    _ => {}
                }
            }
            if owner == 0 {
                if !is_shield {
                    own_sum_x[0] += dx0;
                    own_sum_y[0] += dy0;
                    own_sum_vx[0] += p.vel.x;
                    own_sum_vy[0] += p.vel.y;
                    own_cnt[0] += 1.0;
                }
                if d2_1 < top_p1[2].0 {
                    if d2_1 < top_p1[0].0 {
                        top_p1[2] = top_p1[1];
                        top_p1[1] = top_p1[0];
                        top_p1[0] = (d2_1, pi);
                    } else if d2_1 < top_p1[1].0 {
                        top_p1[2] = top_p1[1];
                        top_p1[1] = (d2_1, pi);
                    } else {
                        top_p1[2] = (d2_1, pi);
                    }
                }
            } else {
                if owner == 1 && !is_shield {
                    own_sum_x[1] += dx1;
                    own_sum_y[1] += dy1;
                    own_sum_vx[1] += p.vel.x;
                    own_sum_vy[1] += p.vel.y;
                    own_cnt[1] += 1.0;
                }
                if d2_0 < top_p0[2].0 {
                    if d2_0 < top_p0[0].0 {
                        top_p0[2] = top_p0[1];
                        top_p0[1] = top_p0[0];
                        top_p0[0] = (d2_0, pi);
                    } else if d2_0 < top_p0[1].0 {
                        top_p0[2] = top_p0[1];
                        top_p0[1] = (d2_0, pi);
                    } else {
                        top_p0[2] = (d2_0, pi);
                    }
                }
            }
        }

        let mut near_blk = [0usize; 2];
        let mut top_blk0: [(f32, usize); 2] = [(f32::INFINITY, usize::MAX); 2];
        let mut top_blk1: [(f32, usize); 2] = [(f32::INFINITY, usize::MAX); 2];
        for (bi, b) in self.blocks.iter().enumerate() {
            let d2_0 = (b.pos - p0).len_sq();
            let d2_1 = (b.pos - p1).len_sq();
            if d2_0 < 260.0 * 260.0 { near_blk[0] += 1; }
            if d2_1 < 260.0 * 260.0 { near_blk[1] += 1; }
            if d2_0 < top_blk0[1].0 {
                if d2_0 < top_blk0[0].0 { top_blk0[1] = top_blk0[0]; top_blk0[0] = (d2_0, bi); }
                else { top_blk0[1] = (d2_0, bi); }
            }
            if d2_1 < top_blk1[1].0 {
                if d2_1 < top_blk1[0].0 { top_blk1[1] = top_blk1[0]; top_blk1[0] = (d2_1, bi); }
                else { top_blk1[1] = (d2_1, bi); }
            }
        }

        let mut best_v0 = None;
        let mut best_v0_d2 = f32::INFINITY;
        let mut best_v1 = None;
        let mut best_v1_d2 = f32::INFINITY;
        for (vi, v) in self.vortices.iter().enumerate() {
            let d2_0 = (v.pos - p0).len_sq();
            let d2_1 = (v.pos - p1).len_sq();
            if d2_0 < best_v0_d2 { best_v0_d2 = d2_0; best_v0 = Some(vi); }
            if d2_1 < best_v1_d2 { best_v1_d2 = d2_1; best_v1 = Some(vi); }
        }

        let mut mist = [false; 2];
        for m in &self.mist_clouds {
            let r2 = m.radius * m.radius;
            if m.owner != 0 && (m.pos - p0).len_sq() < r2 { mist[0] = true; }
            if m.owner != 1 && (m.pos - p1).len_sq() < r2 { mist[1] = true; }
        }

        let mut full0 = [0.0f32; NET_IN];
        self.build_obs_into(
            0, 1, orbit[0], orbit[1], near_water[0], near_fire[0], near_shards[0],
            own_sum_x[0], own_sum_y[0], own_sum_vx[0], own_sum_vy[0], own_cnt[0],
            near_blk[0], top_blk0, top_p0, best_v0, mist[0], steam_cnt,
            (&mut full0[..OBS_DIM]).try_into().unwrap(),
        );
        full0[OBS_DIM..].copy_from_slice(&self.benders[0].mem);
        let mut full1 = [0.0f32; NET_IN];
        self.build_obs_into(
            1, 0, orbit[1], orbit[0], near_water[1], near_fire[1], near_shards[1],
            own_sum_x[1], own_sum_y[1], own_sum_vx[1], own_sum_vy[1], own_cnt[1],
            near_blk[1], top_blk1, top_p1, best_v1, mist[1], steam_cnt,
            (&mut full1[..OBS_DIM]).try_into().unwrap(),
        );
        full1[OBS_DIM..].copy_from_slice(&self.benders[1].mem);
        (full0, full1)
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

    pub fn scripted_bot_action(&self, idx: usize, rng: &mut impl Rng) -> Action {
        self.teacher_action(idx, TeacherLevel::Tactician, rng)
    }

    /// 3-Level Curriculum Sensei Bot (Lv.1 Novice -> Lv.2 Tactician -> Lv.3 Grandmaster)
    /// Used for BOTH Behavioral Cloning (Imitation Learning pre-training) and Elo-scaled PPO sparring!
    pub fn teacher_action(&self, idx: usize, level: TeacherLevel, rng: &mut impl Rng) -> Action { let me = &self.benders[idx];
        let opp_idx = self.nearest_enemy(idx);
        let opp = &self.benders[opp_idx];
        let delta = opp.pos - me.pos;
        let dist = delta.len().max(1.0);
        let toward_center = if me.pos.x < WORLD_W * 0.5 { 2usize  } else { 0usize };
        let offstage = me.pos.x < STAGE_LEFT + 35.0 || me.pos.x > STAGE_RIGHT - 35.0;

        // Movement & ledge safety
        let mut move_dir = if me.pos.x < STAGE_LEFT + 110.0 {
            2
        } else if me.pos.x > STAGE_RIGHT - 110.0 {
            0
        } else if dist > 380.0 {
            if delta.x >= 0.0 { 2 } else { 0 }
        } else if dist < 130.0 {
            if delta.x >= 0.0 { 0 } else { 2 }
        } else if rng.gen_bool(0.28) {
            rng.gen_range(0..3)
        } else {
            1
        };

        let pit_ahead = self.terrain_surface_at(me.pos.x + if move_dir == 2 { 50.0 } else { -50.0 }).is_none();
        let jump = if offstage || pit_ahead || (opp.pos.y < me.pos.y - 80.0 && rng.gen_bool(0.30)) {
            1
        } else {
            0
        };
        if offstage {
            move_dir = toward_center;
        }

        // Predictive aim toward opponent
        let lead = match level {
            TeacherLevel::Novice => 0.06,
            TeacherLevel::Tactician => 0.16,
            TeacherLevel::Grandmaster => 0.24,
        };
        let aim_vec = Vec2::new(delta.x + opp.vel.x * lead, delta.y + opp.vel.y * (lead * 0.75) - 10.0);
        let deg = (-aim_vec.y.atan2(aim_vec.x).to_degrees()).rem_euclid(360.0);
        let cursor_angle = ((deg + 15.0) / 30.0).floor() as usize % 12;
        let cursor_range = if dist < 85.0 { 0 } else if dist < 155.0 { 1 } else if dist < 240.0 { 2 } else { 3 };

        // --- LV.1 NOVICE: simple aiming & core attacks ---
        if level == TeacherLevel::Novice {
            let bend_mode = if me.chi < 14.0 {
                0
            } else if rng.gen_bool(0.25) {
                6
            } else {
                1
            };
            return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode, left_angle: (cursor_angle + 2) % 12, left_range: 0, left_power: 1, left_mode: 0 , shape_mode: 0 };
        }

        // --- LV.2+ OFFSTAGE RECOVERY (Blue Jet / Air Step / Water Lift!) ---
        if offstage && me.chi > 8.0 {
            match me.element {
                Element::Fire => {
                    return Action {
                        move_dir: toward_center,
                        jump: 0,
                        cursor_angle: if me.pos.x < WORLD_W * 0.5 { 8  } else { 10 },
                        cursor_range: 2,
                        cursor_power: 2,
                        bend_mode: 3,
                        left_angle: 3,
                        left_range: 0,
                        left_power: 1,
                        left_mode: 0,
                        shape_mode: 0,
                    };
                }
                Element::Air => {
                    return Action {
                        move_dir: toward_center,
                        jump: 1,
                        cursor_angle: if me.pos.x < WORLD_W * 0.5 { 1  } else { 5 },
                        cursor_range: 2,
                        cursor_power: 0,
                        bend_mode: 6,
                        left_angle: 3,
                        left_range: 0,
                        left_power: 1,
                        left_mode: 2,
                        shape_mode: 0,
                    };
                }
                Element::Water => {
                    return Action {
                        move_dir: toward_center,
                        jump: 0,
                        cursor_angle: 3,
                        cursor_range: 0,
                        cursor_power: 2,
                        bend_mode: 2,
                        left_angle: 9,
                        left_range: 0,
                        left_power: 1,
                        left_mode: 2,
                     shape_mode: 0 };
                }
                Element::Avatar => {
                    return Action {
                        move_dir: toward_center,
                        jump: 1,
                        cursor_angle: if me.pos.x < WORLD_W * 0.5 { 1  } else { 5 },
                        cursor_range: 2,
                        cursor_power: 0,
                        bend_mode: 4,
                        left_angle: 3,
                        left_range: 0,
                        left_power: 1,
                        left_mode: 2,
                        shape_mode: 0,
                    };
                }
                Element::Earth => {}
            }
        }

        // Threat detection (branch-minimal squared-distance scans, no sqrt)
        let incoming_proj = self.particles.iter().any(|p| {
            p.owner != idx && p.shield_orbit <= 0.0 && p.kind != ParticleKind::Steam && (p.pos - me.pos).len_sq() < 145.0 * 145.0
        });
        let incoming_blk = self.blocks.iter().any(|b| {
            b.owner != idx && b.vel.len_sq() > 140.0 * 140.0 && (b.pos - me.pos).len_sq() < 185.0 * 185.0
        });
        let enemy_shield = opp.shield_timer > 0.0;
        let opp_near_cliff = opp.pos.x < STAGE_LEFT + 190.0 || opp.pos.x > STAGE_RIGHT - 190.0;

        // --- LV.2 TACTICIAN: active defense + solid fundamentals ---
        if level == TeacherLevel::Tactician {
            if me.chi < 10.0 {
                return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode: 0, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 0, shape_mode: 0 };
            }
            if (incoming_proj || incoming_blk) && me.shield_timer <= 0.0 {
                let (m, r, pwr) = match me.element {
                    Element::Water => (4, 0, 1),
                    Element::Earth => (3, 0, 1),
                    Element::Fire => (2, 0, 1),
                    Element::Air => (4, 0, 1),
                    Element::Avatar => (4, 0, 1),
                };
                return Action { move_dir, jump, cursor_angle, cursor_range: r, cursor_power: pwr, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj && me.chi > 18.0 { 1 } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
            }
            let bend_mode = match me.element {
                Element::Water => if rng.gen_bool(0.30) { 6 } else if dist < 260.0 && rng.gen_bool(0.35) { 3 } else { 1 },
                Element::Earth => if dist < 240.0 && rng.gen_bool(0.28) { 4 } else if rng.gen_bool(0.32) { 3 } else { 1 },
                Element::Fire => {
                    let own_fire = self.particles.iter().filter(|p| p.owner == idx && p.kind == ParticleKind::Fire && (p.pos - me.pos).len_sq() < 260.0 * 260.0).count();
                    if own_fire >= 5 && me.chi > 22.0 {
                        return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 2, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 2, shape_mode: 0 };
                    }
                    if me.chi > 28.0 && dist < 420.0 && rng.gen_bool(0.22) { 4 } else if rng.gen_bool(0.28) { 6 } else { 1 }
                }
                Element::Air => if dist < 240.0 { 3 } else if rng.gen_bool(0.30) { 6 } else { 1 },
                Element::Avatar => if me.chi > 28.0 && rng.gen_bool(0.20) { 5 } else { rng.gen_range(1..=6) },
            };
            return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj && me.chi > 18.0 { 1 } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
        }

        // --- LV.3 GRANDMASTER: full v0.10/v0.11 combos, counters & mobility! ---
        if me.chi < 7.0 {
            return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode: 0, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 0, shape_mode: 0 };
        }

        // Fire / Avatar burning on self -> instantly ABSORB & fire back!
        if me.burn_timer > 0.1 && matches!(me.element, Element::Fire | Element::Avatar) {
            return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 1, bend_mode: 1, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
        }

        match me.element {
            Element::Water => {
                if incoming_blk {
                    // Ice Prism Wall against boulders!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if incoming_proj && me.shield_timer <= 0.0 {
                    return Action { move_dir, jump, cursor_angle, cursor_range: 0, cursor_power: 1, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if opp_near_cliff && dist < 220.0 {
                    // Water Whip ring-out!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 0, bend_mode: 1, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if opp.on_ground && dist < 260.0 && rng.gen_bool(0.42) {
                    // Ice Spikes from floor!
                    return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if dist > 260.0 && rng.gen_bool(0.18) {
                    // Mist Veil to blur enemy sensors!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 3, cursor_power: 1, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                let (m, pwr) = if rng.gen_bool(0.40) { (6, 2) } else if rng.gen_bool(0.35) { (3, 1) } else { (1, 2) };
                Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: pwr, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 }
            }
            Element::Earth => {
                let earth_jump = if me.chi < 32.0 && !offstage && !pit_ahead { 0 } else { jump };
                if me.chi < 24.0 && (!incoming_proj || me.crystal_armor > 0.0 || me.chi < 5.0) {
                    return Action { move_dir, jump: earth_jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode: 0, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 0, shape_mode: 0 };
                }
                let earth_lmode = if incoming_proj && me.chi > 36.0 && me.crystal_armor <= 0.0 {
                    1
                } else if me.chi > 66.0 && rng.gen_bool(0.28) {
                    3
                } else if me.chi > 46.0 {
                    2
                } else {
                    0
                };
                if incoming_proj && me.crystal_armor <= 0.0 {
                    // Crystal Armor + Stone Orbit Shield!
                    return Action { move_dir, jump: earth_jump, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 };
                }
                if self.benders[idx].seismic_spike_cd <= 0.0 && dist < 240.0 && !opp.on_ground && opp.pos.y > FLOOR_Y - 210.0 && me.chi > 18.0 {
                    // Seismic Spike to intercept low hovering/jumping enemy!
                    return Action { move_dir, jump: 0, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 };
                }
                let mut shard_cnt = 0usize;
                let mut shard_sum = Vec2::ZERO;
                for p in &self.particles {
                    if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - me.pos).len_sq() < 260.0 * 260.0 {
                        shard_cnt += 1;
                        shard_sum += p.pos;
                    }
                }
                if shard_cnt >= 5 && me.chi > 10.0 && rng.gen_bool(0.42) {
                    // Gather scattered EarthShards into a large EarthBlock / Basalt boulder!
                    let sc = shard_sum * (1.0 / shard_cnt as f32) - me.pos;
                    let sd = sc.len().max(1.0);
                    let s_ang = ((-sc.y.atan2(sc.x).to_degrees()).rem_euclid(360.0) + 15.0) / 30.0;
                    let s_rng = if sd < 85.0 { 0 } else if sd < 155.0 { 1 } else if sd < 210.0 { 2 } else { 3 };
                    return Action {
                        move_dir,
                        jump: earth_jump,
                        cursor_angle: s_ang.floor() as usize % 12,
                        cursor_range: s_rng,
                        cursor_power: if me.chi > 32.0 { 2 } else { 1 },
                        bend_mode: 2,
                        left_angle: (cursor_angle + 11) % 12,
                        left_range: 1,
                        left_power: 1,
                        left_mode: 0,
                        shape_mode: 0,
                    };
                }
                if dist > 220.0 && dist < 420.0 && me.on_ground && me.chi > 22.0 && rng.gen_bool(0.20) {
                    // Earth Burrow ambush!
                    return Action { move_dir, jump: 0, cursor_angle, cursor_range: 3, cursor_power: 2, bend_mode: 2, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 };
                }
                if opp.on_ground && dist < 340.0 && me.chi > 20.0 && rng.gen_bool(0.28) {
                    // Rock Trap Cage!
                    return Action { move_dir, jump: earth_jump, cursor_angle, cursor_range: 2, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 };
                }
                if opp.on_ground && dist < 380.0 && me.chi > 20.0 && rng.gen_bool(0.18) {
                    // Ground Shockwave / Seismic Ripple!
                    return Action { move_dir, jump: earth_jump, cursor_angle, cursor_range: 1, cursor_power: 0, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 };
                }
                let big_own_blk = self.blocks.iter().any(|b| b.owner == idx && !b.is_ice && b.w.max(b.h) >= 48.0 && (b.pos - me.pos).len_sq() < 240.0 * 240.0);
                if big_own_blk && dist > 160.0 && me.chi > 18.0 && rng.gen_bool(0.28) {
                    // Cleave own big boulder into dual split barrage!
                    return Action { move_dir, jump: earth_jump, cursor_angle, cursor_range: 1, cursor_power: 0, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 0, shape_mode: 0 };
                }
                let has_blk = self.blocks.iter().any(|b| !b.is_ice && (b.pos - me.pos).len_sq() < 260.0 * 260.0);
                let (m, pwr) = if has_blk && rng.gen_bool(0.45) { (5, 2) } else if rng.gen_bool(0.45) { (1, 2) } else { (3, 2) };
                Action { move_dir, jump: earth_jump, cursor_angle, cursor_range, cursor_power: pwr, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: earth_lmode, shape_mode: 0 }
            }
            Element::Fire => {
                let mut own_fire = 0usize;
                let mut own_blue = 0usize;
                for p in &self.particles {
                    if p.owner == idx && (p.pos - me.pos).len_sq() < 260.0 * 260.0 {
                        if p.kind == ParticleKind::Fire {
                            own_fire += 1;
                        } else if p.kind == ParticleKind::BlueFire {
                            own_blue += 1;
                        }
                    }
                }
                if (incoming_proj || incoming_blk) && me.shield_timer <= 0.0 && own_fire < 5 {
                    // Blue Fire Shield (Overdrive Mode 2 near)!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 2, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if own_blue >= 3 && dist < 440.0 {
                    // Launch compressed Blue Fire barrage toward target!
                    return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode: 5, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if own_fire >= 5 && me.chi > 22.0 && rng.gen_bool(0.68) {
                    // Compress gathered regular Fire into Blue Fire!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 2, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: 2, shape_mode: 0 };
                }
                if own_fire >= 1 && own_fire < 5 && me.chi > 18.0 && dist > 180.0 && rng.gen_bool(0.35) {
                    // Sustain & grow orbiting fire mass!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 1, bend_mode: 2, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if enemy_shield && me.chi > 20.0 && dist < 520.0 {
                    // Solar Beam pierces shields!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 3, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if dist < 240.0 && me.chi > 14.0 && rng.gen_bool(0.32) {
                    // Combustion Blast!
                    return Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 1, bend_mode: 6, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if dist < 170.0 && rng.gen_bool(0.24) {
                    // Ring of Fire!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 5, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if dist > 300.0 && rng.gen_bool(0.20) {
                    // Fire Dash closing!
                    return Action { move_dir, jump: 0, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if rng.gen_bool(0.15) {
                    // Fire Mine trap!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 0, bend_mode: 6, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                let (m, pwr) = if rng.gen_bool(0.45) { (1, 2) } else { (3, 2) };
                Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: pwr, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 }
            }
            Element::Air => {
                if incoming_blk {
                    // Air Scythe slices EarthBlocks in half!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 2, bend_mode: 1, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if incoming_proj && me.shield_timer <= 0.0 {
                    // Air Scooter / Air Ring Shield!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if opp_near_cliff && dist < 240.0 && rng.gen_bool(0.38) {
                    // Vacuum Implosion!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 2, bend_mode: 5, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if dist < 230.0 && rng.gen_bool(0.35) {
                    // Air Gust!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                let (m, pwr) = if rng.gen_bool(0.40) { (6, 2) } else if rng.gen_bool(0.35) { (1, 2) } else { (5, 1) };
                Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: pwr, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 }
            }
            Element::Avatar => {
                if incoming_blk {
                    // Air Scythe!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 2, bend_mode: 4, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if incoming_proj && me.crystal_armor <= 0.0 {
                    // Crystal Armor!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 0, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if enemy_shield && me.chi > 20.0 && dist < 520.0 {
                    // Solar Beam!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 3, cursor_power: 2, bend_mode: 5, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if opp.on_ground && dist < 260.0 && rng.gen_bool(0.32) {
                    // Ice Spikes!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 1, cursor_power: 2, bend_mode: 5, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                if opp.on_ground && dist < 340.0 && rng.gen_bool(0.25) {
                    // Rock Trap Cage!
                    return Action { move_dir, jump, cursor_angle, cursor_range: 2, cursor_power: 2, bend_mode: 3, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 };
                }
                let m = rng.gen_range(1..=6);
                Action { move_dir, jump, cursor_angle, cursor_range, cursor_power: 2, bend_mode: m, left_angle: (cursor_angle + 11) % 12, left_range: 1, left_power: 1, left_mode: if incoming_proj { 1  } else if me.chi > 55.0 && rng.gen_bool(0.35) { 3 } else if me.chi > 35.0 { 2 } else { 0 }, shape_mode: 0 }
            }
        }
    }

    pub fn step(&mut self, actions: [Action; 2]) -> StepOutcome {
        self.step_multi(&actions)
    }

    pub fn step_multi(&mut self, actions: &[Action]) -> StepOutcome {
        self.step_count += 1;
        self.screen_shake = (self.screen_shake - 22.0 * DT).max(0.0);
        let mut rewards = [-0.0014f32, -0.0014f32];
        let nb = self.benders.len();

        // Decay scorched grass & frosted ground gradually
        let rain_wet = if self.weather == Weather::Rain { 0.045 * DT } else { 0.0 };
        for col in 0..TERRAIN_COLS {
            self.surface_scorch[col] = (self.surface_scorch[col] - 0.045 * DT).max(0.0);
            self.surface_frost[col] = (self.surface_frost[col] - 0.030 * DT).max(0.0);
            self.surface_wet[col] = (self.surface_wet[col] - 0.008 * DT + rain_wet).clamp(0.0, 1.0);
            self.crater_glow[col] = (self.crater_glow[col] - 0.16 * DT).max(0.0);
        }

        // Dynamic Weather effects (Rain drops, Snow frost, Storm wind gusts!)
        self.update_weather();

        // Update derived physical shield indicator from actual orbiting shield particles (single pass)!
        let mut orbit_cnt = [0u32; 4];
        for p in &self.particles {
            if p.shield_orbit > 0.0 && p.owner < 4 {
                orbit_cnt[p.owner] += 1;
            }
        }
        for i in 0..nb {
            self.benders[i].shield_timer = if i < 4 && orbit_cnt[i] >= 3 { 1.0 } else { 0.0 };
        }

        // 1. Bender movement, Avatar State, chi regen, cursor update, and bending execution
        let mut chi_spent = [false; 4];
        for i in 0..nb {
            if !self.benders[i].is_alive() {
                continue;
            }
            let act = actions.get(i).copied().unwrap_or_default();
            let opp_idx = self.nearest_enemy(i);
            let opp_pos = self.benders[opp_idx].pos;

            {
                let b = &mut self.benders[i];
                b.hit_cooldown = (b.hit_cooldown - DT).max(0.0);
                b.stuck_ice = (b.stuck_ice - 0.55 * DT).max(0.0);
                b.stuck_mud = (b.stuck_mud - 0.45 * DT).max(0.0);
                b.crystal_armor = (b.crystal_armor - DT).max(0.0);
                b.burrow_timer = (b.burrow_timer - DT).max(0.0);
                b.dash_iframes = (b.dash_iframes - DT).max(0.0);
                b.scooter_timer = (b.scooter_timer - DT).max(0.0);
                b.wet_timer = (b.wet_timer - DT).max(0.0);
                if self.weather == Weather::Rain && b.pos.y < FLOOR_Y + 40.0 {
                    b.wet_timer = b.wet_timer.max(1.2);
                }
                if b.burn_timer > 0.0 {
                    b.burn_timer = (b.burn_timer - DT).max(0.0);
                    b.hp = (b.hp - 3.2 * DT).max(0.0);
                }
                b.avatar_state = (b.avatar_state - DT).max(0.0);
                b.cursor_dir = CursorDir::None;
                b.fire_sustain_active = false;
                b.fire_compressing = false;
                b.air_sustain_active = false;
                b.earth_sustain_active = false;
                b.earth_cluster_count = 0;
                b.seismic_spike_cd = (b.seismic_spike_cd - DT).max(0.0);

                // Avatar State removed in v0.11.0 — Aaizen simply masters all 4 elements on equal footing!
                b.avatar_state = 0.0;

                let dir = angle_index_to_dir(act.cursor_angle);
                let dist = range_index_to_dist(act.cursor_range);
                let pwr = power_index_to_scale(act.cursor_power);
                b.prev_cursor_pos = b.cursor_pos;
                b.cursor_pos = b.pos + dir * dist;
                let raw_cv = (b.cursor_pos - b.prev_cursor_pos) * (1.0 / DT);
                let cv_len = raw_cv.len();
                b.cursor_vel = if cv_len > 900.0 { raw_cv * (900.0 / cv_len) } else { raw_cv };
                b.cursor_power = pwr;

                let dir2 = angle_index_to_dir(act.left_angle);
                let dist2 = range_index_to_dist(act.left_range);
                let pwr2 = power_index_to_scale(act.left_power);
                b.prev_cursor2_pos = b.cursor2_pos;
                b.cursor2_pos = b.pos + dir2 * dist2;
                let raw_cv2 = (b.cursor2_pos - b.prev_cursor2_pos) * (1.0 / DT);
                let cv2_len = raw_cv2.len();
                b.cursor2_vel = if cv2_len > 900.0 { raw_cv2 * (900.0 / cv2_len) } else { raw_cv2 };
                b.cursor2_dir = CursorDir::None;
                b.cursor2_power = pwr2;
                b.left_mode_active = act.left_mode % 7;
                b.shape_mode = act.shape_mode % 3;
                b.synergy_cd = (b.synergy_cd - DT).max(0.0);
                if dir.x.abs() > 0.12 {
                    b.facing = dir.x.signum();
                } else {
                    b.facing = if opp_pos.x >= b.pos.x { 1.0 } else { -1.0 };
                }

                let weight_slow = (1.0 - b.stuck_ice * 0.085 - b.stuck_mud * 0.14).clamp(0.28, 1.0);
                let scooter_mult = if b.scooter_timer > 0.0 { 1.55 } else { 1.0 };
                let speed = b.element.move_speed() * weight_slow * scooter_mult;
                let target_vx = match act.move_dir {
                    0 => -speed,
                    2 => speed,
                    _ => 0.0,
                };
                let accel = if b.on_ice { 2.8 } else if b.on_ground || b.riding_element { 14.5 } else { 6.0 };
                b.vel.x += (target_vx - b.vel.x) * (accel * DT).min(1.0);

                // IMPORTANT: Can ONLY jump from solid ground, solid EarthBlocks, or solid EarthShards — NEVER bunny-hop off liquid Water!
                if act.jump == 1 && b.on_ground {
                    b.vel.y = -b.element.jump_speed() * weight_slow;
                    b.on_ground = false;
                    b.riding_element = false;
                }
            }

            let chi_before_actions = self.benders[i].chi;
            let mode = act.bend_mode % 7;
            self.benders[i].mode_uses[mode] += 1;
            if mode > 0 {
                let extra_dmg = self.execute_bending(i, mode, act.cursor_range, self.benders[i].cursor_power);
                if extra_dmg > 0.0 && i < 2 {
                    rewards[i] += extra_dmg * 0.12;
                    rewards[1 - i] -= extra_dmg * 0.08;
                }
            }

            // Left-Hand (Second Cursor) FULL symmetrical bending — all 7 element modes + 3 power tiers!
            let lmode = act.left_mode % 7;
            if lmode > 0 {
                let l_dmg = self.execute_left_hand_full(i, lmode, act.left_range, self.benders[i].cursor2_power);
                if l_dmg > 0.0 && i < 2 {
                    rewards[i] += l_dmg * 0.12;
                    rewards[1 - i] -= l_dmg * 0.08;
                }
                if mode > 0 && self.benders[i].synergy_cd <= 0.0 {
                    let c_diff = self.benders[i].cursor_pos - self.benders[i].cursor2_pos;
                    let d2_hands = c_diff.len_sq();
                    if d2_hands < 62.0 * 62.0 {
                        let syn_dmg = self.execute_dual_hand_synergy(i);
                        if syn_dmg > 0.0 && i < 2 {
                            rewards[i] += syn_dmg * 0.12;
                            rewards[1 - i] -= syn_dmg * 0.08;
                        }
                    } else if matches!(self.benders[i].element, Element::Earth) && d2_hands > 95.0 * 95.0 {
                        let dv = self.benders[i].cursor_vel - self.benders[i].cursor2_vel;
                        if dv.dot(c_diff) > 120.0 * 95.0 {
                            let mid = (self.benders[i].cursor_pos + self.benders[i].cursor2_pos) * 0.5;
                            if let Some((bi, _)) = self
                                .blocks
                                .iter()
                                .enumerate()
                                .filter(|(_, b)| b.w.max(b.h) >= 34.0 && (b.pos - mid).len_sq() < 110.0 * 110.0)
                                .min_by(|a, b| (a.1.pos - mid).len_sq().total_cmp(&(b.1.pos - mid).len_sq()))
                            {
                                if self.cleave_earth_block(i, bi, c_diff) {
                                    self.benders[i].synergy_cd = 0.65;
                                }
                            }
                        }
                    }
                }
            }
            if i < 4 {
                chi_spent[i] = self.benders[i].chi < chi_before_actions - 1e-4;
            }
            if !self.benders[i].fire_compressing {
                let decay = if self.benders[i].fire_sustain_active { 0.35 } else { 1.8 };
                self.benders[i].fire_compress_charge = (self.benders[i].fire_compress_charge - decay * DT).max(0.0);
            }

            // Clean anti-suicide penalty ONLY when falling offstage (zero free farming on stage!)
            let x = self.benders[i].pos.x;
            let y = self.benders[i].pos.y;
            if (x < STAGE_LEFT || x > STAGE_RIGHT) && y > FLOOR_Y - 10.0 {
                if i < 2 { rewards[i] -= 0.015; }
            }
        }

        // 2. Step 2D Eulerian Gas/Wind Field & Vortices
        self.update_vortices();
        self.update_mines_and_mist(&mut rewards);
        self.wind.step();

        // 3. Update elemental particles (SPH fluid water, physical orbiting shields, thermal & shard clashes)
        self.update_particles(&mut rewards);

        // 4. Update rigid Earth blocks (gravity, block-block collisions, seismic slam, riding, impact)
        self.update_blocks(&mut rewards);

        // 5. Integrate bender physics (buoyant water lifting, earth standing, wind drag, ring-out)
        self.integrate_benders(&mut rewards);

        // 5b. Chi regeneration (evaluated after integrate_benders so grounded/EarthBlock state is exact on every tick!)
        for i in 0..nb {
            let b = &mut self.benders[i];
            if !b.is_alive() {
                continue;
            }
            let act = actions.get(i).copied().unwrap_or_default();
            let koth_bonus = if self.battle_mode == BattleMode::KingOfTheHill
                && b.pos.x >= 780.0
                && b.pos.x <= 1140.0
            {
                22.0
            } else {
                0.0
            };
            let is_resting = (act.bend_mode == 0 && act.left_mode == 0)
                || (b.element == Element::Earth && i < 4 && !chi_spent[i]);
            let base_regen = if is_resting {
                if b.element == Element::Air { 22.0 } else { 32.0 }
            } else {
                15.0
            };
            let grounded_mult = if b.element == Element::Earth && b.earth_grounded {
                1.8
            } else {
                1.0
            };
            b.chi = (b.chi + (base_regen * grounded_mult + koth_bonus) * DT).min(100.0);
            if self.battle_mode == BattleMode::Sandbox {
                b.hp = (b.hp + 18.0 * DT).min(b.max_hp);
                b.chi = (b.chi + 35.0 * DT).min(100.0);
            }
        }

        // 6. Update visual-only bolts, floating damage numbers & VFX sparks
        for bolt in &mut self.bolts {
            bolt.life -= DT;
        }
        self.bolts.retain(|b| b.life > 0.0);

        if self.visual_fx {
            for fx in &mut self.earth_fusions {
                fx.life -= DT;
            }
            self.earth_fusions.retain(|f| f.life > 0.0);

            for ft in &mut self.floating_texts {
                ft.life -= DT;
                ft.pos.y -= 34.0 * DT;
            }
            self.floating_texts.retain(|t| t.life > 0.0);

            for sp in &mut self.vfx {
                sp.life -= DT;
                sp.vel.y += GRAVITY * sp.gravity_scale * DT;
                sp.vel = sp.vel * 0.96;
                sp.pos += sp.vel * DT;
            }
            self.vfx.retain(|s| s.life > 0.0);
        }

        // 7. Check win condition (1v1 or Multi-Team 2v2 / FFA4!)
        let timeout = self.step_count >= MAX_EPISODE_STEPS;
        if self.benders.len() > 2 {
            let mut alive_teams = [0usize; 4];
            let mut n_teams = 0usize;
            for b in &self.benders {
                if b.is_alive() && !alive_teams[..n_teams].contains(&b.team) {
                    if n_teams < 4 {
                        alive_teams[n_teams] = b.team;
                        n_teams += 1;
                    }
                }
            }
            let (done, winner) = if n_teams == 0 {
                (true, None)
            } else if n_teams == 1 {
                (true, Some(alive_teams[0]))
            } else if timeout {
                (true, Some(alive_teams[0]))
            } else {
                (false, None)
            };
            return StepOutcome { rewards, done, winner };
        }

        let alive0 = self.benders[0].is_alive();
        let alive1 = self.benders[1].is_alive();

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
                rewards[w] += 1.5;
                rewards[1 - w] -= 2.0;
                (true, Some(w))
            } else {
                rewards[0] -= 1.0;
                rewards[1] -= 1.0;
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

    fn update_weather(&mut self) {
        if self.weather == Weather::Clear {
            // LakeValley gentle water replenishment so the lake never dries out completely
            if self.biome == MapBiome::LakeValley && self.step_count % 35 == 0 {
                let lake_cnt = self.count_nearby_particles(&[ParticleKind::Water], Vec2::new(960.0, FLOOR_Y + 30.0), 280.0);
                if lake_cnt < 26 {
                    self.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(960.0, FLOOR_Y + 15.0), Vec2::ZERO, 8.2, 35.0));
                    self.trim_particles();
                }
            }
            return;
        }
        match self.weather {
            Weather::Rain => {
                if self.step_count % 14 == 0 {
                    let x = next_f32_range(&mut self.rng_state, STAGE_LEFT + 30.0, STAGE_RIGHT - 30.0);
                    self.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(x, 30.0), Vec2::new(35.0, 280.0), 7.2, 8.0));
                    self.trim_particles();
                }
                for b in &mut self.benders {
                    b.burn_timer = (b.burn_timer - 1.5 * DT).max(0.0);
                }
            }
            Weather::Snow => {
                if self.step_count % 18 == 0 {
                    let col = (next_u64(&mut self.rng_state) as usize) % TERRAIN_COLS;
                    self.surface_frost[col] = (self.surface_frost[col] + 0.14).min(1.0);
                }
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Water {
                        p.temp -= 2.5 * DT;
                    }
                }
            }
            Weather::Storm => {
                let gust_dir = if (self.step_count / 240) % 2 == 0 { 1.0 } else { -1.0 };
                if self.step_count % 10 == 0 {
                    let x = next_f32_range(&mut self.rng_state, STAGE_LEFT, STAGE_RIGHT);
                    let y = next_f32_range(&mut self.rng_state, 260.0, FLOOR_Y - 60.0);
                    self.wind.add_impulse(Vec2::new(x, y), Vec2::new(gust_dir * 165.0, -25.0), 220.0);
                }
                if self.step_count % 18 == 0 {
                    let x = next_f32_range(&mut self.rng_state, STAGE_LEFT + 30.0, STAGE_RIGHT - 30.0);
                    self.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(x, 30.0), Vec2::new(gust_dir * 140.0, 320.0), 7.2, 7.0));
                    self.trim_particles();
                }
            }
            Weather::Clear => {}
        }
    }

    /// Waterbender Phase Mastery (v0.14.0):
    /// 1) Condenses Steam -> Water, 2) Extracts Water from Wet Ground & Mud, 3) Optionally melts Ice -> Water!
    fn water_phase_extract_and_condense(&mut self, caster: usize, cursor: Vec2, melt_ice: bool) {
        let mut condensed = 0u32;
        let mut melted = 0u32;
        let mut extracted_mud = 0u32;
        let old_len = self.particles.len();

        for i in 0..old_len {
            let ppos = self.particles[i].pos;
            let pkind = self.particles[i].kind;
            let d2 = (ppos - cursor).len_sq();
            if pkind == ParticleKind::Steam && d2 < 260.0 * 260.0 {
                let p = &mut self.particles[i];
                p.kind = ParticleKind::Water;
                p.temp = 20.0;
                p.owner = caster;
                p.ttl = 12.0;
                p.radius = 8.2;
                p.vel = (cursor - ppos).normalized() * 190.0;
                condensed += 1;
            } else if pkind == ParticleKind::Mud && d2 < 320.0 * 320.0 {
                // Exact mass conservation: 1 Mud -> 1 dry EarthShard + 1 Water droplet (pushed cleanly apart!)
                let sep_dir = (cursor - ppos).normalized();
                let p = &mut self.particles[i];
                p.kind = ParticleKind::EarthShard;
                p.temp = 22.0;
                p.vel = Vec2::new(-sep_dir.x * 45.0, 55.0);
                self.particles.push(ElemParticle::new(
                    caster,
                    ParticleKind::Water,
                    ppos + sep_dir * 22.0 + Vec2::new(0.0, -12.0),
                    sep_dir * 240.0 + Vec2::new(0.0, -50.0),
                    8.2,
                    12.0,
                ));
                extracted_mud += 1;
            } else if melt_ice && matches!(pkind, ParticleKind::Ice | ParticleKind::IceShard) && d2 < 220.0 * 220.0 {
                let p = &mut self.particles[i];
                p.kind = ParticleKind::Water;
                p.temp = 18.0;
                p.stress = 0.0;
                p.owner = caster;
                p.ttl = 12.0;
                p.vel = (cursor - ppos).normalized() * 165.0;
                melted += 1;
            }
        }

        // Melt Ice blocks back into liquid Water when melting!
        if melt_ice {
            let mut blk_i = 0;
            while blk_i < self.blocks.len() {
                if self.blocks[blk_i].is_ice && (self.blocks[blk_i].pos - cursor).len_sq() < 220.0 * 220.0 {
                    let bpos = self.blocks[blk_i].pos;
                    self.blocks.swap_remove(blk_i);
                    let to_c = (cursor - bpos).normalized() * 180.0;
                    for k in 0..6 {
                        let ang = k as f32 * (std::f32::consts::TAU / 6.0);
                        self.particles.push(ElemParticle::new(
                            caster,
                            ParticleKind::Water,
                            bpos + Vec2::new(ang.cos() * 14.0, ang.sin() * 14.0),
                            to_c,
                            8.5,
                            10.0,
                        ));
                    }
                    melted += 1;
                } else {
                    blk_i += 1;
                }
            }
        }

        // Extract Water from soaked EarthBlocks near cursor!
        for blk in &mut self.blocks {
            if !blk.is_ice && blk.wet > 0.20 && (blk.pos - cursor).len_sq() < 260.0 * 260.0 {
                blk.wet = (blk.wet - 0.45).max(0.0);
                let origin = blk.pos + Vec2::new(0.0, -blk.h * 0.5 - 18.0);
                let vel = (cursor - origin).normalized() * 250.0 + Vec2::new(0.0, -70.0);
                for _ in 0..2 {
                    self.particles.push(ElemParticle::new(
                        caster,
                        ParticleKind::Water,
                        origin,
                        vel,
                        8.2,
                        12.0,
                    ));
                }
                extracted_mud += 1;
            }
        }

        // Extract Water from wet terrain columns near cursor!
        let mut ground_extracted = 0u32;
        if cursor.y > FLOOR_Y - 190.0 {
            for col in 0..TERRAIN_COLS {
                let wx = STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W;
                if (wx - cursor.x).abs() < 145.0 && self.surface_wet[col] > 0.25 && ground_extracted < 4 {
                    self.surface_wet[col] = (self.surface_wet[col] - 0.35).max(0.0);
                    let sy = FLOOR_Y + self.terrain_depth[col].min(MAX_DIG_DEPTH) - 8.0;
                    let origin = Vec2::new(wx, sy);
                    self.particles.push(ElemParticle::new(
                        caster,
                        ParticleKind::Water,
                        origin,
                        (cursor - origin).normalized() * 240.0 + Vec2::new(0.0, -90.0),
                        8.2,
                        10.0,
                    ));
                    ground_extracted += 1;
                }
            }
        }

        if self.particles.len() > old_len {
            self.trim_particles();
        }
        if self.visual_fx {
            if condensed >= 2 {
                self.floating_texts.push(FloatingText { pos: cursor + Vec2::new(0.0, -24.0), text: "CONDENSE!".to_string(), color: [96, 210, 255], life: 0.65 });
            } else if melted >= 2 {
                self.floating_texts.push(FloatingText { pos: cursor + Vec2::new(0.0, -24.0), text: "MELT!".to_string(), color: [110, 224, 255], life: 0.65 });
            } else if ground_extracted + extracted_mud >= 1 {
                self.floating_texts.push(FloatingText { pos: cursor + Vec2::new(0.0, -24.0), text: "EXTRACT!".to_string(), color: [72, 188, 255], life: 0.65 });
            }
        }
    }

    /// Firebender Thermal Extraction (v0.14.0): drains heat from superheated EarthBlocks / molten shards -> Chi + Fire!
    fn fire_drain_heat_from_blocks(&mut self, caster: usize, cursor: Vec2) -> bool {
        let mut drained = 0u32;
        let mut spawn_pts = [(Vec2::ZERO, false); 4];
        let mut n_pts = 0usize;
        for blk in &mut self.blocks {
            if !blk.is_ice && blk.heat > 0.15 && (blk.pos - cursor).len_sq() < 260.0 * 260.0 {
                let hot = blk.heat > 0.55;
                blk.heat = (blk.heat - 0.28).max(0.0);
                if n_pts < 4 {
                    spawn_pts[n_pts] = (blk.pos, hot);
                    n_pts += 1;
                }
                drained += 1;
            }
        }
        for p in &mut self.particles {
            if p.kind == ParticleKind::EarthShard && p.temp > 120.0 && (p.pos - cursor).len_sq() < 240.0 * 240.0 {
                p.temp = (p.temp - 110.0).max(25.0);
                if n_pts < 4 {
                    spawn_pts[n_pts] = (p.pos, false);
                    n_pts += 1;
                }
                drained += 1;
            }
        }
        if drained > 0 {
            let caster_pos = self.benders[caster].pos;
            self.benders[caster].chi = (self.benders[caster].chi + (drained as f32 * 6.5).min(24.0)).min(100.0);
            for &(pt, is_blue) in &spawn_pts[..n_pts] {
                let kind = if is_blue { ParticleKind::BlueFire } else { ParticleKind::Fire };
                let to_caster = (caster_pos - pt).normalized();
                // Spawn just outside the block surface flying toward the Firebender instead of re-heating the block!
                self.particles.push(ElemParticle::new(caster, kind, pt + to_caster * 42.0, to_caster * 290.0, 8.8, 2.2));
            }
            self.trim_particles();
            if self.visual_fx {
                self.floating_texts.push(FloatingText {
                    pos: cursor + Vec2::new(0.0, -26.0),
                    text: "HEAT DRAIN!".to_string(),
                    color: [255, 168, 56],
                    life: 0.72,
                });
            }
        }
        drained > 0
    }

    /// Dual-Hand Synergy Compression (v0.16.0): when R & L cursors converge (<62px) while both active!
    fn execute_dual_hand_synergy(&mut self, caster: usize) -> f32 {
        if !self.spend_chi(caster, 10.0) {
            return 0.0;
        }
        self.benders[caster].synergy_cd = 1.1;
        let elem = self.benders[caster].element;
        let pos = self.benders[caster].pos;
        let mid = (self.benders[caster].cursor_pos + self.benders[caster].cursor2_pos) * 0.5;
        let dir = (mid - pos).normalized();

        match elem {
            Element::Water => {
                for k in 0..5 {
                    self.particles.push(ElemParticle::new(
                        caster,
                        if k % 2 == 0 { ParticleKind::Water } else { ParticleKind::Ice },
                        mid + dir * (k as f32 * 10.0),
                        dir * 920.0,
                        8.5,
                        4.0,
                    ));
                }
                self.trim_particles_keep(5);
                if self.visual_fx {
                    self.floating_texts.push(FloatingText { pos: mid + Vec2::new(0.0, -28.0), text: "HYDRO LANCE!".to_string(), color: [72, 224, 255], life: 0.85 });
                }
                self.push_sfx(SfxEvent::Water);
            }
            Element::Fire => {
                // Compress any gathered regular Fire around convergence midpoint into BlueFire too!
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Fire && (p.pos - mid).len_sq() < 155.0 * 155.0 {
                        p.kind = ParticleKind::BlueFire;
                        p.temp = 820.0;
                        p.radius = 11.0;
                        p.owner = caster;
                        p.sustained = false;
                        p.shield_orbit = 0.0;
                        p.ttl = 2.8;
                        p.vel = dir * 820.0;
                    }
                }
                for k in 0..6 {
                    let ang = k as f32 * (std::f32::consts::TAU / 6.0);
                    self.particles.push(ElemParticle::new(
                        caster,
                        ParticleKind::BlueFire,
                        mid + Vec2::new(ang.cos() * 12.0, ang.sin() * 12.0),
                        dir * 780.0,
                        13.5,
                        2.6,
                    ));
                }
                self.trim_particles_keep(6);
                self.benders[caster].vel -= dir * 135.0;
                if self.visual_fx {
                    self.floating_texts.push(FloatingText { pos: mid + Vec2::new(0.0, -28.0), text: "SOLAR SPHERE!".to_string(), color: [96, 228, 255], life: 0.85 });
                    self.screen_shake = (self.screen_shake + 4.5).min(11.0);
                }
                self.push_sfx(SfxEvent::Explosion);
            }
            Element::Air => {
                self.vortices.push(AirVortex { owner: caster, pos: mid, pull: true, radius: 155.0, ttl: 2.8, on_fire: false });
                if self.vortices.len() > 4 { self.vortices.remove(0); }
                self.wind.add_impulse(mid, dir * 420.0, 180.0);
                if mid.y > FLOOR_Y - 115.0 {
                    self.carve_crater(mid.x, 1.20, 96.0, CraterStyle::Kinetic);
                }
                if self.visual_fx {
                    self.floating_texts.push(FloatingText { pos: mid + Vec2::new(0.0, -28.0), text: "GRAV ORB!".to_string(), color: [224, 248, 255], life: 0.85 });
                }
                self.push_sfx(SfxEvent::Air);
            }
            Element::Earth => {
                let tilt = dir.y.atan2(dir.x).clamp(-0.85, 0.85);
                let mut mono = EarthBlock::new(caster, mid, dir * 560.0 + Vec2::new(0.0, -110.0), 88.0, 84.0, 620.0, false, false);
                mono.angle = tilt;
                mono.ang_vel = dir.x * 2.1;
                mono.ttl = 15.0;
                self.blocks.push(mono);
                if self.blocks.len() > MAX_EARTH_BLOCKS { self.blocks.remove(0); }
                if self.visual_fx {
                    self.floating_texts.push(FloatingText { pos: mid + Vec2::new(0.0, -34.0), text: "MONOLITH!".to_string(), color: [168, 224, 120], life: 0.85 });
                    self.screen_shake = (self.screen_shake + 5.5).min(12.0);
                }
                self.push_sfx(SfxEvent::Earth);
            }
            Element::Avatar => {
                for (k, kind) in [ParticleKind::Water, ParticleKind::BlueFire, ParticleKind::AirWave, ParticleKind::Ice].iter().enumerate() {
                    let ang = k as f32 * (std::f32::consts::TAU / 4.0);
                    let d_k = (dir + Vec2::new(ang.cos() * 0.25, ang.sin() * 0.25)).normalized();
                    self.particles.push(ElemParticle::new(caster, *kind, mid, d_k * 820.0, 10.5, 3.0));
                }
                self.trim_particles_keep(4);
                if self.visual_fx {
                    self.floating_texts.push(FloatingText { pos: mid + Vec2::new(0.0, -32.0), text: "ELEMENTAL NOVA!".to_string(), color: [128, 240, 255], life: 0.90 });
                    self.screen_shake = (self.screen_shake + 5.5).min(12.0);
                }
                self.push_sfx(SfxEvent::Explosion);
            }
        }
        0.0
    }

    /// Full symmetrical Left-Hand bending: executes the exact same 7-mode elemental arsenal
    /// as the right hand at `cursor2_pos` with `cursor2_power` (sharing the bender's Chi pool)!
    fn execute_left_hand_full(&mut self, caster: usize, lmode: usize, lrange: usize, lpower: f32) -> f32 {
        let saved_pos = self.benders[caster].cursor_pos;
        let saved_dir = self.benders[caster].cursor_dir;
        let saved_pwr = self.benders[caster].cursor_power;
        let saved_vel = self.benders[caster].cursor_vel;

        self.benders[caster].cursor_pos = self.benders[caster].cursor2_pos;
        self.benders[caster].cursor_dir = CursorDir::None;
        self.benders[caster].cursor_power = lpower;
        self.benders[caster].cursor_vel = self.benders[caster].cursor2_vel;

        let dmg = self.execute_bending(caster, lmode, lrange, lpower);

        self.benders[caster].cursor2_pos = self.benders[caster].cursor_pos;
        self.benders[caster].cursor2_dir = self.benders[caster].cursor_dir;
        self.benders[caster].cursor_pos = saved_pos;
        self.benders[caster].cursor_dir = saved_dir;
        self.benders[caster].cursor_power = saved_pwr;
        self.benders[caster].cursor_vel = saved_vel;
        dmg
    }

    fn execute_bending(&mut self, caster: usize, mode: usize, range: usize, power: f32) -> f32 {
        let elem = self.benders[caster].element;
        let pos = self.benders[caster].pos;
        let cursor = self.benders[caster].cursor_pos;
        let dir = (cursor - pos).normalized();
        let is_near = (range % 4) <= 1;
        let mut instant_dmg = 0.0;

        // Firebender / Avatar burning on themselves can absorb & weaponize the fire on their body!
        if self.benders[caster].burn_timer > 0.05
            && ((elem == Element::Fire && matches!(mode, 1 | 2 | 3 | 5)) || (elem == Element::Avatar && mode == 1))
        {
            self.benders[caster].burn_timer = 0.0;
            self.benders[caster].chi = (self.benders[caster].chi + 8.0).min(100.0);
            self.spawn_particle_cluster(caster, ParticleKind::Fire, pos + dir * 20.0, dir * 680.0, 3, 9.0, 2.0);
            if self.visual_fx {
                self.floating_texts.push(FloatingText {
                    pos: pos + Vec2::new(0.0, -40.0),
                    text: "ABSORB!".to_string(),
                    color: [255, 178, 56],
                    life: 0.75,
                });
            }
        }

        match (elem, mode) {
            // === WINTER (WATER — SPH Fluid + Low-Cost Cursor Magnetism + Water Jet) ===
            // 1: Throw water wave (> > > O)
            (Element::Water, 1) => {
                if !self.spend_chi(caster, 3.2) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_sfx(SfxEvent::Water);
                if power < 0.8 {
                    // WATER WHIP: flexible lash of water droplets that grabs & flings enemies/blocks toward the nearest cliff!
                    for k in 1..=6 {
                        let pt = pos + dir * (k as f32 * 26.0);
                        self.particles.push(ElemParticle::new(caster, ParticleKind::Water, pt, dir * 320.0, 7.2, 5.5));
                    }
                    self.trim_particles_keep(6);
                    let opp = self.nearest_enemy(caster);
                    let tip = pos + dir * 155.0;
                    if (self.benders[opp].pos - tip).len() < 85.0 {
                        let cliff_dir = if self.benders[opp].pos.x < WORLD_W * 0.5 { -1.0 } else { 1.0 };
                        self.deal_damage(caster, opp, 7.5, Vec2::new(cliff_dir * 320.0, -180.0), [56, 198, 255]);
                        instant_dmg += 7.5;
                    }
                    for blk in &mut self.blocks {
                        if (blk.pos - tip).len() < 90.0 {
                            blk.vel = dir * 560.0 + Vec2::new(0.0, -160.0);
                            blk.owner = caster;
                        }
                    }
                } else {
                    self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * (510.0 * power.clamp(0.8, 1.25)), 5, 8.0, 9.0);
                    self.push_particles(caster, &[ParticleKind::Water], pos, dir, 210.0 * power.clamp(0.85, 1.3), 560.0 * power.clamp(0.85, 1.25));
                }
            }
            // 2: Low-cost Magnetize & Lift + Condense Steam / Extract Wet Ground / Melt Ice (Overdrive)!
            (Element::Water, 2) => {
                if !self.spend_chi(caster, 1.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                self.water_phase_extract_and_condense(caster, cursor, power > 1.3);
                let water_count = self.count_nearby_particles(&[ParticleKind::Water], pos, 240.0);
                if water_count < 18 && self.spend_chi(caster, 0.8) {
                    self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 4, 8.5, 9.5);
                }
                self.magnetize_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], cursor, 310.0 * power.clamp(0.8, 1.35), 26.0 * power, false);
            }
            // 3: Bidirectional Phase Shift — Precise (<0.8) melts Ice -> Water; Normal/Overdrive freezes Water -> Ice!
            (Element::Water, 3) => {
                if power < 0.8 {
                    if !self.spend_chi(caster, 1.6) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    self.water_phase_extract_and_condense(caster, cursor, true);
                    self.push_sfx(SfxEvent::Water);
                    return 0.0;
                }
                if !self.spend_chi(caster, 4.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power > 1.3 {
                    // ICE SPIKES: erupts vertical frozen spikes from the floor beneath cursor, launching enemies skyward!
                    let sx = cursor.x.clamp(STAGE_LEFT + 20.0, STAGE_RIGHT - 20.0);
                    let sy = self.terrain_surface_at(sx).unwrap_or(FLOOR_Y);
                    for k in -2..=2 {
                        let px = sx + k as f32 * 16.0;
                        self.particles.push(ElemParticle::new(
                            caster,
                            ParticleKind::Ice,
                            Vec2::new(px, sy - 10.0),
                            Vec2::new(k as f32 * 25.0, -540.0),
                            8.8,
                            3.6,
                        ));
                    }
                    self.trim_particles_keep(5);
                    let col = (((sx - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                    self.surface_frost[col] = 1.0;
                    let opp = self.nearest_enemy(caster);
                    if (self.benders[opp].pos.x - sx).abs() < 68.0 && (self.benders[opp].foot_y() - sy).abs() < 85.0 {
                        self.benders[opp].stuck_ice = (self.benders[opp].stuck_ice + 1.8).min(8.0);
                        self.deal_damage(caster, opp, 13.0, Vec2::new(dir.x * 95.0, -390.0), [168, 236, 255]);
                        instant_dmg += 13.0;
                    }
                    self.push_sfx(SfxEvent::Water);
                    return instant_dmg;
                }
                let mut converted = 0;
                for p in &mut self.particles {
                    if p.kind == ParticleKind::Water && (p.pos - cursor).len() < 185.0 * power.clamp(0.85, 1.25) {
                        p.kind = ParticleKind::Ice;
                        p.temp = -30.0;
                        p.owner = caster;
                        p.shield_orbit = 0.0;
                        p.vel = dir * (570.0 * power.clamp(0.85, 1.2)) + Vec2::new(0.0, -25.0);
                        p.ttl = p.ttl.max(4.5);
                        converted += 1;
                    }
                }
                if converted < 3 {
                    self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * 550.0, 3, 8.5, 4.4);
                }
            }
            // 4: Mist Veil (far) | Ice Prism Wall (near+Overdrive) | Orbiting Water Shield (near)
            (Element::Water, 4) => {
                if !self.spend_chi(caster, 4.2) { return 0.0; }
                if !is_near {
                    // MIST VEIL: dense fog cloud at cursor that blurs enemy sensors!
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.mist_clouds.push(MistCloud { owner: caster, pos: cursor, radius: 145.0, ttl: 3.8 });
                    if self.mist_clouds.len() > 4 { self.mist_clouds.remove(0); }
                    self.spawn_particle_cluster(caster, ParticleKind::Steam, cursor, Vec2::new(0.0, -18.0), 8, 13.0, 2.6);
                    self.push_sfx(SfxEvent::Water);
                } else if power > 1.3 {
                    // ICE PRISM WALL: solid ice barrier that shatters into 8 Ice shards when broken!
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let wall_pos = pos + Vec2::new(self.benders[caster].facing * 62.0, -12.0);
                    self.blocks.push(EarthBlock {
                        owner: caster,
                        pos: wall_pos,
                        vel: Vec2::ZERO,
                        w: 28.0,
                        h: 88.0,
                        angle: 0.0,
                        ang_vel: 0.0,
                        hp: 46.0,
                        max_hp: 46.0,
                        heat: 0.0,
                        ttl: 8.5,
                        is_ice: true, wet: 0.0, is_obsidian: false, is_basalt: false,
                    });
                    if self.blocks.len() > MAX_EARTH_BLOCKS { self.blocks.remove(0); }
                    self.push_sfx(SfxEvent::Water);
                } else {
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    for p in &mut self.particles {
                        if p.kind == ParticleKind::Ice && (p.pos - pos).len() < 260.0 {
                            p.kind = ParticleKind::Water;
                            p.temp = 20.0;
                            p.owner = caster;
                            p.ttl = 9.0;
                        }
                    }
                    self.spawn_orbit_shield(caster, ParticleKind::Water, 4, 12, 8.0, 2.0);
                }
            }
            // 5: Tidal Surge — launch ALL gathered/orbiting water & ice toward cursor!
            (Element::Water, 5) => {
                if !self.spend_chi(caster, 3.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 290.0 * power.clamp(0.85, 1.3), 760.0 * power.clamp(0.85, 1.25));
            }
            // 6: High-Pressure Water Jet Stream (>>>) — continuous pressurized liquid beam!
            (Element::Water, 6) => {
                if !self.spend_chi(caster, 2.4) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let jet_spd = 700.0 * power.clamp(0.85, 1.25);
                for k in 0..3 {
                    let o = pos + dir * (22.0 + k as f32 * 13.0);
                    self.particles.push(ElemParticle::new(caster, ParticleKind::Water, o, dir * jet_spd, 7.2, 8.5));
                }
                self.trim_particles();
                self.push_particles(caster, &[ParticleKind::Water], pos + dir * 24.0, dir, 140.0, jet_spd);
            }

            // === EVEREST (EARTH — Massive Monoliths, Block Cleave, Seismic Spike, Basalt Fusion, Shard Assembly, Shockwave & Shrapnel) ===
            // 1: Carve & launch standard or Overdrive MASSIVE Monolith Boulder (> > > O)
            (Element::Earth, 1) => {
                // Kinetic downward shove directly into ground from above -> Ground Shockwave!
                if self.benders[caster].cursor_vel.y > 420.0
                    && cursor.y >= FLOOR_Y - 35.0
                    && self.benders[caster].prev_cursor_pos.y < FLOOR_Y - 85.0
                    && self.benders[caster].seismic_spike_cd <= 0.0
                    && self.spend_chi(caster, 4.0)
                {
                    self.benders[caster].seismic_spike_cd = 0.75;
                    return self.trigger_ground_shockwave(caster, cursor.x, 1.0);
                }
                let is_massive = power > 1.3;
                let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                let fresh_emerge = self.blocks.iter().any(|b| {
                    b.owner == caster && !b.is_ice && b.ttl > 13.88 && (b.pos.x - carve_x).abs() < 64.0
                });
                let can_carve = !fresh_emerge && self.can_carve_at(carve_x);
                let has_hurl_blk = self.blocks.iter().any(|b| (b.pos - pos).len_sq() <= 270.0 * 270.0);
                if !can_carve && !has_hurl_blk {
                    return 0.0;
                }
                let cost = if fresh_emerge {
                    0.3
                } else if !can_carve {
                    1.2
                } else if is_massive {
                    3.8
                } else {
                    2.5
                };
                if !self.spend_chi(caster, cost) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let (bw, bh, dig, launch_vel) = if is_massive {
                    (92.0, 74.0, 84.0, dir * 450.0 + Vec2::new(0.0, -170.0))
                } else {
                    (50.0, 42.0, 52.0, dir * (550.0 * power.clamp(0.85, 1.25)) + Vec2::new(0.0, -140.0))
                };
                if fresh_emerge || !self.carve_earth_block(caster, carve_x, bw, bh, dig, launch_vel) {
                    self.hurl_blocks(caster, pos, dir, 270.0, 640.0 * power.clamp(0.85, 1.25));
                } else if is_massive {
                    self.carve_crater(carve_x, 1.15, 76.0, CraterStyle::Kinetic);
                    if self.visual_fx {
                        self.screen_shake = (self.screen_shake + 3.5).min(9.0);
                        self.floating_texts.push(FloatingText {
                            pos: Vec2::new(carve_x, FLOOR_Y - 68.0),
                            text: "BOULDER!".to_string(),
                            color: [188, 152, 112],
                            life: 0.72,
                        });
                    }
                }
            }
            // 2: Magnetize & Lift + Shard->Block Assembly + Compressed Basalt Fusion + Earth Burrow
            (Element::Earth, 2) => {
                if power > 1.3 {
                    // Priority 1: Fuse >=2 clustered blocks OR >=6 EarthShards into dense Compressed Basalt!
                    let mut b_idx = [0usize; 2];
                    let mut nb_cl = 0usize;
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        if !blk.is_ice && (blk.pos - cursor).len_sq() < 135.0 * 135.0 {
                            b_idx[nb_cl] = bi;
                            nb_cl += 1;
                            if nb_cl == 2 { break; }
                        }
                    }
                    if nb_cl == 2 && self.spend_chi(caster, 3.5) {
                        self.benders[caster].cursor_dir = CursorDir::Pull;
                        let b1 = self.blocks.remove(b_idx[1]);
                        let b0 = self.blocks.remove(b_idx[0]);
                        let mid_p = (b0.pos + b1.pos) * 0.5;
                        let fused_v = (b0.vel + b1.vel) * 0.5 + Vec2::new(0.0, -35.0);
                        let area = (b0.w * b0.h + b1.w * b1.h).clamp(2400.0, 8200.0);
                        let w = (area * 1.08).sqrt().clamp(52.0, 92.0);
                        let h = (area / w).clamp(48.0, 86.0);
                        let fused_hp = (b0.hp + b1.hp + 160.0).clamp(460.0, 860.0);
                        self.blocks.push(EarthBlock::new(caster, mid_p, fused_v, w, h, fused_hp, false, true));
                        self.emit_earth_fusion_fx(mid_p, w.max(h) * 0.95, true, 2, "BASALT FUSION!");
                        return instant_dmg;
                    }
                    if self.try_assemble_earth_shards(caster, cursor, true) {
                        return instant_dmg;
                    }
                    if self.benders[caster].on_ground && self.benders[caster].burrow_timer <= 0.0 && self.spend_chi(caster, 3.0) {
                        // EARTH BURROW: underground dash to cursor X with brief invulnerability, erupting upward!
                        let target_x = cursor.x.clamp(STAGE_LEFT + 32.0, STAGE_RIGHT - 32.0);
                        let sy = self.terrain_surface_at(target_x).unwrap_or(FLOOR_Y);
                        self.benders[caster].pos = Vec2::new(target_x, sy - BENDER_H * 0.5 - 6.0);
                        self.benders[caster].vel = Vec2::new(dir.x * 160.0, -340.0);
                        self.benders[caster].on_ground = false;
                        self.benders[caster].earth_grounded = false;
                        self.benders[caster].burrow_timer = 0.45;
                        self.benders[caster].dash_iframes = 0.32;
                        self.spawn_vfx_burst(Vec2::new(target_x, sy - 6.0), [138, 102, 72], 10, 210.0);
                        let opp = self.nearest_enemy(caster);
                        if (self.benders[opp].pos.x - target_x).abs() < 68.0 {
                            self.deal_damage(caster, opp, 10.0, Vec2::new(dir.x * 120.0, -320.0), [184, 142, 102]);
                            instant_dmg += 10.0;
                        }
                        self.push_sfx(SfxEvent::Earth);
                        return instant_dmg;
                    }
                }
                if !self.spend_chi(caster, 0.4) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;

                // Weld incoming EarthShards onto an already held block at cursor, or assemble dense shard cluster into a large EarthBlock!
                let _ = self.try_accrete_shards_to_block(caster, cursor);
                let _ = self.try_assemble_earth_shards(caster, cursor, power > 1.3);

                let near_blocks = self.blocks.iter().filter(|b| (b.pos - pos).len_sq() < 210.0 * 210.0 || (b.pos - cursor).len_sq() < 150.0 * 150.0).count();
                let near_shards = self.count_nearby_particles(&[ParticleKind::EarthShard], pos, 210.0)
                    + self.count_nearby_particles(&[ParticleKind::EarthShard], cursor, 260.0);
                if near_blocks == 0 && near_shards < 4 {
                    let carve_x = self.safe_carve_x(pos.x, pos.x + self.benders[caster].facing * 44.0, self.benders[caster].facing);
                    if self.can_carve_at(carve_x) && self.spend_chi(caster, 1.4) {
                        self.carve_earth_block(caster, carve_x, 52.0, 40.0, 44.0, Vec2::new(0.0, -200.0));
                    }
                }
                let mag_r = 300.0 * power.clamp(0.8, 1.35);
                let my_cvel = self.benders[caster].cursor_vel;
                let target_tilt = dir.y.atan2(dir.x).clamp(-0.85, 0.85);
                let opp_idx = self.nearest_enemy(caster);
                let opp_cur = self.benders[opp_idx].cursor_pos;
                let opp_pwr = self.benders[opp_idx].cursor_power;
                let opp_active = self.benders[opp_idx].cursor_dir != CursorDir::None;
                let mut hijacked_pos: Option<Vec2> = None;
                for b in &mut self.blocks {
                    let d = (b.pos - cursor).len();
                    if d < mag_r {
                        if b.owner != caster && opp_active {
                            let my_dom = power / (d + 40.0);
                            let opp_dom = opp_pwr / ((b.pos - opp_cur).len() + 40.0);
                            if my_dom < opp_dom {
                                continue;
                            }
                            hijacked_pos = Some(b.pos);
                        }
                        let to_c = cursor - b.pos;
                        b.vel += (to_c * (15.5 * power) - b.vel * 4.8 + my_cvel * 2.8) * DT;
                        b.vel.y -= GRAVITY * DT * 0.96;
                        b.owner = caster;
                        let ang_err = target_tilt - b.angle;
                        b.ang_vel = (b.ang_vel * 0.82 + ang_err * 9.0 * DT).clamp(-4.5, 4.5);
                        b.angle = (b.angle + ang_err * 4.5 * DT).clamp(-0.85, 0.85);
                    }
                }
                if let Some(hp) = hijacked_pos {
                    if self.visual_fx {
                        self.floating_texts.push(FloatingText {
                            pos: hp + Vec2::new(0.0, -36.0),
                            text: "HIJACK!".to_string(),
                            color: [255, 224, 96],
                            life: 0.72,
                        });
                    }
                }
                self.magnetize_particles(caster, &[ParticleKind::EarthShard], cursor, mag_r, 27.0 * power.max(0.85), false);
                let cl_cnt = self.count_nearby_particles(&[ParticleKind::EarthShard], cursor, 115.0) as u16;
                if cl_cnt > 0 || self.blocks.iter().any(|b| !b.is_ice && (b.pos - cursor).len_sq() < mag_r * mag_r) {
                    let b = &mut self.benders[caster];
                    b.earth_sustain_active = true;
                    b.earth_sustain_pos = cursor;
                    b.earth_sustain_radius = 84.0 * power.clamp(0.85, 1.35);
                    b.earth_cluster_count = cl_cnt;
                }
            }
            // 3: Block Cleave (Precise / X) | Shatter Shards | Stone Orbit Armor around self!
            (Element::Earth, 3) => {
                // Precise (`power < 0.8` or Key X): cleave nearest large block in half along cursor axis!
                if power < 0.8 && self.blocks.len() < MAX_EARTH_BLOCKS {
                    let cut_ref = if cursor == pos { pos + dir * 70.0 } else { cursor };
                    if let Some((bi, _)) = self
                        .blocks
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.w.max(b.h) >= 34.0 && ((b.pos - cut_ref).len_sq() < 210.0 * 210.0 || (b.pos - pos).len_sq() < 210.0 * 210.0))
                        .min_by(|a, b| (a.1.pos - cut_ref).len_sq().total_cmp(&(b.1.pos - cut_ref).len_sq()))
                    {
                        if !self.spend_chi(caster, 2.0) { return 0.0; }
                        let cut_axis = if self.benders[caster].cursor_vel.len_sq() > 900.0 {
                            self.benders[caster].cursor_vel
                        } else {
                            dir
                        };
                        if self.cleave_earth_block(caster, bi, cut_axis) {
                            self.benders[caster].cursor_dir = CursorDir::Push;
                            return 0.0;
                        }
                    }
                }
                if is_near {
                    let existing_orbit = self
                        .particles
                        .iter()
                        .filter(|p| p.owner == caster && p.kind == ParticleKind::EarthShard && p.shield_orbit > 0.0)
                        .count();
                    if (existing_orbit >= 10 && self.benders[caster].crystal_armor > 1.6)
                        || (existing_orbit >= 4 && self.benders[caster].crystal_armor > 2.3)
                    {
                        if !self.spend_chi(caster, 0.2) { return 0.0; }
                        self.benders[caster].cursor_dir = CursorDir::Pull;
                        self.spawn_orbit_shield(caster, ParticleKind::EarthShard, 0, 12, 8.0, 2.4);
                        self.benders[caster].crystal_armor = 2.6;
                        return 0.0;
                    }
                    let blk_idx = if existing_orbit < 6 {
                        self.blocks.iter().position(|b| !b.is_ice && (b.pos - cursor).len() < 180.0)
                    } else {
                        None
                    };
                    let has_free_shard = self.particles.iter().any(|p| {
                        p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - pos).len_sq() < 260.0 * 260.0
                    });
                    let carve_x = self.safe_carve_x(pos.x, pos.x + self.benders[caster].facing * 42.0, self.benders[caster].facing);
                    let col = (((carve_x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                    let can_dig = pos.x >= STAGE_LEFT && pos.x <= STAGE_RIGHT && self.terrain_depth[col] < MAX_DIG_DEPTH - 10.0;
                    if blk_idx.is_none() && !has_free_shard && !can_dig && self.benders[caster].crystal_armor > 1.6 {
                        return 0.0;
                    }
                    if !self.spend_chi(caster, 2.0) { return 0.0; }
                    if let Some(bi) = blk_idx {
                        let b = self.blocks.remove(bi);
                        self.spawn_vfx_burst(b.pos, [138, 102, 72], 8, 180.0);
                        self.spawn_orbit_shield(caster, ParticleKind::EarthShard, 6, 12, 8.0, 2.4);
                        self.benders[caster].crystal_armor = 2.6;
                        self.push_sfx(SfxEvent::Earth);
                    } else {
                        self.benders[caster].cursor_dir = CursorDir::Pull;
                        let mut pulled = 0usize;
                        for p in &mut self.particles {
                            if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - pos).len() < 260.0 && pulled < 6 {
                                p.owner = caster;
                                p.shield_orbit = 2.4;
                                p.orbit_angle = pulled as f32 * 1.05;
                                pulled += 1;
                            }
                        }
                        if pulled == 0 && can_dig {
                            self.terrain_depth[col] = (self.terrain_depth[col] + 20.0).min(MAX_DIG_DEPTH);
                            self.spawn_orbit_shield(caster, ParticleKind::EarthShard, 4, 12, 8.0, 2.4);
                        }
                        self.benders[caster].crystal_armor = 2.6;
                        self.push_sfx(SfxEvent::Earth);
                    }
                } else if let Some(bi) = self.blocks.iter().position(|b| !b.is_ice && (b.pos - cursor).len() < 180.0) {
                    if !self.spend_chi(caster, 2.2) { return 0.0; }
                    let b = self.blocks.remove(bi);
                    self.spawn_vfx_burst(b.pos, [138, 102, 72], 8, 180.0);
                    self.spawn_particle_cluster(caster, ParticleKind::EarthShard, b.pos, dir * 670.0, 8, 8.0, 9999.0);
                    self.push_sfx(SfxEvent::Earth);
                } else {
                    let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                    let col = (((carve_x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                    let origin = Vec2::new(carve_x, FLOOR_Y + self.terrain_depth[col] - 18.0);
                    let fresh_shatter = self.count_nearby_particles(&[ParticleKind::EarthShard], origin, 95.0) >= 4;
                    if !fresh_shatter && self.terrain_depth[col] < MAX_DIG_DEPTH - 10.0 {
                        if !self.spend_chi(caster, 2.0) { return 0.0; }
                        self.benders[caster].cursor_dir = CursorDir::Push;
                        self.terrain_depth[col] = (self.terrain_depth[col] + 20.0).min(MAX_DIG_DEPTH);
                        let dig_origin = Vec2::new(carve_x, FLOOR_Y + self.terrain_depth[col] - 18.0);
                        self.spawn_particle_cluster(caster, ParticleKind::EarthShard, dig_origin, dir * 680.0 + Vec2::new(0.0, -75.0), 6, 8.0, 9999.0);
                        self.push_sfx(SfxEvent::Earth);
                    } else if self.count_nearby_particles(&[ParticleKind::EarthShard], pos, 260.0) > 0 {
                        if !self.spend_chi(caster, 0.45) { return 0.0; }
                        self.benders[caster].cursor_dir = CursorDir::Push;
                        self.push_particles(caster, &[ParticleKind::EarthShard], pos, dir, 260.0, 680.0);
                    }
                }
            }
            // 4: Meteor Slam (Airborne+Crystal Armor) | Seismic Spike (Near+Overdrive / Up-Flick) | Ground Shockwave (Precise) | Rock Trap | Pillar
            (Element::Earth, 4) => {
                if self.benders[caster].crystal_armor > 0.0 && !self.benders[caster].on_ground {
                    if self.benders[caster].meteor_slam {
                        self.benders[caster].vel.y = self.benders[caster].vel.y.max(780.0);
                        return 0.0;
                    }
                    if !self.spend_chi(caster, 3.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.benders[caster].vel.y = 780.0;
                    self.benders[caster].meteor_slam = true;
                    self.push_sfx(SfxEvent::Earth);
                    return 0.0;
                }
                if is_near && power > 1.3 {
                    return self.trigger_seismic_spike(caster, cursor.x);
                }
                if self.benders[caster].cursor_vel.y < -420.0
                    && cursor.y >= FLOOR_Y - 175.0
                    && self.benders[caster].seismic_spike_cd <= 0.0
                {
                    return self.trigger_seismic_spike(caster, cursor.x);
                }
                if power < 0.8 {
                    if self.benders[caster].seismic_spike_cd > 0.0 || !self.spend_chi(caster, 3.6) {
                        return 0.0;
                    }
                    self.benders[caster].seismic_spike_cd = 0.55;
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.push_sfx(SfxEvent::Earth);
                    for col in 0..TERRAIN_COLS {
                        self.terrain_depth[col] *= 0.45;
                    }
                    instant_dmg += self.trigger_ground_shockwave(caster, pos.x, 1.05);
                } else if power > 1.3 && !is_near {
                    let opp = self.nearest_enemy(caster);
                    let ox = self.benders[opp].pos.x;
                    let sx_l = (ox - 46.0).clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
                    let sx_r = (ox + 46.0).clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
                    let fresh_trap = self.blocks.iter().any(|b| {
                        b.owner == caster && !b.is_ice && b.ttl > 13.86 && (b.pos.x - ox).abs() < 90.0
                    });
                    if fresh_trap || (!self.can_carve_at(sx_l) && !self.can_carve_at(sx_r)) {
                        return 0.0;
                    }
                    if !self.spend_chi(caster, 3.8) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.push_sfx(SfxEvent::Earth);
                    for (side, sx) in [(-1.0f32, sx_l), (1.0f32, sx_r)] {
                        self.carve_earth_block(caster, sx, 34.0, 84.0, 32.0, Vec2::new(-side * 95.0, -290.0));
                    }
                } else {
                    let spawn_x = cursor.x.clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
                    let fresh_pillar = self.blocks.iter().any(|b| {
                        b.owner == caster && !b.is_ice && b.ttl > 13.86 && (b.pos.x - spawn_x).abs() < 64.0
                    });
                    if fresh_pillar || !self.can_carve_at(spawn_x) || !self.spend_chi(caster, 3.5) {
                        return 0.0;
                    }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.push_sfx(SfxEvent::Earth);
                    self.carve_earth_block(caster, spawn_x, 54.0, 92.0, 92.0, Vec2::new(dir.x * 165.0, -360.0));
                }
            }
            // 5: Hurl EarthBlocks + Orbiting Stone Armor Shrapnel Burst! + Metalbending Magnetic Repulse
            (Element::Earth, 5) => {
                let r = 310.0 * power.clamp(0.85, 1.3);
                let r2 = r * r;
                let has_orbit = self.particles.iter().any(|p| p.owner == caster && p.kind == ParticleKind::EarthShard && p.shield_orbit > 0.0);
                let has_blk = self.blocks.iter().any(|b| (b.pos - pos).len_sq() <= r2);
                let has_shard = self.particles.iter().any(|p| p.kind == ParticleKind::EarthShard && (p.pos - pos).len_sq() <= r2);
                let has_repel = self.benders[caster].crystal_armor > 0.0
                    && self.particles.iter().any(|p| p.owner != caster && matches!(p.kind, ParticleKind::Ice | ParticleKind::EarthShard) && (p.pos - pos).len_sq() < 230.0 * 230.0);
                if !has_orbit && !has_blk && !has_shard && !has_repel {
                    return 0.0;
                }
                let need_launch = has_orbit
                    || has_repel
                    || self.blocks.iter().any(|b| (b.pos - pos).len_sq() <= r2 && b.vel.dot(dir) < 420.0)
                    || self.particles.iter().any(|p| p.kind == ParticleKind::EarthShard && (p.pos - pos).len_sq() <= r2 && p.vel.dot(dir) < 450.0);
                let cost = if need_launch { 2.0 } else { 0.25 };
                if !self.spend_chi(caster, cost) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if self.benders[caster].crystal_armor > 0.0 {
                    let mut repelled = 0u32;
                    for p in &mut self.particles {
                        if p.owner != caster && matches!(p.kind, ParticleKind::Ice | ParticleKind::EarthShard) {
                            let d = p.pos - pos;
                            if d.len() < 230.0 {
                                p.owner = caster;
                                p.vel = d.normalized() * 680.0;
                                p.shield_orbit = 0.0;
                                repelled += 1;
                            }
                        }
                    }
                    if repelled > 0 && self.visual_fx {
                        self.floating_texts.push(FloatingText {
                            pos: pos + Vec2::new(0.0, -44.0),
                            text: "MAGNET PULSE!".to_string(),
                            color: [138, 255, 206],
                            life: 0.72,
                        });
                    }
                }
                let base_ang = dir.y.atan2(dir.x);
                let shrapnel_spd = 860.0 * power.clamp(0.85, 1.25);
                let mut fired_orbit = 0usize;
                for p in &mut self.particles {
                    if p.owner == caster && p.kind == ParticleKind::EarthShard && p.shield_orbit > 0.0 {
                        let spread = ((fired_orbit % 5) as f32 - 2.0) * 0.14;
                        let a = base_ang + spread;
                        let (sa, ca) = a.sin_cos();
                        p.shield_orbit = 0.0;
                        p.sustained = false;
                        p.pos = pos + Vec2::new(ca * 24.0, sa * 24.0);
                        p.vel = Vec2::new(ca, sa) * shrapnel_spd;
                        fired_orbit += 1;
                    }
                }
                if fired_orbit > 0 && self.visual_fx {
                    self.floating_texts.push(FloatingText {
                        pos: pos + Vec2::new(0.0, -32.0),
                        text: "SHRAPNEL BURST!".to_string(),
                        color: [216, 178, 120],
                        life: 0.75,
                    });
                }
                self.hurl_blocks(caster, pos, dir, r, 730.0 * power.clamp(0.85, 1.25));
                if fired_orbit == 0 {
                    self.push_particles(caster, &[ParticleKind::EarthShard], pos, dir, r, 770.0 * power.clamp(0.85, 1.25));
                }
            }
            // 6: Sandstorm (Overdrive) | Continuous Rock / Gravel Stream (>>>)
            (Element::Earth, 6) => {
                let existing_near = self.count_nearby_particles(&[ParticleKind::EarthShard], pos, 260.0);
                let near_blk = self.blocks.iter().position(|b| !b.is_ice && (b.pos - pos).len() < 240.0);
                let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                let col = (((carve_x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                let can_dig = pos.x >= STAGE_LEFT && pos.x <= STAGE_RIGHT && self.terrain_depth[col] < MAX_DIG_DEPTH - 8.0;
                if power <= 1.3 && existing_near == 0 && near_blk.is_none() && !can_dig {
                    return 0.0;
                }
                if !self.spend_chi(caster, 1.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power > 1.3 {
                    // SANDSTORM: swirling dust + gravel + wind blur that disrupts flight!
                    let has_mist_near = self.mist_clouds.iter().any(|m| m.owner == caster && (m.pos - cursor).len_sq() < 90.0 * 90.0);
                    if !has_mist_near {
                        self.mist_clouds.push(MistCloud { owner: caster, pos: cursor, radius: 135.0, ttl: 2.8 });
                        if self.mist_clouds.len() > 4 { self.mist_clouds.remove(0); }
                    }
                    self.wind.add_impulse(cursor, dir * 320.0, 170.0);
                }
                let spd = 710.0 * power.clamp(0.85, 1.25);
                // Rock Stream: launches EXISTING shards, OR chips shards off a nearby EarthBlock / excavatable soil (no free air-spawning!)
                if existing_near > 0 {
                    self.push_particles(caster, &[ParticleKind::EarthShard], pos, dir, 260.0, spd);
                } else if let Some(bi) = near_blk {
                    let bpos = self.blocks[bi].pos;
                    self.blocks[bi].hp -= 12.0;
                    for k in 0..2 {
                        self.particles.push(ElemParticle::new(caster, ParticleKind::EarthShard, bpos + dir * (k as f32 * 10.0), dir * spd, 7.8, 9999.0));
                    }
                    self.trim_particles();
                } else if can_dig {
                    self.terrain_depth[col] = (self.terrain_depth[col] + 10.0).min(MAX_DIG_DEPTH);
                    let origin = Vec2::new(carve_x, FLOOR_Y + self.terrain_depth[col] - 14.0);
                    self.particles.push(ElemParticle::new(caster, ParticleKind::EarthShard, origin, dir * spd + Vec2::new(0.0, -45.0), 7.8, 9999.0));
                    self.trim_particles();
                }
            }

            // === FENIX (FIRE — Buffed Flamethrower + Flame Ring + Blue Fire Jet Flight + Combustion!) ===
            // 1: High-Pressure Continuous Flamethrower Stream (>>>)
            (Element::Fire, 1) => {
                if !self.spend_chi(caster, 1.75) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_sfx(SfxEvent::Fire);
                let spd = 650.0 * power.clamp(0.85, 1.25);
                for k in 0..4 {
                    let o = pos + dir * (22.0 + k as f32 * 12.0);
                    self.particles.push(ElemParticle::new(caster, ParticleKind::Fire, o, dir * spd, 8.8, 2.1));
                }
                self.trim_particles_keep(4);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 200.0, spd);
                self.wind.add_impulse(pos + dir * 50.0, dir * 105.0 + Vec2::new(0.0, -45.0), 95.0);
                if !self.benders[caster].on_ground {
                    self.benders[caster].vel += dir * (-65.0);
                }
            }
            // 2: Fire Sustain Magnetic Field & Blue Fire Compression!
            (Element::Fire, 2) => {
                let want_compress = power > 1.3;
                let has_chi_for_compress = self.benders[caster].chi >= 5.2 || self.benders[caster].fire_compress_charge < 0.72;
                let is_compress = want_compress && has_chi_for_compress;
                let cost = if is_compress { 1.15 } else { 0.45 };
                if !self.spend_chi(caster, cost) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                let drained_any = self.fire_drain_heat_from_blocks(caster, cursor);

                let sustain_center = if drained_any || (is_near && !is_compress && self.benders[caster].shape_mode == 2) {
                    pos
                } else {
                    cursor
                };
                let sustain_r = 108.0 * power.clamp(0.85, 1.35);
                {
                    let b = &mut self.benders[caster];
                    b.fire_sustain_active = true;
                    b.fire_sustain_pos = sustain_center;
                    b.fire_sustain_radius = sustain_r;
                    b.fire_sustain_vel = b.cursor_vel;
                }

                let fire_near = self.count_nearby_particles(&[ParticleKind::Fire], sustain_center, 165.0);
                let blue_near = self.count_nearby_particles(&[ParticleKind::BlueFire], sustain_center, 165.0);

                if is_near && is_compress && fire_near < 5 {
                    self.spawn_orbit_shield(caster, ParticleKind::BlueFire, 5, 12, 9.2, 2.3);
                    self.push_sfx(SfxEvent::Fire);
                } else {
                    if is_near && !is_compress {
                        self.spawn_orbit_shield(caster, ParticleKind::Fire, 4, 12, 8.8, 2.1);
                    }
                    if !drained_any && fire_near + blue_near < 10 {
                        let to_feed = if fire_near + blue_near < 4 { 3 } else { 2 };
                        let spawn_pt = pos + dir * 24.0;
                        let blocked_by_blk = self.blocks.iter().any(|b| {
                            let reach = b.w.max(b.h) * 0.65 + 14.0;
                            (b.pos - spawn_pt).len_sq() < reach * reach
                        });
                        if !blocked_by_blk {
                            let feed_vel = (sustain_center - spawn_pt).normalized() * 210.0;
                            self.spawn_particle_cluster(
                                caster,
                                ParticleKind::Fire,
                                spawn_pt,
                                feed_vel,
                                to_feed,
                                9.0,
                                3.0,
                            );
                        }
                    }
                    self.magnetize_particles(
                        caster,
                        &[ParticleKind::Fire, ParticleKind::BlueFire],
                        sustain_center,
                        sustain_r * 2.4,
                        24.0 * power,
                        true,
                    );
                    self.push_sfx(SfxEvent::Fire);
                }

                // Blue Fire Compression when sufficient regular Fire mass (>=5) is concentrated under Overdrive!
                let fire_after = self.count_nearby_particles(&[ParticleKind::Fire], sustain_center, 165.0);
                if want_compress && fire_after >= 5 {
                    self.benders[caster].fire_compressing = true;
                    let gain = 0.26 + ((fire_after - 5) as f32 * 0.03).min(0.18);
                    let next_charge = (self.benders[caster].fire_compress_charge + gain).min(1.0);
                    // Wait cleanly near threshold if Chi is momentarily recovering so Mode 2 doesn't starve Chi regen!
                    if next_charge >= 1.0 && self.benders[caster].chi < 4.5 && self.benders[caster].avatar_state <= 0.0 {
                        self.benders[caster].fire_compress_charge = 0.85;
                    } else {
                        self.benders[caster].fire_compress_charge = next_charge;
                    }
                    // Pre-heat and squeeze gathered fire visibly toward the core
                    for p in &mut self.particles {
                        if p.kind == ParticleKind::Fire && (p.pos - sustain_center).len_sq() < 165.0 * 165.0 {
                            p.temp = (p.temp + 95.0).min(740.0);
                            p.radius = (p.radius - 0.35).max(7.2);
                        }
                    }
                    if self.benders[caster].fire_compress_charge >= 1.0 {
                        let into_orbit = is_near && self.benders[caster].shape_mode == 2;
                        let dmg_comp = self.compress_fire_to_blue(caster, sustain_center, into_orbit);
                        instant_dmg += dmg_comp;
                    }
                }
            }
            // 3: Fire Dash (Overdrive+Near) | Blue Fire Jet Propulsion (Flight!)
            (Element::Fire, 3) => {
                if !self.spend_chi(caster, 3.4) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_sfx(SfxEvent::Fire);
                if power > 1.3 && is_near {
                    // FIRE DASH: blazing directional dash with brief projectile invulnerability!
                    self.benders[caster].vel = dir * 660.0;
                    self.benders[caster].on_ground = false;
                    self.benders[caster].dash_iframes = 0.25;
                    self.spawn_particle_cluster(caster, ParticleKind::Fire, pos, dir * (-180.0), 5, 9.0, 1.5);
                    self.spawn_vfx_burst(pos, [255, 148, 38], 6, 190.0);
                    return 0.0;
                }
                let spd = 790.0 * power.clamp(0.85, 1.25);
                self.spawn_particle_cluster(caster, ParticleKind::BlueFire, pos + dir * 24.0, dir * spd, 4, 8.8, 1.95);
                self.wind.add_impulse(pos + dir * 60.0, dir * 165.0 + Vec2::new(0.0, -50.0), 105.0);
                let near_edge = pos.x < STAGE_LEFT + 180.0 || pos.x > STAGE_RIGHT - 180.0 || !self.benders[caster].on_ground;
                let rec_mult = if near_edge { 1.28 } else { 1.0 };
                let thrust = dir * (-245.0 * rec_mult * power.clamp(0.85, 1.25));
                self.benders[caster].vel.x = (self.benders[caster].vel.x + thrust.x).clamp(-580.0, 580.0);
                self.benders[caster].vel.y = (self.benders[caster].vel.y + thrust.y).clamp(-560.0, 780.0);
                if thrust.y < -35.0 {
                    self.benders[caster].on_ground = false;
                }
                self.spawn_vfx_burst(pos + dir * 16.0, [90, 220, 255], 3, 150.0);
            }
            // 4: Solar Beam / Plasma Laser (Overdrive — pierces shields!) | Lightning bolt
            (Element::Fire, 4) => {
                if !self.spend_chi(caster, 14.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power > 1.3 {
                    instant_dmg += self.cast_solar_beam(caster, pos, dir);
                } else {
                    instant_dmg += self.cast_lightning(caster, pos, dir);
                }
            }
            // 5: Ring of Fire (Overdrive — dual floor flame wall!) | Throw Fireball
            (Element::Fire, 5) => {
                if !self.spend_chi(caster, 2.8) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power > 1.3 {
                    // RING OF FIRE: twin spreading flame walls along the stage floor in both directions!
                    let sy = self.terrain_surface_at(pos.x).unwrap_or(FLOOR_Y) - 10.0;
                    for side in [-1.0f32, 1.0] {
                        for k in 1..=3 {
                            self.particles.push(ElemParticle::new(
                                caster,
                                ParticleKind::Fire,
                                Vec2::new(pos.x + side * (24.0 + k as f32 * 18.0), sy),
                                Vec2::new(side * (360.0 + k as f32 * 60.0), -25.0),
                                10.0,
                                2.0,
                            ));
                        }
                    }
                    self.trim_particles_keep(6);
                    self.push_sfx(SfxEvent::Fire);
                    return 0.0;
                }
                let r = 320.0 * power.clamp(0.85, 1.3);
                let r2 = r * r;
                let mut blue_launched = 0usize;
                for p in &self.particles {
                    if p.kind == ParticleKind::BlueFire && (p.pos - pos).len_sq() <= r2 {
                        blue_launched += 1;
                    }
                }
                let spd = if blue_launched > 0 { 920.0 } else { 840.0 } * power.clamp(0.85, 1.25);
                self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, r, spd);
                self.benders[caster].fire_sustain_active = false;
                self.wind.add_impulse(pos + dir * 70.0, dir * if blue_launched > 0 { 290.0 } else { 200.0 }, 135.0);
                if blue_launched > 0 {
                    let recoil = (95.0 + blue_launched as f32 * 24.0).min(360.0);
                    self.benders[caster].vel -= dir * recoil;
                    if dir.y > 0.25 {
                        self.benders[caster].on_ground = false;
                    }
                }
            }
            // 6: Fire Mines (Precise — proximity explosive mines!) | Combustion Blast (*)
            (Element::Fire, 6) => {
                if power < 0.8 {
                    if !self.spend_chi(caster, 4.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.fire_mines.push(FireMine { owner: caster, pos: cursor, ttl: 7.0 });
                    if self.fire_mines.len() > 4 { self.fire_mines.remove(0); }
                    self.push_sfx(SfxEvent::Fire);
                    return 0.0;
                }
                if !self.spend_chi(caster, 9.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                let blast_r = 128.0 * power.clamp(0.85, 1.25);
                let opp = self.nearest_enemy(caster);
                let d_opp = self.benders[opp].pos - cursor;
                let dist_opp = d_opp.len();
                if dist_opp < blast_r {
                    let falloff = (1.0 - dist_opp / blast_r).clamp(0.35, 1.0);
                    let dmg = 18.0 * falloff;
                    let kb = d_opp.normalized() * (340.0 * falloff) + Vec2::new(0.0, -165.0);
                    self.deal_damage(caster, opp, dmg, kb, [255, 120, 32]);
                    instant_dmg += dmg;
                }
                for blk in &mut self.blocks {
                    let d = blk.pos - cursor;
                    if d.len() < blast_r * 1.15 {
                        blk.hp -= 28.0;
                        blk.heat += 0.55;
                        blk.vel += d.normalized() * (320.0 / blk.mass());
                    }
                }
                for p in &mut self.particles {
                    if (p.pos - cursor).len() < blast_r {
                        if matches!(p.kind, ParticleKind::Water | ParticleKind::Ice) {
                            p.kind = ParticleKind::Steam;
                            p.vel = Vec2::new(0.0, -110.0);
                            p.ttl = 0.8;
                            p.shield_orbit = 0.0;
                        } else if p.owner != caster {
                            p.vel += (p.pos - cursor).normalized() * 480.0;
                            p.shield_orbit = 0.0;
                        }
                    }
                }
                self.spawn_particle_cluster(caster, ParticleKind::Fire, cursor, Vec2::new(0.0, -120.0), 8, 10.5, 1.3);
                self.wind.add_impulse(cursor, dir * 240.0 + Vec2::new(0.0, -180.0), blast_r);
                if cursor.y > FLOOR_Y - 125.0 {
                    self.carve_crater(cursor.x, 1.45 * power.clamp(0.85, 1.25), 96.0, CraterStyle::Thermal);
                }
                if self.visual_fx {
                    self.screen_shake = (self.screen_shake + 5.5).min(11.0);
                    self.spawn_vfx_burst(cursor, [255, 160, 40], 14, 290.0);
                    self.push_sfx(SfxEvent::Explosion);
                }
            }

            // === AVIAN (AIR — Cohesive Gas Clouds, Air Jet Stream, Breakable Air Ring, Vortex) ===
            // 1: Air Blast crescent (> > > O)
            (Element::Air, 1) => {
                if !self.spend_chi(caster, 3.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                self.push_sfx(SfxEvent::Air);
                let launch_spd = 940.0 * power.clamp(0.85, 1.25);
                if self.benders[caster].air_sustain_count > 0 {
                    let s_pos = self.benders[caster].air_sustain_pos;
                    self.push_particles(caster, &[ParticleKind::AirWave], s_pos, dir, 190.0, launch_spd);
                    self.benders[caster].air_sustain_active = false;
                }
                if power > 1.3 {
                    // AIR SCYTHE: razor-thin ultra-fast crescent that slices EarthBlocks in half & strips shields!
                    for k in -1..=1 {
                        let mut p = ElemParticle::new(
                            caster,
                            ParticleKind::AirWave,
                            pos + dir * 28.0 + Vec2::new(-dir.y, dir.x) * (k as f32 * 10.0),
                            dir * 1180.0,
                            8.5,
                            0.65,
                        );
                        p.is_scythe = true;
                        self.particles.push(p);
                    }
                    self.trim_particles_keep(3);
                } else {
                    self.spawn_air_crescent(caster, pos + dir * 28.0, dir, 5, 0.42, launch_spd, 9.5, 0.72);
                }
                self.wind.add_impulse(pos + dir * 70.0, dir * (290.0 * power.clamp(0.85, 1.25)), 145.0);
                self.deflect_nearby_elements(caster, pos + dir * 40.0, dir, 180.0, 550.0);
            }
            // 2: Air Pull & Aerodynamic Containment Field (< < < O)
            (Element::Air, 2) => {
                let cost = if power > 1.3 { 1.15 } else { 0.50 };
                if !self.spend_chi(caster, cost) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                let sustain_r = 112.0 * power.clamp(0.85, 1.35);
                {
                    let b = &mut self.benders[caster];
                    b.air_sustain_active = true;
                    b.air_sustain_pos = cursor;
                    b.air_sustain_radius = sustain_r;
                    b.air_sustain_vel = b.cursor_vel;
                }
                let air_cnt = self.count_nearby_particles(&[ParticleKind::AirWave], cursor, 180.0);
                if air_cnt < 12 {
                    self.spawn_particle_cluster(caster, ParticleKind::AirWave, cursor, Vec2::ZERO, 3, 10.5, 2.4);
                }
                self.magnetize_particles(caster, &[ParticleKind::AirWave], cursor, 280.0 * power.clamp(0.85, 1.35), 22.0 * power, true);
                self.wind.add_impulse(cursor, dir * (-270.0 * power.clamp(0.85, 1.25)), 165.0);
                let opp = self.nearest_enemy(caster);
                if (self.benders[opp].pos - cursor).len() < 200.0 {
                    let ox = self.benders[opp].pos.x;
                    let edge_damp = if ox < STAGE_LEFT + 160.0 || ox > STAGE_RIGHT - 160.0 { 0.65 } else { 1.0 };
                    let kb = dir * (-195.0 * edge_damp * self.benders[opp].element.knockback_scale());
                    self.benders[opp].vel += kb;
                }
                self.deflect_nearby_elements(caster, cursor, dir * -1.0, 210.0, 440.0);
            }
            // 3: Wide Air Gust fan (> > > O) + downward air-boost recoil!
            (Element::Air, 3) => {
                if !self.spend_chi(caster, 4.8) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if self.benders[caster].air_sustain_count > 0 {
                    let s_pos = self.benders[caster].air_sustain_pos;
                    self.push_particles(caster, &[ParticleKind::AirWave], s_pos, dir, 210.0, 900.0);
                    self.benders[caster].air_sustain_active = false;
                }
                self.spawn_air_crescent(caster, pos + dir * 26.0, dir, 7, 0.65, 860.0, 10.0, 0.78);
                self.wind.add_impulse(pos + dir * 90.0, dir * 370.0, 185.0);
                self.deflect_nearby_elements(caster, pos + dir * 50.0, dir, 225.0, 630.0);
                if dir.y > 0.50 {
                    self.benders[caster].vel.y = (self.benders[caster].vel.y - 220.0).max(-560.0);
                }
            }
            // 4: Air Scooter (Overdrive — high-speed air ball!) | Physical Orbiting Air Ring Shield
            (Element::Air, 4) => {
                if !self.spend_chi(caster, 4.5) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Pull;
                if power > 1.3 {
                    // AIR SCOOTER: ride a dense spinning air sphere at 1.55x speed!
                    self.benders[caster].scooter_timer = 2.6;
                    self.spawn_orbit_shield(caster, ParticleKind::AirWave, 3, 8, 11.0, 1.8);
                    self.push_sfx(SfxEvent::Air);
                } else {
                    self.spawn_orbit_shield(caster, ParticleKind::AirWave, 5, 10, 12.0, 1.6);
                    self.wind.add_impulse(pos, Vec2::new(0.0, -90.0), 100.0);
                }
            }
            // 5: Vacuum Implosion (Overdrive — yank inward then blast outward!) | Swirling Air Vortex
            (Element::Air, 5) => {
                if !self.spend_chi(caster, 7.5) { return 0.0; }
                if power > 1.3 {
                    // VACUUM IMPLOSION: yanks nearby enemy & projectiles to cursor, then blasts them outward!
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    let opp = self.nearest_enemy(caster);
                    let d = cursor - self.benders[opp].pos;
                    if d.len() < 240.0 {
                        self.benders[opp].vel = d.normalized() * 380.0 + Vec2::new(0.0, -140.0);
                        self.deal_damage(caster, opp, 7.0, Vec2::new(-d.normalized().x * 240.0, -190.0), [214, 244, 255]);
                        instant_dmg += 7.0;
                    }
                    for p in &mut self.particles {
                        if (p.pos - cursor).len() < 220.0 {
                            p.vel = (p.pos - cursor).normalized() * 520.0;
                            p.shield_orbit = 0.0;
                        }
                    }
                    self.wind.add_impulse(cursor, Vec2::new(0.0, -260.0), 190.0);
                    if cursor.y > FLOOR_Y - 125.0 {
                        self.carve_crater(cursor.x, 1.25 * power.clamp(0.85, 1.25), 102.0, CraterStyle::Kinetic);
                    }
                    self.push_sfx(SfxEvent::Explosion);
                    return instant_dmg;
                }
                let pull = is_near;
                self.benders[caster].cursor_dir = if pull { CursorDir::Pull } else { CursorDir::Push };
                self.vortices.push(AirVortex {
                    owner: caster,
                    pos: cursor,
                    pull,
                    radius: 118.0 * power.clamp(0.85, 1.25),
                    ttl: 2.0,
                    on_fire: false,
                });
                self.push_sfx(SfxEvent::Air);
                if self.vortices.len() > 4 {
                    self.vortices.remove(0);
                }
            }
            // 6: Air Step / Double-Dash (Precise — instant directional dodge!) | Air Jet Stream (>>>)
            (Element::Air, 6) => {
                if !self.spend_chi(caster, 2.4) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power < 0.8 {
                    // AIR STEP: crisp instant mid-air directional dash!
                    self.benders[caster].vel = dir * 560.0;
                    self.benders[caster].on_ground = false;
                    self.spawn_air_crescent(caster, pos, dir * -1.0, 4, 0.7, 260.0, 10.0, 0.55);
                    self.push_sfx(SfxEvent::Air);
                    return 0.0;
                }
                let spd = 1040.0 * power.clamp(0.85, 1.25);
                for k in 0..3 {
                    let o = pos + dir * (22.0 + k as f32 * 16.0);
                    self.particles.push(ElemParticle::new(caster, ParticleKind::AirWave, o, dir * spd, 9.5, 0.80));
                }
                self.trim_particles();
                self.wind.add_impulse(pos + dir * 75.0, dir * (330.0 * power.clamp(0.85, 1.25)), 130.0);
                self.push_particles(caster, &[ParticleKind::AirWave], pos + dir * 24.0, dir, 150.0, spd);
                if dir.y > 0.40 {
                    self.benders[caster].vel += dir * (-135.0);
                }
            }

            // === AAIZEN (THE AVATAR — ALL 4 PHYSICAL ELEMENTS & STYLES; NO OP Elemental Sphere!) ===
            // 1: Fire (Fire Dash | Blue Jet Fly | Fire Mine | Flamethrower)
            (Element::Avatar, 1) => {
                if !self.spend_chi(caster, 3.0) { return 0.0; }
                self.benders[caster].cursor_dir = CursorDir::Push;
                if power > 1.3 && is_near {
                    self.benders[caster].vel = dir * 660.0;
                    self.benders[caster].on_ground = false;
                    self.benders[caster].dash_iframes = 0.25;
                    self.spawn_particle_cluster(caster, ParticleKind::Fire, pos, dir * (-180.0), 4, 9.0, 1.4);
                    self.push_sfx(SfxEvent::Fire);
                } else if power < 0.8 {
                    self.fire_mines.push(FireMine { owner: caster, pos: cursor, ttl: 7.0 });
                    if self.fire_mines.len() > 4 { self.fire_mines.remove(0); }
                    self.push_sfx(SfxEvent::Fire);
                } else {
                    let blue = !is_near;
                    let kind = if blue { ParticleKind::BlueFire } else { ParticleKind::Fire };
                    self.spawn_particle_cluster(caster, kind, pos + dir * 24.0, dir * (620.0 * power.clamp(0.85, 1.2)), 3, 8.5, 2.0);
                    self.push_particles(caster, &[ParticleKind::Fire, ParticleKind::BlueFire], pos, dir, 195.0, 640.0);
                    if blue && dir.y > 0.45 {
                        self.benders[caster].vel += dir * (-170.0);
                    }
                    self.push_sfx(SfxEvent::Fire);
                }
            }
            // 2: Water (Ice Prism Wall | Mist Veil | Water Whip | Water Magnet & Wave)
            (Element::Avatar, 2) => {
                if power > 1.3 && is_near {
                    if !self.spend_chi(caster, 4.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let wall_pos = pos + Vec2::new(self.benders[caster].facing * 62.0, -12.0);
                    self.blocks.push(EarthBlock {
                        owner: caster, pos: wall_pos, vel: Vec2::ZERO, w: 28.0, h: 88.0,
                        angle: 0.0, ang_vel: 0.0, hp: 46.0, max_hp: 46.0, heat: 0.0, ttl: 8.5, is_ice: true, wet: 0.0, is_obsidian: false, is_basalt: false,
                    });
                    if self.blocks.len() > MAX_EARTH_BLOCKS { self.blocks.remove(0); }
                    self.push_sfx(SfxEvent::Water);
                } else if power > 1.3 && !is_near {
                    if !self.spend_chi(caster, 4.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.mist_clouds.push(MistCloud { owner: caster, pos: cursor, radius: 145.0, ttl: 3.8 });
                    if self.mist_clouds.len() > 4 { self.mist_clouds.remove(0); }
                    self.spawn_particle_cluster(caster, ParticleKind::Steam, cursor, Vec2::new(0.0, -18.0), 6, 13.0, 2.4);
                    self.push_sfx(SfxEvent::Water);
                } else if power < 0.8 {
                    if !self.spend_chi(caster, 3.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    for k in 1..=6 {
                        let pt = pos + dir * (k as f32 * 26.0);
                        self.particles.push(ElemParticle::new(caster, ParticleKind::Water, pt, dir * 320.0, 7.2, 5.5));
                    }
                    self.trim_particles_keep(6);
                    let opp = self.nearest_enemy(caster);
                    let tip = pos + dir * 155.0;
                    if (self.benders[opp].pos - tip).len() < 85.0 {
                        let cliff_dir = if self.benders[opp].pos.x < WORLD_W * 0.5 { -1.0 } else { 1.0 };
                        self.deal_damage(caster, opp, 7.5, Vec2::new(cliff_dir * 320.0, -180.0), [56, 198, 255]);
                        instant_dmg += 7.5;
                    }
                    self.push_sfx(SfxEvent::Water);
                } else if is_near {
                    if !self.spend_chi(caster, 1.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    self.water_phase_extract_and_condense(caster, cursor, true);
                    if self.count_nearby_particles(&[ParticleKind::Water], pos, 210.0) < 14 {
                        self.spawn_particle_cluster(caster, ParticleKind::Water, cursor, Vec2::ZERO, 4, 8.0, 8.5);
                    }
                    self.magnetize_particles(caster, &[ParticleKind::Water], cursor, 270.0 * power.clamp(0.85, 1.3), 22.0 * power, false);
                } else {
                    if !self.spend_chi(caster, 3.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_particle_cluster(caster, ParticleKind::Water, pos + dir * 24.0, dir * 560.0, 4, 8.0, 8.0);
                    self.push_particles(caster, &[ParticleKind::Water, ParticleKind::Ice], pos, dir, 210.0, 640.0);
                }
            }
            // 3: Earth (Crystal Armor / Burrow | Rock Trap Cage | Seismic Ripple | Earth Shards & Block)
            (Element::Avatar, 3) => {
                if power < 0.8 {
                    if !self.spend_chi(caster, 7.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    for col in 0..TERRAIN_COLS { self.terrain_depth[col] *= 0.45; }
                    let opp = self.nearest_enemy(caster);
                    if self.benders[opp].on_ground && (self.benders[opp].pos.x - pos.x).abs() < 420.0 {
                        self.benders[opp].vel.y = -340.0;
                        self.benders[opp].on_ground = false;
                        self.deal_damage(caster, opp, 8.0, Vec2::new(dir.x * 130.0, -140.0), [168, 132, 92]);
                        instant_dmg += 8.0;
                    }
                    self.push_sfx(SfxEvent::Earth);
                } else if is_near {
                    if !self.spend_chi(caster, 3.8) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    let mut pulled = 0usize;
                    for p in &mut self.particles {
                        if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - pos).len() < 240.0 && pulled < 4 {
                            p.owner = caster;
                            p.shield_orbit = 2.0;
                            p.orbit_angle = pulled as f32 * 1.5;
                            pulled += 1;
                        }
                    }
                    if pulled == 0 && pos.x >= STAGE_LEFT && pos.x <= STAGE_RIGHT {
                        let carve_x = self.safe_carve_x(pos.x, pos.x + self.benders[caster].facing * 42.0, self.benders[caster].facing);
                        let col = (((carve_x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                        if self.terrain_depth[col] < MAX_DIG_DEPTH - 10.0 {
                            self.terrain_depth[col] = (self.terrain_depth[col] + 18.0).min(MAX_DIG_DEPTH);
                            self.spawn_orbit_shield(caster, ParticleKind::EarthShard, 4, 10, 8.0, 2.0);
                        }
                    }
                    if power > 1.3 { self.benders[caster].crystal_armor = 2.6; }
                    self.push_sfx(SfxEvent::Earth);
                } else if power > 1.3 {
                    if !self.spend_chi(caster, 7.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let opp = self.nearest_enemy(caster);
                    let ox = self.benders[opp].pos.x;
                    for side in [-1.0f32, 1.0] {
                        let sx = (ox + side * 46.0).clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
                        self.carve_earth_block(caster, sx, 34.0, 84.0, 32.0, Vec2::new(-side * 95.0, -290.0));
                    }
                    self.push_sfx(SfxEvent::Earth);
                } else {
                    if !self.spend_chi(caster, 5.8) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let carve_x = self.safe_carve_x(pos.x, cursor.x, dir.x);
                    if !self.carve_earth_block(caster, carve_x, 48.0, 40.0, 48.0, dir * 560.0 + Vec2::new(0.0, -135.0)) {
                        self.hurl_blocks(caster, pos, dir, 250.0, 640.0);
                    }
                    self.push_sfx(SfxEvent::Earth);
                }
            }
            // 4: Air (Air Scooter | Air Scythe | Air Step | Air Ring Shield & Crescent Blast)
            (Element::Avatar, 4) => {
                if power < 0.8 {
                    if !self.spend_chi(caster, 2.4) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.benders[caster].vel = dir * 560.0;
                    self.benders[caster].on_ground = false;
                    self.spawn_air_crescent(caster, pos, dir * -1.0, 4, 0.7, 260.0, 10.0, 0.55);
                    self.push_sfx(SfxEvent::Air);
                } else if is_near {
                    if !self.spend_chi(caster, 4.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    if power > 1.3 {
                        self.benders[caster].scooter_timer = 2.6;
                        self.spawn_orbit_shield(caster, ParticleKind::AirWave, 3, 8, 11.0, 1.8);
                    } else {
                        self.spawn_orbit_shield(caster, ParticleKind::AirWave, 4, 8, 11.5, 1.45);
                    }
                    self.push_sfx(SfxEvent::Air);
                } else if power > 1.3 {
                    if !self.spend_chi(caster, 3.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    for k in -1..=1 {
                        let mut p = ElemParticle::new(
                            caster, ParticleKind::AirWave,
                            pos + dir * 28.0 + Vec2::new(-dir.y, dir.x) * (k as f32 * 10.0),
                            dir * 860.0, 9.5, 1.15,
                        );
                        p.is_scythe = true;
                        self.particles.push(p);
                    }
                    self.trim_particles();
                    self.push_sfx(SfxEvent::Air);
                } else {
                    if !self.spend_chi(caster, 3.2) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    self.spawn_air_crescent(caster, pos + dir * 28.0, dir, 5, 0.50, 630.0, 11.5, 1.35);
                    self.wind.add_impulse(pos + dir * 75.0, dir * 285.0, 145.0);
                    self.deflect_nearby_elements(caster, pos + dir * 45.0, dir, 175.0, 540.0);
                    self.push_sfx(SfxEvent::Air);
                }
            }
            // 5: Ice Spikes / Ice Freeze (near) | Solar Beam / Lightning (far)
            (Element::Avatar, 5) => {
                if is_near {
                    if !self.spend_chi(caster, 4.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    if power > 1.3 {
                        let sx = cursor.x.clamp(STAGE_LEFT + 20.0, STAGE_RIGHT - 20.0);
                        let sy = self.terrain_surface_at(sx).unwrap_or(FLOOR_Y);
                        for k in -2..=2 {
                            self.particles.push(ElemParticle::new(
                                caster, ParticleKind::Ice, Vec2::new(sx + k as f32 * 16.0, sy - 10.0),
                                Vec2::new(k as f32 * 25.0, -540.0), 8.8, 3.6,
                            ));
                        }
                        self.trim_particles();
                        let opp = self.nearest_enemy(caster);
                        if (self.benders[opp].pos.x - sx).abs() < 68.0 && (self.benders[opp].foot_y() - sy).abs() < 85.0 {
                            self.benders[opp].stuck_ice = (self.benders[opp].stuck_ice + 1.8).min(8.0);
                            self.deal_damage(caster, opp, 13.0, Vec2::new(dir.x * 95.0, -390.0), [168, 236, 255]);
                            instant_dmg += 13.0;
                        }
                    } else {
                        self.spawn_particle_cluster(caster, ParticleKind::Ice, pos + dir * 24.0, dir * 560.0, 3, 8.5, 4.2);
                    }
                } else {
                    if !self.spend_chi(caster, 14.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    if power > 1.3 {
                        instant_dmg += self.cast_solar_beam(caster, pos, dir);
                    } else {
                        instant_dmg += self.cast_lightning(caster, pos, dir);
                    }
                }
            }
            // 6: Ring of Fire / Vacuum Implosion (Overdrive) | Elemental Stream (>>>)
            (Element::Avatar, 6) => {
                if power > 1.3 && !is_near {
                    if !self.spend_chi(caster, 7.0) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Pull;
                    let opp = self.nearest_enemy(caster);
                    let d = cursor - self.benders[opp].pos;
                    if d.len() < 240.0 {
                        self.benders[opp].vel = d.normalized() * 380.0 + Vec2::new(0.0, -140.0);
                        self.deal_damage(caster, opp, 7.0, Vec2::new(-d.normalized().x * 240.0, -190.0), [214, 244, 255]);
                        instant_dmg += 7.0;
                    }
                    self.push_sfx(SfxEvent::Explosion);
                } else if power > 1.3 && is_near {
                    if !self.spend_chi(caster, 3.5) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let sy = self.terrain_surface_at(pos.x).unwrap_or(FLOOR_Y) - 10.0;
                    for side in [-1.0f32, 1.0] {
                        for k in 1..=3 {
                            self.particles.push(ElemParticle::new(
                                caster, ParticleKind::Fire,
                                Vec2::new(pos.x + side * (24.0 + k as f32 * 18.0), sy),
                                Vec2::new(side * (360.0 + k as f32 * 60.0), -25.0), 10.0, 2.0,
                            ));
                        }
                    }
                    self.trim_particles_keep(6);
                    self.push_sfx(SfxEvent::Fire);
                } else {
                    if !self.spend_chi(caster, 2.6) { return 0.0; }
                    self.benders[caster].cursor_dir = CursorDir::Push;
                    let spd = 690.0 * power.clamp(0.85, 1.25);
                    let kind = match range % 4 {
                        0 => ParticleKind::Water,
                        1 => ParticleKind::Fire,
                        2 => ParticleKind::AirWave,
                        _ => ParticleKind::BlueFire,
                    };
                    let ttl = match kind {
                        ParticleKind::Water => 8.5,
                        ParticleKind::AirWave => 1.5,
                        _ => 2.0,
                    };
                    for k in 0..3 {
                        let o = pos + dir * (22.0 + k as f32 * 13.0);
                        self.particles.push(ElemParticle::new(caster, kind, o, dir * spd, 8.5, ttl));
                    }
                    self.trim_particles_keep(3);
                    if kind == ParticleKind::AirWave {
                        self.wind.add_impulse(pos + dir * 70.0, dir * 280.0, 125.0);
                    }
                }
            }
            _ => {}
        }

        instant_dmg
    }

    /// Priority FIFO eviction keeping `protect_tail` newest particles intact and avoiding swap_remove chaos!
    fn trim_particles_keep(&mut self, protect_tail: usize) {
        let n = self.particles.len();
        if n <= MAX_PARTICLES {
            return;
        }
        let mut need = n - MAX_PARTICLES;
        let keep_start = n.saturating_sub(protect_tail);
        if keep_start == 0 || n > 512 {
            self.particles.drain(..need.min(n));
            return;
        }
        let mut drop_flags = [false; 512];
        for tier in 0u8..=2u8 {
            if need == 0 {
                break;
            }
            for (i, p) in self.particles[..keep_start].iter().enumerate() {
                if drop_flags[i] {
                    continue;
                }
                let matches_tier = match tier {
                    // Tier 0: oldest un-sustained transient flames, steam, wind, ice
                    0 => {
                        !p.sustained
                            && p.shield_orbit <= 0.0
                            && !matches!(p.kind, ParticleKind::Water | ParticleKind::EarthShard)
                    }
                    // Tier 1: oldest free Water / EarthShards when buffer is choked so new casts always spawn!
                    1 => !p.sustained && p.shield_orbit <= 0.0,
                    // Tier 2: oldest sustained / shield excess
                    _ => true,
                };
                if matches_tier {
                    drop_flags[i] = true;
                    need -= 1;
                    if need == 0 {
                        break;
                    }
                }
            }
        }
        let mut write = 0usize;
        for read in 0..n {
            if drop_flags[read] {
                continue;
            }
            if write != read {
                self.particles.swap(write, read);
            }
            write += 1;
        }
        self.particles.truncate(write);
    }

    /// Evict oldest particles using priority tiers without disturbing freshly appended elements.
    fn trim_particles(&mut self) {
        self.trim_particles_keep(0);
    }

    /// Spawn physical orbiting shield particles around `caster` (capped at `max_orbit` so it's never infinite!).
    fn spawn_orbit_shield(
        &mut self,
        caster: usize,
        kind: ParticleKind,
        count: usize,
        max_orbit: usize,
        radius: f32,
        duration: f32,
    ) {
        let existing = self
            .particles
            .iter()
            .filter(|p| p.owner == caster && p.kind == kind && p.shield_orbit > 0.0)
            .count();
        let to_spawn = max_orbit.saturating_sub(existing).min(count);
        let center = self.benders[caster].pos;
        for k in 0..to_spawn {
            let ang = (existing + k) as f32 * (std::f32::consts::TAU / max_orbit.max(1) as f32);
            let mut p = ElemParticle::new(
                caster,
                kind,
                center + Vec2::new(ang.cos() * 44.0, ang.sin() * 44.0),
                Vec2::ZERO,
                radius,
                duration + 0.6,
            );
            p.shield_orbit = duration;
            p.orbit_angle = ang;
            self.particles.push(p);
        }
        // Refresh duration slightly on existing orbit particles of this kind
        for p in &mut self.particles {
            if p.owner == caster && p.kind == kind && p.shield_orbit > 0.0 {
                p.shield_orbit = p.shield_orbit.max(duration * 0.75);
                p.ttl = p.ttl.max(p.shield_orbit + 0.5);
            }
        }
        self.trim_particles_keep(to_spawn);
    }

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
        if self.benders[caster].avatar_state > 0.0 {
            self.benders[caster].chi = 100.0;
            return true;
        }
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
        self.trim_particles_keep(n);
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
        let shape = self.benders.get(owner).map(|b| b.shape_mode).unwrap_or(0);
        let dir = if base_vel.len_sq() > 1.0 { base_vel.normalized() } else { Vec2::new(1.0, 0.0) };
        let perp = Vec2::new(-dir.y, dir.x);
        for k in 0..count {
            let (p_off, p_vel) = match shape {
                0 => (
                    dir * (k as f32 * 5.0)
                        + Vec2::new(
                            next_f32_range(&mut self.rng_state, -4.0, 4.0),
                            next_f32_range(&mut self.rng_state, -4.0, 4.0),
                        ),
                    base_vel * 1.18
                        + Vec2::new(
                            next_f32_range(&mut self.rng_state, -18.0, 18.0),
                            next_f32_range(&mut self.rng_state, -18.0, 18.0),
                        ),
                ),
                1 => {
                    let frac = if count > 1 { (k as f32 / (count - 1) as f32) - 0.5 } else { 0.0 };
                    (
                        perp * (frac * 84.0),
                        base_vel * 0.65
                            + Vec2::new(
                                next_f32_range(&mut self.rng_state, -16.0, 16.0),
                                next_f32_range(&mut self.rng_state, -16.0, 16.0),
                            ),
                    )
                }
                _ => {
                    let ang = (k as f32 / count.max(1) as f32) * std::f32::consts::TAU;
                    let (sa, ca) = ang.sin_cos();
                    let r_vec = Vec2::new(ca, sa);
                    let tang = Vec2::new(-sa, ca);
                    (r_vec * 28.0, base_vel * 0.72 + tang * 260.0)
                }
            };
            self.particles.push(ElemParticle::new(owner, kind, origin + p_off, p_vel, radius, ttl));
        }
        self.trim_particles_keep(count);
    }

    fn push_particles(&mut self, caster: usize, kinds: &[ParticleKind], origin: Vec2, dir: Vec2, radius: f32, speed: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if kinds.contains(&p.kind) && (p.pos - origin).len_sq() <= r2 {
                p.owner = caster;
                p.shield_orbit = 0.0; // Release from orbit & launch!
                p.sustained = false;
                p.vel = dir * speed + Vec2::new(0.0, -32.0);
            }
        }
    }

    /// Compress gathered regular Fire around `center` into superheated, high-impulse Blue Fire!
    fn compress_fire_to_blue(&mut self, caster: usize, center: Vec2, into_orbit: bool) -> f32 {
        if !self.spend_chi(caster, 4.5) {
            self.benders[caster].fire_compress_charge = 0.72;
            return 0.0;
        }
        self.benders[caster].fire_compress_charge = 0.0;
        let mut converted = 0usize;
        let r2 = 165.0 * 165.0;
        for p in &mut self.particles {
            if p.kind == ParticleKind::Fire && (p.pos - center).len_sq() <= r2 && converted < 14 {
                p.kind = ParticleKind::BlueFire;
                p.owner = caster;
                p.temp = 820.0;
                p.radius = 10.2;
                p.ttl = 3.2;
                p.sustained = true;
                p.pos = center + (p.pos - center) * 0.42;
                if into_orbit {
                    p.shield_orbit = 2.6;
                    p.orbit_angle = converted as f32 * 0.65;
                }
                converted += 1;
            }
        }
        if converted == 0 {
            return 0.0;
        }

        // Physical recoil + thermal shockwave
        let c_pos = self.benders[caster].pos;
        let diff_c = c_pos - center;
        if diff_c.len_sq() > 25.0 {
            self.benders[caster].vel += diff_c.normalized() * 145.0;
        }
        self.wind.add_impulse(center, Vec2::new(0.0, -240.0), 155.0);

        let mut dmg_out = 0.0f32;
        let my_team = self.benders[caster].team;
        let nb = self.benders.len();
        for ti in 0..nb {
            if self.benders[ti].is_alive() && self.benders[ti].team != my_team {
                let d = self.benders[ti].pos - center;
                let dist = d.len();
                if dist < 115.0 {
                    let falloff = (1.0 - dist / 115.0).clamp(0.35, 1.0);
                    let dmg = 11.0 * falloff;
                    self.benders[ti].burn_timer = (self.benders[ti].burn_timer + 1.6).min(3.5);
                    self.deal_damage(caster, ti, dmg, d.normalized() * (240.0 * falloff) + Vec2::new(0.0, -110.0), [68, 210, 255]);
                    dmg_out += dmg;
                }
            }
        }

        // Scorch ground immediately below if close to terrain
        if let Some(sy) = self.terrain_surface_at(center.x) {
            if (sy - center.y).abs() < 95.0 {
                let col = (((center.x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                self.surface_scorch[col] = 1.0;
            }
        }

        if self.visual_fx {
            self.screen_shake = (self.screen_shake + 3.8).min(9.5);
            self.spawn_vfx_burst(center, [72, 216, 255], 12, 250.0);
            self.floating_texts.push(FloatingText {
                pos: center + Vec2::new(0.0, -28.0),
                text: "BLUE FIRE!".to_string(),
                color: [84, 226, 255],
                life: 0.85,
            });
        }
        self.push_sfx(SfxEvent::Explosion);
        dmg_out
    }

    /// True Cursor Magnetism: pulls & orbits matching elements tightly around the `O` cursor!
    fn magnetize_particles(
        &mut self,
        caster: usize,
        kinds: &[ParticleKind],
        target: Vec2,
        radius: f32,
        strength: f32,
        swirl: bool,
    ) {
        let r2 = radius * radius;
        let my_pwr = self.benders[caster].cursor_power;
        let my_cvel = self.benders[caster].cursor_vel;
        let my_shape = self.benders[caster].shape_mode;
        let opp_idx = self.nearest_enemy(caster);
        let opp_cur = self.benders[opp_idx].cursor_pos;
        let opp_pwr = self.benders[opp_idx].cursor_power;
        let opp_active = self.benders[opp_idx].cursor_dir != CursorDir::None;

        for p in &mut self.particles {
            let d2 = (p.pos - target).len_sq();
            if kinds.contains(&p.kind) && d2 <= r2 {
                if p.owner != caster && opp_active {
                    let my_dom = my_pwr / (d2.sqrt() + 40.0);
                    let opp_dom = opp_pwr / ((p.pos - opp_cur).len() + 40.0);
                    if my_dom < opp_dom {
                        continue;
                    }
                }
                p.owner = caster;
                p.shield_orbit = 0.0;
                let to_t = target - p.pos;
                let mut acc = to_t * strength - p.vel * 5.2 + my_cvel * 3.4;
                let grav_cancel = if p.kind == ParticleKind::EarthShard { 1.02 } else { 0.92 };
                acc.y -= GRAVITY * grav_cancel;
                if swirl || my_shape == 2 {
                    let tang = Vec2::new(-to_t.y, to_t.x).normalized() * 340.0;
                    acc += tang;
                }
                p.vel += acc * DT;
            }
        }
    }

    #[inline]
    fn smooth_terrain_range(&mut self, lo: usize, hi: usize) {
        let lo = lo.max(1);
        let hi = hi.min(TERRAIN_COLS - 1);
        for _ in 0..2 {
            for col in lo..hi {
                let d = self.terrain_depth[col];
                let l = self.terrain_depth[col - 1];
                let r = self.terrain_depth[col + 1];
                if d + 20.0 < l && d + 20.0 < r {
                    let target = l.min(r) - 10.0;
                    self.terrain_depth[col] = (d + (target - d) * 0.72).clamp(0.0, MAX_DIG_DEPTH);
                } else {
                    let max_lr = l.max(r);
                    if d > max_lr + 42.0 {
                        let excess = d - (max_lr + 42.0);
                        self.terrain_depth[col - 1] = (l + excess * 0.35).min(MAX_DIG_DEPTH);
                        self.terrain_depth[col + 1] = (r + excess * 0.35).min(MAX_DIG_DEPTH);
                    }
                }
            }
            if lo <= 1 && self.terrain_depth[0] + 24.0 < self.terrain_depth[1] {
                self.terrain_depth[0] = (self.terrain_depth[1] - 12.0).clamp(0.0, MAX_DIG_DEPTH);
            }
            let last = TERRAIN_COLS - 1;
            if hi >= last && self.terrain_depth[last] + 24.0 < self.terrain_depth[last - 1] {
                self.terrain_depth[last] = (self.terrain_depth[last - 1] - 12.0).clamp(0.0, MAX_DIG_DEPTH);
            }
        }
    }

    /// Eliminates isolated jagged single-column spikes/needles so fighters and rigid blocks never snag.
    pub fn smooth_terrain_spikes(&mut self) {
        self.smooth_terrain_range(1, TERRAIN_COLS - 1);
    }

    /// Carves a bowl-shaped terrain crater strictly above bedrock (`MAX_DIG_DEPTH`) when impact `energy >= 1.0`.
    pub fn carve_crater(&mut self, center_x: f32, energy: f32, radius: f32, style: CraterStyle) {
        if energy < 1.0 {
            return;
        }
        let cx = center_x.clamp(STAGE_LEFT + 20.0, STAGE_RIGHT - 20.0);
        let r = radius.clamp(38.0, 200.0);
        let inv_r = 1.0 / r;
        let max_add = (energy * 26.0).clamp(16.0, 62.0);
        let col_lo = (((cx - r - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as isize).clamp(0, (TERRAIN_COLS - 1) as isize) as usize;
        let col_hi = (((cx + r - STAGE_LEFT) * INV_TERRAIN_COL_W).ceil() as isize).clamp(0, (TERRAIN_COLS - 1) as isize) as usize;

        for col in col_lo..=col_hi {
            let wx = STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W;
            let dist = (wx - cx).abs();
            if dist > r {
                continue;
            }
            let norm = dist * inv_r;
            let w = 1.0 - norm * norm;
            self.terrain_depth[col] = (self.terrain_depth[col] + max_add * w).min(MAX_DIG_DEPTH);
            match style {
                CraterStyle::Thermal => {
                    self.surface_scorch[col] = (self.surface_scorch[col] + 0.95 * w).min(1.0);
                    self.crater_glow[col] = (self.crater_glow[col] + 0.95 * w).min(1.0);
                    self.surface_frost[col] *= (1.0 - w).max(0.0);
                    self.surface_wet[col] *= (1.0 - w).max(0.0);
                }
                CraterStyle::Hydraulic => {
                    self.surface_wet[col] = (self.surface_wet[col] + 0.92 * w).min(1.0);
                    self.surface_scorch[col] *= (1.0 - 0.55 * w).max(0.0);
                    self.crater_glow[col] *= (1.0 - 0.85 * w).max(0.0);
                }
                CraterStyle::Kinetic => {
                    self.surface_scorch[col] = (self.surface_scorch[col] + 0.35 * w).min(1.0);
                    self.crater_glow[col] = (self.crater_glow[col] + 0.32 * w).min(1.0);
                }
                CraterStyle::LightningShock => {
                    self.surface_scorch[col] = (self.surface_scorch[col] + 0.95 * w).min(1.0);
                    self.crater_glow[col] = (self.crater_glow[col] + 0.85 * w).min(1.0);
                }
            }
        }
        self.smooth_terrain_range(col_lo, col_hi + 2);

        let surf_y = self.terrain_surface_at(cx).unwrap_or(FLOOR_Y) - 6.0;
        let impact_pos = Vec2::new(cx, surf_y);
        if self.particles.len() + 6 <= MAX_PARTICLES {
            match style {
                CraterStyle::Thermal => {
                    for s in [-1.0f32, 0.0, 1.0] {
                        let mut sh = ElemParticle::new(
                            0,
                            ParticleKind::EarthShard,
                            impact_pos + Vec2::new(s * 10.0, -2.0),
                            Vec2::new(s * 140.0, -230.0),
                            6.8,
                            18.0,
                        );
                        sh.temp = 440.0;
                        self.particles.push(sh);
                    }
                    for s in [-0.7f32, 0.7] {
                        self.particles.push(ElemParticle::new(
                            0,
                            ParticleKind::Fire,
                            impact_pos + Vec2::new(s * 14.0, -4.0),
                            Vec2::new(s * 95.0, -145.0),
                            9.0,
                            1.3,
                        ));
                    }
                }
                CraterStyle::Hydraulic => {
                    for s in [-1.0f32, 1.0] {
                        self.particles.push(ElemParticle::new(
                            0,
                            ParticleKind::Mud,
                            impact_pos + Vec2::new(s * 12.0, -2.0),
                            Vec2::new(s * 135.0, -210.0),
                            7.6,
                            5.0,
                        ));
                        self.particles.push(ElemParticle::new(
                            0,
                            ParticleKind::Water,
                            impact_pos + Vec2::new(s * 8.0, -6.0),
                            Vec2::new(s * 165.0, -250.0),
                            7.8,
                            8.0,
                        ));
                    }
                }
                CraterStyle::Kinetic => {
                    for s in [-1.0f32, 0.0, 1.0] {
                        self.particles.push(ElemParticle::new(
                            0,
                            ParticleKind::EarthShard,
                            impact_pos + Vec2::new(s * 12.0, -4.0),
                            Vec2::new(s * 150.0, -245.0),
                            7.2,
                            18.0,
                        ));
                    }
                }
                CraterStyle::LightningShock => {
                    for s in [-1.0f32, 1.0] {
                        let mut sh = ElemParticle::new(
                            0,
                            ParticleKind::EarthShard,
                            impact_pos + Vec2::new(s * 10.0, -2.0),
                            Vec2::new(s * 135.0, -220.0),
                            6.6,
                            18.0,
                        );
                        sh.temp = 310.0;
                        self.particles.push(sh);
                    }
                }
            }
        }
        if self.visual_fx {
            let vfx_col = match style {
                CraterStyle::Thermal => [255, 168, 52],
                CraterStyle::Hydraulic => [84, 198, 255],
                CraterStyle::Kinetic => [164, 128, 92],
                CraterStyle::LightningShock => [255, 240, 96],
            };
            self.spawn_vfx_burst(impact_pos, vfx_col, 9, 240.0);
        }
    }

    fn cast_solar_beam(&mut self, caster: usize, pos: Vec2, dir: Vec2) -> f32 {
        let mut instant_dmg = 0.0;
        let opp = self.nearest_enemy(caster);
        let mut end_pt = pos + dir * 560.0;
        let to_opp = self.benders[opp].pos - pos;
        let proj = to_opp.dot(dir);
        if proj > 0.0 && proj < 560.0 && (to_opp - dir * proj).len() < 36.0 {
            self.benders[opp].burn_timer = 3.0;
            self.deal_damage(caster, opp, 24.0, dir * 280.0 + Vec2::new(0.0, -90.0), [96, 232, 255]);
            instant_dmg += 24.0;
        }
        // Check terrain intersection along beam ray for glowing thermal crater carving!
        for step in 2..=14 {
            let pt = pos + dir * (step as f32 * 40.0);
            if let Some(sy) = self.terrain_surface_at(pt.x) {
                if pt.y >= sy - 4.0 {
                    end_pt = Vec2::new(pt.x, sy);
                    self.carve_crater(pt.x, 1.55, 86.0, CraterStyle::Thermal);
                    break;
                }
            }
        }
        if self.visual_fx {
            self.solar_beams.push(SolarBeam { start: pos + dir * 18.0, end: end_pt, life: 0.28 });
            self.screen_shake = (self.screen_shake + 4.5).min(10.0);
        }
        self.push_sfx(SfxEvent::Lightning);
        instant_dmg
    }

    #[inline]
    fn can_carve_at(&self, target_x: f32) -> bool {
        let x = target_x.clamp(STAGE_LEFT + 22.0, STAGE_RIGHT - 22.0);
        let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
        self.terrain_depth[col] < MAX_DIG_DEPTH - 6.0
    }

    fn emit_earth_fusion_fx(&mut self, pos: Vec2, radius: f32, is_basalt: bool, shard_count: u16, label: &str) {
        self.push_sfx(SfxEvent::Earth);
        if !self.visual_fx {
            return;
        }
        if self.earth_fusions.len() >= 8 {
            self.earth_fusions.remove(0);
        }
        self.earth_fusions.push(EarthFusionFx {
            pos,
            radius,
            life: 0.42,
            max_life: 0.42,
            is_basalt,
            shard_count,
        });
        let burst_col = if is_basalt { [120, 148, 188] } else { [214, 174, 108] };
        self.spawn_vfx_burst(pos, burst_col, (6 + shard_count as usize).min(16), 185.0);
        self.screen_shake = (self.screen_shake + 2.4 + (shard_count as f32 * 0.22)).min(9.5);
        self.floating_texts.push(FloatingText {
            pos: pos + Vec2::new(0.0, -34.0),
            text: label.to_string(),
            color: if is_basalt { [164, 210, 255] } else { [232, 194, 118] },
            life: 0.85,
        });
    }

    /// Merges a dense cluster of `EarthShard`s gathered around `cursor` into a single `EarthBlock`
    /// whose dimensions and HP scale proportionally with the collected shard mass (zero mass duplication).
    fn try_assemble_earth_shards(&mut self, caster: usize, cursor: Vec2, is_overdrive: bool) -> bool {
        const MAX_FUSE_SHARDS: usize = 32;
        let mut cluster = [0usize; MAX_FUSE_SHARDS];
        let mut n_cl = 0usize;

        if is_overdrive {
            let r2 = 115.0 * 115.0;
            for (pi, p) in self.particles.iter().enumerate() {
                if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - cursor).len_sq() < r2 {
                    cluster[n_cl] = pi;
                    n_cl += 1;
                    if n_cl == MAX_FUSE_SHARDS {
                        break;
                    }
                }
            }
            if n_cl < 6 {
                return false;
            }
        } else {
            let core_r2 = 58.0 * 58.0;
            let inflow_r2 = 128.0 * 128.0;
            let mut core_cnt = 0usize;
            let mut core_sum = Vec2::ZERO;
            let mut inflow_cnt = 0usize;
            for p in &self.particles {
                if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 {
                    let to_c = cursor - p.pos;
                    let d2 = to_c.len_sq();
                    if d2 < core_r2 {
                        core_cnt += 1;
                        core_sum += p.pos;
                    } else if d2 < inflow_r2 && to_c.dot(p.vel) > 35.0 * d2.sqrt() {
                        inflow_cnt += 1;
                    }
                }
            }
            if core_cnt < 5 || (inflow_cnt > 0 && core_cnt < 12) {
                return false;
            }
            let centroid = core_sum * (1.0 / core_cnt as f32);
            let gather_r2 = 78.0 * 78.0;
            let tight_r2 = 50.0 * 50.0;
            let mut tight_cnt = 0usize;
            for (pi, p) in self.particles.iter().enumerate() {
                if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 {
                    let d2 = (p.pos - centroid).len_sq();
                    if d2 <= gather_r2 {
                        if d2 <= tight_r2 {
                            tight_cnt += 1;
                        }
                        cluster[n_cl] = pi;
                        n_cl += 1;
                        if n_cl == MAX_FUSE_SHARDS {
                            break;
                        }
                    }
                }
            }
            if n_cl < 5 || tight_cnt < 4 {
                return false;
            }
        }

        let cost = if is_overdrive { 3.5 } else { 2.5 };
        if !self.spend_chi(caster, cost) {
            return false;
        }

        let mut total_mass = 0.0f32;
        let mut pos_sum = Vec2::ZERO;
        let mut vel_sum = Vec2::ZERO;
        let mut heat_sum = 0.0f32;
        for &pi in &cluster[..n_cl] {
            let p = &self.particles[pi];
            let m_i = (p.radius / 7.8).powi(2).clamp(0.65, 1.55);
            total_mass += m_i;
            pos_sum += p.pos * m_i;
            vel_sum += p.vel * m_i;
            heat_sum += ((p.temp - 25.0) / 500.0).clamp(0.0, 1.0) * m_i;
        }
        for &pi in cluster[..n_cl].iter().rev() {
            self.particles.swap_remove(pi);
        }

        let is_basalt = is_overdrive;
        let area = (total_mass * 490.0).clamp(1800.0, 10200.0);
        let w = (area * 1.08).sqrt().clamp(44.0, 102.0);
        let h = (area / w).clamp(40.0, 94.0);
        let hp_per_unit = if is_basalt { 82.0 } else { 48.0 };
        let max_cap = if is_basalt { 960.0 } else { 780.0 };
        let hp = (total_mass * hp_per_unit).clamp(190.0, max_cap);

        let inv_m = 1.0 / total_mass.max(1e-3);
        let mut mid_pos = pos_sum * inv_m;
        if let Some(sy) = self.terrain_surface_at(mid_pos.x) {
            mid_pos.y = mid_pos.y.min(sy - h * 0.5 - 1.0);
        }
        let avg_vel = vel_sum * inv_m;
        let blk_vel = Vec2::new(avg_vel.x * 0.65, (avg_vel.y * 0.45 - 35.0).clamp(-160.0, 40.0));
        let mut blk = EarthBlock::new(caster, mid_pos, blk_vel, w, h, hp, false, is_basalt);
        blk.heat = (heat_sum * inv_m).clamp(0.0, 0.75);
        self.blocks.push(blk);
        if self.blocks.len() > MAX_EARTH_BLOCKS {
            self.blocks.remove(0);
        }

        self.benders[caster].cursor_dir = CursorDir::Pull;
        self.benders[caster].earth_sustain_active = true;
        self.benders[caster].earth_sustain_pos = mid_pos;
        self.benders[caster].earth_sustain_radius = w.max(h) * 0.85;
        self.benders[caster].earth_cluster_count = n_cl as u16;
        let label = if is_basalt {
            "BASALT FUSION!"
        } else if n_cl >= 9 {
            "MEGA BOULDER!"
        } else {
            "EARTH FORGE!"
        };
        self.emit_earth_fusion_fx(mid_pos, w.max(h) * 0.95, is_basalt, n_cl as u16, label);
        true
    }

    /// Welds pulled `EarthShard`s directly onto a held non-ice `EarthBlock` near `cursor`,
    /// growing its dimensions and HP proportionally without duplicating shard mass.
    fn try_accrete_shards_to_block(&mut self, caster: usize, cursor: Vec2) -> bool {
        const MAX_ACCRETE: usize = 24;
        let mut best_bi = None;
        let mut best_d2 = 115.0 * 115.0;
        for (bi, blk) in self.blocks.iter().enumerate() {
            if blk.is_ice || blk.w * blk.h >= 102.0 * 94.0 - 40.0 {
                continue;
            }
            let d2 = (blk.pos - cursor).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_bi = Some(bi);
            }
        }
        let Some(bi) = best_bi else {
            return false;
        };

        let blk_pos = self.blocks[bi].pos;
        let grab_r = self.blocks[bi].w.max(self.blocks[bi].h) * 0.55 + 24.0;
        let grab_r2 = grab_r * grab_r;
        let mut hits = [0usize; MAX_ACCRETE];
        let mut n_hits = 0usize;
        for (pi, p) in self.particles.iter().enumerate() {
            if p.kind == ParticleKind::EarthShard
                && p.shield_orbit <= 0.0
                && (p.pos - blk_pos).len_sq() <= grab_r2
            {
                hits[n_hits] = pi;
                n_hits += 1;
                if n_hits == MAX_ACCRETE {
                    break;
                }
            }
        }
        if n_hits == 0 {
            return false;
        }

        let mut added_mass = 0.0f32;
        let mut heat_sum = 0.0f32;
        for &pi in &hits[..n_hits] {
            let p = &self.particles[pi];
            let m_i = (p.radius / 7.8).powi(2).clamp(0.65, 1.55);
            added_mass += m_i;
            heat_sum += ((p.temp - 25.0) / 500.0).clamp(0.0, 1.0) * m_i;
        }
        for &pi in hits[..n_hits].iter().rev() {
            self.particles.swap_remove(pi);
        }

        let is_basalt = self.blocks[bi].is_basalt;
        let hp_per_unit = if is_basalt { 82.0 } else { 48.0 };
        let max_cap = if is_basalt { 960.0 } else { 780.0 };
        let hp_gain = added_mass * hp_per_unit;
        let new_area = (self.blocks[bi].w * self.blocks[bi].h + added_mass * 490.0).min(102.0 * 94.0);
        let new_w = (new_area * 1.08).sqrt().clamp(44.0, 102.0);
        let new_h = (new_area / new_w).clamp(40.0, 94.0);
        let mut new_pos = self.blocks[bi].pos;
        if let Some(sy) = self.terrain_surface_at(new_pos.x) {
            new_pos.y = new_pos.y.min(sy - new_h * 0.5);
        }

        {
            let blk = &mut self.blocks[bi];
            blk.owner = caster;
            blk.pos = new_pos;
            blk.w = new_w;
            blk.h = new_h;
            blk.max_hp = (blk.max_hp + hp_gain).min(max_cap);
            blk.hp = (blk.hp + hp_gain).min(blk.max_hp);
            blk.heat = (blk.heat + (heat_sum / added_mass.max(1e-3)) * 0.25).clamp(0.0, 0.85);
            blk.ttl = blk.ttl.max(14.0);
        }
        if n_hits >= 2 {
            self.emit_earth_fusion_fx(new_pos, new_w.max(new_h) * 0.90, is_basalt, n_hits as u16, "EARTH MERGE!");
        } else {
            self.spawn_vfx_burst(new_pos, [214, 174, 108], 4, 130.0);
            self.push_sfx(SfxEvent::Earth);
        }
        true
    }

    pub fn carve_earth_block(&mut self, owner: usize, target_x: f32, w: f32, h: f32, dig_depth: f32, vel: Vec2) -> bool {
        let x = target_x.clamp(STAGE_LEFT + 22.0, STAGE_RIGHT - 22.0);
        let col = (((x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
        if self.terrain_depth[col] >= MAX_DIG_DEPTH - 6.0 {
            return false;
        }
        let spawn_y = FLOOR_Y + self.terrain_depth[col] - h * 0.5 - 4.0;
        self.terrain_depth[col] = (self.terrain_depth[col] + dig_depth).min(MAX_DIG_DEPTH);
        self.smooth_terrain_range(col.saturating_sub(2), col + 3);
        let max_hp = (w * h * 0.095).clamp(75.0, 480.0);
        let bpos = Vec2::new(STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W, spawn_y);

        self.blocks.push(EarthBlock {
            owner,
            pos: bpos,
            vel,
            w,
            h,
            angle: 0.0,
            ang_vel: vel.x * 0.005,
            hp: max_hp,
            max_hp,
            heat: 0.0,
            ttl: 14.0,
            is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
        });
        if self.blocks.len() > MAX_EARTH_BLOCKS {
            self.blocks.remove(0);
        }
        self.spawn_vfx_burst(bpos + Vec2::new(0.0, h * 0.4), [122, 92, 64], 5, 130.0);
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

    /// Cleave a large `EarthBlock` cleanly into two equal-area rotating halves along a fault line.
    pub fn cleave_earth_block(&mut self, caster: usize, block_idx: usize, cut_axis: Vec2) -> bool {
        if block_idx >= self.blocks.len() || self.blocks.len() >= MAX_EARTH_BLOCKS {
            return false;
        }
        let b = &self.blocks[block_idx];
        if b.w.max(b.h) < 34.0 {
            return false;
        }
        let b = self.blocks.remove(block_idx);
        let (sa, ca) = b.angle.sin_cos();
        let cut_local_x = cut_axis.x * ca + cut_axis.y * sa;
        let cut_local_y = -cut_axis.x * sa + cut_axis.y * ca;
        let split_width = if b.w >= 36.0 && (cut_local_y.abs() >= cut_local_x.abs() || b.h < 34.0) {
            true
        } else {
            b.w >= b.h
        };
        let (hw, hh, loc_n) = if split_width {
            (b.w * 0.5, b.h, Vec2::new(1.0, 0.0))
        } else {
            (b.w, b.h * 0.5, Vec2::new(0.0, 1.0))
        };
        let world_n = Vec2::new(loc_n.x * ca - loc_n.y * sa, loc_n.x * sa + loc_n.y * ca).normalized();
        let offset_d = if split_width { hw * 0.58 } else { hh * 0.58 };
        let half_hp = (b.hp * 0.54).max(32.0);
        let half_max_hp = (b.max_hp * 0.54).max(32.0);

        for s in [-1.0f32, 1.0] {
            let mut half = EarthBlock {
                owner: caster,
                pos: b.pos + world_n * (s * offset_d),
                vel: b.vel + world_n * (s * 195.0) + Vec2::new(0.0, -55.0),
                w: hw,
                h: hh,
                angle: b.angle,
                ang_vel: b.ang_vel + s * 3.0,
                hp: half_hp,
                max_hp: half_max_hp,
                heat: b.heat,
                ttl: b.ttl.max(8.0),
                is_ice: b.is_ice,
                wet: b.wet,
                is_obsidian: b.is_obsidian,
                is_basalt: b.is_basalt,
            };
            half.vel.x = half.vel.x.clamp(-880.0, 880.0);
            self.blocks.push(half);
        }
        let shard_kind = if b.is_ice { ParticleKind::IceShard } else { ParticleKind::EarthShard };
        for k in 0..4 {
            let dir_s = if (k % 2) == 0 { 1.0 } else { -1.0 };
            let perp_s = Vec2::new(-world_n.y, world_n.x) * ((k as f32 - 1.5) * 90.0);
            self.particles.push(ElemParticle::new(
                caster,
                shard_kind,
                b.pos + world_n * (dir_s * 6.0),
                b.vel * 0.5 + world_n * (dir_s * 160.0) + perp_s + Vec2::new(0.0, -80.0),
                6.8,
                if b.is_ice { 4.0 } else { 9999.0 },
            ));
        }
        self.trim_particles_keep(4);
        if self.visual_fx {
            let burst_col = if b.is_ice { [175, 238, 255] } else { [184, 148, 106] };
            self.spawn_vfx_burst(b.pos, burst_col, 10, 220.0);
            self.floating_texts.push(FloatingText {
                pos: b.pos + Vec2::new(0.0, -32.0),
                text: "CLEAVE!".to_string(),
                color: [255, 224, 130],
                life: 0.72,
            });
        }
        self.push_sfx(SfxEvent::Earth);
        true
    }

    /// Erupts a tall piercing stone spire out of the floor at `target_x`, launching & interrupting foes.
    pub fn trigger_seismic_spike(&mut self, caster: usize, target_x: f32) -> f32 {
        if self.benders[caster].seismic_spike_cd > 0.0 || !self.spend_chi(caster, 3.6) {
            return 0.0;
        }
        self.benders[caster].seismic_spike_cd = 0.85;
        self.benders[caster].cursor_dir = CursorDir::Push;
        let sx = target_x.clamp(STAGE_LEFT + 28.0, STAGE_RIGHT - 28.0);
        let sy = self.terrain_surface_at(sx).unwrap_or(FLOOR_Y);
        self.carve_earth_block(caster, sx, 32.0, 108.0, 56.0, Vec2::new(0.0, -490.0));
        let mut dmg_out = 0.0f32;
        let my_team = self.benders[caster].team;
        let nb = self.benders.len();
        for ti in 0..nb {
            if self.benders[ti].is_alive() && self.benders[ti].team != my_team {
                if (self.benders[ti].pos.x - sx).abs() < 64.0 && self.benders[ti].foot_y() >= sy - 115.0 {
                    self.benders[ti].fire_sustain_active = false;
                    self.benders[ti].air_sustain_active = false;
                    self.benders[ti].on_ground = false;
                    self.deal_damage(caster, ti, 11.0, Vec2::new((self.benders[ti].pos.x - sx).signum() * 115.0, -410.0), [196, 158, 114]);
                    dmg_out += 11.0;
                }
            }
        }
        if self.visual_fx {
            self.screen_shake = (self.screen_shake + 4.5).min(9.5);
            self.spawn_vfx_burst(Vec2::new(sx, sy - 12.0), [168, 134, 92], 12, 260.0);
            self.floating_texts.push(FloatingText {
                pos: Vec2::new(sx, sy - 58.0),
                text: "SEISMIC SPIKE!".to_string(),
                color: [224, 186, 128],
                life: 0.78,
            });
        }
        self.push_sfx(SfxEvent::Earth);
        dmg_out
    }

    /// Sends a surface deformation shockwave along the arena floor knocking grounded foes & breaking low Ice/Water.
    pub fn trigger_ground_shockwave(&mut self, caster: usize, center_x: f32, strength: f32) -> f32 {
        let s = strength.clamp(0.75, 1.55);
        let cx = center_x.clamp(STAGE_LEFT + 24.0, STAGE_RIGHT - 24.0);
        let r = 175.0 * s;
        let inv_r = 1.0 / r;
        let col_lo = (((cx - r - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as isize).clamp(0, (TERRAIN_COLS - 1) as isize) as usize;
        let col_hi = (((cx + r - STAGE_LEFT) * INV_TERRAIN_COL_W).ceil() as isize).clamp(0, (TERRAIN_COLS - 1) as isize) as usize;
        for col in col_lo..=col_hi {
            let wx = STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W;
            let dist = (wx - cx).abs();
            if dist < r {
                let w = 1.0 - dist * inv_r;
                self.terrain_depth[col] = (self.terrain_depth[col] * (1.0 - 0.35 * w) + 12.0 * s * w).min(MAX_DIG_DEPTH);
            }
        }
        self.smooth_terrain_range(col_lo, col_hi + 2);
        let surf_c = self.terrain_surface_at(cx).unwrap_or(FLOOR_Y);
        for p in &mut self.particles {
            let dx = p.pos.x - cx;
            if dx.abs() < r && p.shield_orbit <= 0.0 {
                let p_surf = if p.pos.x >= STAGE_LEFT && p.pos.x <= STAGE_RIGHT {
                    let col = (((p.pos.x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                    FLOOR_Y + self.terrain_depth[col].min(MAX_DIG_DEPTH)
                } else {
                    FLOOR_Y
                };
                if p.pos.y < p_surf - 65.0 {
                    continue;
                }
                let push_x = if dx.abs() < 8.0 { 1.0 } else { dx.signum() };
                match p.kind {
                    ParticleKind::Water => {
                        p.vel = Vec2::new(push_x * 260.0 * s, -220.0 * s);
                    }
                    ParticleKind::Ice | ParticleKind::IceShard => {
                        p.stress += 0.65 * s;
                        p.vel = Vec2::new(push_x * 210.0 * s, -230.0 * s);
                    }
                    _ => {}
                }
            }
        }
        let mut dmg_out = 0.0f32;
        let my_team = self.benders[caster].team;
        let nb = self.benders.len();
        for ti in 0..nb {
            if self.benders[ti].is_alive() && self.benders[ti].team != my_team {
                let dx = self.benders[ti].pos.x - cx;
                let t_surf = self.terrain_surface_at(self.benders[ti].pos.x).unwrap_or(FLOOR_Y);
                if dx.abs() < 230.0 * s && self.benders[ti].foot_y() >= t_surf - 90.0 {
                    let falloff = (1.0 - dx.abs() / (240.0 * s)).clamp(0.45, 1.0);
                    let dmg = 9.0 * s * falloff;
                    self.benders[ti].on_ground = false;
                    self.deal_damage(caster, ti, dmg, Vec2::new(dx.signum() * 145.0 * s, -320.0 * s), [176, 138, 96]);
                    dmg_out += dmg;
                }
            }
        }
        if self.visual_fx {
            self.screen_shake = (self.screen_shake + 5.2 * s).min(11.0);
            self.spawn_vfx_burst(Vec2::new(cx, surf_c - 6.0), [168, 134, 92], 12, 240.0);
            self.floating_texts.push(FloatingText {
                pos: Vec2::new(cx, surf_c - 44.0),
                text: "SHOCKWAVE!".to_string(),
                color: [228, 194, 136],
                life: 0.72,
            });
        }
        self.push_sfx(SfxEvent::Earth);
        dmg_out
    }

    fn cast_lightning(&mut self, caster: usize, origin: Vec2, dir: Vec2) -> f32 {
        let mut pts = if self.visual_fx { Vec::with_capacity(9) } else { Vec::new() };
        let mut cur = origin + dir * 20.0;
        if self.visual_fx {
            pts.push(cur);
        }

        self.push_sfx(SfxEvent::Lightning);
        let opp = self.nearest_enemy(caster);
        let opp_pos = self.benders[opp].pos;
        let mut hit_opp = false;
        let mut hit_water = false;
        let mut steam_hits = 0u32;
        let mut steam_sum = Vec2::ZERO;
        let perp = Vec2::new(-dir.y, dir.x);

        let mut hit_floor_x: Option<f32> = None;
        for step in 1..=8 {
            let jag = if step == 8 { 0.0 } else { next_f32_range(&mut self.rng_state, -20.0, 20.0) };
            cur = origin + dir * (step as f32 * 54.0) + perp * jag;
            if let Some(sy) = self.terrain_surface_at(cur.x) {
                if cur.y >= sy - 4.0 {
                    cur.y = sy - 2.0;
                    if self.visual_fx {
                        pts.push(cur);
                    }
                    hit_floor_x = Some(cur.x);
                    break;
                }
            }
            if self.visual_fx {
                pts.push(cur);
            }

            if (cur - opp_pos).len_sq() < 44.0 * 44.0 {
                hit_opp = true;
            }
            for p in &mut self.particles {
                if p.kind == ParticleKind::Water && (p.pos - cur).len_sq() < 54.0 * 54.0 {
                    p.electrified = 0.7;
                    hit_water = true;
                } else if p.kind == ParticleKind::Steam && p.electrified <= 0.0 && (p.pos - cur).len_sq() < 95.0 * 95.0 {
                    p.electrified = 3.0;
                    steam_hits += 1;
                    steam_sum += p.pos;
                }
            }
        }
        if let Some(fx) = hit_floor_x {
            self.carve_crater(fx, 1.15, 72.0, CraterStyle::LightningShock);
        }
        if steam_hits >= 3 {
            let center = steam_sum * (1.0 / steam_hits as f32);
            self.storm_clouds.push(StormCloud {
                owner: caster,
                pos: center,
                radius: 135.0,
                ttl: 7.5,
                strike_cd: 1.1,
            });
            if self.storm_clouds.len() > 3 {
                self.storm_clouds.remove(0);
            }
            if self.visual_fx {
                self.floating_texts.push(FloatingText {
                    pos: center + Vec2::new(0.0, -36.0),
                    text: "STORM CLOUD!".to_string(),
                    color: [168, 224, 255],
                    life: 0.9,
                });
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
            self.screen_shake = (self.screen_shake + 4.5).min(10.0);
            self.spawn_vfx_burst(cur, [255, 240, 96], 8, 220.0);
        }

        if hit_opp {
            // Lightning Redirection (Parry)! Firebender or Avatar actively pulling/channeling redirects the bolt back!
            let can_redirect = matches!(self.benders[opp].element, Element::Fire | Element::Avatar)
                && self.benders[opp].cursor_dir == CursorDir::Pull;
            if can_redirect {
                let back_dir = (self.benders[caster].pos - opp_pos).normalized();
                self.deal_damage(opp, caster, 22.0, back_dir * 240.0 + Vec2::new(0.0, -120.0), [96, 238, 255]);
                if self.visual_fx {
                    self.bolts.push(LightningBolt {
                        points: vec![opp_pos, (opp_pos + self.benders[caster].pos) * 0.5 + Vec2::new(0.0, -24.0), self.benders[caster].pos],
                        life: 0.32,
                    });
                    self.floating_texts.push(FloatingText {
                        pos: opp_pos + Vec2::new(0.0, -44.0),
                        text: "REDIRECT!".to_string(),
                        color: [96, 240, 255],
                        life: 0.9,
                    });
                }
                return 0.0;
            }
            let armor_shock = self.benders[opp].crystal_armor > 0.0;
            let is_wet = self.benders[opp].wet_timer > 0.0;
            let mut dmg = if hit_water { 32.0 } else { 21.0 };
            if is_wet {
                dmg *= 1.50;
                if self.visual_fx {
                    self.floating_texts.push(FloatingText {
                        pos: opp_pos + Vec2::new(0.0, -58.0),
                        text: "SOAKED SHOCK!".to_string(),
                        color: [96, 224, 255],
                        life: 0.85,
                    });
                }
            }
            if armor_shock {
                dmg *= 1.65; // Metal/Crystal armor conducts lightning!
                if self.visual_fx {
                    self.floating_texts.push(FloatingText {
                        pos: opp_pos + Vec2::new(0.0, -46.0),
                        text: "CONDUCTED!".to_string(),
                        color: [255, 240, 88],
                        life: 0.85,
                    });
                }
            }
            self.deal_damage(caster, opp, dmg, dir * 210.0 + Vec2::new(0.0, -110.0), [255, 235, 59]);
            dmg
        } else {
            0.0
        }
    }

    fn deflect_nearby_elements(&mut self, caster: usize, origin: Vec2, dir: Vec2, radius: f32, strength: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if !matches!(p.kind, ParticleKind::Steam | ParticleKind::AirWave)
                && (p.pos - origin).len_sq() <= r2
            {
                p.vel = p.vel * 0.35 + dir * (strength * 0.95);
                p.shield_orbit = 0.0;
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

    fn update_mines_and_mist(&mut self, rewards: &mut [f32; 2]) {
        // Decay mist clouds & solar beams
        for m in &mut self.mist_clouds { m.ttl -= DT; }
        self.mist_clouds.retain(|m| m.ttl > 0.0);

        let mut strikes = [(0usize, Vec2::ZERO, 0usize); 4];
        let mut n_strikes = 0usize;
        for sc in &mut self.storm_clouds {
            sc.ttl -= DT;
            sc.strike_cd -= DT;
            sc.pos += self.wind.sample(sc.pos) * (0.25 * DT);
            if sc.strike_cd <= 0.0 {
                sc.strike_cd = 1.65;
                let mut best: Option<(f32, usize)> = None;
                for (bi, b) in self.benders.iter().enumerate() {
                    if !b.is_alive() { continue; }
                    let dx = (b.pos.x - sc.pos.x).abs();
                    if dx < sc.radius * 1.65 && b.pos.y > sc.pos.y - 40.0 {
                        let priority = dx - if b.wet_timer > 0.0 || b.crystal_armor > 0.0 { 110.0 } else { 0.0 };
                        if best.map(|(bd, _)| priority < bd).unwrap_or(true) {
                            best = Some((priority, bi));
                        }
                    }
                }
                if let Some((_, target)) = best {
                    if n_strikes < strikes.len() {
                        strikes[n_strikes] = (sc.owner, sc.pos, target);
                        n_strikes += 1;
                    }
                }
            }
        }
        for &(owner, sc_pos, target) in &strikes[..n_strikes] {
            let tpos = self.benders[target].pos;
            let mult = if self.benders[target].wet_timer > 0.0 || self.benders[target].crystal_armor > 0.0 { 1.45 } else { 1.0 };
            let dmg = 14.0 * mult;
            self.deal_damage(owner, target, dmg, Vec2::new(0.0, 140.0), [255, 240, 96]);
            if owner < 2 && target != owner { rewards[owner] += dmg * 0.08; }
            if target < 2 { rewards[target] -= dmg * 0.06; }
            if tpos.y > FLOOR_Y - 110.0 {
                self.carve_crater(tpos.x, 1.10, 68.0, CraterStyle::LightningShock);
            }
            if self.visual_fx {
                let mid = (sc_pos + tpos) * 0.5 + Vec2::new(18.0, 0.0);
                self.bolts.push(LightningBolt { points: vec![sc_pos, mid, tpos], life: 0.28 });
                self.floating_texts.push(FloatingText {
                    pos: tpos + Vec2::new(0.0, -48.0),
                    text: "STORM STRIKE!".to_string(),
                    color: [255, 244, 110],
                    life: 0.8,
                });
                self.push_sfx(SfxEvent::Lightning);
            }
        }
        self.storm_clouds.retain(|s| s.ttl > 0.0);
        for sb in &mut self.solar_beams { sb.life -= DT; }
        self.solar_beams.retain(|sb| sb.life > 0.0);

        // Proximity Fire Mines detonate when an enemy comes within 72px!
        let mut detonated = [(0usize, Vec2::ZERO); 6];
        let mut n_det = 0usize;
        for mine in &mut self.fire_mines {
            mine.ttl -= DT;
            let owner_team = self.benders[mine.owner].team;
            let triggered = self.benders.iter().any(|b| {
                b.is_alive() && b.team != owner_team && (b.pos - mine.pos).len_sq() < 74.0 * 74.0
            });
            if triggered {
                mine.ttl = 0.0;
                if n_det < detonated.len() {
                    detonated[n_det] = (mine.owner, mine.pos);
                    n_det += 1;
                }
            }
        }
        self.fire_mines.retain(|m| m.ttl > 0.0);

        for &(owner, pos) in &detonated[..n_det] {
            let owner_team = self.benders[owner].team;
            for ti in 0..self.benders.len() {
                if self.benders[ti].is_alive() && self.benders[ti].team != owner_team {
                    let d = self.benders[ti].pos - pos;
                    if d.len_sq() < 120.0 * 120.0 {
                        self.benders[ti].burn_timer = (self.benders[ti].burn_timer + 2.0).min(3.2);
                        self.deal_damage(owner, ti, 15.0, d.normalized() * 310.0 + Vec2::new(0.0, -140.0), [255, 130, 32]);
                        if owner < 2 { rewards[owner] += 1.5; }
                        if ti < 2 { rewards[ti] -= 1.0; }
                    }
                }
            }
            self.spawn_particle_cluster(owner, ParticleKind::Fire, pos, Vec2::new(0.0, -90.0), 6, 9.5, 1.2);
            if pos.y > FLOOR_Y - 120.0 {
                self.carve_crater(pos.x, 1.35, 90.0, CraterStyle::Thermal);
            }
            self.spawn_vfx_burst(pos, [255, 150, 36], 10, 260.0);
            self.push_sfx(SfxEvent::Explosion);
        }
    }

    fn update_vortices(&mut self) {
        for v in &mut self.vortices {
            v.ttl -= DT;
            let sign = if v.pull { 1.0 } else { -1.0 };
            let swirl_dir = if v.pull { Vec2::new(0.0, -110.0) } else { Vec2::new(0.0, -160.0) };
            self.wind.add_impulse(v.pos, swirl_dir, v.radius);

            let v_team = self.benders[v.owner].team;
            for b in &mut self.benders {
                if b.team == v_team || !b.is_alive() {
                    continue;
                }
                let diff = v.pos - b.pos;
                let dist = diff.len();
                if dist < v.radius && dist > 4.0 {
                    let n = diff.normalized();
                    let kb_scale = b.element.knockback_scale();
                    let tang = Vec2::new(-n.y, n.x) * 140.0;
                    b.vel += (n * (340.0 * sign) + tang + Vec2::new(0.0, -120.0)) * (DT * kb_scale);
                    if v.on_fire {
                        // Fire Tornado burns & chars enemies caught inside!
                        b.burn_timer = (b.burn_timer + 1.2 * DT).min(3.0);
                        b.hp = (b.hp - 5.5 * DT).max(0.0);
                    }
                }
            }
            for p in &mut self.particles {
                let d = v.pos - p.pos;
                let l = d.len();
                if l < v.radius && l > 2.0 {
                    if matches!(p.kind, ParticleKind::Fire | ParticleKind::BlueFire) {
                        v.on_fire = true;
                    }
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
        if len == 0 {
            return;
        }
        SIM_SCRATCH.with(|cell| {
            let mut sc_ref = cell.borrow_mut();
            let SimScratch {
                cell_cnt,
                cell_off,
                cell_cur,
                soa_px,
                soa_py,
                soa_vx,
                soa_vy,
                soa_dens,
                soa_rad,
                soa_orig,
                soa_meta,
                part_alive,
                water_tmp,
                air_tmp,
                shard_tmp,
                pass_c_tmp,
                ice_shard_spawn,
                ..
            } = &mut *sc_ref;

            part_alive.clear();
            part_alive.resize(len, true);
            ice_shard_spawn.clear();

            #[inline(always)]
            fn pos_to_cell(x: f32, y: f32) -> (usize, usize, usize) {
                let cx = ((x * (1.0 / GRID_CELL)).floor() as isize).clamp(0, (GRID_W - 1) as isize) as usize;
                let cy = ((y * (1.0 / GRID_CELL)).floor() as isize).clamp(0, (GRID_H - 1) as isize) as usize;
                (cx, cy, cy * GRID_W + cx)
            }

            #[inline(always)]
            fn sustain_swirl_vel(pos: Vec2, center: Vec2, cur_vel: Vec2, target_r: f32, spring_k: f32, swirl: f32) -> Vec2 {
                let to_c = center - pos;
                let dist = to_c.len().max(0.5);
                let n_in = to_c * (1.0 / dist);
                let tang = Vec2::new(-n_in.y, n_in.x);
                let rad_err = dist - target_r;
                cur_vel * 0.82 + n_in * (rad_err * spring_k) + tang * swirl
            }

            #[inline(always)]
            fn pick_sustain_field(
                p_pos: Vec2,
                nb: usize,
                active: &[bool; 4],
                fpos: &[Vec2; 4],
                fr2: &[f32; 4],
                pwr: &[f32; 4],
                counts: &[u16; 4],
            ) -> Option<usize> {
                let mut best_dom = -1.0f32;
                let mut best_bi = None;
                for bi in 0..nb {
                    if active[bi] && counts[bi] < MAX_SUSTAINED_PER_BENDER {
                        let d2 = (p_pos - fpos[bi]).len_sq();
                        if d2 <= fr2[bi] {
                            let dom = pwr[bi] / (d2.sqrt() + 35.0);
                            if dom > best_dom {
                                best_dom = dom;
                                best_bi = Some(bi);
                            }
                        }
                    }
                }
                best_bi
            }

            #[inline]
            fn build_csr_masked(
                items: &[(u16, u16)],
                cell_cnt: &mut [u16],
                cell_off: &mut [u16],
                cell_cur: &mut [u16],
            ) -> [u64; GRID_H] {
                cell_cnt.fill(0);
                let mut row_mask = [0u64; GRID_H];
                for &(_, cell) in items {
                    let c = cell as usize;
                    cell_cnt[c] += 1;
                    let cy = c / GRID_W;
                    let cx = c - cy * GRID_W;
                    row_mask[cy] |= 1u64 << cx;
                }
                let mut sum = 0u16;
                for c in 0..GRID_CELLS {
                    cell_off[c] = sum;
                    cell_cur[c] = sum;
                    sum += cell_cnt[c];
                }
                cell_off[GRID_CELLS] = sum;
                row_mask
            }

            #[inline(always)]
            fn pack_meta(p: &ElemParticle) -> u8 {
                if p.shield_orbit > 0.0 {
                    1 << 6
                } else {
                    let base = match p.kind {
                        ParticleKind::Water => 1 << 0,
                        ParticleKind::Ice | ParticleKind::IceShard => 1 << 1,
                        ParticleKind::EarthShard => 1 << 2,
                        ParticleKind::Fire => 1 << 3,
                        ParticleKind::BlueFire => 1 << 7,
                        ParticleKind::AirWave => 1 << 4,
                        ParticleKind::Mud => 1 << 5,
                        ParticleKind::Steam => 0,
                    };
                    if p.sustained { base | (1 << 6) } else { base }
                }
            }

            #[inline(always)]
            fn compat_mask(kind: ParticleKind, is_shield: bool) -> u8 {
                if is_shield {
                    0b1011_1111
                } else {
                    match kind {
                        ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard => (1 << 7) | (1 << 6) | (1 << 4) | (1 << 3) | (1 << 2),
                        ParticleKind::EarthShard => (1 << 7) | (1 << 6) | (1 << 4) | (1 << 3) | (1 << 1) | (1 << 0),
                        ParticleKind::Fire => (1 << 7) | (1 << 6) | (1 << 4) | (1 << 2) | (1 << 1) | (1 << 0),
                        ParticleKind::BlueFire => (1 << 6) | (1 << 4) | (1 << 3) | (1 << 2) | (1 << 1) | (1 << 0),
                        ParticleKind::AirWave => (1 << 7) | (1 << 6) | (1 << 3) | (1 << 2) | (1 << 1) | (1 << 0),
                        ParticleKind::Mud => 1 << 6,
                        ParticleKind::Steam => 0,
                    }
                }
            }

            // --- PASS A: Collect non-shield SPH/Shard indices & cells in one scan ---
            water_tmp.clear();
            air_tmp.clear();
            shard_tmp.clear();

            for (i, p) in self.particles.iter().enumerate() {
                if p.shield_orbit > 0.0 {
                    continue;
                }
                match p.kind {
                    ParticleKind::Water => {
                        let (_, _, cell) = pos_to_cell(p.pos.x, p.pos.y);
                        water_tmp.push((i as u16, cell as u16));
                    }
                    ParticleKind::AirWave => {
                        let (_, _, cell) = pos_to_cell(p.pos.x, p.pos.y);
                        air_tmp.push((i as u16, cell as u16));
                    }
                    ParticleKind::EarthShard => {
                        let (_, _, cell) = pos_to_cell(p.pos.x, p.pos.y);
                        shard_tmp.push((i as u16, cell as u16));
                    }
                    _ => {}
                }
            }

            // A1: Water SPH via Contiguous Cell-Sorted SoA + wide::f32x8 SIMD
            let nw = water_tmp.len();
            if nw >= 2 {
                let row_mask = build_csr_masked(water_tmp, cell_cnt, cell_off, cell_cur);
                soa_px.resize(nw, 0.0);
                soa_py.resize(nw, 0.0);
                soa_vx.resize(nw, 0.0);
                soa_vy.resize(nw, 0.0);
                soa_dens.resize(nw, 0.0);
                soa_orig.resize(nw, 0);

                for &(orig, cell) in water_tmp.iter() {
                    let c = cell as usize;
                    let dst = cell_cur[c] as usize;
                    cell_cur[c] = (dst + 1) as u16;
                    let p = &self.particles[orig as usize];
                    soa_orig[dst] = orig;
                    soa_px[dst] = p.pos.x;
                    soa_py[dst] = p.pos.y;
                    soa_vx[dst] = p.vel.x;
                    soa_vy[dst] = p.vel.y;
                }

                let h = 32.0f32;
                let h2 = h * h;
                let inv_h = 1.0 / h;
                let rest_density = 1.65f32;
                let stiffness = 1050.0f32;
                let cohesion = 175.0f32;
                let viscosity = 0.11f32;

                let h2_v = f32x8::splat(h2);
                let inv_h_v = f32x8::splat(inv_h);
                let one_v = f32x8::splat(1.0);
                let zero_v = f32x8::ZERO;
                let min_d2_v = f32x8::splat(0.25);
                let r14_v = f32x8::splat(14.0);
                let k34_v = f32x8::splat(34.0);
                let r15_v = f32x8::splat(15.0);
                let half_stiff_v = f32x8::splat(0.5 * stiffness);
                let neg_coh_v = f32x8::splat(-cohesion);
                let dt_v = f32x8::splat(DT);
                let visc_v = f32x8::splat(viscosity);

                // Density pass (non-empty cells only via row bitmask)
                for cy in 0..GRID_H {
                    let mut m = row_mask[cy];
                    if m == 0 {
                        continue;
                    }
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(GRID_H - 1);
                    while m != 0 {
                        let cx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let cell = cy * GRID_W + cx;
                        let c_start = cell_off[cell] as usize;
                        let c_end = cell_off[cell + 1] as usize;
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(GRID_W - 1);
                        let mut strips = [(0usize, 0usize); 3];
                        let mut n_strips = 0usize;
                        for ny in y0..=y1 {
                            let rs = cell_off[ny * GRID_W + nx0] as usize;
                            let re = cell_off[ny * GRID_W + nx1 + 1] as usize;
                            if rs < re {
                                strips[n_strips] = (rs, re);
                                n_strips += 1;
                            }
                        }

                        for ia in c_start..c_end {
                            let pax = soa_px[ia];
                            let pay = soa_py[ia];
                            let pax_v = f32x8::splat(pax);
                            let pay_v = f32x8::splat(pay);
                            let mut dens_v = zero_v;
                            let mut dens_s = 0.0f32;
                            for &(rs, re) in &strips[..n_strips] {
                                let chunks = (re - rs) / 8;
                                let rem_s = rs + chunks * 8;
                                for off in (rs..rem_s).step_by(8) {
                                    let dx = pax_v - f32x8::new(soa_px[off..off + 8].try_into().unwrap());
                                    let dy = pay_v - f32x8::new(soa_py[off..off + 8].try_into().unwrap());
                                    let d2 = dx * dx + dy * dy;
                                    let mask = d2.simd_lt(h2_v);
                                    if mask.any() {
                                        let q = one_v - d2.sqrt() * inv_h_v;
                                        dens_v += mask.select(q * q, zero_v);
                                    }
                                }
                                for ib in rem_s..re {
                                    let dx = pax - soa_px[ib];
                                    let dy = pay - soa_py[ib];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 < h2 {
                                        let q = 1.0 - d2.sqrt() * inv_h;
                                        dens_s += q * q;
                                    }
                                }
                            }
                            let dens = dens_s + dens_v.reduce_add();
                            soa_dens[ia] = (dens - rest_density).max(0.0);
                            self.particles[soa_orig[ia] as usize].density = dens;
                        }
                    }
                }

                // Force pass (non-empty cells only via row bitmask)
                for cy in 0..GRID_H {
                    let mut m = row_mask[cy];
                    if m == 0 {
                        continue;
                    }
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(GRID_H - 1);
                    while m != 0 {
                        let cx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let cell = cy * GRID_W + cx;
                        let c_start = cell_off[cell] as usize;
                        let c_end = cell_off[cell + 1] as usize;
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(GRID_W - 1);
                        let mut strips = [(0usize, 0usize); 3];
                        let mut n_strips = 0usize;
                        for ny in y0..=y1 {
                            let rs = cell_off[ny * GRID_W + nx0] as usize;
                            let re = cell_off[ny * GRID_W + nx1 + 1] as usize;
                            if rs < re {
                                strips[n_strips] = (rs, re);
                                n_strips += 1;
                            }
                        }

                        for ia in c_start..c_end {
                            let pax = soa_px[ia];
                            let pay = soa_py[ia];
                            let vax = soa_vx[ia];
                            let vay = soa_vy[ia];
                            let press_a = soa_dens[ia];

                            let pax_v = f32x8::splat(pax);
                            let pay_v = f32x8::splat(pay);
                            let vax_v = f32x8::splat(vax);
                            let vay_v = f32x8::splat(vay);
                            let press_a_v = f32x8::splat(press_a);

                            let mut dvx_v = zero_v;
                            let mut dvy_v = zero_v;
                            let mut dvx_s = 0.0f32;
                            let mut dvy_s = 0.0f32;

                            for &(rs, re) in &strips[..n_strips] {
                                let chunks = (re - rs) / 8;
                                let rem_s = rs + chunks * 8;
                                for off in (rs..rem_s).step_by(8) {
                                    let dx = pax_v - f32x8::new(soa_px[off..off + 8].try_into().unwrap());
                                    let dy = pay_v - f32x8::new(soa_py[off..off + 8].try_into().unwrap());
                                    let d2 = dx * dx + dy * dy;
                                    let mask = d2.simd_lt(h2_v) & d2.simd_gt(min_d2_v);
                                    if mask.any() {
                                        let d = d2.max(min_d2_v).sqrt();
                                        let inv_d = one_v / d;
                                        let q = one_v - d * inv_h_v;
                                        let press_b = f32x8::new(soa_dens[off..off + 8].try_into().unwrap());
                                        let rep = d.simd_lt(r14_v).select((r14_v - d) * k34_v, zero_v);
                                        let p_force = (press_a_v + press_b) * half_stiff_v * q + rep;
                                        let c_force = d.simd_gt(r15_v).select(neg_coh_v * q * (one_v - q), zero_v);
                                        let total_f = (p_force + c_force) * dt_v;
                                        let scale_dir = total_f * inv_d;
                                        let vbx = f32x8::new(soa_vx[off..off + 8].try_into().unwrap());
                                        let vby = f32x8::new(soa_vy[off..off + 8].try_into().unwrap());
                                        let visc = visc_v * q;
                                        let fx = dx * scale_dir + (vbx - vax_v) * visc;
                                        let fy = dy * scale_dir + (vby - vay_v) * visc;
                                        dvx_v += mask.select(fx, zero_v);
                                        dvy_v += mask.select(fy, zero_v);
                                    }
                                }
                                for ib in rem_s..re {
                                    let dx = pax - soa_px[ib];
                                    let dy = pay - soa_py[ib];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 < h2 && d2 > 0.25 {
                                        let d = d2.sqrt();
                                        let inv_d = 1.0 / d;
                                        let q = 1.0 - d * inv_h;
                                        let press_b = soa_dens[ib];
                                        let p_force = (press_a + press_b) * (0.5 * stiffness) * q
                                            + if d < 14.0 { (14.0 - d) * 34.0 } else { 0.0 };
                                        let c_force = if d > 15.0 { -cohesion * q * (1.0 - q) } else { 0.0 };
                                        let total_f = (p_force + c_force) * DT;
                                        let scale_dir = total_f * inv_d;
                                        let visc = viscosity * q;
                                        dvx_s += dx * scale_dir + (soa_vx[ib] - vax) * visc;
                                        dvy_s += dy * scale_dir + (soa_vy[ib] - vay) * visc;
                                    }
                                }
                            }

                            let orig = soa_orig[ia] as usize;
                            self.particles[orig].vel.x += dvx_s + dvx_v.reduce_add();
                            self.particles[orig].vel.y += dvy_s + dvy_v.reduce_add();
                        }
                    }
                }
            }

            // A2: Cohesive Gas / Air SPH (h = 58px) via Contiguous CSR + wide::f32x8 SIMD
            let na = air_tmp.len();
            if na >= 2 {
                let row_mask = build_csr_masked(air_tmp, cell_cnt, cell_off, cell_cur);
                soa_px.resize(na, 0.0);
                soa_py.resize(na, 0.0);
                soa_vx.resize(na, 0.0);
                soa_vy.resize(na, 0.0);
                soa_orig.resize(na, 0);

                for &(orig, cell) in air_tmp.iter() {
                    let c = cell as usize;
                    let dst = cell_cur[c] as usize;
                    cell_cur[c] = (dst + 1) as u16;
                    let p = &self.particles[orig as usize];
                    soa_orig[dst] = orig;
                    soa_px[dst] = p.pos.x;
                    soa_py[dst] = p.pos.y;
                    soa_vx[dst] = p.vel.x;
                    soa_vy[dst] = p.vel.y;
                }

                let h = 58.0f32;
                let h2 = h * h;
                let inv_h = 1.0 / h;
                let h2_v = f32x8::splat(h2);
                let inv_h_v = f32x8::splat(inv_h);
                let one_v = f32x8::splat(1.0);
                let zero_v = f32x8::ZERO;
                let min_d2_v = f32x8::splat(0.25);
                let r18_v = f32x8::splat(18.0);
                let k28_dt_v = f32x8::splat(28.0 * DT);
                let blend_v = f32x8::splat(0.20);

                for cy in 0..GRID_H {
                    let mut m = row_mask[cy];
                    if m == 0 {
                        continue;
                    }
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(GRID_H - 1);
                    while m != 0 {
                        let cx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let cell = cy * GRID_W + cx;
                        let c_start = cell_off[cell] as usize;
                        let c_end = cell_off[cell + 1] as usize;
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(GRID_W - 1);
                        let mut strips = [(0usize, 0usize); 3];
                        let mut n_strips = 0usize;
                        for ny in y0..=y1 {
                            let rs = cell_off[ny * GRID_W + nx0] as usize;
                            let re = cell_off[ny * GRID_W + nx1 + 1] as usize;
                            if rs < re {
                                strips[n_strips] = (rs, re);
                                n_strips += 1;
                            }
                        }

                        for ia in c_start..c_end {
                            let pax = soa_px[ia];
                            let pay = soa_py[ia];
                            let vax = soa_vx[ia];
                            let vay = soa_vy[ia];

                            let pax_v = f32x8::splat(pax);
                            let pay_v = f32x8::splat(pay);
                            let vax_v = f32x8::splat(vax);
                            let vay_v = f32x8::splat(vay);

                            let mut dvx_v = zero_v;
                            let mut dvy_v = zero_v;
                            let mut dvx_s = 0.0f32;
                            let mut dvy_s = 0.0f32;

                            for &(rs, re) in &strips[..n_strips] {
                                let chunks = (re - rs) / 8;
                                let rem_s = rs + chunks * 8;
                                for off in (rs..rem_s).step_by(8) {
                                    let dx = pax_v - f32x8::new(soa_px[off..off + 8].try_into().unwrap());
                                    let dy = pay_v - f32x8::new(soa_py[off..off + 8].try_into().unwrap());
                                    let d2 = dx * dx + dy * dy;
                                    let mask = d2.simd_lt(h2_v) & d2.simd_gt(min_d2_v);
                                    if mask.any() {
                                        let d = d2.max(min_d2_v).sqrt();
                                        let inv_d = one_v / d;
                                        let q = one_v - d * inv_h_v;
                                        let f = d.simd_lt(r18_v).select((r18_v - d) * k28_dt_v, zero_v);
                                        let scale_dir = f * inv_d;
                                        let vbx = f32x8::new(soa_vx[off..off + 8].try_into().unwrap());
                                        let vby = f32x8::new(soa_vy[off..off + 8].try_into().unwrap());
                                        let blend = blend_v * q;
                                        let fx = dx * scale_dir + (vbx - vax_v) * blend;
                                        let fy = dy * scale_dir + (vby - vay_v) * blend;
                                        dvx_v += mask.select(fx, zero_v);
                                        dvy_v += mask.select(fy, zero_v);
                                    }
                                }
                                for ib in rem_s..re {
                                    let dx = pax - soa_px[ib];
                                    let dy = pay - soa_py[ib];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 < h2 && d2 > 0.25 {
                                        let d = d2.sqrt();
                                        let inv_d = 1.0 / d;
                                        let q = 1.0 - d * inv_h;
                                        let f = if d < 18.0 { (18.0 - d) * (28.0 * DT) } else { 0.0 };
                                        let scale_dir = f * inv_d;
                                        let blend = 0.20 * q;
                                        dvx_s += dx * scale_dir + (soa_vx[ib] - vax) * blend;
                                        dvy_s += dy * scale_dir + (soa_vy[ib] - vay) * blend;
                                    }
                                }
                            }

                            let orig = soa_orig[ia] as usize;
                            self.particles[orig].vel.x += dvx_s + dvx_v.reduce_add();
                            self.particles[orig].vel.y += dvy_s + dvy_v.reduce_add();
                        }
                    }
                }
            }

            // A3: Solid Rigid EarthShard <-> EarthShard Collisions via Contiguous CSR SoA
            let ns = shard_tmp.len();
            if ns >= 2 {
                let row_mask = build_csr_masked(shard_tmp, cell_cnt, cell_off, cell_cur);
                soa_px.resize(ns, 0.0);
                soa_py.resize(ns, 0.0);
                soa_vx.resize(ns, 0.0);
                soa_vy.resize(ns, 0.0);
                soa_rad.resize(ns, 0.0);
                soa_orig.resize(ns, 0);

                for &(orig, cell) in shard_tmp.iter() {
                    let c = cell as usize;
                    let dst = cell_cur[c] as usize;
                    cell_cur[c] = (dst + 1) as u16;
                    let p = &self.particles[orig as usize];
                    soa_orig[dst] = orig;
                    soa_px[dst] = p.pos.x;
                    soa_py[dst] = p.pos.y;
                    soa_vx[dst] = p.vel.x;
                    soa_vy[dst] = p.vel.y;
                    soa_rad[dst] = p.radius;
                }

                for cy in 0..GRID_H {
                    let mut m = row_mask[cy];
                    if m == 0 {
                        continue;
                    }
                    let y0 = cy.saturating_sub(1);
                    let y1 = (cy + 1).min(GRID_H - 1);
                    while m != 0 {
                        let cx = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let cell = cy * GRID_W + cx;
                        let c_start = cell_off[cell] as usize;
                        let c_end = cell_off[cell + 1] as usize;
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(GRID_W - 1);
                        let mut strips = [(0usize, 0usize); 3];
                        let mut n_strips = 0usize;
                        for ny in y0..=y1 {
                            let rs = cell_off[ny * GRID_W + nx0] as usize;
                            let re = cell_off[ny * GRID_W + nx1 + 1] as usize;
                            if rs < re {
                                strips[n_strips] = (rs, re);
                                n_strips += 1;
                            }
                        }

                        for ia in c_start..c_end {
                            let orig_a = soa_orig[ia];
                            let rad_a = soa_rad[ia];
                            for &(rs, re) in &strips[..n_strips] {
                                for ib in rs..re {
                                    if soa_orig[ib] <= orig_a {
                                        continue;
                                    }
                                    let dx = soa_px[ib] - soa_px[ia];
                                    let dy = soa_py[ib] - soa_py[ia];
                                    let min_d = rad_a + soa_rad[ib];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 < min_d * min_d && d2 > 0.01 {
                                        let d = d2.sqrt();
                                        let inv_d = 1.0 / d;
                                        let nx = dx * inv_d;
                                        let ny = dy * inv_d;
                                        let pen = (min_d - d) * 0.5;
                                        soa_px[ia] -= nx * pen;
                                        soa_py[ia] -= ny * pen;
                                        soa_px[ib] += nx * pen;
                                        soa_py[ib] += ny * pen;
                                        let rvx = soa_vx[ib] - soa_vx[ia];
                                        let rvy = soa_vy[ib] - soa_vy[ia];
                                        let vn = rvx * nx + rvy * ny;
                                        if vn < 0.0 {
                                            let imp = -0.62 * vn;
                                            soa_vx[ia] -= nx * imp;
                                            soa_vy[ia] -= ny * imp;
                                            soa_vx[ib] += nx * imp;
                                            soa_vy[ib] += ny * imp;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for k in 0..ns {
                    let p = &mut self.particles[soa_orig[k] as usize];
                    p.pos.x = soa_px[k];
                    p.pos.y = soa_py[k];
                    p.vel.x = soa_vx[k];
                    p.vel.y = soa_vy[k];
                }
            }

        // --- PASS B: Integrate kinematics, Physical Orbiting Shields, WindField & Collisions ---
        let nb = self.benders.len().min(4);
        let mut b_pos = [Vec2::ZERO; 4];
        let mut b_vel = [Vec2::ZERO; 4];
        let mut b_riding = [false; 4];
        let mut b_iframes = [0.0f32; 4];
        let mut b_kb_scale = [1.0f32; 4];
        let mut b_opp = [0usize; 4];
        let mut b_opp_pos = [Vec2::ZERO; 4];
        let mut b_opp_iframes = [0.0f32; 4];
        let mut b_water_sum_v = [Vec2::ZERO; 4];
        let mut b_water_cnt = [0.0f32; 4];
        let mut b_water_fast_hits = [0u16; 4];
        let mut b_water_fast_owner = [0usize; 4];
        let mut b_water_max_rel = [0.0f32; 4];
        let mut b_water_plunge = [false; 4];
        let mut fs_active = [false; 4];
        let mut fs_pos = [Vec2::ZERO; 4];
        let mut fs_r2 = [0.0f32; 4];
        let mut fs_vel = [Vec2::ZERO; 4];
        let mut fs_pwr = [1.0f32; 4];
        let mut fs_comp = [false; 4];
        let mut fs_charge = [0.0f32; 4];
        let mut fs_shape = [0usize; 4];
        let mut fs_counts = [0u16; 4];
        let mut ar_active = [false; 4];
        let mut ar_pos = [Vec2::ZERO; 4];
        let mut ar_r2 = [0.0f32; 4];
        let mut ar_vel = [Vec2::ZERO; 4];
        let mut ar_counts = [0u16; 4];
        let mut pending_craters = [(0.0f32, 0.0f32, 0.0f32, CraterStyle::Kinetic); 4];
        let mut n_pending_craters = 0usize;
        let mut pending_cleave: Option<(usize, usize, Vec2)> = None;
        let mut fs_any = false;
        let mut ar_any = false;
        for bi in 0..nb {
            b_pos[bi] = self.benders[bi].pos;
            b_vel[bi] = self.benders[bi].vel;
            b_riding[bi] = self.benders[bi].riding_element;
            b_iframes[bi] = self.benders[bi].dash_iframes;
            b_kb_scale[bi] = self.benders[bi].element.knockback_scale();
            let opp = self.nearest_enemy(bi);
            b_opp[bi] = opp;
            b_opp_pos[bi] = self.benders[opp].pos;
            b_opp_iframes[bi] = self.benders[opp].dash_iframes;
            fs_active[bi] = self.benders[bi].fire_sustain_active;
            fs_any |= fs_active[bi];
            fs_pos[bi] = self.benders[bi].fire_sustain_pos;
            let eff_r = self.benders[bi].fire_sustain_radius * 1.35;
            fs_r2[bi] = eff_r * eff_r;
            fs_vel[bi] = self.benders[bi].fire_sustain_vel;
            fs_pwr[bi] = self.benders[bi].cursor_power;
            fs_comp[bi] = self.benders[bi].fire_compressing;
            fs_charge[bi] = self.benders[bi].fire_compress_charge;
            fs_shape[bi] = self.benders[bi].shape_mode;
            ar_active[bi] = self.benders[bi].air_sustain_active;
            ar_any |= ar_active[bi];
            ar_pos[bi] = self.benders[bi].air_sustain_pos;
            let ar_r = self.benders[bi].air_sustain_radius * 1.35;
            ar_r2[bi] = ar_r * ar_r;
            ar_vel[bi] = self.benders[bi].air_sustain_vel;
        }

        #[derive(Clone, Copy)]
        struct BlkCache {
            sin_neg: f32,
            cos_neg: f32,
            sin_w: f32,
            cos_w: f32,
            bound: f32,
        }
        let n_blocks = self.blocks.len().min(MAX_EARTH_BLOCKS);
        let mut blk_cache = [BlkCache {
            sin_neg: 0.0, cos_neg: 1.0, sin_w: 0.0, cos_w: 1.0, bound: 0.0,
        }; MAX_EARTH_BLOCKS];
        let mut blk_min_x = f32::INFINITY;
        let mut blk_max_x = f32::NEG_INFINITY;
        let mut blk_min_y = f32::INFINITY;
        let mut blk_max_y = f32::NEG_INFINITY;
        for (bi, blk) in self.blocks.iter().take(n_blocks).enumerate() {
            let (sin_w, cos_w) = blk.angle.sin_cos();
            let bound = blk.w.max(blk.h) * 0.62;
            blk_cache[bi] = BlkCache {
                sin_neg: -sin_w,
                cos_neg: cos_w,
                sin_w,
                cos_w,
                bound,
            };
            let reach = bound + 16.0;
            blk_min_x = blk_min_x.min(blk.pos.x - reach);
            blk_max_x = blk_max_x.max(blk.pos.x + reach);
            blk_min_y = blk_min_y.min(blk.pos.y - reach);
            blk_max_y = blk_max_y.max(blk.pos.y + reach);
        }

            let wind_active = self.wind.active;
            pass_c_tmp.clear();

            for i in 0..len {
                let p_pos_init = self.particles[i].pos;
                let p_owner_init = self.particles[i].owner;
                let owner_pos = b_pos[p_owner_init.min(nb.saturating_sub(1))];
                let p_kind_init = self.particles[i].kind;
                let p_is_fire = matches!(p_kind_init, ParticleKind::Fire | ParticleKind::BlueFire);
                let p_is_air = p_kind_init == ParticleKind::AirWave && !self.particles[i].is_scythe;
                let p_orbit = self.particles[i].shield_orbit > 0.0;

                // Check capture into active Fire or Air sustain containment field (strict per-bender quota!)
                let mut captured_by: Option<usize> = None;
                if !p_orbit {
                    if fs_any && p_is_fire {
                        captured_by = pick_sustain_field(p_pos_init, nb, &fs_active, &fs_pos, &fs_r2, &fs_pwr, &fs_counts);
                        if let Some(cap_bi) = captured_by {
                            fs_counts[cap_bi] += 1;
                        }
                    } else if ar_any && p_is_air {
                        captured_by = pick_sustain_field(p_pos_init, nb, &ar_active, &ar_pos, &ar_r2, &fs_pwr, &ar_counts);
                        if let Some(cap_bi) = captured_by {
                            ar_counts[cap_bi] += 1;
                        }
                    }
                }

                let p = &mut self.particles[i];
                if let Some(cap_bi) = captured_by {
                    p.owner = cap_bi;
                    p.sustained = true;
                    // Freeze / continuously refresh lifetime while held inside the containment field!
                    p.ttl = p.ttl.max(2.4);
                } else {
                    p.sustained = false;
                    if !(matches!(p.kind, ParticleKind::Water | ParticleKind::EarthShard | ParticleKind::Mud | ParticleKind::Steam) && p.shield_orbit <= 0.0) {
                        p.ttl -= DT;
                    }
                }
                p.electrified = (p.electrified - DT).max(0.0);

                if p.shield_orbit > 0.0 {
                    p.shield_orbit = (p.shield_orbit - DT).max(0.0);
                    let spin_speed = match p.kind {
                        ParticleKind::AirWave => 8.5,
                        ParticleKind::Fire | ParticleKind::BlueFire => 6.8,
                        ParticleKind::Water => 5.5,
                        ParticleKind::EarthShard => 4.8,
                        _ => 5.0,
                    };
                    p.orbit_angle += spin_speed * DT;
                    let orbit_r = 45.0;
                    let (so, co) = p.orbit_angle.sin_cos();
                    let target_pt = owner_pos + Vec2::new(co * orbit_r, so * orbit_r);
                    let to_pt = target_pt - p.pos;
                    p.vel = to_pt * 18.0;
                    p.pos += p.vel * DT;
                    if p.ttl <= 0.0 {
                        part_alive[i] = false;
                    } else if p.kind != ParticleKind::Steam {
                        let (_, _, cell) = pos_to_cell(p.pos.x, p.pos.y);
                        pass_c_tmp.push((i as u16, cell as u16));
                    }
                    continue;
                }

                let wind_v = if wind_active
                    && captured_by.is_none()
                    && !matches!(p_kind_init, ParticleKind::Mud | ParticleKind::AirWave)
                {
                    self.wind.sample(p_pos_init)
                } else {
                    Vec2::ZERO
                };
                let p = &mut self.particles[i];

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
                    p.stress = (p.stress - 0.04 * DT).max(0.0);
                    if p.temp >= 5.0 {
                        p.kind = ParticleKind::Water;
                        p.stress = 0.0;
                        p.ttl = p.ttl.max(6.0);
                    }
                }
                ParticleKind::IceShard => {
                    p.vel.y += GRAVITY * 0.94 * DT;
                    p.vel += wind_v * (0.28 * DT);
                    p.vel.x *= 0.996;
                    p.temp += (12.0 - p.temp) * (0.04 * DT);
                    if p.temp >= 4.0 {
                        p.kind = ParticleKind::Water;
                        p.ttl = p.ttl.max(5.5);
                    }
                }
                ParticleKind::EarthShard => {
                    p.vel.y += GRAVITY * 0.96 * DT;
                    p.vel += wind_v * (0.30 * DT);
                    p.vel.x *= 0.994;
                }
                ParticleKind::Fire | ParticleKind::BlueFire => {
                    if let Some(cap_bi) = captured_by {
                        let target_r = if fs_comp[cap_bi] {
                            (34.0 * (1.0 - 0.72 * fs_charge[cap_bi])).max(8.0)
                        } else if fs_shape[cap_bi] == 2 {
                            38.0
                        } else if fs_shape[cap_bi] == 1 {
                            28.0
                        } else {
                            24.0
                        };
                        let spring_k = if fs_comp[cap_bi] { 32.0 } else { 19.0 };
                        let swirl = if fs_comp[cap_bi] { 340.0 + 180.0 * fs_charge[cap_bi] } else { 220.0 };
                        let target_vel = sustain_swirl_vel(p.pos, fs_pos[cap_bi], fs_vel[cap_bi], target_r, spring_k, swirl);
                        p.vel += (target_vel - p.vel) * (15.0 * DT).min(1.0);
                    } else {
                        let buoy = if p.kind == ParticleKind::BlueFire { 165.0 } else { 130.0 };
                        p.vel.y -= buoy * DT;
                        p.vel += wind_v * (1.5 * DT);
                        p.vel = p.vel * 0.985;
                    }
                }
                ParticleKind::AirWave => {
                    if let Some(cap_bi) = captured_by {
                        let overdrive = fs_pwr[cap_bi] > 1.3;
                        let target_r = if overdrive { 24.0 } else { 32.0 };
                        let spring_k = if overdrive { 28.0 } else { 20.0 };
                        let swirl = if overdrive { 320.0 } else { 245.0 };
                        let target_vel = sustain_swirl_vel(p.pos, ar_pos[cap_bi], ar_vel[cap_bi], target_r, spring_k, swirl);
                        p.vel += (target_vel - p.vel) * (15.0 * DT).min(1.0);
                        p.radius = (p.radius + 1.5 * DT).clamp(8.5, 11.2);
                    } else {
                        p.radius = (p.radius + 3.0 * DT).min(11.5);
                        p.vel = p.vel * 0.991;
                    }
                }
                ParticleKind::Steam => {
                    p.vel.y = (p.vel.y - 42.0 * DT).max(-95.0);
                    p.vel += wind_v * (1.8 * DT);
                    p.vel.x *= 0.97;
                }
                ParticleKind::Mud => {
                    p.vel.y += GRAVITY * 1.05 * DT;
                    p.vel.x *= 0.985;
                }
            }

            let pkind_wind = p.kind;
            let ppos_wind = p.pos;
            let pvel_wind = p.vel;
            if pkind_wind == ParticleKind::AirWave {
                self.wind.add_impulse(ppos_wind, pvel_wind * 0.14, 52.0);
            } else if matches!(pkind_wind, ParticleKind::Fire | ParticleKind::BlueFire) && i % 4 == 0 {
                self.wind.add_impulse(ppos_wind, Vec2::new(0.0, -26.0), 46.0);
            }

            let p = &mut self.particles[i];
            p.pos += p.vel * DT;

            if p.ttl <= 0.0 || p.pos.x < -80.0 || p.pos.x > WORLD_W + 80.0 || p.pos.y > WORLD_H + 80.0 || p.pos.y < -120.0 {
                part_alive[i] = false;
                continue;
            }

            // Terrain floor collision + high-energy crater carving
            let mut floor_crater: Option<(f32, f32, f32, CraterStyle)> = None;
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, p.pos.x) {
                if p.pos.y + p.radius >= surf_y {
                    p.pos.y = surf_y - p.radius;
                    match p.kind {
                        ParticleKind::Water => {
                            let col = (((p.pos.x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                            self.surface_wet[col] = (self.surface_wet[col] + 0.18).min(1.0);
                            let spd_sq = p.vel.len_sq();
                            if spd_sq > 660.0 * 660.0 && (p.vel.y > 160.0 || (p.radius >= 8.4 && p.vel.y > 80.0)) {
                                floor_crater = Some((p.pos.x, (spd_sq.sqrt() / 540.0).clamp(1.0, 1.45), 76.0, CraterStyle::Hydraulic));
                                p.vel = p.vel * 0.35;
                            } else if p.vel.y > 140.0 {
                                let splash = p.vel.y * 0.24;
                                p.vel.x += if i % 2 == 0 { splash } else { -splash };
                            }
                            p.vel.y = -p.vel.y * 0.06;
                            p.vel.x *= 0.95;
                        }
                        ParticleKind::Ice => {
                            let col = (((p.pos.x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                            self.surface_frost[col] = (self.surface_frost[col] + 0.14).min(1.0);
                            if p.vel.y > 290.0 {
                                p.stress += (p.vel.y - 250.0) * 0.0022;
                            }
                            if p.stress >= 1.0 {
                                part_alive[i] = false;
                                append_ice_shards(ice_shard_spawn, p.owner, p.pos, p.vel, Vec2::new(p.vel.x * 0.4, -220.0), 2, 240.0, i);
                                continue;
                            }
                            p.vel.y = -p.vel.y * 0.18;
                            p.vel.x *= 0.975;
                        }
                        ParticleKind::IceShard => {
                            let col = (((p.pos.x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                            self.surface_frost[col] = (self.surface_frost[col] + 0.10).min(1.0);
                            p.vel.y = -p.vel.y * 0.28;
                            p.vel.x *= 0.94;
                        }
                        ParticleKind::EarthShard => {
                            p.vel.y = -p.vel.y * 0.22;
                            p.vel.x *= 0.85;
                        }
                        ParticleKind::Fire | ParticleKind::BlueFire => {
                            let col = (((p.pos.x - STAGE_LEFT) * INV_TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                            self.surface_scorch[col] = (self.surface_scorch[col] + 0.12).min(1.0);
                            let spd_sq = p.vel.len_sq();
                            if p.kind == ParticleKind::BlueFire && p.ttl > 0.55 && spd_sq > 420.0 * 420.0 {
                                floor_crater = Some((p.pos.x, (spd_sq.sqrt() / 400.0).clamp(1.05, 1.65), 80.0, CraterStyle::Thermal));
                                p.ttl = p.ttl.min(0.35);
                                p.vel = p.vel * 0.45;
                            }
                            p.vel.y = -32.0;
                            p.vel.x *= 0.85;
                        }
                        ParticleKind::Mud => {
                            p.vel.y = 0.0;
                            p.vel.x *= 0.55;
                        }
                        _ => {
                            p.vel.y = 0.0;
                        }
                    }
                }
            }
            if let Some((cx, eng, rad, style)) = floor_crater {
                if n_pending_craters < pending_craters.len()
                    && !pending_craters[..n_pending_craters].iter().any(|c| (c.0 - cx).abs() < 34.0)
                {
                    pending_craters[n_pending_craters] = (cx, eng, rad, style);
                    n_pending_craters += 1;
                }
            }

            if p.kind == ParticleKind::Steam {
                continue;
            }

            let p_owner = p.owner;
            let mut p_pos = p.pos;
            let p_vel = p.vel;
            let p_kind = p.kind;
            let p_rad = p.radius;
            let fast_swept = p_vel.len_sq() > 480.0 * 480.0;
            let p_mid = if fast_swept { (p_pos_init + p_pos) * 0.5 } else { p_pos };

            let (target, t_pos, t_iframes) = if p_owner < nb {
                (b_opp[p_owner], b_opp_pos[p_owner], b_opp_iframes[p_owner])
            } else {
                let opp = self.nearest_enemy(p_owner);
                (opp, self.benders[opp].pos, self.benders[opp].dash_iframes)
            };

            // EarthBlocks physically block ALL enemy projectiles (swept anti-tunneling midpoint check + cached trig)!
            let mut hit_block = false;
            if !self.blocks.is_empty() && !matches!(p_kind, ParticleKind::Mud) {
                let min_px = p_pos.x.min(p_mid.x);
                let max_px = p_pos.x.max(p_mid.x);
                let min_py = p_pos.y.min(p_mid.y);
                let max_py = p_pos.y.max(p_mid.y);
                if max_px >= blk_min_x && min_px <= blk_max_x && max_py >= blk_min_y && min_py <= blk_max_y {
                for (bi, blk) in self.blocks.iter_mut().enumerate() {
                    let bound = if bi < n_blocks { blk_cache[bi].bound } else { blk.w.max(blk.h) * 0.62 } + p_rad;
                    let dx_end = p_pos.x - blk.pos.x;
                    let dy_end = p_pos.y - blk.pos.y;
                    let (dx, dy) = if dx_end.abs() < bound && dy_end.abs() < bound {
                        (dx_end, dy_end)
                    } else if fast_swept && (p_mid.x - blk.pos.x).abs() < bound && (p_mid.y - blk.pos.y).abs() < bound {
                        p_pos = p_mid;
                        self.particles[i].pos = p_mid;
                        (p_mid.x - blk.pos.x, p_mid.y - blk.pos.y)
                    } else {
                        continue;
                    };
                    {
                        match p_kind {
                            ParticleKind::Fire | ParticleKind::BlueFire => {
                                if blk.is_ice {
                                    if p_kind == ParticleKind::BlueFire {
                                        blk.heat += 0.42;
                                        blk.hp -= 44.0;
                                    } else {
                                        blk.heat += 0.14;
                                        blk.hp -= 6.5;
                                    }
                                    if (i % 2 == 0) && ice_shard_spawn.len() < 48 {
                                        ice_shard_spawn.push(ElemParticle::new(
                                            blk.owner,
                                            ParticleKind::Water,
                                            Vec2::new(p_pos.x, blk.pos.y + blk.h * 0.42),
                                            Vec2::new(p_vel.x * 0.15, 75.0),
                                            7.8,
                                            8.0,
                                        ));
                                    }
                                } else if blk.is_basalt {
                                    // Compressed Basalt resists normal fire completely and blunts BlueFire heat/damage
                                    if p_kind == ParticleKind::BlueFire {
                                        blk.heat += 0.08;
                                        blk.hp -= 3.5;
                                        blk.vel += p_vel * (0.025 / blk.mass());
                                    }
                                } else if !blk.is_obsidian {
                                    if p_kind == ParticleKind::BlueFire {
                                        blk.heat += 0.22;
                                        blk.hp -= 12.0;
                                        blk.vel += p_vel * (0.045 / blk.mass());
                                    } else {
                                        // Regular fire only heats solid rock without chipping stone durability
                                        blk.heat += 0.045;
                                    }
                                } else if p_kind == ParticleKind::BlueFire {
                                    blk.hp -= 4.5;
                                }
                                if (blk.heat >= 1.0 || blk.hp <= 0.0) && p_owner < 2 {
                                    rewards[p_owner] += 0.15;
                                }
                                hit_block = true;
                                break;
                            }
                            ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard => {
                                let (sin_a, cos_a, sin_w, cos_w) = if bi < n_blocks {
                                    let c = blk_cache[bi];
                                    (c.sin_neg, c.cos_neg, c.sin_w, c.cos_w)
                                } else {
                                    let (sw, cw) = blk.angle.sin_cos();
                                    (-sw, cw, sw, cw)
                                };
                                let lx = dx * cos_a - dy * sin_a;
                                let ly = dx * sin_a + dy * cos_a;
                                let hw = blk.w * 0.5 + p_rad;
                                let hh = blk.h * 0.5 + p_rad;
                                let pen_x = hw - lx.abs();
                                let pen_y = hh - ly.abs();
                                if pen_x > 0.0 && pen_y > 0.0 {
                                    let (n_lx, n_ly, push_d) = if pen_x < pen_y {
                                        (if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0, pen_x + 1.5)
                                    } else {
                                        (0.0, if ly >= 0.0 { 1.0 } else { -1.0 }, pen_y + 1.5)
                                    };
                                    let n = Vec2::new(
                                        n_lx * cos_w - n_ly * sin_w,
                                        n_lx * sin_w + n_ly * cos_w,
                                    );
                                    let tang = Vec2::new(-n.y, n.x);
                                    let splash_side = if (i % 2) == 0 { 1.0 } else { -1.0 };
                                    if p_kind == ParticleKind::Water {
                                        self.particles[i].pos += n * push_d;
                                        let rel_v = p_vel - blk.vel;
                                        let rel_spd = rel_v.len();
                                        let mass = blk.mass();
                                        let imp_scale = (0.095 / mass).min(0.24);
                                        blk.vel += rel_v * imp_scale;
                                        if blk.vel.y > 40.0 && n.y < -0.25 {
                                            blk.vel.y -= (24.0 / mass).min(42.0);
                                            blk.vel.x *= 0.96;
                                        }
                                        let arm = p_pos - blk.pos;
                                        let torque = (arm.x * rel_v.y - arm.y * rel_v.x) * (0.00018 / mass);
                                        blk.ang_vel = (blk.ang_vel + torque).clamp(-9.0, 9.0);
                                        if rel_spd > 430.0 {
                                            let dmg = ((rel_spd - 430.0) * 0.015).clamp(0.4, 2.8);
                                            blk.hp -= if blk.is_ice { dmg * 1.4 } else { dmg };
                                        }
                                        let rel_n_blk = (blk.vel - p_vel).dot(n).max(0.0);
                                        self.particles[i].vel = blk.vel * 0.85
                                            + n * (115.0 + rel_n_blk * 0.72)
                                            + tang * (splash_side * (55.0 + rel_n_blk * 0.35))
                                            + Vec2::new(0.0, -35.0);
                                        if blk.heat > 0.70 && !blk.is_obsidian {
                                            blk.is_obsidian = true;
                                            blk.heat = 0.0;
                                            blk.max_hp = (blk.max_hp * 2.0).min(240.0);
                                            blk.hp = blk.max_hp;
                                            self.particles[i].kind = ParticleKind::Steam;
                                            self.particles[i].vel = Vec2::new(0.0, -95.0);
                                            self.particles[i].ttl = 4.0;
                                            if self.visual_fx {
                                                self.floating_texts.push(FloatingText {
                                                    pos: blk.pos + Vec2::new(0.0, -34.0),
                                                    text: "OBSIDIAN!".to_string(),
                                                    color: [168, 118, 255],
                                                    life: 0.85,
                                                });
                                            }
                                        } else if blk.heat > 0.55 {
                                            self.particles[i].kind = ParticleKind::Steam;
                                            self.particles[i].vel = Vec2::new(0.0, -90.0);
                                            self.particles[i].ttl = 4.0;
                                            blk.heat = (blk.heat - 0.08).max(0.0);
                                        } else if !blk.is_ice {
                                            blk.heat = (blk.heat - 0.06).max(0.0);
                                            blk.wet = (blk.wet + 0.22).min(1.0);
                                        }
                                        if self.visual_fx && rel_spd > 160.0 && (i % 3 == 0) {
                                            let sp_pos = self.particles[i].pos;
                                            self.vfx.push(VfxSpark {
                                                pos: sp_pos,
                                                vel: n * 160.0 + Vec2::new(splash_side * 70.0, -90.0),
                                                color: [110, 210, 255],
                                                size: 3.5,
                                                life: 0.30,
                                                max_life: 0.30,
                                                gravity_scale: 0.65,
                                            });
                                        }
                                    } else if p_kind == ParticleKind::Ice {
                                        let rel_v = p_vel - blk.vel;
                                        let rel_spd = rel_v.len();
                                        let mass = blk.mass();
                                        if rel_spd > 160.0 {
                                            blk.hp -= ((rel_spd - 160.0) * 0.025).clamp(1.0, 8.0);
                                        }
                                        blk.vel += rel_v * (0.085 / mass).min(0.22);
                                        self.particles[i].stress += 0.22 + (rel_spd / 420.0).min(0.95);
                                        if self.particles[i].stress >= 1.0 {
                                            part_alive[i] = false;
                                            append_ice_shards(ice_shard_spawn, p_owner, p_pos, p_vel, n, 2, (rel_spd * 0.55).clamp(150.0, 320.0), i);
                                            if self.visual_fx {
                                                self.spawn_vfx_burst(p_pos, [175, 238, 255], 4, 150.0);
                                            }
                                        } else {
                                            self.particles[i].pos += n * push_d;
                                            self.particles[i].vel = blk.vel * 0.78 + n * (rel_spd * 0.38).max(55.0) + tang * (splash_side * 28.0);
                                        }
                                    } else {
                                        // IceShard rigid crystal impact & chip
                                        let rel_v = p_vel - blk.vel;
                                        let rel_spd = rel_v.len();
                                        if rel_spd > 300.0 {
                                            blk.hp -= 2.0;
                                        }
                                        blk.vel += rel_v * (0.04 / blk.mass());
                                        self.particles[i].pos += n * push_d;
                                        self.particles[i].vel = blk.vel * 0.75 + n * (rel_spd * 0.42).max(50.0);
                                    }
                                    break;
                                }
                            }
                            ParticleKind::EarthShard => {
                                let n = Vec2::new(dx, dy).normalized();
                                self.particles[i].pos = blk.pos + n * (bound + 1.5);
                                let spd = p_vel.len();
                                self.particles[i].vel = blk.vel * 0.75 + n * (spd * 0.38).max(45.0);
                                blk.vel += p_vel * (0.04 / blk.mass());
                                if spd > 360.0 {
                                    blk.hp -= 2.5;
                                }
                                break;
                            }
                            ParticleKind::AirWave => {
                                blk.vel += p_vel * (0.065 / blk.mass());
                                blk.ang_vel += p_vel.x * 0.002 / blk.mass();
                                if self.particles[i].is_scythe {
                                    if !blk.is_ice && blk.w.max(blk.h) >= 38.0 {
                                        if pending_cleave.is_none() {
                                            pending_cleave = Some((p_owner, bi, p_vel));
                                        }
                                    } else {
                                        blk.hp -= 38.0;
                                    }
                                }
                                hit_block = true;
                                break;
                            }
                            ParticleKind::Steam | ParticleKind::Mud => {}
                        }
                    }
                }
                }
            }
            if hit_block {
                part_alive[i] = false;
                continue;
            }

            // Hit benders: two-way Water hydrodynamics + brittle Ice solids + projectiles
            if p_kind == ParticleKind::Water {
                for bi in 0..nb {
                    if !self.benders[bi].is_alive() {
                        continue;
                    }
                    let owner_surfing = bi == p_owner
                        && (b_riding[bi] || p_vel.y < -15.0 || p_pos.y >= b_pos[bi].y + BENDER_H * 0.12);
                    if owner_surfing {
                        continue;
                    }
                    let dx = p_pos.x - b_pos[bi].x;
                    let dy = p_pos.y - b_pos[bi].y;
                    let hw = BENDER_W * 0.5 + p_rad;
                    let hh = BENDER_H * 0.5 + p_rad;
                    let pen_x = hw - dx.abs();
                    let pen_y = hh - dy.abs();
                    if pen_x > 0.0 && pen_y > 0.0 {
                        let (n, push_d) = if pen_x < pen_y {
                            (Vec2::new(if dx >= 0.0 { 1.0 } else { -1.0 }, 0.0), pen_x)
                        } else {
                            (Vec2::new(0.0, if dy >= 0.0 { 1.0 } else { -1.0 }), pen_y)
                        };
                        self.particles[i].pos += n * (push_d + 1.5);
                        let tang = Vec2::new(-n.y, n.x);
                        let splash_side = if (i % 2) == 0 { 1.0 } else { -1.0 };
                        let rel_v = p_vel - b_vel[bi];
                        let inward = (b_vel[bi] - p_vel).dot(n).max(0.0);
                        if n.y > 0.5 && b_vel[bi].y > 110.0 {
                            self.particles[i].vel = Vec2::new(
                                splash_side * (120.0 + inward * 0.55) + b_vel[bi].x * 0.40,
                                -78.0 - inward * 0.28,
                            );
                        } else {
                            self.particles[i].vel = b_vel[bi] * 0.60
                                + n * (110.0 + inward * 0.72)
                                + tang * (splash_side * (55.0 + rel_v.len() * 0.25))
                                + Vec2::new(0.0, -45.0);
                        }
                        b_water_sum_v[bi] += p_vel;
                        b_water_cnt[bi] += 1.0;
                        if b_vel[bi].y > 140.0 {
                            b_water_plunge[bi] = true;
                        }
                        if bi != p_owner && b_iframes[bi] <= 0.0 {
                            let rel_spd = rel_v.len();
                            if rel_spd > 150.0 {
                                b_water_fast_hits[bi] += 1;
                                b_water_fast_owner[bi] = p_owner;
                                if rel_spd > b_water_max_rel[bi] {
                                    b_water_max_rel[bi] = rel_spd;
                                }
                            }
                        }
                        if self.visual_fx && rel_v.len_sq() > 190.0 * 190.0 && (i % 3 == 0) {
                            self.spawn_vfx_burst(self.particles[i].pos, [110, 212, 255], 2, 145.0);
                        }
                        break;
                    }
                }
            } else if p_kind == ParticleKind::Ice {
                let dx = p_pos.x - t_pos.x;
                let dy = p_pos.y - t_pos.y;
                let hw = BENDER_W * 0.5 + p_rad;
                let hh = BENDER_H * 0.5 + p_rad;
                let pen_x = hw - dx.abs();
                let pen_y = hh - dy.abs();
                if pen_x > 0.0 && pen_y > 0.0 {
                    let (n, push_d) = if pen_x < pen_y {
                        (Vec2::new(if dx >= 0.0 { 1.0 } else { -1.0 }, 0.0), pen_x)
                    } else {
                        (Vec2::new(0.0, if dy >= 0.0 { 1.0 } else { -1.0 }), pen_y)
                    };
                    let tv = if target < nb { b_vel[target] } else { self.benders[target].vel };
                    let rel_v = p_vel - tv;
                    let rel_spd = rel_v.len();
                    if t_iframes <= 0.0 && rel_spd > 135.0 {
                        let p_dir = rel_v * (1.0 / rel_spd);
                        self.benders[target].stuck_ice = (self.benders[target].stuck_ice + 1.15).min(8.0);
                        let armor_mult = if self.benders[target].crystal_armor > 0.0 { 1.45 } else { 1.0 };
                        let dmg = ((4.8 + rel_spd * 0.015) * armor_mult).clamp(4.8, 19.0);
                        self.deal_damage(p_owner, target, dmg, p_dir * 165.0, [144, 224, 255]);
                        if p_owner < 2 { rewards[p_owner] += dmg * 0.10 + 0.14; }
                        if target < 2 { rewards[target] -= dmg * 0.07; }
                        self.particles[i].stress += 0.42 + (rel_spd / 450.0);
                        if self.particles[i].stress >= 1.0 {
                            part_alive[i] = false;
                            append_ice_shards(ice_shard_spawn, p_owner, p_pos, p_vel, n, 2, (rel_spd * 0.55).clamp(160.0, 320.0), i);
                            self.spawn_vfx_burst(p_pos, [175, 238, 255], 5, 180.0);
                            continue;
                        } else {
                            self.particles[i].pos += n * (push_d + 2.0);
                            self.particles[i].vel = tv * 0.45 + n * (rel_spd * 0.45).max(80.0);
                        }
                    } else {
                        self.particles[i].pos += n * (push_d + 1.0);
                        self.particles[i].vel.x *= 0.7;
                        if pen_x < pen_y {
                            self.benders[target].pos.x -= n.x * 2.5;
                        }
                    }
                }
            } else if t_iframes <= 0.0 {
                let b_hw = BENDER_W * 0.5 + p_rad;
                let b_hh = BENDER_H * 0.5 + p_rad;
                let hit_bender = if (p_pos.x - t_pos.x).abs() < b_hw && (p_pos.y - t_pos.y).abs() < b_hh {
                    true
                } else if fast_swept && (p_mid.x - t_pos.x).abs() < b_hw && (p_mid.y - t_pos.y).abs() < b_hh {
                    p_pos = p_mid;
                    self.particles[i].pos = p_mid;
                    true
                } else {
                    false
                };
                if hit_bender {
                let speed = p_vel.len();
                let inv_spd = if speed > 1e-6 { 1.0 / speed } else { 0.0 };
                let p_dir = if speed > 1e-6 { p_vel * inv_spd } else { Vec2::new(1.0, 0.0) };
                let (dmg, kb, color, extra_reward) = match p_kind {
                    ParticleKind::IceShard => {
                        if speed > 120.0 {
                            self.benders[target].stuck_ice = (self.benders[target].stuck_ice + 0.45).min(8.0);
                            let armor_mult = if self.benders[target].crystal_armor > 0.0 { 1.35 } else { 1.0 };
                            let d = ((3.2 + speed * 0.012) * armor_mult).clamp(3.2, 12.5);
                            (d, p_dir * 115.0, [180, 240, 255], 0.08)
                        } else {
                            (0.0, Vec2::ZERO, [180, 240, 255], 0.0)
                        }
                    }
                    ParticleKind::EarthShard => {
                        let molten = self.particles[i].temp > 220.0;
                        if molten {
                            self.benders[target].burn_timer = (self.benders[target].burn_timer + 1.2).min(3.0);
                        }
                        let bonus = if molten { 2.5 } else { 0.0 };
                        let d = (2.2 + bonus + speed * 0.008).clamp(2.2, 9.5);
                        let col = if molten { [255, 118, 28] } else { [184, 142, 102] };
                        (d, p_dir * 105.0 + Vec2::new(0.0, -24.0), col, 0.02)
                    }
                    ParticleKind::Mud => {
                        self.benders[target].stuck_mud = (self.benders[target].stuck_mud + 1.5).min(4.5);
                        (1.8, p_dir * 75.0, [118, 88, 56], 0.06)
                    }
                    ParticleKind::Fire => {
                        if self.benders[target].wet_timer > 0.0 {
                            self.benders[target].wet_timer = (self.benders[target].wet_timer - 0.8).max(0.0);
                            (4.6 * 0.60, p_dir * 90.0, [180, 210, 235], 0.01)
                        } else {
                            self.benders[target].burn_timer = (self.benders[target].burn_timer + 1.1).min(3.0);
                            (4.6, p_dir * 110.0, [255, 138, 43], 0.02)
                        }
                    }
                    ParticleKind::BlueFire => {
                        self.benders[target].burn_timer = (self.benders[target].burn_timer + 1.8).min(3.5);
                        let d = (8.2 + speed * 0.008).clamp(8.2, 16.5);
                        (d, p_dir * 220.0 + Vec2::new(0.0, -52.0), [64, 196, 255], 0.07)
                    }
                    ParticleKind::AirWave => {
                        let edge_damp = if t_pos.x < STAGE_LEFT + 160.0 || t_pos.x > STAGE_RIGHT - 160.0 { 0.65 } else { 1.0 };
                        (1.8, p_dir * (160.0 * edge_damp) + Vec2::new(0.0, -38.0 * edge_damp), [224, 247, 250], 0.04)
                    }
                    ParticleKind::Water | ParticleKind::Ice | ParticleKind::Steam => (0.0, Vec2::ZERO, [200, 200, 200], 0.0),
                };
                if p_kind == ParticleKind::EarthShard || (p_kind == ParticleKind::IceShard && speed <= 120.0) {
                    if p_kind == ParticleKind::EarthShard && speed > 180.0 && dmg > 0.0 {
                        self.deal_damage(p_owner, target, dmg, kb, color);
                        if p_owner < 2 { rewards[p_owner] += dmg * 0.10 + extra_reward; }
                        if target < 2 { rewards[target] -= dmg * 0.07; }
                        self.spawn_vfx_burst(p_pos, color, 4, 170.0);
                    }
                    let out = (p_pos - t_pos).normalized();
                    self.particles[i].pos = t_pos + out * (BENDER_W * 0.55 + p_rad + 2.0);
                    self.particles[i].vel = out * (speed * 0.35).max(55.0);
                } else {
                    if dmg > 0.0 {
                        self.deal_damage(p_owner, target, dmg, kb, color);
                        if p_owner < 2 { rewards[p_owner] += dmg * 0.10 + extra_reward; }
                        if target < 2 { rewards[target] -= dmg * 0.07; }
                        self.spawn_vfx_burst(p_pos, color, 4, 170.0);
                    }
                    part_alive[i] = false;
                    continue;
                }
                }
            }

            if self.particles[i].kind != ParticleKind::Steam {
                let p_final = self.particles[i].pos;
                let (_, _, cell) = pos_to_cell(p_final.x, p_final.y);
                pass_c_tmp.push((i as u16, cell as u16));
            }
        }
        for bi in 0..nb {
            self.benders[bi].fire_sustain_count = fs_counts[bi];
            self.benders[bi].air_sustain_count = ar_counts[bi];
            if b_water_cnt[bi] > 0.0 && self.benders[bi].is_alive() {
                let n_drop = b_water_cnt[bi];
                let avg_w = b_water_sum_v[bi] * (1.0 / n_drop);
                let kb_s = b_kb_scale[bi];
                let old_v = self.benders[bi].vel;
                let drag_alpha = ((n_drop * 0.14).clamp(0.10, 0.72) * kb_s).min(0.85);
                let mut new_v = old_v + (avg_w - old_v) * drag_alpha;
                if old_v.y > 120.0 || b_water_plunge[bi] {
                    new_v.y = (new_v.y - (n_drop * 18.0).min(115.0)).min(old_v.y * 0.78);
                }
                if b_water_fast_hits[bi] > 0 {
                    let att = b_water_fast_owner[bi];
                    self.benders[bi].burn_timer = 0.0;
                    self.benders[bi].wet_timer = 3.5;
                    let hits = (b_water_fast_hits[bi] as f32).min(6.0);
                    let dmg = (2.0 + (b_water_max_rel[bi] - 150.0) * 0.011 + hits * 0.65).clamp(2.2, 11.5);
                    let push_dv = new_v - old_v;
                    let wave_kb = push_dv * (1.0 / kb_s.max(0.1)) + Vec2::new(0.0, -32.0);
                    self.deal_damage(att, bi, dmg, wave_kb, [52, 168, 255]);
                    if att < 2 { rewards[att] += dmg * 0.10; }
                    if bi < 2 { rewards[bi] -= dmg * 0.07; }
                    self.spawn_vfx_burst(self.benders[bi].pos, [72, 188, 255], 4, 175.0);
                } else {
                    self.benders[bi].vel = new_v;
                }
            }
        }

        // --- PASS C: O(N) Flat CSR Spatial Grid Shield Blocking & Pairwise Elemental Interactions ---
        let nc = pass_c_tmp.len();
        if nc >= 2 {
            let _ = build_csr_masked(pass_c_tmp, cell_cnt, cell_off, cell_cur);
            soa_px.resize(nc, 0.0);
            soa_py.resize(nc, 0.0);
            soa_orig.resize(nc, 0);
            soa_meta.resize(nc, 0);

            for &(orig, cell) in pass_c_tmp.iter() {
                let c = cell as usize;
                let dst = cell_cur[c] as usize;
                cell_cur[c] = (dst + 1) as u16;
                let p = &self.particles[orig as usize];
                soa_orig[dst] = orig;
                soa_px[dst] = p.pos.x;
                soa_py[dst] = p.pos.y;
                soa_meta[dst] = pack_meta(p);
            }

            const PASS_C_APPROX_R2: f32 = 34.0 * 34.0;
            const PASS_C_R2: f32 = 26.0 * 26.0;

            for p_idx in 0..nc {
                let (orig_i, cell_u16) = pass_c_tmp[p_idx];
                let i = orig_i as usize;
                if !part_alive[i] {
                    continue;
                }
                let ki = self.particles[i].kind;
                if ki == ParticleKind::Steam {
                    continue;
                }
                let mut pi = self.particles[i].pos;
                let oi = self.particles[i].owner;
                let orb_i = self.particles[i].shield_orbit > 0.0;
                let compat = compat_mask(ki, orb_i || self.particles[i].sustained);
                let cell = cell_u16 as usize;
                let cy = cell / GRID_W;
                let cx = cell - cy * GRID_W;
                let nx0 = cx.saturating_sub(1);
                let nx1 = (cx + 1).min(GRID_W - 1);
                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(GRID_H - 1);

                'rows: for ny in y0..=y1 {
                    let rs = cell_off[ny * GRID_W + nx0] as usize;
                    let re = cell_off[ny * GRID_W + nx1 + 1] as usize;
                    for k in rs..re {
                        if !part_alive[i] {
                            break 'rows;
                        }
                        if (compat & soa_meta[k]) == 0 {
                            continue;
                        }
                        let j = soa_orig[k] as usize;
                        if j <= i || !part_alive[j] {
                            continue;
                        }
                        let dx_a = pi.x - soa_px[k];
                        let dy_a = pi.y - soa_py[k];
                        if dx_a * dx_a + dy_a * dy_a > PASS_C_APPROX_R2 {
                            continue;
                        }
                        let kj = self.particles[j].kind;
                        if kj == ParticleKind::Steam {
                            continue;
                        }
                        let oj = self.particles[j].owner;
                        let orb_j = self.particles[j].shield_orbit > 0.0;
                        let sus_i = self.particles[i].sustained;
                        let sus_j = self.particles[j].sustained;

                        let d2 = (pi - self.particles[j].pos).len_sq();
                        if d2 > PASS_C_R2 {
                            continue;
                        }

                        // 1. Physical Orbiting Shield particle intercepts hostile incoming projectile!
                        if oi != oj && (orb_i != orb_j) {
                            let (shield_idx, atk_idx) = if orb_i { (i, j) } else { (j, i) };
                            let s_kind = self.particles[shield_idx].kind;
                            let s_owner = self.particles[shield_idx].owner;
                            let s_pos = self.particles[shield_idx].pos;
                            match s_kind {
                                ParticleKind::AirWave => {
                                    let out = (self.particles[atk_idx].pos - self.benders[s_owner].pos).normalized();
                                    self.particles[atk_idx].vel = out * 500.0;
                                    self.particles[atk_idx].owner = s_owner;
                                    part_alive[shield_idx] = false;
                                    if s_owner < 2 { rewards[s_owner] += 0.10; }
                                    self.spawn_vfx_burst(s_pos, [220, 240, 255], 3, 120.0);
                                    break 'rows;
                                }
                                ParticleKind::EarthShard => {
                                    part_alive[shield_idx] = false;
                                    part_alive[atk_idx] = false;
                                    if s_owner < 2 { rewards[s_owner] += 0.10; }
                                    self.spawn_vfx_burst(s_pos, [150, 114, 80], 4, 140.0);
                                    break 'rows;
                                }
                                ParticleKind::Water => {
                                    part_alive[shield_idx] = false;
                                    if matches!(self.particles[atk_idx].kind, ParticleKind::Fire | ParticleKind::BlueFire) {
                                        self.particles[atk_idx].kind = ParticleKind::Steam;
                                        self.particles[atk_idx].vel = Vec2::new(0.0, -70.0);
                                        self.particles[atk_idx].ttl = 0.7;
                                    } else {
                                        part_alive[atk_idx] = false;
                                    }
                                    if s_owner < 2 { rewards[s_owner] += 0.10; }
                                    self.spawn_vfx_burst(s_pos, [80, 190, 255], 4, 120.0);
                                    break 'rows;
                                }
                                ParticleKind::Ice | ParticleKind::IceShard => {
                                    part_alive[shield_idx] = false;
                                    part_alive[atk_idx] = false;
                                    if s_kind == ParticleKind::Ice {
                                        let out = (self.particles[atk_idx].pos - self.benders[s_owner].pos).normalized();
                                        append_ice_shards(ice_shard_spawn, s_owner, s_pos, self.particles[shield_idx].vel, out, 2, 220.0, shield_idx);
                                    }
                                    if s_owner < 2 { rewards[s_owner] += 0.10; }
                                    self.spawn_vfx_burst(s_pos, [156, 232, 255], 4, 140.0);
                                    break 'rows;
                                }
                                ParticleKind::Fire | ParticleKind::BlueFire => {
                                    part_alive[shield_idx] = false;
                                    part_alive[atk_idx] = false;
                                    if s_owner < 2 { rewards[s_owner] += 0.08; }
                                    self.spawn_vfx_burst(s_pos, [255, 168, 48], 4, 150.0);
                                    break 'rows;
                                }
                                _ => {}
                            }
                        }

                        // 1a. Sustained Fire / Air Containment Field acts as a moving shield!
                        if oi != oj && (sus_i || sus_j) && !(sus_i && sus_j) {
                            let (sh_idx, atk_idx) = if sus_i { (i, j) } else { (j, i) };
                            let sh_kind = self.particles[sh_idx].kind;
                            let sh_owner = self.particles[sh_idx].owner;
                            let sh_pos = self.particles[sh_idx].pos;
                            let sh_vel = self.particles[sh_idx].vel;
                            let atk_kind = self.particles[atk_idx].kind;
                            if matches!(sh_kind, ParticleKind::Fire | ParticleKind::BlueFire) {
                                match atk_kind {
                                    ParticleKind::Water => {
                                        self.particles[atk_idx].kind = ParticleKind::Steam;
                                        self.particles[atk_idx].temp = 120.0;
                                        self.particles[atk_idx].vel = Vec2::new(0.0, -85.0);
                                        self.particles[atk_idx].ttl = 0.7;
                                        self.particles[sh_idx].temp -= if sh_kind == ParticleKind::BlueFire { 160.0 } else { 190.0 };
                                        if self.particles[sh_idx].temp < 210.0 {
                                            part_alive[sh_idx] = false;
                                        }
                                        if sh_owner < 2 { rewards[sh_owner] += 0.06; }
                                        continue;
                                    }
                                    ParticleKind::Ice | ParticleKind::IceShard => {
                                        self.particles[atk_idx].kind = ParticleKind::Water;
                                        self.particles[atk_idx].temp = 25.0;
                                        self.particles[atk_idx].stress = 0.0;
                                        self.particles[atk_idx].vel = (self.particles[atk_idx].pos - sh_pos).normalized() * 140.0;
                                        if sh_kind != ParticleKind::BlueFire {
                                            self.particles[sh_idx].temp -= 150.0;
                                            if self.particles[sh_idx].temp < 220.0 { part_alive[sh_idx] = false; }
                                        }
                                        if sh_owner < 2 { rewards[sh_owner] += 0.06; }
                                        continue;
                                    }
                                    ParticleKind::EarthShard => {
                                        let out = (self.particles[atk_idx].pos - sh_pos).normalized();
                                        self.particles[atk_idx].vel = out * 340.0;
                                        self.particles[atk_idx].temp += 160.0;
                                        self.particles[atk_idx].owner = sh_owner;
                                        self.spawn_vfx_burst(sh_pos, [255, 168, 64], 3, 140.0);
                                        continue;
                                    }
                                    ParticleKind::AirWave | ParticleKind::Fire => {
                                        part_alive[atk_idx] = false;
                                        self.spawn_vfx_burst(sh_pos, [255, 188, 72], 2, 130.0);
                                        continue;
                                    }
                                    _ => {}
                                }
                            } else if sh_kind == ParticleKind::AirWave {
                                let out = (self.particles[atk_idx].pos - sh_pos).normalized();
                                match atk_kind {
                                    ParticleKind::Fire => {
                                        part_alive[atk_idx] = false;
                                        self.spawn_vfx_burst(sh_pos, [214, 248, 255], 2, 130.0);
                                        if sh_owner < 2 { rewards[sh_owner] += 0.05; }
                                        continue;
                                    }
                                    ParticleKind::BlueFire => {
                                        part_alive[sh_idx] = false;
                                        self.particles[atk_idx].vel = self.particles[atk_idx].vel * 0.52 + out * 240.0;
                                        if sh_owner < 2 { rewards[sh_owner] += 0.06; }
                                        continue;
                                    }
                                    ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard | ParticleKind::EarthShard => {
                                        self.particles[atk_idx].vel = out * 350.0 + sh_vel * 0.35;
                                        self.particles[atk_idx].owner = sh_owner;
                                        self.spawn_vfx_burst(sh_pos, [196, 242, 255], 3, 145.0);
                                        if sh_owner < 2 { rewards[sh_owner] += 0.06; }
                                        continue;
                                    }
                                    _ => {}
                                }
                            }
                        }

                        // 2a. BlueFire pierces & extinguishes enemy regular Fire!
                        if oi != oj
                            && ((ki == ParticleKind::BlueFire && kj == ParticleKind::Fire)
                                || (kj == ParticleKind::BlueFire && ki == ParticleKind::Fire))
                        {
                            let (bf_idx, rf_idx) = if ki == ParticleKind::BlueFire { (i, j) } else { (j, i) };
                            part_alive[rf_idx] = false;
                            self.particles[bf_idx].vel = self.particles[bf_idx].vel * 0.94;
                            self.spawn_vfx_burst(self.particles[bf_idx].pos, [88, 220, 255], 3, 160.0);
                            continue;
                        }

                        // 1b. Water + EarthShard -> Newton's 3rd Law hydrodynamic drag, displacement splash, OR sticky Mud on fast mixing!
                        if (ki == ParticleKind::EarthShard && kj == ParticleKind::Water)
                            || (kj == ParticleKind::EarthShard && ki == ParticleKind::Water)
                        {
                            let (s_idx, w_idx) = if ki == ParticleKind::EarthShard { (i, j) } else { (j, i) };
                            let rel_v = self.particles[s_idx].vel - self.particles[w_idx].vel;
                            let rel_spd_sq = rel_v.len_sq();
                            if rel_spd_sq > 210.0 * 210.0 {
                                self.particles[w_idx].kind = ParticleKind::Mud;
                                self.particles[w_idx].ttl = 5.5;
                                self.particles[w_idx].vel = (self.particles[s_idx].vel + self.particles[w_idx].vel) * 0.5;
                                part_alive[s_idx] = false;
                                break 'rows;
                            } else {
                                let diff = self.particles[w_idx].pos - self.particles[s_idx].pos;
                                let n = diff.normalized();
                                self.particles[s_idx].vel -= rel_v * 0.24;
                                self.particles[w_idx].pos += n * 5.0;
                                self.particles[w_idx].vel += rel_v * 0.42 + n * 95.0;
                                pi = self.particles[i].pos;
                            }
                            continue;
                        }
                        if oi != oj
                            && ((ki == ParticleKind::EarthShard && kj == ParticleKind::Ice)
                                || (kj == ParticleKind::EarthShard && ki == ParticleKind::Ice))
                        {
                            let (s_idx, ice_idx) = if ki == ParticleKind::EarthShard { (i, j) } else { (j, i) };
                            let rel_v = self.particles[s_idx].vel - self.particles[ice_idx].vel;
                            let rel_spd = rel_v.len();
                            if rel_spd > 150.0 {
                                self.particles[ice_idx].stress += 0.48 + rel_spd * 0.002;
                                self.particles[ice_idx].vel += rel_v * 0.35;
                                self.particles[s_idx].vel = self.particles[s_idx].vel * 0.62;
                                if self.particles[ice_idx].stress >= 1.0 {
                                    part_alive[ice_idx] = false;
                                    let ipos = self.particles[ice_idx].pos;
                                    let ivel = self.particles[ice_idx].vel;
                                    let iown = self.particles[ice_idx].owner;
                                    append_ice_shards(ice_shard_spawn, iown, ipos, ivel, rel_v, 2, (rel_spd * 0.5).clamp(150.0, 300.0), ice_idx);
                                    self.spawn_vfx_burst(ipos, [175, 238, 255], 4, 150.0);
                                }
                            }
                            continue;
                        }
                        if oi != oj
                            && ((ki == ParticleKind::EarthShard && matches!(kj, ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::IceShard | ParticleKind::AirWave))
                                || (kj == ParticleKind::EarthShard && matches!(ki, ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::IceShard | ParticleKind::AirWave)))
                        {
                            let (s_idx, atk_idx) = if ki == ParticleKind::EarthShard { (i, j) } else { (j, i) };
                            let atk_v = self.particles[atk_idx].vel;
                            self.particles[s_idx].vel += atk_v * 0.28;
                            part_alive[atk_idx] = false;
                            self.spawn_vfx_burst(self.particles[s_idx].pos, [160, 128, 92], 3, 120.0);
                            continue;
                        }

                        // 2. REAL Air <-> Fire & Air <-> Water physical clashes!
                        let is_fire_i = matches!(ki, ParticleKind::Fire | ParticleKind::BlueFire);
                        let is_fire_j = matches!(kj, ParticleKind::Fire | ParticleKind::BlueFire);
                        let is_wet_i = matches!(ki, ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard);
                        let is_wet_j = matches!(kj, ParticleKind::Water | ParticleKind::Ice | ParticleKind::IceShard);

                        if (ki == ParticleKind::AirWave && is_fire_j) || (kj == ParticleKind::AirWave && is_fire_i) {
                            let (a_idx, f_idx) = if ki == ParticleKind::AirWave { (i, j) } else { (j, i) };
                            let a_vel = self.particles[a_idx].vel;
                            let a_owner = self.particles[a_idx].owner;
                            if self.particles[f_idx].kind == ParticleKind::BlueFire {
                                part_alive[a_idx] = false;
                                self.particles[f_idx].vel = self.particles[f_idx].vel * 0.82 + a_vel * 0.15;
                            } else {
                                self.particles[f_idx].vel = a_vel * 1.15;
                                self.particles[f_idx].owner = a_owner;
                                self.particles[a_idx].vel = a_vel * 0.75;
                                if a_vel.len_sq() > 300.0 * 300.0 {
                                    part_alive[f_idx] = false;
                                }
                            }
                            continue;
                        }

                        if (ki == ParticleKind::AirWave && is_wet_j) || (kj == ParticleKind::AirWave && is_wet_i) {
                            let (a_idx, w_idx) = if ki == ParticleKind::AirWave { (i, j) } else { (j, i) };
                            let a_vel = self.particles[a_idx].vel;
                            self.particles[w_idx].vel += a_vel * 0.65;
                            self.particles[a_idx].vel = a_vel * 0.65;
                            continue;
                        }

                        // 3. Fire/BlueFire + Water/Ice -> Steam, Thermal Stress Cracking & Progressive Melting!
                        if (is_fire_i && is_wet_j) || (is_fire_j && is_wet_i) {
                            let (f_idx, w_idx) = if is_fire_i { (i, j) } else { (j, i) };
                            let is_blue = self.particles[f_idx].kind == ParticleKind::BlueFire;
                            let w_kind = self.particles[w_idx].kind;
                            if w_kind == ParticleKind::Ice {
                                if is_blue {
                                    self.particles[w_idx].temp += 145.0;
                                    self.particles[w_idx].stress += 1.05;
                                    let ipos = self.particles[w_idx].pos;
                                    let ivel = self.particles[w_idx].vel;
                                    let iown = self.particles[w_idx].owner;
                                    let fvel = self.particles[f_idx].vel;
                                    append_ice_shards(ice_shard_spawn, iown, ipos, ivel, fvel, 2, 230.0, w_idx);
                                    self.particles[w_idx].kind = ParticleKind::Water;
                                    self.particles[w_idx].temp = 38.0;
                                    self.particles[w_idx].stress = 0.0;
                                    self.particles[w_idx].ttl = 7.5;
                                } else {
                                    self.particles[w_idx].temp += 12.0;
                                    self.particles[w_idx].stress += 0.38;
                                    if self.particles[w_idx].temp >= 5.0 {
                                        self.particles[w_idx].kind = ParticleKind::Water;
                                        self.particles[w_idx].stress = 0.0;
                                        self.particles[w_idx].ttl = 7.5;
                                    } else if self.particles[w_idx].stress >= 1.0 {
                                        part_alive[w_idx] = false;
                                        let ipos = self.particles[w_idx].pos;
                                        let ivel = self.particles[w_idx].vel;
                                        let iown = self.particles[w_idx].owner;
                                        let fvel = self.particles[f_idx].vel;
                                        append_ice_shards(ice_shard_spawn, iown, ipos, ivel, fvel, 2, 210.0, w_idx);
                                    }
                                }
                            } else if w_kind == ParticleKind::IceShard {
                                self.particles[w_idx].temp += if is_blue { 110.0 } else { 16.0 };
                                if self.particles[w_idx].temp >= 4.0 {
                                    self.particles[w_idx].kind = ParticleKind::Water;
                                    self.particles[w_idx].ttl = 6.0;
                                }
                            } else {
                                self.particles[w_idx].kind = ParticleKind::Steam;
                                self.particles[w_idx].temp = 120.0;
                                self.particles[w_idx].vel = Vec2::new(0.0, -65.0);
                                self.particles[w_idx].ttl = 0.7;
                                self.particles[w_idx].shield_orbit = 0.0;
                            }
                            if is_blue {
                                self.particles[f_idx].temp -= 140.0;
                                if self.particles[f_idx].temp < 250.0 {
                                    self.particles[f_idx].kind = ParticleKind::Steam;
                                    self.particles[f_idx].ttl = 0.7;
                                    self.particles[f_idx].shield_orbit = 0.0;
                                }
                            } else {
                                self.particles[f_idx].kind = ParticleKind::Steam;
                                self.particles[f_idx].temp = 120.0;
                                self.particles[f_idx].vel = Vec2::new(0.0, -75.0);
                                self.particles[f_idx].ttl = 0.7;
                                self.particles[f_idx].shield_orbit = 0.0;
                            }
                            break 'rows;
                        }
                    }
                }
            }
        }

        let mut idx = 0;
        self.particles.retain(|_| {
            let keep = part_alive[idx];
            idx += 1;
            keep
        });
        if !ice_shard_spawn.is_empty() {
            let room = MAX_PARTICLES.saturating_sub(self.particles.len());
            if room > 0 {
                let take = ice_shard_spawn.len().min(room);
                self.particles.extend(ice_shard_spawn.drain(..take));
            }
            ice_shard_spawn.clear();
        }
        for &(cx, eng, rad, style) in &pending_craters[..n_pending_craters] {
            self.carve_crater(cx, eng, rad, style);
        }
        part_alive.clear();
        water_tmp.clear();
        air_tmp.clear();
        shard_tmp.clear();
        pass_c_tmp.clear();
        if let Some((co, cbi, cvel)) = pending_cleave {
            self.cleave_earth_block(co, cbi, cvel);
        }
        });
    }

    fn update_blocks(&mut self, rewards: &mut [f32; 2]) {
        let len = self.blocks.len();
        if len == 0 {
            return;
        }
        SIM_SCRATCH.with(|cell| {
            let mut sc_ref = cell.borrow_mut();
            let SimScratch { part_alive: alive, debris_scratch, .. } = &mut *sc_ref;
            debris_scratch.clear();
            alive.clear();
            alive.resize(len, true);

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

            let drop_ice_melt = b.is_ice && b.heat > 0.32 && (self.step_count as usize + i) % 10 == 0;
            let b_drip_pos = b.pos + Vec2::new(0.0, b.h * 0.45);
            let b_drip_vel = b.vel * 0.25 + Vec2::new(0.0, 65.0);
            let b_drip_owner = b.owner;

            if b.ttl <= 0.0 || b.pos.y > WORLD_H + 120.0 || b.pos.x < -120.0 || b.pos.x > WORLD_W + 120.0 {
                alive[i] = false;
                continue;
            }
            if drop_ice_melt && self.particles.len() < MAX_PARTICLES {
                self.particles.push(ElemParticle::new(
                    b_drip_owner,
                    ParticleKind::Water,
                    b_drip_pos,
                    b_drip_vel,
                    7.6,
                    8.0,
                ));
            }
            let b = &mut self.blocks[i];

            if b.heat >= 1.0 || b.hp <= 0.0 {
                alive[i] = false;
                let bpos = b.pos;
                let bvel = b.vel;
                let bw = b.w;
                let bowner = b.owner;
                let b_is_ice = b.is_ice;
                let b_heat = b.heat;
                if b_is_ice {
                    // Brittle Ice fractures into sharp crystal IceShards preserving impact momentum (+ meltwater & steam if heated)!
                    let out_dir = if bvel.len_sq() > 100.0 { bvel } else { Vec2::new(0.0, -1.0) };
                    append_ice_shards(&mut self.particles, bowner, bpos, bvel, out_dir, 9, 340.0, self.step_count as usize + i);
                    if b_heat >= 0.40 {
                        for k in 0..4 {
                            let ang = (k as f32) * std::f32::consts::FRAC_PI_2 + 0.3;
                            let mut w = ElemParticle::new(
                                bowner,
                                ParticleKind::Water,
                                bpos + Vec2::new(ang.cos() * 10.0, ang.sin() * 10.0),
                                bvel * 0.35 + Vec2::new(ang.cos() * 110.0, 45.0),
                                8.0,
                                8.0,
                            );
                            w.temp = 24.0;
                            self.particles.push(w);
                        }
                    }
                    if b_heat >= 0.65 {
                        self.spawn_particle_cluster(bowner, ParticleKind::Steam, bpos, Vec2::new(0.0, -85.0), 3, 12.0, 0.75);
                    }
                    self.trim_particles();
                    self.spawn_vfx_burst(bpos, [170, 238, 255], 10, 220.0);
                    continue;
                }
                if bw > 30.0 {
                    for s in [-1.0f32, 1.0] {
                        debris_scratch.push(EarthBlock {
                            owner: bowner,
                            pos: bpos + Vec2::new(s * 12.0, -6.0),
                            vel: Vec2::new(s * 175.0, -190.0),
                            w: 22.0,
                            h: 20.0,
                            angle: s * 0.3,
                            ang_vel: s * 4.5,
                            hp: 16.0,
                            max_hp: 16.0,
                            heat: 0.75,
                            ttl: 3.5,
                            is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
                        });
                    }
                }
                if b_heat >= 0.85 {
                    // Superheated EarthBlock erupts into molten Lava shards & fire!
                    for k in 0..4 {
                        let ang = (k as f32) * 1.57 + 0.4;
                        let (sa, ca) = ang.sin_cos();
                        let mut lava_s = ElemParticle::new(
                            bowner,
                            ParticleKind::EarthShard,
                            bpos + Vec2::new(ca * 10.0, sa * 10.0),
                            Vec2::new(ca * 210.0, sa * 210.0 - 110.0),
                            8.2,
                            9999.0,
                        );
                        lava_s.temp = 540.0;
                        self.particles.push(lava_s);
                    }
                    self.spawn_particle_cluster(bowner, ParticleKind::Fire, bpos, Vec2::new(0.0, -110.0), 4, 9.0, 1.4);
                }
                if !b_is_ice && bw > 26.0 {
                    // Shattered EarthBlock also leaves 4 persistent EarthShards!
                    for k in 0..4 {
                        let ang = (k as f32) * 1.57 + 0.2;
                        let (sa, ca) = ang.sin_cos();
                        self.particles.push(ElemParticle::new(
                            bowner,
                            ParticleKind::EarthShard,
                            bpos + Vec2::new(ca * 10.0, sa * 10.0),
                            Vec2::new(ca * 145.0, sa * 145.0 - 80.0),
                            7.6,
                            9999.0,
                        ));
                    }
                    self.trim_particles();
                }
                self.spawn_vfx_burst(bpos, [255, 130, 38], 10, 220.0);
                continue;
            }

            // Floor landing + seismic slam
            if let Some(surf_y) = surface_at_depth(&self.terrain_depth, b.pos.x) {
                if b.pos.y + b.h * 0.5 >= surf_y {
                    let impact_vy = b.vel.y;
                    let blk_pos = b.pos;
                    let blk_owner = b.owner;
                    let blk_mass = b.mass();
                    let blk_w = b.w;
                    let blk_is_ice = b.is_ice;
                    let blk_basalt = b.is_basalt;

                    b.pos.y = surf_y - b.h * 0.5;
                    b.vel.y = -b.vel.y * 0.16;
                    if b.vel.y.abs() < 25.0 {
                        b.vel.y = 0.0;
                    }
                    b.vel.x *= 0.82;
                    let snap = (b.angle / std::f32::consts::FRAC_PI_2).round() * std::f32::consts::FRAC_PI_2;
                    b.angle += (snap - b.angle) * 0.18;
                    b.ang_vel *= 0.7;
                    if blk_is_ice && impact_vy > 310.0 {
                        b.hp -= (impact_vy - 260.0) * 0.075;
                    }

                    if impact_vy > 280.0 && blk_mass >= 1.2 {
                        let ke_energy = (blk_mass * impact_vy * impact_vy) / (1.4 * 340.0 * 340.0);
                        if ke_energy >= 1.0 && !blk_is_ice {
                            self.carve_crater(
                                blk_pos.x,
                                ke_energy.min(2.6),
                                (64.0 + blk_w * 0.85).min(155.0),
                                CraterStyle::Kinetic,
                            );
                        }
                        if !blk_is_ice && (blk_mass >= 1.8 || blk_basalt) {
                            let sdmg = self.trigger_ground_shockwave(blk_owner, blk_pos.x, (blk_mass / 2.2).clamp(0.85, 1.45));
                            if blk_owner < 2 && sdmg > 0.0 {
                                rewards[blk_owner] += sdmg * 0.08;
                            }
                        } else {
                            let opp = self.nearest_enemy(blk_owner);
                            let dx = self.benders[opp].pos.x - blk_pos.x;
                            if self.benders[opp].on_ground && dx.abs() < 120.0 {
                                self.benders[opp].vel.y -= 170.0;
                                self.benders[opp].vel.x += dx.signum() * 125.0;
                                self.benders[opp].on_ground = false;
                            }
                        }
                        if self.visual_fx {
                            self.screen_shake = (self.screen_shake + 3.5).min(8.0);
                            self.spawn_vfx_burst(Vec2::new(blk_pos.x, surf_y - 4.0), [140, 108, 76], 6, 160.0);
                        }
                    }
                }
            }

            let owner = self.blocks[i].owner;
            let target = self.nearest_enemy(owner);
            let t_pos = self.benders[target].pos;
            let b_pos = self.blocks[i].pos;
            let b_vel = self.blocks[i].vel;
            let b_w = self.blocks[i].w;
            let b_h = self.blocks[i].h;
            let speed_sq = b_vel.len_sq();

            // Physical orbiting shield blocks EarthBlocks (Blue Fire Shield is stronger: needs only 1 particle vs 2!)
            if speed_sq > 115.0 * 115.0 && (b_pos - t_pos).len_sq() < 64.0 * 64.0 {
                let mut power_pts = 0usize;
                for p in &mut self.particles {
                    if p.owner == target && p.shield_orbit > 0.0 && power_pts < 2 {
                        let pts = if p.kind == ParticleKind::BlueFire { 2 } else { 1 };
                        p.ttl = 0.0;
                        p.shield_orbit = 0.0;
                        power_pts += pts;
                    }
                }
                if power_pts >= 2 {
                    let out_dir = (b_pos - t_pos).normalized();
                    self.blocks[i].vel = out_dir * (330.0 / self.blocks[i].mass());
                    self.blocks[i].owner = target;
                    if target < 2 { rewards[target] += 0.14; }
                    self.spawn_vfx_burst(b_pos, [120, 220, 255], 6, 190.0);
                    continue;
                }
            }

            // Crushing impact damage on opponent bender
            if speed_sq > 115.0 * 115.0
                && (b_pos.x - t_pos.x).abs() < (b_w + BENDER_W) * 0.50
                && (b_pos.y - t_pos.y).abs() < (b_h + BENDER_H) * 0.50
            {
                let speed = speed_sq.sqrt();
                let density_mult = if self.blocks[i].is_basalt { 1.45 } else { 1.0 };
                let mass_factor = (b_w * b_h / 1600.0 * density_mult).clamp(0.55, 2.8);
                let dmg = (speed * 0.042 * mass_factor).clamp(9.0, 52.0);
                let kb = b_vel.normalized() * (215.0 * mass_factor) + Vec2::new(0.0, -115.0);
                self.deal_damage(owner, target, dmg, kb, [188, 150, 110]);
                if owner < 2 { rewards[owner] += dmg * 0.10; }
                if target < 2 { rewards[target] -= dmg * 0.07; }
                self.blocks[i].vel = if b_vel.y < -250.0 && b_h >= 95.0 {
                    self.blocks[i].vel * 0.68
                } else {
                    self.blocks[i].vel * 0.32
                };
                self.blocks[i].hp -= if self.blocks[i].is_basalt { 2.0 } else { 4.0 };
                if self.visual_fx {
                    self.screen_shake = (self.screen_shake + 4.0).min(9.0);
                    self.spawn_vfx_burst(b_pos, [162, 126, 90], 7, 190.0);
                }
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
                        let ap_i: f32 = if self.blocks[i].is_basalt { 2.4 } else if mi >= 2.2 { 1.45 } else { 1.0 };
                        let ap_j: f32 = if self.blocks[j].is_basalt { 2.4 } else if mj >= 2.2 { 1.45 } else { 1.0 };
                        let dmg_thresh = if ap_i > 1.2 || ap_j > 1.2 { 150.0 } else { 220.0 };
                        // Only high-velocity collisions damage blocks (gentle stacking deals 0!)
                        if -sep > dmg_thresh {
                            let base_dmg = ((-sep - dmg_thresh) * 0.055 + 8.0).min(45.0);
                            self.blocks[i].hp -= base_dmg * ap_j / ap_i.max(1.0);
                            self.blocks[j].hp -= base_dmg * ap_i / ap_j.max(1.0);
                        }
                        let avg_h = (self.blocks[i].heat + self.blocks[j].heat) * 0.5;
                        self.blocks[i].heat = avg_h;
                        self.blocks[j].heat = avg_h;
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
        alive.clear();

        for d in debris_scratch.drain(..) {
            if self.blocks.len() < MAX_EARTH_BLOCKS {
                self.blocks.push(d);
            }
        }
        });
    }

    fn integrate_benders(&mut self, rewards: &mut [f32; 2]) {
        let nb = self.benders.len();
        for i in 0..nb {
            if !self.benders[i].is_alive() { continue; }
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
            let bv = self.benders[i].vel;
            self.benders[i].pos += bv * DT;
            self.benders[i].on_ground = false;
            self.benders[i].earth_grounded = false;
            self.benders[i].riding_element = false;
            self.benders[i].on_ice = false;

            // 1. TRUE FLUID WATER & ICE FLIGHT SUPPORT (Cannot jump off liquid water, CAN surf & fly by lifting Water/Ice!)
            let bx = self.benders[i].pos.x;
            let by = self.benders[i].pos.y;
            let foot = self.benders[i].foot_y();
            let is_water_master = matches!(self.benders[i].element, Element::Water | Element::Avatar);
            let mut support_n = 0;
            let mut avg_vy = 0.0f32;
            let mut avg_vx = 0.0f32;
            let mut imm_n = 0;
            let mut imm_vx = 0.0f32;
            let mut imm_vy = 0.0f32;
            let mut has_earth_shard = false;
            let mut has_slow_ice = false;
            if !self.particles.is_empty() {
                for p in &self.particles {
                    if p.shield_orbit > 0.0 {
                        continue;
                    }
                    match p.kind {
                        ParticleKind::Water => {
                            if (p.pos.x - bx).abs() < 52.0
                                && p.pos.y >= foot - 24.0
                                && p.pos.y <= foot + 48.0
                            {
                                support_n += 1;
                                avg_vx += p.vel.x;
                                avg_vy += p.vel.y;
                            }
                            if (p.pos.x - bx).abs() < BENDER_W * 0.5 + 16.0
                                && p.pos.y >= by - BENDER_H * 0.5
                                && p.pos.y <= foot + 10.0
                            {
                                imm_n += 1;
                                imm_vx += p.vel.x;
                                imm_vy += p.vel.y;
                            }
                        }
                        ParticleKind::Ice => {
                            if p.vel.len_sq() <= 140.0 * 140.0 {
                                has_slow_ice = true;
                            }
                            if (p.pos.x - bx).abs() < 52.0
                                && p.pos.y >= foot - 24.0
                                && p.pos.y <= foot + 48.0
                            {
                                support_n += 1;
                                avg_vx += p.vel.x;
                                avg_vy += p.vel.y;
                            }
                        }
                        ParticleKind::IceShard => {
                            if p.vel.len_sq() <= 140.0 * 140.0 {
                                has_slow_ice = true;
                            }
                        }
                        ParticleKind::EarthShard => {
                            has_earth_shard = true;
                        }
                        _ => {}
                    }
                }
            }
            let min_support = if is_water_master { 2 } else { 4 };
            let active_water_lift = is_water_master && support_n >= min_support && avg_vy < -15.0 * (support_n as f32);
            if imm_n >= 2 && !active_water_lift {
                let n = imm_n as f32;
                let w_vx = imm_vx / n;
                let w_vy = imm_vy / n;
                let drag = (n * 0.06).clamp(0.10, 0.52);
                self.benders[i].vel.x += (w_vx - self.benders[i].vel.x) * (drag * 12.0 * DT).min(0.65);
                if self.benders[i].vel.y > 120.0 {
                    self.benders[i].vel.y += (w_vy - self.benders[i].vel.y) * (drag * 9.0 * DT).min(0.55);
                }
            }
            if support_n >= min_support {
                let n = support_n as f32;
                let w_vx = avg_vx / n;
                let w_vy = avg_vy / n;
                let buoy_strength = (n / 4.0).clamp(0.85, 1.15);
                self.benders[i].vel.y -= GRAVITY * buoy_strength * DT;
                if self.benders[i].vel.y > 10.0 {
                    self.benders[i].vel.y *= 0.80;
                }
                // Lifting/magnetizing Water or Ice physically carries & flies the bender upward and laterally!
                if w_vy < -5.0 {
                    let lift_target = w_vy.clamp(-420.0, 0.0);
                    self.benders[i].vel.y += (lift_target - self.benders[i].vel.y) * (11.0 * DT).min(1.0);
                }
                self.benders[i].vel.x += (w_vx - self.benders[i].vel.x) * (5.5 * DT);
                self.benders[i].riding_element = true;
                // Explicitly DO NOT set `on_ground = true` so benders cannot bunny-hop off liquid water!
            }

            // 2. FULL Solid EarthBlock collision for BOTH benders (including Earth bender's own blocks!)
            for blk in &self.blocks {
                let hw = (blk.w + BENDER_W) * 0.5;
                let hh = (blk.h + BENDER_H) * 0.5;
                let dx = self.benders[i].pos.x - blk.pos.x;
                let dy = self.benders[i].pos.y - blk.pos.y;
                let pen_x = hw - dx.abs();
                let pen_y = hh - dy.abs();
                let top = blk.pos.y - blk.h * 0.5;
                let flush_stand = pen_x > 0.0
                    && pen_y >= -0.5
                    && prev_foot <= top + 24.0
                    && dy < 0.0
                    && self.benders[i].vel.y >= blk.vel.y - 5.0;
                if flush_stand {
                    // True Earth-Surfing / Flying Boulder Support: strongly couples bender to lifted/moving rock platform!
                    self.benders[i].pos.y = top - BENDER_H * 0.5;
                    if blk.vel.y < -10.0 {
                        let lift = blk.vel.y.clamp(-460.0, 0.0);
                        self.benders[i].vel.y += (lift - self.benders[i].vel.y) * (14.0 * DT).min(1.0);
                    } else {
                        self.benders[i].vel.y = blk.vel.y;
                    }
                    let x_couple = if blk.owner == i { 14.0 } else { 7.0 };
                    self.benders[i].vel.x += (blk.vel.x - self.benders[i].vel.x) * (x_couple * DT).min(1.0);
                    self.benders[i].on_ground = true;
                    self.benders[i].riding_element = true;
                    if blk.is_ice {
                        self.benders[i].on_ice = true;
                    } else {
                        self.benders[i].earth_grounded = true;
                    }
                } else if pen_x > 0.0 && pen_y > 0.0 {
                    if pen_x < pen_y {
                        // Solid side wall push
                        let s = if dx >= 0.0 { 1.0 } else { -1.0 };
                        self.benders[i].pos.x += s * pen_x;
                        if self.benders[i].vel.x * s < blk.vel.x * s {
                            self.benders[i].vel.x = blk.vel.x * 0.7;
                        }
                    } else {
                        // Solid ceiling / underside push
                        let s = if dy >= 0.0 { 1.0 } else { -1.0 };
                        self.benders[i].pos.y += s * pen_y;
                        if s > 0.0 && self.benders[i].vel.y < blk.vel.y {
                            self.benders[i].vel.y = blk.vel.y.max(0.0);
                        }
                    }
                }
            }

            // 2b. Solid collision & standing on persistent EarthShards (including OWN shards!)
            if has_earth_shard {
                for p in &self.particles {
                    if p.kind != ParticleKind::EarthShard || p.shield_orbit > 0.0 {
                        continue;
                    }
                    let hw = BENDER_W * 0.5 + p.radius;
                    let hh = BENDER_H * 0.5 + p.radius;
                    let dx = self.benders[i].pos.x - p.pos.x;
                    let dy = self.benders[i].pos.y - p.pos.y;
                    let pen_x = hw - dx.abs();
                    let pen_y = hh - dy.abs();
                    if pen_x > 0.0 && pen_y > 0.0 {
                        let top = p.pos.y - p.radius;
                        if prev_foot <= top + 20.0 && dy < 0.0 {
                            // Lifted EarthShards underfoot smoothly carry & surf the Earthbender just like Water!
                            self.benders[i].pos.y = top - BENDER_H * 0.5;
                            if p.vel.y < -10.0 {
                                let lift = p.vel.y.clamp(-420.0, 0.0);
                                self.benders[i].vel.y += (lift - self.benders[i].vel.y) * (12.0 * DT).min(1.0);
                            } else {
                                self.benders[i].vel.y = p.vel.y.min(0.0);
                            }
                            self.benders[i].vel.x += (p.vel.x - self.benders[i].vel.x) * (9.0 * DT).min(1.0);
                            self.benders[i].on_ground = true;
                            self.benders[i].riding_element = true;
                        } else if pen_x < pen_y {
                            let s = if dx >= 0.0 { 1.0 } else { -1.0 };
                            self.benders[i].pos.x += s * (pen_x * 0.6);
                        }
                    }
                }
            }

            // 2c. Slippery Solid Ice platforms & obstacles (standing gives low-friction sliding!)
            if has_slow_ice {
                for p in &self.particles {
                    if !matches!(p.kind, ParticleKind::Ice | ParticleKind::IceShard)
                        || p.shield_orbit > 0.0
                        || p.vel.len_sq() > 140.0 * 140.0
                    {
                        continue;
                    }
                    let hw = BENDER_W * 0.5 + p.radius;
                    let hh = BENDER_H * 0.5 + p.radius;
                    let dx = self.benders[i].pos.x - p.pos.x;
                    let dy = self.benders[i].pos.y - p.pos.y;
                    let pen_x = hw - dx.abs();
                    let pen_y = hh - dy.abs();
                    if pen_x > 0.0 && pen_y > 0.0 {
                        let top = p.pos.y - p.radius;
                        if prev_foot <= top + 16.0 && dy < 0.0 {
                            self.benders[i].pos.y = top - BENDER_H * 0.5;
                            self.benders[i].vel.y = self.benders[i].vel.y.min(0.0);
                            self.benders[i].on_ground = true;
                            self.benders[i].on_ice = true;
                        } else if p.kind == ParticleKind::Ice && pen_x < pen_y {
                            let s = if dx >= 0.0 { 1.0 } else { -1.0 };
                            self.benders[i].pos.x += s * (pen_x * 0.55);
                        }
                    }
                }
            }

            // 2d. Air Temple Floating Static Platforms
            for plat in &self.platforms {
                if self.benders[i].pos.x + BENDER_W * 0.45 >= plat.x
                    && self.benders[i].pos.x - BENDER_W * 0.45 <= plat.x + plat.w
                    && self.benders[i].vel.y >= -10.0
                    && prev_foot <= plat.y + 18.0
                    && self.benders[i].foot_y() >= plat.y
                {
                    self.benders[i].pos.y = plat.y - BENDER_H * 0.5;
                    self.benders[i].vel.y = 0.0;
                    self.benders[i].on_ground = true;
                }
            }

            // 3. Rock-solid stage terrain collision (prevents high-speed tunneling & pit-wall clipping!)
            let cur_x = self.benders[i].pos.x;
            let foot_samples = [cur_x, cur_x - 9.0, cur_x + 9.0];
            let mut best_surf: Option<f32> = None;
            for sx in foot_samples {
                if let Some(sy) = self.terrain_surface_at(sx) {
                    best_surf = Some(match best_surf {
                        Some(prev) => prev.min(sy),
                        None => sy,
                    });
                }
            }
            if let Some(surf_y) = best_surf {
                if self.benders[i].foot_y() >= surf_y {
                    // Always catch landings from above or minor steps (up to 72px) without tunneling!
                    if prev_foot <= surf_y + 72.0 {
                        self.benders[i].pos.y = surf_y - BENDER_H * 0.5;
                        self.benders[i].vel.y = self.benders[i].vel.y.min(0.0);
                        self.benders[i].on_ground = true;
                        self.benders[i].earth_grounded = true;
                        let fcol = (((cur_x - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(TERRAIN_COLS - 1);
                        if self.surface_frost[fcol] > 0.35 {
                            self.benders[i].on_ice = true;
                        }
                        if self.benders[i].meteor_slam {
                            self.benders[i].meteor_slam = false;
                            let slam_pos = self.benders[i].pos;
                            let _ = self.trigger_ground_shockwave(i, slam_pos.x, 1.35);
                            self.carve_crater(slam_pos.x, 1.9, 130.0, CraterStyle::Kinetic);
                            let opp = self.nearest_enemy(i);
                            let d_opp = self.benders[opp].pos - slam_pos;
                            if d_opp.len() < 260.0 {
                                let dmg = 20.0 * (1.0 - d_opp.len() / 290.0).clamp(0.45, 1.0);
                                self.deal_damage(i, opp, dmg, Vec2::new(d_opp.normalized().x * 320.0, -340.0), [138, 255, 206]);
                                if i < 2 { rewards[i] += dmg * 0.10; }
                                if opp < 2 { rewards[opp] -= dmg * 0.07; }
                            }
                            if self.visual_fx {
                                self.screen_shake = (self.screen_shake + 7.5).min(12.0);
                                self.spawn_vfx_burst(slam_pos + Vec2::new(0.0, 20.0), [138, 255, 206], 16, 320.0);
                                self.floating_texts.push(FloatingText {
                                    pos: slam_pos + Vec2::new(0.0, -48.0),
                                    text: "METEOR SLAM!".to_string(),
                                    color: [138, 255, 206],
                                    life: 0.85,
                                });
                                self.push_sfx(SfxEvent::Explosion);
                            }
                        }
                    } else if let Some(center_surf) = self.terrain_surface_at(cur_x) {
                        // Deep inside solid dirt column (e.g. pushed sideways from a deep pit) -> eject upward safely!
                        if self.benders[i].foot_y() >= center_surf {
                            self.benders[i].pos.y = center_surf - BENDER_H * 0.5;
                            self.benders[i].vel.y = self.benders[i].vel.y.min(0.0);
                            self.benders[i].on_ground = true;
                            self.benders[i].earth_grounded = true;
                        }
                    }
                }
            }

            if self.benders[i].pos.y < 36.0 {
                self.benders[i].pos.y = 36.0;
                self.benders[i].vel.y = self.benders[i].vel.y.max(0.0);
            }

            // 4. Ring-out / Volcanic Lava check
            let lava_ko = self.biome == MapBiome::VolcanicCrater
                && (self.benders[i].pos.x < STAGE_LEFT - 10.0 || self.benders[i].pos.x > STAGE_RIGHT + 10.0)
                && self.benders[i].pos.y > FLOOR_Y + 95.0;
            if lava_ko
                || self.benders[i].pos.y > WORLD_H + 35.0
                || self.benders[i].pos.x < -70.0
                || self.benders[i].pos.x > WORLD_W + 70.0
            {
                self.benders[i].offstage_ko = true;
                self.benders[i].hp = 0.0;
                if i < 2 && self.benders.len() == 2 {
                    rewards[i] -= 1.2;
                    rewards[1 - i] += 1.2;
                }
            }
        }

        // 5. Physical Bender <-> Bender body collision & dash/scooter momentum transfer!
        for i in 0..nb {
            if !self.benders[i].is_alive() { continue; }
            for j in (i + 1)..nb {
                if !self.benders[j].is_alive() { continue; }
                let dx = self.benders[j].pos.x - self.benders[i].pos.x;
                let dy = self.benders[j].pos.y - self.benders[i].pos.y;
                if dx.abs() < BENDER_W && dy.abs() < BENDER_H * 0.85 {
                    let s = if dx >= 0.0 { 1.0 } else { -1.0 };
                    let pen = (BENDER_W - dx.abs()) * 0.5;
                    self.benders[i].pos.x -= s * pen;
                    self.benders[j].pos.x += s * pen;
                    let rel_vx = self.benders[i].vel.x - self.benders[j].vel.x;
                    if rel_vx * s > 40.0 {
                        let imp = (rel_vx * 0.45).clamp(-320.0, 320.0);
                        self.benders[j].vel.x += imp;
                        self.benders[i].vel.x -= imp * 0.5;
                    }
                }
            }
        }
    }

    fn spawn_vfx_burst(&mut self, origin: Vec2, color: [u8; 3], count: usize, speed: f32) {
        if !self.visual_fx {
            return;
        }
        for _ in 0..count {
            let ang = next_f32_range(&mut self.rng_state, 0.0, std::f32::consts::TAU);
            let spd = next_f32_range(&mut self.rng_state, speed * 0.35, speed);
            let life = next_f32_range(&mut self.rng_state, 0.22, 0.52);
            let (sa, ca) = ang.sin_cos();
            self.vfx.push(VfxSpark {
                pos: origin,
                vel: Vec2::new(ca * spd, sa * spd - 45.0),
                color,
                size: next_f32_range(&mut self.rng_state, 2.5, 5.5),
                life,
                max_life: life,
                gravity_scale: 0.45,
            });
        }
        if self.vfx.len() > MAX_VFX_SPARKS {
            let excess = self.vfx.len() - MAX_VFX_SPARKS;
            self.vfx.drain(0..excess);
        }
    }

    fn deal_damage(&mut self, attacker: usize, victim: usize, dmg: f32, kb: Vec2, color: [u8; 3]) {
        let v = &mut self.benders[victim];
        if !v.is_alive() {
            return;
        }
        let (eff_dmg, armor_kb) = if v.crystal_armor > 0.0 {
            (dmg * 0.65, 0.60)
        } else {
            (dmg, 1.0)
        };
        v.hp = (v.hp - eff_dmg).max(0.0);
        let water_shield_kb = if v.element == Element::Water && v.shield_timer > 0.0 { 0.70 } else { 1.0 };
        let kb_scale = v.element.knockback_scale() * armor_kb * water_shield_kb;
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
