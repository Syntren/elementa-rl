use serde::{Deserialize, Serialize};

pub const WORLD_W: f32 = 1920.0;
pub const WORLD_H: f32 = 1080.0;

/// Much larger elevated island stage (1560px wide!) with open ring-out ledges on left & right.
pub const STAGE_LEFT: f32 = 180.0;
pub const STAGE_RIGHT: f32 = 1740.0;
pub const FLOOR_Y: f32 = 820.0;
/// Maximum depth Earthbenders can excavate before hitting the indestructible basalt bedrock layer!
pub const MAX_DIG_DEPTH: f32 = 135.0;
pub const BEDROCK_Y: f32 = FLOOR_Y + MAX_DIG_DEPTH; // 955.0
pub const TERRAIN_COLS: usize = 39;
pub const TERRAIN_COL_W: f32 = (STAGE_RIGHT - STAGE_LEFT) / TERRAIN_COLS as f32; // 40.0

/// 2D Eulerian gas/wind velocity field covering the large arena (48x27 cells of 40x40 px).
pub const WIND_COLS: usize = 48;
pub const WIND_ROWS: usize = 27;
pub const WIND_CELL: f32 = 40.0;

pub const GRAVITY: f32 = 980.0;
pub const DT: f32 = 1.0 / 60.0;
/// Number of 60 FPS physics sub-steps per RL decision (15 Hz decisions -> 4x faster & smoother RL!).
pub const ACTION_REPEAT: usize = 4;
pub const MAX_EPISODE_STEPS: u32 = 1800; // 30 seconds at 60 FPS

/// Tall rectangular pixel-art bender dimensions (matching the video's proportions).
pub const BENDER_W: f32 = 28.0;
pub const BENDER_H: f32 = 52.0;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn len_sq(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            Self::new(self.x / l, self.y / l)
        } else {
            Self::new(1.0, 0.0)
        }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f32 {
        (self - other).len()
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }
}

impl std::ops::Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl std::ops::AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl std::ops::Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl std::ops::SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl std::ops::Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

const SQRT3_2: f32 = 0.866_025_4;

const ANGLE_DIRS: [Vec2; 12] = [
    Vec2::new(1.0, 0.0),
    Vec2::new(SQRT3_2, -0.5),
    Vec2::new(0.5, -SQRT3_2),
    Vec2::new(0.0, -1.0),
    Vec2::new(-0.5, -SQRT3_2),
    Vec2::new(-SQRT3_2, -0.5),
    Vec2::new(-1.0, 0.0),
    Vec2::new(-SQRT3_2, 0.5),
    Vec2::new(-0.5, SQRT3_2),
    Vec2::new(0.0, 1.0),
    Vec2::new(0.5, SQRT3_2),
    Vec2::new(SQRT3_2, 0.5),
];

/// 12-way target cursor angle (every 30 degrees) converted to unit vector via LUT (zero trig calls!).
#[inline(always)]
pub fn angle_index_to_dir(idx: usize) -> Vec2 {
    ANGLE_DIRS[idx % 12]
}

/// Horizontal mirror of 12-way angle index across the vertical axis (0=E <-> 6=W, 3=Up stays 3, 9=Down stays 9).
#[inline]
pub fn mirror_angle_index(idx: usize) -> usize {
    (18 - (idx % 12)) % 12
}

/// 4-level cursor distance from bender center (0=48px Very Near, 1=96px Close, 2=155px Mid, 3=225px Far).
pub fn range_index_to_dist(idx: usize) -> f32 {
    match idx % 4 {
        0 => 48.0,
        1 => 96.0,
        2 => 155.0,
        _ => 225.0,
    }
}

/// 3-level cursor magnetism / manipulation power multiplier (0=0.65x Precise, 1=1.0x Normal, 2=1.65x Overdrive).
pub fn power_index_to_scale(idx: usize) -> f32 {
    match idx % 3 {
        0 => 0.65,
        1 => 1.00,
        _ => 1.65,
    }
}
