use serde::{Deserialize, Serialize};

pub const WORLD_W: f32 = 1280.0;
pub const WORLD_H: f32 = 720.0;

/// Elevated flat island stage with open ring-out ledges on both left and right.
pub const STAGE_LEFT: f32 = 140.0;
pub const STAGE_RIGHT: f32 = 1140.0;
pub const FLOOR_Y: f32 = 560.0;
pub const TERRAIN_COLS: usize = 25;
pub const TERRAIN_COL_W: f32 = (STAGE_RIGHT - STAGE_LEFT) / TERRAIN_COLS as f32; // 40.0

pub const GRAVITY: f32 = 980.0;
pub const DT: f32 = 1.0 / 60.0;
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

impl std::ops::Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

/// 12-way target cursor angle (every 30 degrees) converted to unit vector.
pub fn angle_index_to_dir(idx: usize) -> Vec2 {
    let rad = (idx % 12) as f32 * (std::f32::consts::TAU / 12.0);
    // y grows downward, so negate sin so idx=3 is straight Up and idx=9 is straight Down
    Vec2::new(rad.cos(), -rad.sin())
}

/// Cursor distance from bender center for near (0 = riding/shield) vs far (1 = throwing/sniping).
pub fn range_index_to_dist(idx: usize) -> f32 {
    match idx % 2 {
        0 => 64.0,
        _ => 170.0,
    }
}
