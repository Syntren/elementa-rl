use serde::{Deserialize, Serialize};

pub const WORLD_W: f32 = 1200.0;
pub const WORLD_H: f32 = 680.0;
pub const FLOOR_Y: f32 = 610.0;
pub const GRAVITY: f32 = 1050.0;
pub const DT: f32 = 1.0 / 60.0;
pub const MAX_EPISODE_STEPS: u32 = 1800; // 30 seconds at 60 FPS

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

/// Axis-aligned rectangle in world coordinates (y grows downward).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub fn left(&self) -> f32 {
        self.x
    }
    #[inline]
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    #[inline]
    pub fn top(&self) -> f32 {
        self.y
    }
    #[inline]
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    #[inline]
    pub fn center(&self) -> Vec2 {
        Vec2::new(self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    #[inline]
    pub fn intersects_circle(&self, c: Vec2, r: f32) -> bool {
        let closest_x = c.x.clamp(self.left(), self.right());
        let closest_y = c.y.clamp(self.top(), self.bottom());
        let dx = c.x - closest_x;
        let dy = c.y - closest_y;
        dx * dx + dy * dy <= r * r
    }
}

/// 8-way compass aim direction converted to unit vector.
pub fn aim_index_to_dir(idx: usize) -> Vec2 {
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),          // 0: East
        (0.7071, -0.7071),   // 1: North-East
        (0.0, -1.0),         // 2: North (Up)
        (-0.7071, -0.7071),  // 3: North-West
        (-1.0, 0.0),         // 4: West
        (-0.7071, 0.7071),   // 5: South-West
        (0.0, 1.0),          // 6: South (Down — enables recoil flight!)
        (0.7071, 0.7071),    // 7: South-East
    ];
    let (x, y) = DIRS[idx % 8];
    Vec2::new(x, y)
}
