use serde::{Deserialize, Serialize};
use std::fmt;

/// The 4 classic bending elements plus the Avatar who wields all four.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Element {
    Fire = 0,
    Water = 1,
    Earth = 2,
    Air = 3,
    Avatar = 4,
}

impl Element {
    pub const ALL: [Element; 5] = [
        Element::Fire,
        Element::Water,
        Element::Earth,
        Element::Air,
        Element::Avatar,
    ];

    pub const COUNT: usize = 5;

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i % Self::COUNT]
    }

    pub fn name(self) -> &'static str {
        match self {
            Element::Fire => "Fire",
            Element::Water => "Water",
            Element::Earth => "Earth",
            Element::Air => "Air",
            Element::Avatar => "Avatar",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Element::Fire => "fire",
            Element::Water => "water",
            Element::Earth => "earth",
            Element::Air => "air",
            Element::Avatar => "avatar",
        }
    }

    /// Primary RGB color for rendering.
    pub fn primary_rgb(self) -> [u8; 3] {
        match self {
            Element::Fire => [255, 92, 43],
            Element::Water => [41, 182, 246],
            Element::Earth => [161, 136, 127],
            Element::Air => [178, 235, 242],
            Element::Avatar => [0, 229, 255],
        }
    }

    /// Accent RGB color for aura/effects.
    pub fn accent_rgb(self) -> [u8; 3] {
        match self {
            Element::Fire => [255, 193, 7],
            Element::Water => [129, 212, 250],
            Element::Earth => [121, 85, 72],
            Element::Air => [224, 247, 250],
            Element::Avatar => [224, 64, 251],
        }
    }

    pub fn max_hp(self) -> f32 {
        match self {
            Element::Earth => 115.0,
            Element::Avatar => 115.0,
            _ => 100.0,
        }
    }

    pub fn move_speed(self) -> f32 {
        match self {
            Element::Air => 355.0,
            Element::Fire => 315.0,
            Element::Avatar => 325.0,
            Element::Water => 300.0,
            Element::Earth => 270.0,
        }
    }

    pub fn jump_speed(self) -> f32 {
        match self {
            Element::Air => 640.0,
            Element::Avatar => 600.0,
            Element::Fire => 560.0,
            Element::Water => 550.0,
            Element::Earth => 520.0,
        }
    }

    /// Names of the 4 ability slots for telemetry and UI.
    pub fn ability_names(self) -> [&'static str; 4] {
        match self {
            Element::Fire => ["Fireball", "Flame Wave", "Fire Jet", "—"],
            Element::Water => ["Hydro Stream", "Ice Lance", "Water Barrier", "—"],
            Element::Earth => ["Boulder Toss", "Earth Pillar", "Seismic Slam", "—"],
            Element::Air => ["Air Gust", "Air Scooter", "Tornado", "—"],
            Element::Avatar => ["Fireball", "Hydro Stream", "Earth Pillar", "Air Gust"],
        }
    }

    /// Chi cost for ability slot `0..4`.
    pub fn ability_chi_cost(self, slot: usize) -> f32 {
        match (self, slot) {
            (Element::Fire, 0) => 12.0,
            (Element::Fire, 1) => 26.0,
            (Element::Fire, 2) => 20.0,

            (Element::Water, 0) => 8.0,
            (Element::Water, 1) => 18.0,
            (Element::Water, 2) => 24.0,

            (Element::Earth, 0) => 16.0,
            (Element::Earth, 1) => 22.0,
            (Element::Earth, 2) => 28.0,

            (Element::Air, 0) => 14.0,
            (Element::Air, 1) => 12.0,
            (Element::Air, 2) => 28.0,

            (Element::Avatar, 0) => 12.0,
            (Element::Avatar, 1) => 9.0,
            (Element::Avatar, 2) => 20.0,
            (Element::Avatar, 3) => 14.0,

            _ => 999.0,
        }
    }

    /// Cooldown in seconds for ability slot `0..4`.
    pub fn ability_cooldown(self, slot: usize) -> f32 {
        match (self, slot) {
            (Element::Fire, 0) => 0.35,
            (Element::Fire, 1) => 1.25,
            (Element::Fire, 2) => 0.90,

            (Element::Water, 0) => 0.16,
            (Element::Water, 1) => 0.85,
            (Element::Water, 2) => 1.60,

            (Element::Earth, 0) => 0.65,
            (Element::Earth, 1) => 0.95,
            (Element::Earth, 2) => 1.80,

            (Element::Air, 0) => 0.50,
            (Element::Air, 1) => 0.45,
            (Element::Air, 2) => 2.10,

            (Element::Avatar, 0) => 0.40,
            (Element::Avatar, 1) => 0.18,
            (Element::Avatar, 2) => 1.05,
            (Element::Avatar, 3) => 0.55,

            _ => 99.0,
        }
    }
}

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}
