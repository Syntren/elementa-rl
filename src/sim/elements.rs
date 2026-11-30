use serde::{Deserialize, Serialize};
use std::fmt;

/// The 5 benders from the video:
/// Winter (Water), Everest (Earth), Fenix (Fire), Avian (Air), and Aaizen (Avatar).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Element {
    Water = 0,
    Earth = 1,
    Fire = 2,
    Air = 3,
    Avatar = 4,
}

impl Element {
    pub const ALL: [Element; 5] = [
        Element::Water,
        Element::Earth,
        Element::Fire,
        Element::Air,
        Element::Avatar,
    ];

    pub const BASE_FOUR: [Element; 4] = [
        Element::Water,
        Element::Earth,
        Element::Fire,
        Element::Air,
    ];

    pub const COUNT: usize = 5;

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i % Self::COUNT]
    }

    /// Character name from the video.
    pub fn bender_name(self) -> &'static str {
        match self {
            Element::Water => "Winter",
            Element::Earth => "Everest",
            Element::Fire => "Fenix",
            Element::Air => "Avian",
            Element::Avatar => "Aaizen",
        }
    }

    pub fn element_name(self) -> &'static str {
        match self {
            Element::Water => "Water",
            Element::Earth => "Earth",
            Element::Fire => "Fire",
            Element::Air => "Air",
            Element::Avatar => "Avatar",
        }
    }

    pub fn display_title(self) -> &'static str {
        match self {
            Element::Water => "Winter (Water)",
            Element::Earth => "Everest (Earth)",
            Element::Fire => "Fenix (Fire)",
            Element::Air => "Avian (Air)",
            Element::Avatar => "Aaizen (Avatar)",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Element::Water => "winter_water",
            Element::Earth => "everest_earth",
            Element::Fire => "fenix_fire",
            Element::Air => "avian_air",
            Element::Avatar => "aaizen_avatar",
        }
    }

    /// Primary element RGB color (cursor, damage text, highlights).
    pub fn primary_rgb(self) -> [u8; 3] {
        match self {
            Element::Water => [52, 152, 245],
            Element::Earth => [134, 198, 92],
            Element::Fire => [244, 92, 44],
            Element::Air => [235, 200, 95],
            Element::Avatar => [72, 188, 255],
        }
    }

    pub fn max_hp(self) -> f32 {
        match self {
            Element::Earth => 120.0,
            Element::Avatar => 115.0,
            _ => 100.0,
        }
    }

    /// Knockback resistance multiplier (lower = heavier stance, harder to ring out).
    pub fn knockback_scale(self) -> f32 {
        match self {
            Element::Earth => 0.72,
            Element::Avatar => 0.90,
            Element::Water => 0.95,
            Element::Fire => 1.00,
            Element::Air => 1.08,
        }
    }

    pub fn move_speed(self) -> f32 {
        match self {
            Element::Air => 315.0,
            Element::Avatar => 295.0,
            Element::Fire => 285.0,
            Element::Water => 278.0,
            Element::Earth => 262.0,
        }
    }

    pub fn jump_speed(self) -> f32 {
        match self {
            Element::Air => 565.0,
            Element::Avatar => 535.0,
            Element::Fire => 515.0,
            Element::Water => 510.0,
            Element::Earth => 495.0,
        }
    }

    /// Names of the 6 bend modes (`0..6`) for telemetry and UI.
    pub fn bend_mode_names(self) -> [&'static str; 6] {
        match self {
            Element::Water => [
                "Rest",
                "Water Wave >",
                "Draw / Ride <",
                "Freeze Ice",
                "Melt Ice",
                "Tidal Surge >",
            ],
            Element::Earth => [
                "Rest",
                "Medium Block >",
                "Lift / Ride <",
                "Rock Chunks >",
                "Earth Pillar",
                "Hurl Barrage >",
            ],
            Element::Fire => [
                "Rest",
                "Fire Stream >",
                "Swirl Ball <",
                "Blue Fire >",
                "Lightning",
                "Throw Ball >",
            ],
            Element::Air => [
                "Rest",
                "Air Blast >",
                "Air Pull <",
                "Air Gust >",
                "Air Shield",
                "Air Vortex",
            ],
            Element::Avatar => [
                "Rest",
                "Fire / Blue >",
                "Water / Ride <",
                "Earth Block >",
                "Air Blast/Shd",
                "Ice / Lightning",
            ],
        }
    }
}

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.bender_name())
    }
}
