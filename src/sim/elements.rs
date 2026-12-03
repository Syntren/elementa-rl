use serde::{Deserialize, Serialize};
use std::fmt;

/// The 5 benders:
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

    pub fn primary_rgb(self) -> [u8; 3] {
        match self {
            Element::Water => [52, 168, 255],
            Element::Earth => [134, 198, 92],
            Element::Fire => [255, 108, 44],
            Element::Air => [238, 206, 102],
            Element::Avatar => [72, 212, 255],
        }
    }

    pub fn max_hp(self) -> f32 {
        match self {
            Element::Earth => 118.0,
            Element::Avatar => 115.0,
            _ => 100.0,
        }
    }

    pub fn knockback_scale(self) -> f32 {
        match self {
            Element::Earth => 0.76,
            Element::Avatar => 0.90,
            Element::Water => 0.95,
            Element::Fire => 0.98,
            Element::Air => 1.05,
        }
    }

    pub fn move_speed(self) -> f32 {
        match self {
            Element::Air => 320.0,
            Element::Avatar => 298.0,
            Element::Fire => 288.0,
            Element::Water => 278.0,
            Element::Earth => 260.0,
        }
    }

    pub fn jump_speed(self) -> f32 {
        match self {
            Element::Air => 570.0,
            Element::Avatar => 535.0,
            Element::Fire => 515.0,
            Element::Water => 510.0,
            Element::Earth => 492.0,
        }
    }

    /// Names of the 7 bend modes (`0..7`) for telemetry and UI.
    pub fn bend_mode_names(self) -> [&'static str; 7] {
        match self {
            Element::Water => [
                "Rest",
                "Water Wave >",
                "Magnet / Lift <",
                "Freeze Ice",
                "Water Shield",
                "Tidal Surge >",
                "Water Jet >>>",
            ],
            Element::Earth => [
                "Rest",
                "Block / Monolith >",
                "Lift / Basalt <",
                "Shards / Cleave (X)",
                "Spike / Ripple",
                "Hurl / Shrapnel >",
                "Rock Stream >>>",
            ],
            Element::Fire => [
                "Rest",
                "Flamethrower >>>",
                "Sustain / Compress <",
                "Blue Jet (Fly)",
                "Lightning",
                "Throw Ball >",
                "Combustion *",
            ],
            Element::Air => [
                "Rest",
                "Air Blast >",
                "Air Pull / Sustain <",
                "Air Gust >",
                "Air Ring Shield",
                "Air Vortex",
                "Air Jet >>>",
            ],
            Element::Avatar => [
                "Rest",
                "Fire / Blue Jet",
                "Water Magnet <",
                "Earth / Shards",
                "Air Blast/Ring",
                "Ice / Lightning",
                "Elem Stream >>>",
            ],
        }
    }
}

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.bender_name())
    }
}
