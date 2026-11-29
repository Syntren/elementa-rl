pub mod nn;
pub mod ppo;
pub mod trainer;

pub use nn::{ActorCriticNet, PolicyProbs};
pub use ppo::{PpoConfig, UpdateMetrics};
pub use trainer::{BrainPool, ElementStats};
