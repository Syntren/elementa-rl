#[cfg(feature = "gpu")]
pub mod gpu;
pub mod nn;
pub mod ppo;
pub mod trainer;

pub use nn::{ActorCriticNet, ForwardTrace, PolicyProbs};
pub use ppo::{PpoConfig, UpdateMetrics};
pub use trainer::{BrainPool, ComputeDevice, ElementStats};
