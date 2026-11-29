use elementa_rl::rl::BrainPool;
use elementa_rl::sim::{Action, Arena, Element};
use elementa_rl::tournament::run_round_robin;

#[test]
fn water_recoil_and_earth_pillar_enable_vertical_launch() {
    // Waterbender aiming straight down (aim=6) fires Hydro Stream and launches upward via recoil
    let mut arena = Arena::new(Element::Water, Element::Earth, false);
    let initial_y = arena.benders[0].pos.y;
    let water_down = Action {
        move_dir: 1,
        jump: 0,
        aim: 6, // South (downward)
        ability: 1,
    };
    let earth_pillar_down = Action {
        move_dir: 1,
        jump: 0,
        aim: 6, // Underfoot Earth Pillar launch
        ability: 2,
    };
    arena.step([water_down, earth_pillar_down]);
    assert!(arena.benders[0].vel.y < -150.0, "Water recoil should propel upward");
    assert!(arena.benders[1].vel.y < -400.0, "Earth pillar underfoot should launch skyward");
    assert!(!arena.pillars.is_empty(), "Earth pillar should spawn physically");

    // Step a few frames to confirm vertical lift
    for _ in 0..8 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(arena.benders[0].pos.y < initial_y);
    assert!(arena.benders[1].pos.y < initial_y);
}

#[test]
fn avatar_wields_all_four_elements_and_awakens_avatar_state() {
    let mut arena = Arena::new(Element::Avatar, Element::Fire, false);
    // Cast all 4 elemental slots (Fireball, Hydro Stream, Earth Pillar, Air Gust)
    for slot in 1..=4 {
        arena.benders[0].chi = 100.0;
        arena.step([
            Action {
                move_dir: 1,
                jump: 0,
                aim: 0,
                ability: slot,
            },
            Action::default(),
        ]);
    }
    assert_eq!(arena.benders[0].ability_uses, [1, 1, 1, 1]);

    // Drop Avatar HP below 38% and verify Avatar State triggers
    arena.benders[0].hp = arena.benders[0].max_hp * 0.30;
    arena.step([Action::default(), Action::default()]);
    assert!(arena.benders[0].avatar_state_used);
    assert!(arena.benders[0].avatar_state_timer > 4.0);
}

#[test]
fn ppo_training_updates_weights_without_nans_and_checkpoints_roundtrip() {
    let mut pool = BrainPool::new();
    let before_w = pool.nets[Element::Avatar.index()].fc1.w[0];

    let metrics = pool.train_iteration(5, 128);
    assert!(metrics.policy_loss.is_finite());
    assert!(metrics.value_loss.is_finite());
    assert!(metrics.entropy.is_finite());
    assert!(pool.total_env_steps >= 512);

    let after_w = pool.nets[Element::Avatar.index()].fc1.w[0];
    assert_ne!(before_w, after_w, "PPO Adam step should update network weights");

    // Round-trip save & load
    let tmp = std::env::temp_dir().join("elementa_rl_test_models");
    let _ = std::fs::remove_dir_all(&tmp);
    pool.save_dir(&tmp).expect("save_dir should succeed");

    let mut loaded = BrainPool::new();
    let count = loaded.load_dir(&tmp).expect("load_dir should succeed");
    assert_eq!(count, Element::COUNT);
    assert_eq!(
        loaded.nets[Element::Avatar.index()].fc1.w[0],
        pool.nets[Element::Avatar.index()].fc1.w[0]
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn five_element_tournament_runs_cleanly() {
    let pool = BrainPool::new();
    let summary = run_round_robin(&pool, 2);
    assert_eq!(summary.leaderboard.len(), Element::COUNT);
    for (_, _, games, _) in &summary.leaderboard {
        assert_eq!(*games, 8); // 4 opponents * 2 rounds
    }
}
