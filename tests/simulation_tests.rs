use elementa_rl::rl::BrainPool;
use elementa_rl::sim::{Action, Arena, Element, ParticleKind, Vec2};
use elementa_rl::tournament::run_video_tournament;

#[test]
fn everest_carves_terrain_pit_and_spawns_earth_block() {
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    assert!(arena.terrain_depth.iter().all(|&d| d == 0.0));

    let carve_medium = Action {
        move_dir: 1,
        jump: 0,
        cursor_angle: 0, // East
        cursor_range: 0, // Near
        bend_mode: 1,    // Medium block from terrain
    };
    arena.step([carve_medium, Action::default()]);

    assert!(!arena.blocks.is_empty(), "Everest should spawn a rigid EarthBlock");
    assert!(
        arena.terrain_depth.iter().any(|&d| d > 30.0),
        "Carving earth should excavate a real hole in the stage terrain"
    );
}

#[test]
fn elemental_interactions_steam_melt_and_water_lightning() {
    let mut arena = Arena::new(Element::Water, Element::Fire, false);

    // Spawn Water and Fire right next to each other -> should react into Steam!
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, bend_mode: 1 },
        Action::default(),
    ]);
    // Move Fire particle onto Water particle
    let water_pos = arena.particles[0].pos;
    arena.particles.push(elementa_rl::sim::ElemParticle {
        owner: 1,
        kind: ParticleKind::Fire,
        pos: water_pos + Vec2::new(4.0, 0.0),
        vel: Vec2::ZERO,
        radius: 8.0,
        ttl: 2.0,
        electrified: 0.0,
    });
    arena.step([Action::default(), Action::default()]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Fire + Water contact should produce Steam"
    );

    // Test Lightning conducting through Water puddle
    let mut arena2 = Arena::new(Element::Fire, Element::Water, false);
    let w_pos = arena2.benders[1].pos;
    // Place a water puddle touching Fenix's lightning path AND Winter's feet
    arena2.particles.push(elementa_rl::sim::ElemParticle {
        owner: 1,
        kind: ParticleKind::Water,
        pos: arena2.benders[0].pos + Vec2::new(80.0, 0.0),
        vel: Vec2::ZERO,
        radius: 8.0,
        ttl: 4.0,
        electrified: 0.0,
    });
    arena2.particles.push(elementa_rl::sim::ElemParticle {
        owner: 1,
        kind: ParticleKind::Water,
        pos: w_pos + Vec2::new(0.0, 10.0),
        vel: Vec2::ZERO,
        radius: 8.0,
        ttl: 4.0,
        electrified: 0.0,
    });
    let hp_before = arena2.benders[1].hp;
    arena2.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, bend_mode: 4 }, // Lightning
        Action::default(),
    ]);
    assert!(
        arena2.benders[1].hp < hp_before,
        "Lightning touching water should conduct and shock opponent standing in water"
    );
}

#[test]
fn aaizen_avatar_wields_all_four_elements() {
    let mut arena = Arena::new(Element::Avatar, Element::Fire, false);
    for mode in 1..=5 {
        arena.benders[0].chi = 100.0;
        arena.step([
            Action {
                move_dir: 1,
                jump: 0,
                cursor_angle: 0,
                cursor_range: 1,
                bend_mode: mode,
            },
            Action::default(),
        ]);
    }
    assert!(arena.benders[0].mode_uses[1] >= 1);
    assert!(arena.benders[0].mode_uses[2] >= 1);
    assert!(arena.benders[0].mode_uses[3] >= 1);
    assert!(arena.benders[0].mode_uses[4] >= 1);
    assert!(arena.benders[0].mode_uses[5] >= 1);
    assert!(!arena.blocks.is_empty(), "Aaizen should be able to earthbend blocks");
}

#[test]
fn ppo_updates_and_video_tournament_run_cleanly() {
    let mut pool = BrainPool::new();
    let before = pool.nets[Element::Avatar.index()].fc1.w[0];

    let metrics = pool.train_iteration(5, 128);
    assert!(metrics.policy_loss.is_finite());
    assert!(metrics.value_loss.is_finite());
    assert!(metrics.entropy.is_finite());
    assert_ne!(before, pool.nets[Element::Avatar.index()].fc1.w[0]);

    let summary = run_video_tournament(&pool);
    assert_eq!(summary.group_matches.len(), 6);
    assert_eq!(summary.podium.len(), 3);
}
