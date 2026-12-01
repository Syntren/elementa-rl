use elementa_rl::rl::BrainPool;
use elementa_rl::sim::{Action, Arena, ElemParticle, Element, ParticleKind, Vec2};
use elementa_rl::tournament::run_video_tournament;

#[test]
fn everest_carves_terrain_pit_and_spawns_earth_block() {
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    assert!(arena.terrain_depth.iter().all(|&d| d == 0.0));

    let carve_medium = Action {
        move_dir: 1,
        jump: 0,
        cursor_angle: 0,
        cursor_range: 0,
        bend_mode: 1,
    };
    arena.step([carve_medium, Action::default()]);

    assert!(!arena.blocks.is_empty(), "Everest should spawn a rigid EarthBlock");
    assert!(
        arena.terrain_depth.iter().any(|&d| d > 30.0),
        "Carving earth should excavate a real hole in the stage terrain"
    );
}

#[test]
fn water_sph_fluid_spreads_and_freezes_to_ice() {
    let mut arena = Arena::new(Element::Water, Element::Fire, false);
    let center = Vec2::new(500.0, 480.0);
    for i in 0..8 {
        arena.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            center + Vec2::new((i as f32) * 1.5, 0.0),
            Vec2::ZERO,
            7.5,
            5.0,
        ));
    }
    let init_span = arena.particles.iter().map(|p| p.pos.x).fold(f32::NEG_INFINITY, f32::max)
        - arena.particles.iter().map(|p| p.pos.x).fold(f32::INFINITY, f32::min);

    for _ in 0..12 {
        arena.step([Action::default(), Action::default()]);
    }
    let after_span = arena.particles.iter().map(|p| p.pos.x).fold(f32::NEG_INFINITY, f32::max)
        - arena.particles.iter().map(|p| p.pos.x).fold(f32::INFINITY, f32::min);
    assert!(
        after_span > init_span + 6.0,
        "SPH hydrostatic pressure should spread water fluid outward (init={:.1}, after={:.1})",
        init_span,
        after_span
    );

    arena.benders[0].pos = center - Vec2::new(64.0, 0.0);
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, bend_mode: 3 },
        Action::default(),
    ]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Ice),
        "Winter's Freeze mode should turn fluid water into solid Ice"
    );
}

#[test]
fn winter_cannot_jump_off_water_but_can_float_on_it() {
    let mut arena = Arena::new(Element::Water, Element::Fire, false);
    arena.benders[0].pos = Vec2::new(500.0, 320.0);
    arena.benders[0].vel = Vec2::ZERO;
    let foot_y = arena.benders[0].foot_y();
    for i in 0..6 {
        arena.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            Vec2::new(485.0 + (i as f32) * 6.0, foot_y + 6.0),
            Vec2::ZERO,
            8.0,
            5.0,
        ));
    }
    // Attempt to jump while floating on water -> should NOT get jump impulse (-510)!
    arena.step([
        Action { move_dir: 1, jump: 1, cursor_angle: 0, cursor_range: 0, bend_mode: 0 },
        Action::default(),
    ]);
    assert!(
        arena.benders[0].riding_element,
        "Winter should be buoyantly supported on fluid water"
    );
    assert!(
        !arena.benders[0].on_ground,
        "Fluid water should NOT count as solid ground for jumping"
    );
    assert!(
        arena.benders[0].vel.y > -100.0,
        "Winter should not be able to bunny-hop jump off liquid water (vy={})",
        arena.benders[0].vel.y
    );
}

#[test]
fn fenix_blue_fire_jet_propels_upward_for_flight() {
    let mut arena = Arena::new(Element::Fire, Element::Water, false);
    // Aim Blue Fire straight down (angle 9 = Down) -> Newton's 3rd law rocket thrust lifts Fenix!
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 9, cursor_range: 1, bend_mode: 3 },
        Action::default(),
    ]);
    assert!(
        arena.benders[0].vel.y < -150.0,
        "Downward Blue Fire Jet should propel Fenix upward (vy={})",
        arena.benders[0].vel.y
    );
}

#[test]
fn earth_shatter_and_physical_orbit_shield_work() {
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    // Mode 3 with range 0 -> spawns physical orbiting EarthShard shield!
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, bend_mode: 3 },
        Action::default(),
    ]);
    let orbit_shards = arena
        .particles
        .iter()
        .filter(|p| p.kind == ParticleKind::EarthShard && p.shield_orbit > 0.0)
        .count();
    assert!(
        orbit_shards >= 4,
        "Everest should be able to create a physical orbiting EarthShard shield"
    );
}

#[test]
fn air_bending_injects_physical_gas_wind_field() {
    let mut arena = Arena::new(Element::Air, Element::Fire, false);
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, bend_mode: 3 },
        Action::default(),
    ]);
    let wind_ahead = arena.wind.sample(arena.benders[0].pos + Vec2::new(90.0, 0.0));
    assert!(
        wind_ahead.x > 100.0,
        "Air Gust should inject real gas velocity into the 2D WindField (got {:?})",
        wind_ahead
    );
}

#[test]
fn canonical_mirroring_is_exact_involution() {
    for move_dir in 0..3 {
        for angle in 0..12 {
            let a = Action {
                move_dir,
                jump: 1,
                cursor_angle: angle,
                cursor_range: 1,
                bend_mode: 3,
            };
            assert_eq!(a.mirrored().mirrored(), a);
        }
    }
    assert_eq!(Action { cursor_angle: 0, ..Default::default() }.mirrored().cursor_angle, 6);
    assert_eq!(Action { cursor_angle: 3, ..Default::default() }.mirrored().cursor_angle, 3);
    assert_eq!(Action { cursor_angle: 9, ..Default::default() }.mirrored().cursor_angle, 9);
}

#[test]
fn elemental_interactions_steam_melt_and_water_lightning() {
    let mut arena = Arena::new(Element::Water, Element::Fire, false);

    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, bend_mode: 1 },
        Action::default(),
    ]);
    let water_pos = arena.particles[0].pos;
    arena.particles.push(ElemParticle::new(
        1,
        ParticleKind::Fire,
        water_pos + Vec2::new(4.0, 0.0),
        Vec2::ZERO,
        8.0,
        2.0,
    ));
    arena.step([Action::default(), Action::default()]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Fire + Water contact should produce Steam"
    );

    let mut arena2 = Arena::new(Element::Fire, Element::Water, false);
    let w_pos = arena2.benders[1].pos;
    arena2.particles.push(ElemParticle::new(
        1,
        ParticleKind::Water,
        arena2.benders[0].pos + Vec2::new(80.0, 0.0),
        Vec2::ZERO,
        8.0,
        4.0,
    ));
    arena2.particles.push(ElemParticle::new(
        1,
        ParticleKind::Water,
        w_pos + Vec2::new(0.0, 10.0),
        Vec2::ZERO,
        8.0,
        4.0,
    ));
    let hp_before = arena2.benders[1].hp;
    arena2.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, bend_mode: 4 },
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

    let metrics = pool.train_iteration(5, 256);
    assert!(metrics.policy_loss.is_finite());
    assert!(metrics.value_loss.is_finite());
    assert!(metrics.entropy.is_finite());
    assert!(metrics.approx_kl.is_finite());
    assert_ne!(before, pool.nets[Element::Avatar.index()].fc1.w[0]);

    let summary = run_video_tournament(&pool);
    assert_eq!(summary.group_matches.len(), 6);
    assert_eq!(summary.podium.len(), 3);
}

#[test]
fn bender_never_falls_through_solid_ground_at_high_speed() {
    let mut arena = Arena::new(Element::Fire, Element::Water, false);
    // Drop Fenix from right above the stage at max terminal velocity (850 px/s)
    arena.benders[0].pos = Vec2::new(640.0, 520.0);
    arena.benders[0].vel = Vec2::new(0.0, 850.0);
    for _ in 0..15 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.benders[0].is_alive() && arena.benders[0].pos.y <= 560.0,
        "Bender must never tunnel through solid terrain (y={})",
        arena.benders[0].pos.y
    );
}

#[test]
fn sighted_84_dim_observation_detects_opponent_shield_cursor_and_own_matter() {
    use elementa_rl::sim::OBS_DIM;
    assert_eq!(OBS_DIM, 84);

    let mut arena = Arena::new(Element::Water, Element::Earth, false);
    // Water spawns a wave in front of itself; Earth activates orbiting EarthShard shield & aims Push cursor.
    let water_wave = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, bend_mode: 1 };
    let earth_shield = Action { move_dir: 1, jump: 0, cursor_angle: 6, cursor_range: 0, bend_mode: 3 };
    arena.step([water_wave, earth_shield]);

    let obs = arena.observe(0);
    assert_eq!(obs.len(), 84);
    assert!(obs.iter().all(|v| v.is_finite()), "All 84 observation features must be finite");

    // Opponent orbit shield density (index 18 + 11 = 29) should be > 0
    assert!(
        obs[29] > 0.0,
        "Water should see Earth's active physical orbiting shield (obs[29]={})",
        obs[29]
    );
    // Opponent cursor cast direction (index 18 + 15 = 33) should be non-zero
    assert!(
        obs[33].abs() > 0.0,
        "Water should see Earth's active cursor Push/Pull direction (obs[33]={})",
        obs[33]
    );
    // Own elemental matter centroid dx (index 45) should be non-zero because Water spawned droplets
    assert!(
        obs[45].abs() > 0.0,
        "Water should see its own spawned water centroid (obs[45]={})",
        obs[45]
    );
    // Nearest hostile particle slot (index 62..68) should detect Earth's orbiting shard with is_orbit_shield == 1.0
    assert!(
        obs[67] > 0.5 || obs[73] > 0.5 || obs[79] > 0.5,
        "Water should detect that hostile particles are orbiting shield shards"
    );
}
