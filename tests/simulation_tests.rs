use elementa_rl::rl::BrainPool;
use elementa_rl::sim::{Action, Arena, EarthBlock, ElemParticle, Element, ParticleKind, Vec2};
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
        cursor_power: 1,
        bend_mode: 1,
     ..Default::default() };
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
    let center = Vec2::new(760.0, 720.0);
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
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 3 , ..Default::default() },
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
    arena.benders[0].pos = Vec2::new(760.0, 520.0);
    arena.benders[0].vel = Vec2::ZERO;
    let foot_y = arena.benders[0].foot_y();
    for i in 0..6 {
        arena.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            Vec2::new(745.0 + (i as f32) * 6.0, foot_y + 6.0),
            Vec2::ZERO,
            8.0,
            5.0,
        ));
    }
    // Attempt to jump while floating on water -> should NOT get jump impulse (-510)!
    arena.step([
        Action { move_dir: 1, jump: 1, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 0 , ..Default::default() },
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
        Action { move_dir: 1, jump: 0, cursor_angle: 9, cursor_range: 1, cursor_power: 1, bend_mode: 3 , ..Default::default() },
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
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 3 , ..Default::default() },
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
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 3 , ..Default::default() },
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
                cursor_power: 1,
                bend_mode: 3,
             ..Default::default() };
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
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 1 , ..Default::default() },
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
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 4 , ..Default::default() },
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
    for mode in 1..=6 {
        arena.benders[0].chi = 100.0;
        arena.step([
            Action {
                move_dir: 1,
                jump: 0,
                cursor_angle: 0,
                cursor_range: 2,
                cursor_power: 1,
                bend_mode: mode,
             ..Default::default() },
            Action::default(),
        ]);
    }
    for m in 1..=6 {
        assert!(arena.benders[0].mode_uses[m] >= 1);
    }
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
    arena.benders[0].pos = Vec2::new(960.0, elementa_rl::sim::FLOOR_Y - 40.0);
    arena.benders[0].vel = Vec2::new(0.0, 850.0);
    for _ in 0..15 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.benders[0].is_alive() && arena.benders[0].pos.y <= elementa_rl::sim::FLOOR_Y,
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
    let water_wave = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 1 , ..Default::default() };
    let earth_shield = Action { move_dir: 1, jump: 0, cursor_angle: 6, cursor_range: 0, cursor_power: 1, bend_mode: 3 , ..Default::default() };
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

#[test]
fn v011_avatar_state_removed_fire_absorb_and_blue_fire_resilience() {
    // 1. Avatar State is removed: low-HP Aaizen gets NO heal and NO avatar_state
    let mut arena = Arena::new(Element::Avatar, Element::Fire, false);
    arena.benders[0].hp = 20.0;
    arena.step([Action::default(), Action::default()]);
    assert_eq!(arena.benders[0].avatar_state, 0.0, "Avatar State must be disabled in v0.11");
    assert!(arena.benders[0].hp <= 20.1, "Aaizen must not auto-heal at low HP");

    // 2. Fenix absorbs self-burn & fires it back
    let mut af = Arena::new(Element::Fire, Element::Water, true);
    af.benders[0].burn_timer = 2.0;
    af.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 2, cursor_power: 1, bend_mode: 1 , ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(af.benders[0].burn_timer, 0.0, "Fenix should extinguish & absorb self-burn when firebending");

    // 3. BlueFire survives vaporizing 1 Water droplet (can vaporize up to 3!)
    let mut ab = Arena::new(Element::Fire, Element::Water, false);
    let pt = Vec2::new(900.0, 600.0);
    ab.particles.push(ElemParticle::new(0, ParticleKind::BlueFire, pt, Vec2::ZERO, 8.5, 2.0));
    ab.particles.push(ElemParticle::new(1, ParticleKind::Water, pt + Vec2::new(4.0, 0.0), Vec2::ZERO, 8.0, 5.0));
    ab.step([Action::default(), Action::default()]);
    assert!(
        ab.particles.iter().any(|p| p.kind == ParticleKind::BlueFire),
        "BlueFire should survive vaporizing a single Water droplet"
    );
    assert!(
        ab.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Water hit by BlueFire should vaporize into Steam"
    );
}

#[test]
fn earth_shards_are_persistent_and_earth_bender_collides_with_own_block() {
    let mut arena = Arena::new(Element::Earth, Element::Water, false);
    // Mode 6 Rock Stream spawns persistent EarthShards
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 2, cursor_power: 1, bend_mode: 6 , ..Default::default() },
        Action::default(),
    ]);
    let initial_shards = arena.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count();
    assert!(initial_shards >= 1, "Rock Stream should carve/shatter EarthShards from soil");

    // Step 120 frames (2 full seconds) — shards on stage must NOT expire by TTL
    for _ in 0..120 {
        arena.step([Action::default(), Action::default()]);
    }
    let after_shards = arena.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count();
    assert!(after_shards >= 1, "EarthShards should persist without expiring on a timer");

    // Place Everest's OWN EarthBlock directly beside Everest and walk into it -> solid collision blocks him!
    arena.blocks.push(elementa_rl::sim::EarthBlock {
        owner: 0,
        pos: arena.benders[0].pos + Vec2::new(32.0, 0.0),
        vel: Vec2::ZERO,
        w: 44.0,
        h: 54.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 50.0,
        max_hp: 50.0,
        heat: 0.0,
        ttl: 10.0,
        is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
    });
    let blk_left = arena.blocks.last().unwrap().pos.x - 22.0;
    for _ in 0..8 {
        arena.step([
            Action { move_dir: 2, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 0 , ..Default::default() },
            Action::default(),
        ]);
    }
    assert!(
        arena.benders[0].pos.x <= blk_left + 4.0,
        "Everest should collide solidly with his own EarthBlock (x={:.1}, blk_left={:.1})",
        arena.benders[0].pos.x,
        blk_left
    );
}

#[test]
fn earthbender_cannot_dig_through_indestructible_bedrock_layer() {
    use elementa_rl::sim::{BEDROCK_Y, MAX_DIG_DEPTH};
    let mut arena = Arena::new(Element::Earth, Element::Water, false);
    let dig_x = arena.benders[0].pos.x + 80.0;
    for _ in 0..10 {
        arena.benders[0].chi = 100.0;
        arena.step([
            Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 4 , ..Default::default() },
            Action::default(),
        ]);
    }
    assert!(
        arena.terrain_depth.iter().all(|&d| d <= MAX_DIG_DEPTH + 0.01),
        "Terrain depth must never exceed MAX_DIG_DEPTH (bedrock)"
    );
    let surf = arena.terrain_surface_at(dig_x);
    assert!(
        surf.is_some() && surf.unwrap() <= BEDROCK_Y + 0.01,
        "Indestructible bedrock must always remain solid beneath excavated pits (got {:?})",
        surf
    );
}

#[test]
fn v09_blue_fire_shield_crystal_armor_and_multi_battle_work() {
    use elementa_rl::sim::{BattleMode, MapBiome, NET_IN};
    assert_eq!(NET_IN, 100);

    // 1. Fenix Overdrive (cursor_power: 2) near Mode 2 -> BlueFire Shield!
    let mut arena = Arena::new(Element::Fire, Element::Earth, false);
    arena.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 2, bend_mode: 2 , ..Default::default() },
        Action { move_dir: 1, jump: 0, cursor_angle: 6, cursor_range: 0, cursor_power: 2, bend_mode: 3 , ..Default::default() },
    ]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::BlueFire && p.shield_orbit > 0.0),
        "Fenix Overdrive Mode 2 near should create a stronger Blue Fire Ring Shield"
    );
    assert!(
        arena.benders[1].crystal_armor > 0.0,
        "Everest Overdrive Mode 3 near should activate Crystal/Metal Armor"
    );

    // 2. 2v2 Team Battle on AirTemple biome with 4 benders & 100-dim recurrent obs
    arena.biome = MapBiome::AirTemple;
    arena.reset_multi(BattleMode::Team2v2, [Element::Water, Element::Earth, Element::Fire, Element::Air]);
    assert_eq!(arena.benders.len(), 4);
    assert_eq!(arena.platforms.len(), 3);
    let obs_mem = arena.observe_with_memory(0);
    assert_eq!(obs_mem.len(), 100);
    assert!(obs_mem.iter().all(|v| v.is_finite()));
    let _ = arena.step_multi(&[Action::default(); 4]);
}

#[test]
fn v010_new_elemental_techniques_work_without_breaking_avatar_or_arch() {
    // Water: Ice Prism Wall (near + Overdrive Mode 4) + Mist Veil (far Mode 4)
    let mut a_w = Arena::new(Element::Water, Element::Fire, true);
    a_w.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 2, bend_mode: 4 , ..Default::default() },
        Action { move_dir: 1, jump: 0, cursor_angle: 6, cursor_range: 2, cursor_power: 0, bend_mode: 6 , ..Default::default() },
    ]);
    assert!(a_w.blocks.iter().any(|b| b.is_ice), "Winter should create an Ice Prism Wall");
    assert!(!a_w.fire_mines.is_empty(), "Fenix Precise Mode 6 should deploy a Fire Mine");

    // Fire: Solar Beam (Overdrive Mode 4) + Air: Air Scooter (Overdrive Mode 4)
    let mut a_fa = Arena::new(Element::Fire, Element::Air, true);
    a_fa.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 2, cursor_power: 2, bend_mode: 4 , ..Default::default() },
        Action { move_dir: 1, jump: 0, cursor_angle: 6, cursor_range: 1, cursor_power: 2, bend_mode: 4 , ..Default::default() },
    ]);
    assert!(!a_fa.solar_beams.is_empty(), "Fenix Overdrive Mode 4 should fire a Solar Beam");
    assert!(a_fa.benders[1].scooter_timer > 0.0, "Avian Overdrive Mode 4 should ride the Air Scooter");

    // Earth: Seismic Ripple (Precise Mode 4) levels pits
    let mut a_e = Arena::new(Element::Earth, Element::Water, false);
    a_e.terrain_depth[10] = 100.0;
    a_e.step([
        Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 0, bend_mode: 4 , ..Default::default() },
        Action::default(),
    ]);
    assert!(a_e.terrain_depth[10] < 60.0, "Seismic Ripple should level dug pits");
}

#[test]
fn v011_three_level_sensei_and_behavioral_cloning_pretrain_work() {
    use elementa_rl::sim::TeacherLevel;
    let mut pool = BrainPool::new();
    let (loss, acc) = pool.pretrain_from_sensei(320, 4, TeacherLevel::Grandmaster);
    assert!(loss.is_finite() && loss > 0.0, "BC cross-entropy loss must be finite (got {})", loss);
    assert!(acc > 0.25, "BC pretraining should learn Lv.3 Sensei bend modes above random chance (acc={:.2})", acc);
}

#[test]
fn v012_persistent_water_shard_merge_boss3v1_and_benchmark_work() {
    use elementa_rl::sim::BattleMode;
    // 1. Water persists indefinitely (does not vanish on TTL!)
    let mut aw = Arena::new(Element::Water, Element::Air, false);
    aw.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(960.0, 790.0), Vec2::ZERO, 8.0, 0.2));
    for _ in 0..40 {
        aw.step([Action::default(), Action::default()]);
    }
    assert!(
        aw.particles.iter().any(|p| p.kind == ParticleKind::Water),
        "Water must persist without expiring on a timer"
    );

    // 2. Boss 3v1 mode spawns 3 allies + 240 HP Boss Aaizen
    aw.reset_multi(BattleMode::Boss3v1, [Element::Water, Element::Earth, Element::Fire, Element::Avatar]);
    assert_eq!(aw.benders.len(), 4);
    assert!((aw.benders[3].max_hp - 240.0).abs() < 0.1, "Boss Aaizen should have 240 HP");
    assert_eq!(aw.benders[0].team, 0);
    assert_eq!(aw.benders[3].team, 1);

    // 3. Balance Benchmark runs cleanly
    let pool = BrainPool::new();
    let bm = pool.benchmark_balance(2);
    assert_eq!(bm.games[0][1], 2);
}


#[test]
fn v013_dual_cursor_weight_surgery_wet_status_and_muon_work() {
    use elementa_rl::rl::nn::{ActorCriticNet, LinearLayer, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS};
    use elementa_rl::rl::{BrainPool, ComputeDevice};
    use elementa_rl::sim::{Action, Arena, CursorDir, Element, NET_IN};

    // 1. Automatic Weight Surgery: migrate v0.12 (100->192->192->31) -> v0.13 (51 logits) losslessly!
    let mut rng = rand::thread_rng();
    let legacy_v012 = ActorCriticNet {
        fc1: LinearLayer::new_xavier(NET_IN, HIDDEN_1, 1.414, &mut rng),
        fc2: LinearLayer::new_xavier(HIDDEN_1, HIDDEN_2, 1.414, &mut rng),
        actor: LinearLayer::new_xavier(HIDDEN_2, 31, 0.05, &mut rng),
        critic: LinearLayer::new_xavier(HIDDEN_2, 1, 1.0, &mut rng),
    };
    assert!(!legacy_v012.matches_current_arch());
    let migrated = legacy_v012.try_migrate_legacy().expect("Weight Surgery should migrate v0.12 -> v0.13");
    assert!(migrated.matches_current_arch());
    assert_eq!(migrated.actor.out_dim, TOTAL_LOGITS);
    assert_eq!(&migrated.actor.b[0..31], &legacy_v012.actor.b[0..31]);

    // 2. Dual-Cursor bending activates second cursor without panicking
    let mut arena = Arena::new(Element::Avatar, Element::Water, true);
    let dual_act = Action {
        move_dir: 1,
        jump: 0,
        cursor_angle: 0,
        cursor_range: 1,
        cursor_power: 1,
        bend_mode: 1,
        left_angle: 3,
        left_range: 1,
        left_power: 1,
        left_mode: 1,
        shape_mode: 0,
    };
    arena.step([dual_act, Action::default()]);
    assert_eq!(arena.benders[0].cursor2_dir, CursorDir::Push);

    // 3. Double-Buffered rollout snapshot + Muon PPO update runs cleanly
    let mut pool = BrainPool::new_with_device(ComputeDevice::Cpu, 64).expect("CPU pool");
    pool.ppo_cfg.use_muon = true;
    let snap = pool.snapshot_for_rollout();
    let pkg = BrainPool::collect_rollout_from_snapshot(&snap, 2, 64);
    let m = pool.apply_rollout_and_update(pkg);
    assert!(m.policy_loss.is_finite() && m.value_loss.is_finite());
}


#[test]
fn v014_steam_persistence_condense_wet_ground_melt_and_heat_drain_work() {
    use elementa_rl::sim::{Action, Arena, EarthBlock, ElemParticle, Element, ParticleKind, Vec2, STAGE_LEFT, TERRAIN_COL_W};

    // 1. Steam persists inside screen bounds (does NOT vanish from ttl!)
    let mut arena = Arena::new(Element::Water, Element::Fire, false);
    arena.particles.push(ElemParticle::new(0, ParticleKind::Steam, Vec2::new(960.0, 500.0), Vec2::ZERO, 12.0, 0.05));
    for _ in 0..20 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Steam must persist until off-screen!"
    );

    // 2. Waterbender condenses Steam -> Water and extracts Water from wet ground!
    let wx = arena.benders[0].pos.x;
    let col = (((wx - STAGE_LEFT) / TERRAIN_COL_W).floor() as usize).min(38);
    arena.surface_wet[col] = 1.0;
    arena.particles.push(ElemParticle::new(0, ParticleKind::Steam, arena.benders[0].pos + Vec2::new(48.0, 0.0), Vec2::ZERO, 12.0, 5.0));
    let pull_act = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 1, bend_mode: 2, ..Default::default() };
    arena.step([pull_act, Action::default()]);
    assert!(arena.surface_wet[col] < 1.0, "Waterbender should extract water from wet terrain!");
    assert!(arena.particles.iter().any(|p| p.kind == ParticleKind::Water), "Condensed/extracted Water must exist!");

    // 3. Bidirectional Ice -> Water melt (Mode 3 Precise power=0)
    arena.particles.clear();
    arena.particles.push(ElemParticle::new(0, ParticleKind::Ice, arena.benders[0].pos + Vec2::new(48.0, 0.0), Vec2::ZERO, 8.5, 5.0));
    let melt_act = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 0, cursor_power: 0, bend_mode: 3, ..Default::default() };
    arena.step([melt_act, Action::default()]);
    assert!(arena.particles.iter().any(|p| p.kind == ParticleKind::Water), "Ice should melt back into Water!");

    // 4. Firebender drains thermal energy from hot EarthBlock -> restores Chi & cools block!
    let mut f_arena = Arena::new(Element::Fire, Element::Earth, false);
    f_arena.benders[0].chi = 40.0;
    f_arena.blocks.push(EarthBlock {
        owner: 1,
        pos: f_arena.benders[0].pos + Vec2::new(60.0, 0.0),
        vel: Vec2::ZERO,
        w: 44.0,
        h: 44.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 60.0,
        max_hp: 60.0,
        heat: 0.9,
        ttl: 8.0,
        is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
    });
    let drain_act = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 2, ..Default::default() };
    f_arena.step([drain_act, Action::default()]);
    assert!(f_arena.blocks[0].heat < 0.85, "Hot block should cool down when Firebender drains heat!");
    assert!(f_arena.benders[0].chi > 40.0, "Firebender should gain Chi from draining hot block!");
}


#[test]
fn v015_mud_wet_block_obsidian_storm_cloud_meteor_and_batch4_work() {
    use elementa_rl::rl::nn::ActorCriticNet;
    use elementa_rl::sim::{Action, Arena, EarthBlock, ElemParticle, Element, ParticleKind, Vec2};

    // 1. Waterbender extracts Water from persistent Mud blobs AND wet EarthBlocks!
    let mut arena = Arena::new(Element::Water, Element::Earth, false);
    let cpos = arena.benders[0].pos + Vec2::new(60.0, 0.0);
    arena.particles.push(ElemParticle::new(0, ParticleKind::Mud, cpos, Vec2::ZERO, 8.5, 0.05));
    arena.blocks.push(EarthBlock {
        owner: 1, pos: cpos + Vec2::new(140.0, -40.0), vel: Vec2::ZERO,
        w: 44.0, h: 44.0, angle: 0.0, ang_vel: 0.0, hp: 60.0, max_hp: 60.0,
        heat: 0.0, ttl: 8.0, is_ice: false, wet: 0.85, is_obsidian: false, is_basalt: false,
    });
    let pull = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 2, ..Default::default() };
    arena.step([pull, Action::default()]);
    assert!(arena.particles.iter().any(|p| p.kind == ParticleKind::Water), "Must extract Water from Mud & wet EarthBlock!");
    assert!(arena.blocks[0].wet < 0.80, "Wet EarthBlock must dry as Water is extracted!");

    // 2. Lava Quenching -> Obsidian (Water + hot EarthBlock heat > 0.70 -> 2x HP, is_obsidian = true)
    let mut q_arena = Arena::new(Element::Water, Element::Earth, false);
    q_arena.blocks.push(EarthBlock {
        owner: 1, pos: Vec2::new(960.0, 740.0), vel: Vec2::ZERO,
        w: 50.0, h: 50.0, angle: 0.0, ang_vel: 0.0, hp: 60.0, max_hp: 60.0,
        heat: 0.90, ttl: 8.0, is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
    });
    q_arena.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(960.0, 740.0), Vec2::ZERO, 9.0, 5.0));
    q_arena.step([Action::default(), Action::default()]);
    assert!(q_arena.blocks[0].is_obsidian, "Molten EarthBlock hit by Water must quench into Obsidian!");
    assert!(q_arena.blocks[0].max_hp >= 119.0, "Obsidian must have 2x max HP!");

    // 3. Electrolysis: Lightning hitting >=3 Steam particles creates a StormCloud!
    let mut s_arena = Arena::new(Element::Fire, Element::Water, false);
    let base = s_arena.benders[0].pos + Vec2::new(110.0, 0.0);
    for k in 0..4 {
        s_arena.particles.push(ElemParticle::new(1, ParticleKind::Steam, base + Vec2::new(k as f32 * 10.0, 0.0), Vec2::ZERO, 12.0, 5.0));
    }
    let bolt = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 2, cursor_power: 1, bend_mode: 4, ..Default::default() };
    s_arena.step([bolt, Action::default()]);
    assert!(!s_arena.storm_clouds.is_empty(), "Lightning hitting dense Steam must form a StormCloud!");

    // 4. 4-Way Batched SIMD inference matches single-sample forward() exactly!
    let mut rng = rand::thread_rng();
    let net = ActorCriticNet::new(&mut rng);
    let obs = s_arena.observe_with_memory(0);
    let single = net.forward(&obs);
    let batch = net.forward_batch_4([&obs, &obs, &obs, &obs]);
    assert!((single.value - batch[0].value).abs() < 1e-4);
    assert!((single.logits[0] - batch[3].logits[0]).abs() < 1e-4);
}


#[test]
fn v016_flick_dual_synergy_counter_bend_shape_and_tilt_work() {
    use elementa_rl::rl::nn::{ActorCriticNet, LinearLayer, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS};
    use elementa_rl::sim::{Action, Arena, EarthBlock, Element, Vec2, NET_IN};

    // 1. Lossless Weight Surgery from v0.15 (57 logits) -> v0.16 (60 logits)
    let mut rng = rand::thread_rng();
    let legacy_57 = ActorCriticNet {
        fc1: LinearLayer::new_xavier(NET_IN, HIDDEN_1, 1.414, &mut rng),
        fc2: LinearLayer::new_xavier(HIDDEN_1, HIDDEN_2, 1.414, &mut rng),
        actor: LinearLayer::new_xavier(HIDDEN_2, 57, 0.05, &mut rng),
        critic: LinearLayer::new_xavier(HIDDEN_2, 1, 1.0, &mut rng),
    };
    let mig = legacy_57.try_migrate_legacy().expect("Should migrate 57 -> 60 logits");
    assert_eq!(mig.actor.out_dim, TOTAL_LOGITS);
    assert_eq!(&mig.actor.b[0..57], &legacy_57.actor.b[0..57]);

    // 2. Dual-Hand Synergy Compression: converging R & L cursors triggers Monolith for Earth!
    let mut arena = Arena::new(Element::Earth, Element::Water, false);
    let converge = Action {
        move_dir: 1, jump: 0,
        cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 2,
        left_angle: 0, left_range: 1, left_power: 1, left_mode: 2,
        shape_mode: 1,
    };
    let blks_before = arena.blocks.len();
    arena.step([converge, Action::default()]);
    assert!(arena.blocks.len() > blks_before, "Converging Earth cursors must compress a Monolith!");
    assert!(arena.benders[0].synergy_cd > 0.5);

    // 3. Tilted EarthBlock + Counter-Bend Hijack by Earthbender!
    let mut t_arena = Arena::new(Element::Earth, Element::Earth, false);
    let target_pt = t_arena.benders[0].pos + Vec2::new(68.0, -68.0);
    t_arena.blocks.push(EarthBlock {
        owner: 1, pos: target_pt, vel: Vec2::ZERO,
        w: 44.0, h: 44.0, angle: 0.0, ang_vel: 0.0, hp: 60.0, max_hp: 60.0,
        heat: 0.0, ttl: 8.0, is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
    });
    let hijack_tilt = Action {
        move_dir: 1, jump: 0,
        cursor_angle: 1, cursor_range: 1, cursor_power: 1, bend_mode: 2,
        ..Default::default()
    };
    t_arena.step([hijack_tilt, Action::default()]);
    assert_eq!(t_arena.blocks[0].owner, 0, "Earthbender must hijack enemy EarthBlock!");
    assert!(t_arena.blocks[0].angle.abs() > 0.005, "EarthBlock must tilt toward cursor angle!");
}


#[test]
fn mud_fusion_and_extraction_conserve_earth_shards() {
    let mut arena = Arena::new(Element::Water, Element::Earth, false);
    arena.particles.clear();
    let origin = arena.benders[0].pos + Vec2::new(80.0, -10.0);
    // Start with exactly 1 EarthShard + 1 fast Water droplet colliding -> fuses into 1 Mud (0 EarthShards)
    arena.particles.push(ElemParticle::new(1, ParticleKind::EarthShard, origin, Vec2::new(-150.0, 0.0), 8.0, 10.0));
    arena.particles.push(ElemParticle::new(0, ParticleKind::Water, origin + Vec2::new(4.0, 0.0), Vec2::new(150.0, 0.0), 8.0, 10.0));
    arena.step([Action::default(), Action::default()]);
    let shards_after_fuse = arena.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count();
    let muds_after_fuse = arena.particles.iter().filter(|p| p.kind == ParticleKind::Mud).count();
    assert_eq!(shards_after_fuse + muds_after_fuse, 1, "EarthShard + Water must fuse conservatively into 1 Mud without duplicating!");

    // Now Waterbender extracts Water from Mud -> back to at most 1 EarthShard (NEVER 2+!)
    let pull = Action { move_dir: 1, jump: 0, cursor_angle: 0, cursor_range: 1, cursor_power: 1, bend_mode: 2, ..Default::default() };
    for _ in 0..10 {
        arena.step([pull, Action::default()]);
    }
    let total_earth = arena.particles.iter().filter(|p| matches!(p.kind, ParticleKind::EarthShard | ParticleKind::Mud)).count();
    assert!(total_earth <= 1, "EarthShard count must NEVER duplicate during repeated Mud extraction (got {})!", total_earth);
}

#[test]
fn dual_cursor_simultaneous_bending_and_all_element_synergies() {
    // 1. Both Right and Left hands execute independently (Water R=Wave, L=Far Mist Veil -> Water + Steam)
    let mut a = Arena::new(Element::Water, Element::Fire, false);
    let act = Action {
        move_dir: 1,
        jump: 0,
        cursor_angle: 0,
        cursor_range: 1,
        cursor_power: 1,
        bend_mode: 1,
        left_angle: 6,
        left_range: 2,
        left_power: 1,
        left_mode: 4,
        shape_mode: 0,
    };
    a.step([act, Action::default()]);
    assert!(a.particles.iter().any(|p| p.kind == ParticleKind::Water), "Right hand should cast Water Wave");
    assert!(a.particles.iter().any(|p| p.kind == ParticleKind::Steam) && !a.mist_clouds.is_empty(), "Left hand should simultaneously cast Mist Veil");

    // 2. Dual-hand synergy compression for Water (Hydro Lance), Fire (Solar Sphere), Air (Grav Orb), Avatar (Elemental Nova)
    for (elem, min_vortices) in [
        (Element::Water, 0),
        (Element::Fire, 0),
        (Element::Air, 1),
        (Element::Avatar, 0),
    ] {
        let mut syn = Arena::new(elem, Element::Earth, false);
        let converge = Action {
            move_dir: 1,
            jump: 0,
            cursor_angle: 0,
            cursor_range: 1,
            cursor_power: 1,
            bend_mode: 1,
            left_angle: 0,
            left_range: 1,
            left_power: 1,
            left_mode: 1,
            shape_mode: 0,
        };
        syn.step([converge, Action::default()]);
        assert!(syn.benders[0].synergy_cd > 0.5, "{:?} synergy compression must trigger", elem);
        assert!(syn.vortices.len() >= min_vortices);
        if elem != Element::Air {
            assert!(!syn.particles.is_empty(), "{:?} synergy must emit compressed particles", elem);
        }
    }
}

#[test]
fn cursor_flick_inertia_magnetism_and_particle_counter_bend() {
    let mut arena = Arena::new(Element::Water, Element::Water, false);
    arena.particles.clear();

    // First tick: aim straight up (angle 3) with pull; Second tick: flick right (angle 0) with pull!
    let aim_up = Action {
        cursor_angle: 3,
        cursor_range: 1,
        cursor_power: 2,
        bend_mode: 2,
        ..Default::default()
    };
    let flick_right = Action {
        cursor_angle: 0,
        cursor_range: 1,
        cursor_power: 2,
        bend_mode: 2,
        ..Default::default()
    };
    arena.step([aim_up, Action::default()]);
    // Place an enemy Water particle right at cursor_pos of bender 0 so counter-bend hijack + flick inertia apply!
    let target_pt = arena.benders[0].pos + Vec2::new(96.0, 0.0);
    arena.particles.clear();
    arena.particles.push(ElemParticle::new(1, ParticleKind::Water, target_pt + Vec2::new(10.0, 0.0), Vec2::ZERO, 8.2, 10.0));
    arena.step([flick_right, Action::default()]);

    assert!(arena.benders[0].cursor_vel.len() > 100.0 && arena.benders[0].cursor_vel.len() <= 901.0);
    let p = arena.particles.iter().find(|p| p.kind == ParticleKind::Water).expect("Water particle exists");
    assert_eq!(p.owner, 0, "Counter-bend magnetism should hijack enemy Water particle");
    assert!(p.vel.x > 0.0, "Flick inertia & magnetism should pull/fling Water right (vx={})", p.vel.x);
}

#[test]
fn flow_shape_modifiers_lance_wall_ring_differ_distinctly() {
    let run_shape = |shape_mode: usize| -> Vec<ElemParticle> {
        let mut a = Arena::new(Element::Fire, Element::Water, false);
        a.particles.clear();
        let act = Action {
            cursor_angle: 0,
            cursor_range: 1,
            cursor_power: 1,
            bend_mode: 3,
            shape_mode,
            ..Default::default()
        };
        a.step([act, Action::default()]);
        a.particles
    };
    let p_lance = run_shape(0);
    let p_wall = run_shape(1);
    let p_ring = run_shape(2);

    let y_span = |ps: &[ElemParticle]| -> f32 {
        let min_y = ps.iter().map(|p| p.pos.y).fold(f32::INFINITY, f32::min);
        let max_y = ps.iter().map(|p| p.pos.y).fold(f32::NEG_INFINITY, f32::max);
        max_y - min_y
    };
    assert!(y_span(&p_wall) > y_span(&p_lance) + 20.0, "Wall shape must spread vertically wider than Lance");
    let min_vx_ring = p_ring.iter().map(|p| p.vel.x).fold(f32::INFINITY, f32::min);
    let max_vx_ring = p_ring.iter().map(|p| p.vel.x).fold(f32::NEG_INFINITY, f32::max);
    assert!(max_vx_ring - min_vx_ring > 200.0, "Ring shape must impart tangential spin velocities");
}

#[test]
fn particle_shields_intercept_projectiles_and_blocks() {
    // 1. Orbiting Water shield intercepts hostile Fire particle
    let mut a = Arena::new(Element::Water, Element::Fire, false);
    let p0 = a.benders[0].pos;
    let mut sh = ElemParticle::new(0, ParticleKind::Water, p0 + Vec2::new(45.0, 0.0), Vec2::ZERO, 8.0, 4.0);
    sh.shield_orbit = 3.0;
    a.particles.push(sh);
    a.particles.push(ElemParticle::new(1, ParticleKind::Fire, p0 + Vec2::new(50.0, 0.0), Vec2::new(-300.0, 0.0), 8.5, 2.0));
    a.step([Action::default(), Action::default()]);
    assert!(
        a.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Orbiting Water shield must intercept & steam hostile Fire particle"
    );

    // 2. Orbiting BlueFire shield deflects fast enemy EarthBlock
    let mut b = Arena::new(Element::Fire, Element::Earth, false);
    let bp = b.benders[0].pos;
    let mut bf = ElemParticle::new(0, ParticleKind::BlueFire, bp + Vec2::new(45.0, 0.0), Vec2::ZERO, 9.0, 4.0);
    bf.shield_orbit = 3.0;
    b.particles.push(bf);
    b.blocks.push(EarthBlock {
        owner: 1,
        pos: bp + Vec2::new(48.0, 0.0),
        vel: Vec2::new(-400.0, 0.0),
        w: 44.0,
        h: 44.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 60.0,
        max_hp: 60.0,
        heat: 0.0,
        ttl: 8.0,
        is_ice: false,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    });
    b.step([Action::default(), Action::default()]);
    assert_eq!(b.blocks[0].owner, 0, "BlueFire shield must deflect & reclaim enemy EarthBlock");
    assert!(b.blocks[0].vel.x > 0.0, "Deflected EarthBlock must bounce outward");
}

#[test]
fn controlled_water_lift_no_bounce_pit_ejection_and_no_debris_dupe() {
    // 1. Lifting upward water smoothly lifts bender upward without wild jumping when stationary
    let mut aw = Arena::new(Element::Water, Element::Fire, false);
    aw.benders[0].pos = Vec2::new(760.0, 520.0);
    aw.benders[0].vel = Vec2::ZERO;
    let fy = aw.benders[0].foot_y();
    for i in 0..6 {
        aw.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            Vec2::new(745.0 + i as f32 * 6.0, fy + 8.0),
            Vec2::new(0.0, -240.0),
            8.0,
            5.0,
        ));
    }
    aw.step([Action::default(), Action::default()]);
    assert!(aw.benders[0].riding_element);
    assert!(aw.benders[0].vel.y < -20.0 && aw.benders[0].vel.y > -300.0, "Controlled water lift must smoothly carry bender upward (vy={})", aw.benders[0].vel.y);

    // 2. Sideways pit-wall ejection keeps bender above solid soil surface
    let mut ae = Arena::new(Element::Earth, Element::Water, false);
    ae.benders[0].pos = Vec2::new(960.0, elementa_rl::sim::FLOOR_Y + 60.0);
    ae.benders[0].vel = Vec2::ZERO;
    ae.step([Action::default(), Action::default()]);
    assert!(
        ae.benders[0].foot_y() <= elementa_rl::sim::FLOOR_Y + 0.1,
        "Bender embedded inside solid soil column must be safely ejected upward"
    );

    // 3. Small EarthBlock (w <= 30) shatter does NOT duplicate into extra debris EarthBlocks
    ae.blocks.clear();
    ae.blocks.push(EarthBlock {
        owner: 0,
        pos: Vec2::new(960.0, 600.0),
        vel: Vec2::ZERO,
        w: 22.0,
        h: 20.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 0.0,
        max_hp: 16.0,
        heat: 0.0,
        ttl: 3.0,
        is_ice: false,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    });
    ae.step([Action::default(), Action::default()]);
    assert!(ae.blocks.is_empty(), "Small debris EarthBlock (w<=30) must not spawn duplicate sub-blocks on shatter");
}

#[test]
fn rl_saved_brain_json_colab_compat_and_sensei_levels() {
    use elementa_rl::rl::trainer::SavedBrain;
    use elementa_rl::sim::TeacherLevel;

    let mut pool = BrainPool::new();
    let _ = pool.pretrain_from_sensei(256, 2, TeacherLevel::Novice);
    let _ = pool.pretrain_from_sensei(256, 2, TeacherLevel::Tactician);

    // Colab notebook expects JSON with keys "element", "net", "stats" -> "reward_history", "winrate_history"
    let saved = SavedBrain {
        element: Element::Water,
        net: pool.nets[0].clone(),
        stats: pool.stats[0].clone(),
    };
    let json = serde_json::to_string(&saved).expect("Serialize SavedBrain");
    let v: serde_json::Value = serde_json::from_str(&json).expect("Parse JSON");
    assert_eq!(v["element"], "Water");
    assert!(v["stats"]["reward_history"].is_array());
    assert!(v["stats"]["winrate_history"].is_array());
    let roundtrip: SavedBrain = serde_json::from_str(&json).expect("Deserialize SavedBrain");
    assert!(roundtrip.net.matches_current_arch());

    // Turbo Neuron Inspector trace check
    let arena = Arena::heavy_combat_fixture(false);
    let obs = arena.observe_with_memory(0);
    let trace = roundtrip.net.forward_trace(&obs);
    assert!(trace.h1.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
    assert!(trace.h2.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
    assert!(trace.probs.value.is_finite());
}

#[cfg(feature = "gui")]
#[test]
fn gui_rendering_day_evening_night_air_and_podium() {
    use elementa_rl::sim::{Bender, EarthFusionFx, LightningBolt, Weather, BENDER_H, FLOOR_Y};
    use elementa_rl::ui::renderer::{draw_arena, draw_podium_ceremony, TimeOfDay};

    let mut arena = Arena::heavy_combat_fixture(true);
    arena.weather = Weather::Storm;
    arena.benders[0].air_sustain_active = true;
    arena.benders[0].air_sustain_pos = arena.benders[0].pos + Vec2::new(100.0, -40.0);
    arena.benders[0].air_sustain_radius = 95.0;
    arena.benders[1].fire_sustain_active = true;
    arena.benders[1].fire_sustain_pos = arena.benders[1].pos + Vec2::new(-100.0, -40.0);
    arena.benders[1].fire_sustain_radius = 100.0;
    arena.benders[1].earth_sustain_active = true;
    arena.benders[1].earth_sustain_pos = arena.benders[1].pos + Vec2::new(-120.0, -15.0);
    arena.benders[1].earth_sustain_radius = 84.0;
    arena.benders[1].earth_cluster_count = 5;
    arena.earth_fusions.push(EarthFusionFx {
        pos: Vec2::new(860.0, FLOOR_Y - 50.0),
        radius: 82.0,
        life: 0.25,
        max_life: 0.42,
        is_basalt: true,
        shard_count: 8,
    });
    let mut cracked_basalt = EarthBlock::new(0, Vec2::new(860.0, FLOOR_Y - 50.0), Vec2::ZERO, 88.0, 72.0, 480.0, false, true);
    cracked_basalt.hp = 160.0;
    arena.blocks.push(cracked_basalt);
    arena.bolts.push(LightningBolt {
        points: vec![Vec2::new(760.0, 700.0), Vec2::new(820.0, 680.0), Vec2::new(890.0, 710.0), Vec2::new(960.0, 690.0)],
        life: 0.2,
    });
    let mut sb_arena = Arena::new(Element::Fire, Element::Air, true);
    sb_arena.step([Action { bend_mode: 4, cursor_power: 2, ..Default::default() }, Action::default()]);
    arena.solar_beams.extend(sb_arena.solar_beams);

    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 840.0))),
        ..Default::default()
    };

    for tod in [TimeOfDay::Day, TimeOfDay::Evening, TimeOfDay::Night] {
        let out = ctx.run(raw_input.clone(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                draw_arena(ui.painter(), rect, &arena, 1.25, 0.5, 2, 1, Some("TEST"), tod);
            });
        });
        let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        assert!(!prims.is_empty(), "draw_arena({:?}) must emit render primitives", tod);
        let verts: usize = prims.iter().map(|p| match &p.primitive {
            egui::epaint::Primitive::Mesh(m) => m.vertices.len(),
            egui::epaint::Primitive::Callback(_) => 0,
        }).sum();
        assert!(verts > 1500, "draw_arena({:?}) should tessellate detailed geometry (got {} verts)", tod, verts);
    }

    let medalists = [
        Bender::new(Element::Fire, Vec2::new(960.0, FLOOR_Y - 210.0 - BENDER_H * 0.5), 1.0),
        Bender::new(Element::Water, Vec2::new(765.0, FLOOR_Y - 140.0 - BENDER_H * 0.5), 1.0),
        Bender::new(Element::Air, Vec2::new(1155.0, FLOOR_Y - 100.0 - BENDER_H * 0.5), -1.0),
    ];
    let out = ctx.run(raw_input, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let rect = ui.available_rect_before_wrap();
            draw_podium_ceremony(ui.painter(), rect, &arena, &medalists, "Fenix", 4.0, 4.0, TimeOfDay::Night);
        });
    });
    let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
    assert!(!prims.is_empty(), "draw_podium_ceremony must emit render primitives");
}

#[test]
fn fused_observe_both_matches_single_observe() {
    let mut arena = Arena::heavy_combat_fixture(false);
    arena.benders[0].mem = [0.25; 16];
    arena.benders[1].mem = [-0.4; 16];
    let s0 = arena.observe_with_memory(0);
    let s1 = arena.observe_with_memory(1);
    let (f0, f1) = arena.observe_both_with_memory();
    for i in 0..s0.len() {
        assert!((s0[i] - f0[i]).abs() < 1e-6, "obs0 mismatch at {}: {} vs {}", i, s0[i], f0[i]);
        assert!((s1[i] - f1[i]).abs() < 1e-6, "obs1 mismatch at {}: {} vs {}", i, s1[i], f1[i]);
    }
}

#[test]
fn v018_fire_sustain_keeps_alive_moves_with_cursor_and_shields() {
    use elementa_rl::sim::FLOOR_Y;
    let mut arena = Arena::new(Element::Fire, Element::Water, false);
    arena.particles.clear();
    let p0 = arena.benders[0].pos;
    // Place short-lived Fire mass (0.08s TTL) near P1 cursor (angle 0, range 1 => ~110px right)
    for k in 0..4 {
        arena.particles.push(ElemParticle::new(
            0,
            ParticleKind::Fire,
            p0 + Vec2::new(98.0 + (k as f32) * 5.0, -8.0 + (k as f32) * 3.0),
            Vec2::ZERO,
            9.5,
            0.08,
        ));
    }
    let sustain_right = Action {
        cursor_angle: 0,
        cursor_range: 1,
        cursor_power: 1,
        bend_mode: 2,
        ..Default::default()
    };
    for _ in 0..6 {
        arena.step([sustain_right, Action::default()]);
    }
    assert!(arena.benders[0].fire_sustain_active, "Fire sustain magnetic field should be active");
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Fire && p.sustained && p.ttl > 0.08),
        "Sustained fire must stay alive well past its initial 0.08s lifetime"
    );

    // Move sustained fire cloud upward by aiming cursor up-right (angle 2) & incoming Water bolt hits thermal shield
    let sustain_up = Action {
        cursor_angle: 2,
        cursor_range: 1,
        cursor_power: 1,
        bend_mode: 2,
        ..Default::default()
    };
    for _ in 0..5 {
        arena.step([sustain_up, Action::default()]);
    }
    let shield_pt = arena
        .particles
        .iter()
        .find(|p| p.kind == ParticleKind::Fire && p.sustained)
        .expect("Sustained Fire particle must remain tracked at new cursor height")
        .pos;
    assert!(shield_pt.y < p0.y - 25.0, "Sustained fire orb should move smoothly upward with cursor (y={} vs p0.y={})", shield_pt.y, p0.y);
    arena.particles.push(ElemParticle::new(
        1,
        ParticleKind::Water,
        shield_pt + Vec2::new(12.0, 0.0),
        Vec2::new(-180.0, 0.0),
        8.2,
        4.0,
    ));
    arena.step([sustain_up, Action::default()]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Steam),
        "Sustained Fire magnetic field should act as a moving thermal shield vaporizing incoming Water"
    );
    let _ = FLOOR_Y;
}

#[test]
fn v018_blue_fire_compression_melts_ice_shatters_blocks_pierces_fire_and_recoils() {
    let mut arena = Arena::new(Element::Fire, Element::Water, false);
    arena.particles.clear();
    let p0 = arena.benders[0].pos;
    for k in 0..8 {
        arena.particles.push(ElemParticle::new(
            0,
            ParticleKind::Fire,
            p0 + Vec2::new(95.0 + ((k % 3) as f32) * 8.0, ((k / 3) as f32 - 1.0) * 8.0),
            Vec2::ZERO,
            9.5,
            2.5,
        ));
    }
    let compress_act = Action {
        cursor_angle: 0,
        cursor_range: 1,
        cursor_power: 2,
        bend_mode: 2,
        ..Default::default()
    };
    for _ in 0..5 {
        arena.step([compress_act, Action::default()]);
    }
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::BlueFire),
        "Compressing accumulated regular Fire must form BlueFire"
    );

    // Throwing compressed BlueFire downward imparts crisp upward recoil
    arena.step([
        Action {
            cursor_angle: 9,
            cursor_range: 1,
            cursor_power: 1,
            bend_mode: 5,
            ..Default::default()
        },
        Action::default(),
    ]);
    assert!(
        arena.benders[0].vel.y < -30.0 || !arena.benders[0].on_ground,
        "Launching BlueFire downward must apply upward physical recoil (vy={})",
        arena.benders[0].vel.y
    );

    // BlueFire pierces & extinguishes enemy regular Fire AND rapidly fractures Ice walls
    let mut arena2 = Arena::new(Element::Fire, Element::Fire, false);
    arena2.particles.clear();
    let pos = arena2.benders[0].pos + Vec2::new(140.0, -20.0);
    arena2.particles.push(ElemParticle::new(0, ParticleKind::BlueFire, pos, Vec2::new(620.0, 0.0), 11.0, 2.5));
    arena2.particles.push(ElemParticle::new(1, ParticleKind::Fire, pos + Vec2::new(12.0, 0.0), Vec2::new(-300.0, 0.0), 9.5, 2.0));
    arena2.step([Action::default(), Action::default()]);
    assert!(
        arena2.particles.iter().any(|p| p.kind == ParticleKind::BlueFire),
        "BlueFire must pierce through enemy regular Fire"
    );
    assert!(
        !arena2.particles.iter().any(|p| p.kind == ParticleKind::Fire && p.owner == 1),
        "BlueFire must extinguish colliding enemy regular Fire"
    );

    arena2.blocks.push(EarthBlock {
        owner: 1,
        pos: pos + Vec2::new(120.0, 0.0),
        vel: Vec2::ZERO,
        w: 28.0,
        h: 88.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 36.0,
        max_hp: 46.0,
        heat: 0.25,
        ttl: 8.0,
        is_ice: true,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    });
    for _ in 0..3 {
        arena2.particles.push(ElemParticle::new(
            0,
            ParticleKind::BlueFire,
            pos + Vec2::new(108.0, 0.0),
            Vec2::new(420.0, 0.0),
            11.0,
            2.5,
        ));
    }
    for _ in 0..3 {
        arena2.step([Action::default(), Action::default()]);
    }
    assert!(arena2.blocks.is_empty(), "BlueFire barrage must fracture & melt Ice wall");
    assert!(
        arena2.particles.iter().any(|p| matches!(p.kind, ParticleKind::IceShard | ParticleKind::Water)),
        "Fractured/melted Ice wall must yield crystal IceShards and meltwater"
    );
}

#[test]
fn v018_water_hydrodynamics_slows_objects_sweeps_fighters_and_preserves_owner_surfing() {
    use elementa_rl::sim::FLOOR_Y;
    // Compare EarthBlock horizontal slowdown in Air vs dense Water pool
    let mut a_air = Arena::new(Element::Water, Element::Earth, false);
    a_air.particles.clear();
    let blk_template = EarthBlock {
        owner: 1,
        pos: Vec2::new(920.0, FLOOR_Y - 26.0),
        vel: Vec2::new(360.0, 0.0),
        w: 38.0,
        h: 38.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 60.0,
        max_hp: 60.0,
        heat: 0.0,
        ttl: 10.0,
        is_ice: false,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    };
    a_air.blocks.push(blk_template.clone());

    let mut a_wat = Arena::new(Element::Water, Element::Earth, false);
    a_wat.particles.clear();
    a_wat.blocks.push(blk_template);
    for k in 0..16 {
        let px = 935.0 + (k % 4) as f32 * 10.0;
        let py = FLOOR_Y - 12.0 - (k / 4) as f32 * 10.0;
        a_wat.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(px, py), Vec2::ZERO, 8.2, 20.0));
    }
    for _ in 0..4 {
        a_air.step([Action::default(), Action::default()]);
        a_wat.step([Action::default(), Action::default()]);
    }
    assert!(
        a_wat.blocks[0].vel.x < a_air.blocks[0].vel.x - 45.0,
        "Hydrodynamic drag in Water must slow EarthBlock substantially (water vx={} vs air vx={})",
        a_wat.blocks[0].vel.x,
        a_air.blocks[0].vel.x
    );
    assert_eq!(
        a_wat.particles.iter().filter(|p| p.kind == ParticleKind::Water).count(),
        16,
        "Water droplets must splash & remain conserved instead of vanishing on impact"
    );

    // Hydraulic wave sweeps enemy fighter AND conserves water
    let mut wave = Arena::new(Element::Water, Element::Fire, false);
    wave.particles.clear();
    let tpos = wave.benders[1].pos;
    for k in 0..12 {
        wave.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            tpos + Vec2::new(-18.0 - (k % 3) as f32 * 6.0, ((k / 3) as f32 - 1.5) * 8.0),
            Vec2::new(560.0, 0.0),
            8.2,
            10.0,
        ));
    }
    wave.step([Action::default(), Action::default()]);
    assert!(
        wave.benders[1].vel.x > 140.0,
        "Fast hydraulic wave must sweep opponent cleanly (opp vx={})",
        wave.benders[1].vel.x
    );
    assert!(
        wave.particles.iter().filter(|p| p.kind == ParticleKind::Water).count() >= 10,
        "Water wave droplets must splash around opponent without disappearing"
    );

    // Owner lifting Water stays responsive and elevates smoothly
    let mut surf = Arena::new(Element::Water, Element::Fire, false);
    surf.particles.clear();
    surf.benders[0].pos = Vec2::new(760.0, 620.0);
    surf.benders[0].vel = Vec2::ZERO;
    let s0 = surf.benders[0].pos;
    let fy = surf.benders[0].foot_y();
    for k in 0..8 {
        surf.particles.push(ElemParticle::new(
            0,
            ParticleKind::Water,
            Vec2::new(742.0 + (k as f32) * 5.0, fy + 8.0),
            Vec2::new(0.0, -260.0),
            8.2,
            15.0,
        ));
    }
    let lift_up = Action {
        cursor_angle: 3,
        cursor_range: 1,
        cursor_power: 1,
        bend_mode: 2,
        ..Default::default()
    };
    for _ in 0..5 {
        surf.step([lift_up, Action::default()]);
    }
    assert!(surf.benders[0].riding_element, "Owner water surfing/lift must remain responsive");
    assert!(
        surf.benders[0].pos.y < s0.y - 4.0 && surf.benders[0].vel.y < -15.0,
        "Waterbender should smoothly rise with lifted water (y={} vs start={}, vy={})",
        surf.benders[0].pos.y,
        s0.y,
        surf.benders[0].vel.y
    );
}

#[test]
fn v018_ice_brittle_stress_fractures_into_shards_solid_collision_and_melts() {
    use elementa_rl::sim::FLOOR_Y;
    // 1. Progressive thermal stress/melting on Ice particle (does not insta-pop in 1 regular fire hit!)
    let mut arena = Arena::new(Element::Water, Element::Fire, false);
    arena.particles.clear();
    let pt = Vec2::new(960.0, 620.0);
    arena.particles.push(ElemParticle::new(0, ParticleKind::Ice, pt, Vec2::ZERO, 9.0, 6.0));
    arena.particles.push(ElemParticle::new(1, ParticleKind::Fire, pt + Vec2::new(3.0, 0.0), Vec2::ZERO, 9.0, 2.0));
    arena.step([Action::default(), Action::default()]);
    let ice_after_one = arena.particles.iter().find(|p| p.kind == ParticleKind::Ice);
    assert!(ice_after_one.is_some(), "Single regular Fire spark must heat & stress cold Ice (-25C) rather than instantly erasing it");
    assert!(ice_after_one.unwrap().stress > 0.2, "Thermal shock must accumulate visible crack stress on Ice");

    // Heat two more times -> melts into Water!
    for _ in 0..3 {
        let ipt = arena.particles.iter().find(|p| p.kind == ParticleKind::Ice).map(|p| p.pos);
        if let Some(p) = ipt {
            arena.particles.push(ElemParticle::new(1, ParticleKind::Fire, p + Vec2::new(2.0, 0.0), Vec2::ZERO, 9.0, 2.0));
        }
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::Water),
        "Sustained heating must melt Ice back into liquid Water"
    );

    // 2. Ice block fracturing yields physical crystal IceShards + standing on Ice block sets on_ice = true
    let mut ab = Arena::new(Element::Water, Element::Earth, false);
    ab.particles.clear();
    let b0 = ab.benders[0].pos;
    ab.blocks.push(EarthBlock {
        owner: 0,
        pos: Vec2::new(b0.x, FLOOR_Y - 14.0),
        vel: Vec2::ZERO,
        w: 60.0,
        h: 28.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 40.0,
        max_hp: 40.0,
        heat: 0.0,
        ttl: 10.0,
        is_ice: true,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    });
    ab.benders[0].pos = Vec2::new(b0.x, FLOOR_Y - 28.0 - 26.0);
    ab.benders[0].vel = Vec2::new(0.0, 20.0);
    ab.step([Action::default(), Action::default()]);
    assert!(ab.benders[0].on_ice, "Standing atop Ice block must grant low-friction on_ice physics");

    ab.blocks[0].hp = -1.0;
    ab.blocks[0].vel = Vec2::new(220.0, 0.0);
    ab.step([Action::default(), Action::default()]);
    assert!(
        ab.particles.iter().filter(|p| p.kind == ParticleKind::IceShard).count() >= 6,
        "Shattered brittle Ice block must fracture into physical IceShard crystals"
    );
}

#[test]
fn v018_terrain_craters_respect_threshold_bedrock_and_smooth_needles() {
    use elementa_rl::sim::{CraterStyle, BEDROCK_Y, FLOOR_Y, MAX_DIG_DEPTH, TERRAIN_COLS};
    let mut arena = Arena::new(Element::Fire, Element::Earth, false);

    // Weak energy < 1.0 must NOT chew terrain
    arena.carve_crater(960.0, 0.45, 90.0, CraterStyle::Thermal);
    assert!(
        arena.terrain_depth.iter().all(|&d| d == 0.0),
        "Impacts below energy threshold (<1.0) must never deform terrain"
    );

    // High-energy blasts carve craters strictly above BEDROCK_Y and populate style overlays
    for _ in 0..8 {
        arena.carve_crater(960.0, 2.0, 120.0, CraterStyle::Thermal);
    }
    assert!(arena.terrain_depth.iter().any(|&d| d > 50.0), "Thermal crater must excavate terrain bowl");
    assert!(arena.surface_scorch.iter().any(|&s| s > 0.5) && arena.crater_glow.iter().any(|&g| g > 0.5));
    arena.carve_crater(720.0, 1.4, 85.0, CraterStyle::Hydraulic);
    assert!(arena.surface_wet.iter().any(|&w| w > 0.5), "Hydraulic crater must soak washed terrain furrow");
    for col in 0..TERRAIN_COLS {
        assert!(
            arena.terrain_depth[col] <= MAX_DIG_DEPTH && FLOOR_Y + arena.terrain_depth[col] <= BEDROCK_Y,
            "Crater depth must never pierce indestructible bedrock layer!"
        );
    }

    // Needle smoothing collapses sharp protruding 1-column spikes so fighters don't snag
    arena.terrain_depth = [84.0; TERRAIN_COLS];
    arena.terrain_depth[19] = 0.0;
    arena.smooth_terrain_spikes();
    assert!(
        arena.terrain_depth[19] > 40.0,
        "Isolated protruding 1-column needle must slump cleanly (depth={})",
        arena.terrain_depth[19]
    );
}

#[test]
fn v018_swept_anti_tunneling_sensors_sensei_and_checkpoint_compat() {
    use elementa_rl::rl::nn::{ACTION_HEADS, TOTAL_LOGITS};
    use elementa_rl::rl::trainer::SavedBrain;
    use elementa_rl::sim::{OBS_DIM, TeacherLevel};

    // 1. High-speed BlueFire cannot tunnel through an 18px thin block wall
    let mut arena = Arena::new(Element::Fire, Element::Earth, false);
    arena.particles.clear();
    arena.blocks.push(EarthBlock {
        owner: 1,
        pos: Vec2::new(980.0, 740.0),
        vel: Vec2::ZERO,
        w: 18.0,
        h: 96.0,
        angle: 0.0,
        ang_vel: 0.0,
        hp: 80.0,
        max_hp: 80.0,
        heat: 0.0,
        ttl: 10.0,
        is_ice: false,
        wet: 0.0,
        is_obsidian: false,
        is_basalt: false,
    });
    // Positioned right before wall at 1150 px/s -> would step ~19.2px cleanly past an 18px wall without swept check!
    arena.particles.push(ElemParticle::new(
        0,
        ParticleKind::BlueFire,
        Vec2::new(968.0, 740.0),
        Vec2::new(1150.0, 0.0),
        9.0,
        2.0,
    ));
    arena.step([Action::default(), Action::default()]);
    assert!(arena.blocks[0].hp < 80.0, "Swept midpoint check must prevent fast projectile tunneling past thin walls");

    // 2. 84-dim sensor repurposing (obs[10]) + canonical mirroring + SavedBrain compat
    arena.particles.clear();
    arena.benders[0].fire_sustain_active = true;
    arena.benders[0].fire_compress_charge = 0.5;
    let obs = arena.observe_with_memory(0);
    assert_eq!(OBS_DIM, 84);
    assert_eq!(TOTAL_LOGITS, 60);
    assert_eq!(ACTION_HEADS.iter().sum::<usize>(), 60);
    assert!((obs[10] - 0.7).abs() < 1e-3, "obs[10] should encode fire sustain / compression charge (got {})", obs[10]);

    let pool = BrainPool::new();
    let brain = SavedBrain {
        element: Element::Fire,
        net: pool.nets[Element::Fire.index()].clone(),
        stats: Default::default(),
    };
    let json = serde_json::to_string(&brain).expect("serialize SavedBrain");
    let loaded: SavedBrain = serde_json::from_str(&json).expect("deserialize SavedBrain");
    assert_eq!(loaded.element, Element::Fire);

    // 3. Fire Sensei actively compresses gathered regular Fire into Blue Fire!
    let mut sa = Arena::new(Element::Fire, Element::Water, false);
    sa.particles.clear();
    let p0 = sa.benders[0].pos;
    for k in 0..6 {
        sa.particles.push(ElemParticle::new(0, ParticleKind::Fire, p0 + Vec2::new(80.0 + k as f32 * 5.0, 0.0), Vec2::ZERO, 9.0, 3.0));
    }
    let mut rng = rand::thread_rng();
    let mut saw_compress = false;
    for _ in 0..8 {
        let act = sa.teacher_action(0, TeacherLevel::Tactician, &mut rng);
        if act.bend_mode == 2 && act.cursor_power == 2 {
            saw_compress = true;
            break;
        }
    }
    assert!(saw_compress, "Fire Tactician Sensei should actively compress gathered regular Fire into Blue Fire");
}

#[test]
fn v018_fire_long_fight_never_exhausts_spawns_or_chi() {
    use elementa_rl::sim::{FLOOR_Y, ParticleKind, STAGE_LEFT};
    let mut arena = Arena::new(Element::Fire, Element::Water, false);
    arena.particles.clear();
    // Flood arena with persistent Water & EarthShards up near MAX_PARTICLES
    for k in 0..320 {
        let kind = if k % 2 == 0 { ParticleKind::Water } else { ParticleKind::EarthShard };
        let x = STAGE_LEFT + 60.0 + ((k * 37) % 1000) as f32;
        arena.particles.push(ElemParticle::new(1, kind, Vec2::new(x, FLOOR_Y - 12.0), Vec2::ZERO, 7.6, 9999.0));
    }

    arena.benders[0].pos.x = 920.0;

    // 25 seconds (1500 ticks) of heavy combat with Fire Sustain + BlueFire compression + Flamethrower
    let mut fire_spawns_during_full = 0usize;
    let mut min_chi = 100.0f32;
    for t in 0..1500 {
        arena.benders[0].hp = 100.0;
        arena.benders[1].hp = 100.0;
        while arena.particles.len() < 328 {
            let k = arena.particles.len();
            let kind = if k % 2 == 0 { ParticleKind::Water } else { ParticleKind::EarthShard };
            let x = STAGE_LEFT + 60.0 + ((k * 37) % 400) as f32;
            arena.particles.push(ElemParticle::new(1, kind, Vec2::new(x, FLOOR_Y - 12.0), Vec2::ZERO, 7.6, 9999.0));
        }
        let move_dir = if arena.benders[0].pos.x < 840.0 {
            2
        } else if arena.benders[0].pos.x > 1060.0 {
            0
        } else {
            1
        };
        let phase = t % 150;
        let act0 = if phase < 25 {
            Action { move_dir, bend_mode: 2, cursor_range: 5, cursor_angle: 11, cursor_power: 2, ..Default::default() }
        } else if phase < 40 {
            Action { move_dir, bend_mode: 1, cursor_range: 5, cursor_angle: 11, cursor_power: 1, ..Default::default() }
        } else {
            Action { move_dir, bend_mode: 0, cursor_range: 4, cursor_angle: 11, cursor_power: 1, ..Default::default() }
        };
        let prev_fire = arena
            .particles
            .iter()
            .filter(|p| matches!(p.kind, ParticleKind::Fire | ParticleKind::BlueFire) && p.owner == 0)
            .count();
        let had_chi = arena.benders[0].chi >= 2.0;
        min_chi = min_chi.min(arena.benders[0].chi);
        arena.step([act0, Action::default()]);
        assert!(arena.benders[0].is_alive(), "Firebender must stay alive on stage at t={}", t);
        assert!(
            arena.benders[0].fire_sustain_count <= 16,
            "Fire sustain quota must cap at 16 (got {})",
            arena.benders[0].fire_sustain_count
        );
        if (phase == 25 || phase == 28) && had_chi {
            let now_fire = arena
                .particles
                .iter()
                .filter(|p| matches!(p.kind, ParticleKind::Fire | ParticleKind::BlueFire) && p.owner == 0)
                .count();
            if now_fire > prev_fire || now_fire >= 8 {
                fire_spawns_during_full += 1;
            }
        }
    }
    assert!(
        fire_spawns_during_full >= 18,
        "Fire must continue spawning new Fire even when persistent Water/Shards flood MAX_PARTICLES (ok={}, min_chi={}, end_chi={})",
        fire_spawns_during_full, min_chi, arena.benders[0].chi
    );

    // Releasing sustain & idle regen recovers Chi cleanly and Mode 1 immediately summons Fire!
    for _ in 0..180 {
        arena.step([Action::default(), Action::default()]);
        assert!(!arena.benders[0].fire_sustain_active);
        assert!(!arena.benders[0].fire_compressing);
    }
    assert!(arena.benders[0].chi > 70.0, "Chi must regenerate cleanly after sustain (got {})", arena.benders[0].chi);
    let before = arena.particles.iter().filter(|p| p.kind == ParticleKind::Fire && p.owner == 0).count();
    arena.step([Action { bend_mode: 1, cursor_angle: 0, cursor_range: 4, cursor_power: 1, ..Default::default() }, Action::default()]);
    let after = arena.particles.iter().filter(|p| p.kind == ParticleKind::Fire && p.owner == 0).count();
    assert!(after > before, "Fire Mode 1 must spawn fresh Fire after long fight (before={}, after={})", before, after);
}

#[test]
fn v018_earth_blocks_durable_shelter_under_light_hits_and_stacking() {
    use elementa_rl::sim::ParticleKind;
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    arena.particles.clear();
    let base_hp;
    assert!(arena.carve_earth_block(0, 620.0, 64.0, 52.0, 32.0, Vec2::ZERO));
    base_hp = arena.blocks[0].hp;
    assert!(base_hp >= 220.0, "Rebalanced 64x52 EarthBlock should have robust base HP (got {})", base_hp);

    // Stack a second block directly atop it cleanly at low relative speed
    assert!(arena.carve_earth_block(0, 620.0, 54.0, 44.0, 12.0, Vec2::ZERO));
    arena.blocks[1].pos = arena.blocks[0].pos + Vec2::new(0.0, -40.0);
    for _ in 0..45 {
        arena.step([Action::default(), Action::default()]);
    }
    assert_eq!(arena.blocks.len(), 2, "Resting/stacked EarthBlocks must not chip each other to death");
    assert!(arena.blocks[0].hp >= base_hp * 0.92, "Stacking must preserve block HP (got {})", arena.blocks[0].hp);

    // Light regular Fire + gentle slow Water should not immediately smash the stone shield
    arena.blocks.truncate(1);
    let hp_before = arena.blocks[0].hp;
    for k in 0..8 {
        arena.particles.push(ElemParticle::new(
            1,
            if k % 2 == 0 { ParticleKind::Fire } else { ParticleKind::Water },
            arena.blocks[0].pos + Vec2::new(-38.0, (k as f32 - 3.5) * 4.0),
            Vec2::new(220.0, 0.0),
            8.0,
            2.0,
        ));
    }
    for _ in 0..10 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.blocks[0].hp >= hp_before * 0.90,
        "Gentle water & regular fire must not melt/shatter sturdy stone cover (before={}, after={})",
        hp_before,
        arena.blocks[0].hp
    );

    // Superheated BlueFire does break stone cover!
    for k in 0..24 {
        arena.particles.push(ElemParticle::new(
            1,
            ParticleKind::BlueFire,
            arena.blocks[0].pos + Vec2::new(-28.0 - (k % 3) as f32 * 6.0, 0.0),
            Vec2::new(720.0, 0.0),
            10.0,
            2.5,
        ));
    }
    for _ in 0..16 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(
        arena.blocks.is_empty() || arena.blocks[0].hp < hp_before * 0.5,
        "Concentrated BlueFire barrages must break or heavily crack stone cover"
    );
}

#[test]
fn v018_air_sustain_containment_vortex_and_deflection() {
    use elementa_rl::sim::ParticleKind;
    let mut arena = Arena::new(Element::Air, Element::Fire, false);
    arena.particles.clear();

    // Sustain Air Containment around cursor for 85 ticks (~1.4s — longer than normal 0.7s blast TTL!)
    for t in 0..85 {
        let ang = if t < 45 { 0 } else { 11 };
        arena.step([
            Action { bend_mode: 2, cursor_range: 5, cursor_angle: ang, cursor_power: 1, ..Default::default() },
            Action::default(),
        ]);
    }
    assert!(arena.benders[0].air_sustain_active);
    assert!(arena.benders[0].air_sustain_count > 0 && arena.benders[0].air_sustain_count <= 16);

    // Verify sustained vortex acts as a live shield against enemy Fire particles
    let field_c = arena.benders[0].air_sustain_pos;
    for k in 0..6 {
        arena.particles.push(ElemParticle::new(
            1,
            ParticleKind::Fire,
            field_c + Vec2::new(14.0 + k as f32 * 3.0, 0.0),
            Vec2::new(-450.0, 0.0),
            8.5,
            2.0,
        ));
    }
    let fire_before = arena.particles.iter().filter(|p| p.kind == ParticleKind::Fire && p.owner == 1).count();
    for _ in 0..6 {
        arena.step([
            Action { bend_mode: 2, cursor_range: 5, cursor_angle: 11, cursor_power: 1, ..Default::default() },
            Action::default(),
        ]);
    }
    let fire_after = arena.particles.iter().filter(|p| p.kind == ParticleKind::Fire && p.owner == 1).count();
    assert!(fire_after < fire_before, "Sustained aerodynamic vortex must extinguish/deflect enemy Fire");

    // Sharp flick launch with Mode 1 sends gathered AirWaves flying forward
    arena.step([
        Action { bend_mode: 1, cursor_range: 6, cursor_angle: 0, cursor_power: 1, ..Default::default() },
        Action::default(),
    ]);
    assert!(
        arena.particles.iter().any(|p| p.kind == ParticleKind::AirWave && p.owner == 0 && p.vel.x > 400.0),
        "Mode 1 launch must flick sustained AirWaves forward at high velocity"
    );
}

#[test]
fn v018_earth_massive_boulder_cleave_spike_basalt_shockwave_and_shrapnel() {
    use elementa_rl::sim::{FLOOR_Y, ParticleKind, TERRAIN_COLS};

    // 1. Massive Boulder (Mode 1 Overdrive) + Block Cleave (Mode 3 Precise / X)
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    arena.particles.clear();
    arena.step([
        Action { bend_mode: 1, cursor_range: 5, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(arena.blocks.len(), 1, "Mode 1 Overdrive should carve a Massive Boulder");
    let big_mass = arena.blocks[0].mass();
    let orig_area = arena.blocks[0].w * arena.blocks[0].h;
    assert!(orig_area >= 6000.0 && big_mass >= 4.0, "Massive boulder area/mass too small: area={}, mass={}", orig_area, big_mass);
    assert!(arena.terrain_depth.iter().any(|&d| d > 50.0), "Massive boulder should leave deep crater");

    // Cleave it in half using Mode 3 Precise (power=0, Play P1 'X')
    let bpos = arena.blocks[0].pos;
    arena.benders[0].pos = bpos + Vec2::new(-75.0, 0.0);
    arena.benders[0].chi = 100.0;
    arena.step([
        Action { bend_mode: 3, cursor_range: 0, cursor_angle: 0, cursor_power: 0, ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(arena.blocks.len(), 2, "Block Cleave must split 1 boulder into 2 halves");
    let total_area: f32 = arena.blocks.iter().map(|b| b.w * b.h).sum();
    assert!((total_area - orig_area).abs() < 20.0, "Cleave must conserve total area ({} vs {})", total_area, orig_area);
    let sep_vx = (arena.blocks[0].vel.x - arena.blocks[1].vel.x).abs();
    let sep_vy = (arena.blocks[0].vel.y - arena.blocks[1].vel.y).abs();
    assert!(sep_vx + sep_vy > 150.0, "Cleaved halves must receive diverging separation impulse");

    // 2. Seismic Spike (Mode 4 Near Overdrive) launches nearby enemy & interrupts Fire Sustain
    let mut sp_arena = Arena::new(Element::Earth, Element::Fire, false);
    sp_arena.particles.clear();
    sp_arena.benders[0].pos.x = 700.0;
    sp_arena.benders[1].pos.x = 810.0;
    sp_arena.benders[1].fire_sustain_active = true;
    sp_arena.step([
        Action { bend_mode: 4, cursor_range: 1, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert!(
        sp_arena.blocks.iter().any(|b| b.h >= 95.0 && b.w <= 36.0 && b.vel.y < -200.0),
        "Seismic Spike should erupt a tall spire rapidly upward"
    );
    assert!(sp_arena.benders[0].seismic_spike_cd > 0.0);
    assert!(sp_arena.benders[1].vel.y < -150.0, "Seismic Spike should launch nearby enemy");
    assert!(!sp_arena.benders[1].fire_sustain_active, "Seismic Spike should interrupt active sustain");

    // 3. Compressed Basalt Fusion (Mode 2 Overdrive on >=6 EarthShards and >=2 EarthBlocks) + Fire resistance
    let mut ba = Arena::new(Element::Earth, Element::Fire, false);
    ba.particles.clear();
    let p0 = ba.benders[0].pos;
    let cur = p0 + Vec2::new(225.0, 0.0);
    for k in 0..6 {
        ba.particles.push(ElemParticle::new(0, ParticleKind::EarthShard, cur + Vec2::new(k as f32 * 4.0, 0.0), Vec2::ZERO, 7.5, 9999.0));
    }
    ba.step([
        Action { bend_mode: 2, cursor_range: 3, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(ba.blocks.len(), 1);
    assert!(ba.blocks[0].is_basalt, "Mode 2 Overdrive over >=6 shards must forge a Compressed Basalt boulder");
    assert!(ba.blocks[0].mass() >= 3.0 && ba.blocks[0].hp >= 400.0);
    // Also verify fusing >=2 EarthBlocks produces a Basalt boulder!
    let mut b2 = Arena::new(Element::Earth, Element::Fire, false);
    b2.particles.clear();
    let cur2 = b2.benders[0].pos + Vec2::new(155.0, 0.0);
    b2.blocks.push(EarthBlock::new(0, cur2 + Vec2::new(-18.0, 0.0), Vec2::ZERO, 48.0, 42.0, 180.0, false, false));
    b2.blocks.push(EarthBlock::new(0, cur2 + Vec2::new(18.0, 0.0), Vec2::ZERO, 48.0, 42.0, 180.0, false, false));
    b2.step([
        Action { bend_mode: 2, cursor_range: 2, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(b2.blocks.len(), 1);
    assert!(b2.blocks[0].is_basalt, "Mode 2 Overdrive over >=2 clustered EarthBlocks must compress into Basalt");
    let b_hp0 = ba.blocks[0].hp;
    for k in 0..8 {
        ba.particles.push(ElemParticle::new(
            1,
            ParticleKind::Fire,
            ba.blocks[0].pos + Vec2::new(-32.0 - k as f32 * 2.0, 0.0),
            Vec2::new(500.0, 0.0),
            9.0,
            2.0,
        ));
    }
    for _ in 0..5 {
        ba.step([Action::default(), Action::default()]);
    }
    assert!((ba.blocks[0].hp - b_hp0).abs() < 1.0, "Compressed Basalt must resist normal Fire completely");

    // 4. Heavy slam triggers Ground Shockwave knocking up grounded enemy & breaking low Ice
    let mut sw = Arena::new(Element::Earth, Element::Water, false);
    sw.particles.clear();
    sw.benders[1].pos = Vec2::new(830.0, FLOOR_Y - 29.0);
    sw.benders[1].on_ground = true;
    let mut ice = ElemParticle::new(1, ParticleKind::Ice, Vec2::new(660.0, FLOOR_Y - 12.0), Vec2::ZERO, 9.0, 6.0);
    ice.temp = -25.0;
    sw.particles.push(ice);
    let mut heavy = EarthBlock::new(0, Vec2::new(760.0, FLOOR_Y - 38.0), Vec2::new(0.0, 420.0), 84.0, 72.0, 420.0, false, true);
    heavy.ttl = 10.0;
    sw.blocks.push(heavy);
    sw.step([Action::default(), Action::default()]);
    assert!(sw.benders[1].vel.y < -120.0, "Heavy boulder ground slam shockwave must launch grounded enemy");
    assert!(
        sw.particles.iter().any(|p| matches!(p.kind, ParticleKind::Ice | ParticleKind::IceShard) && (p.vel.y < -80.0 || p.stress > 0.3)),
        "Shockwave must disrupt/launch low resting Ice"
    );

    // 5. Stone Orbit Armor + Shrapnel Burst (Mode 3 near -> Mode 5)
    let mut oa = Arena::new(Element::Earth, Element::Water, false);
    oa.particles.clear();
    let o_pos = oa.benders[0].pos;
    oa.step([
        Action { bend_mode: 3, cursor_range: 0, cursor_angle: 0, cursor_power: 1, ..Default::default() },
        Action::default(),
    ]);
    assert!(oa.benders[0].crystal_armor > 0.0, "Near Mode 3 must activate Stone Orbit Armor");
    assert!(oa.particles.iter().any(|p| p.kind == ParticleKind::EarthShard && p.shield_orbit > 0.0 && (p.pos - o_pos).len() < 120.0));
    oa.step([
        Action { bend_mode: 5, cursor_range: 5, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert!(
        oa.particles.iter().any(|p| p.kind == ParticleKind::EarthShard && p.shield_orbit == 0.0 && p.vel.x > 650.0),
        "Mode 5 must fire orbiting stone armor as a fast shotgun Shrapnel Burst"
    );
    let _ = TERRAIN_COLS;
}

#[test]
fn earth_grounded_chi_regen_beats_air_and_platforms() {
    use elementa_rl::sim::{MapBiome, BENDER_H, FLOOR_Y};

    // 1. Resting on arena terrain vs airborne
    let mut a_ground = Arena::new(Element::Earth, Element::Fire, false);
    a_ground.benders[0].chi = 20.0;

    let mut a_air = Arena::new(Element::Earth, Element::Fire, false);
    a_air.benders[0].pos = Vec2::new(560.0, 200.0);
    a_air.benders[0].chi = 20.0;

    for _ in 0..20 {
        a_ground.step([Action::default(), Action::default()]);
        a_air.step([Action::default(), Action::default()]);
    }
    assert!(a_ground.benders[0].earth_grounded, "Earthbender standing on arena terrain must be earth_grounded");
    assert!(!a_air.benders[0].earth_grounded, "Airborne Earthbender must not be earth_grounded");
    assert!(
        a_ground.benders[0].chi > a_air.benders[0].chi + 5.0,
        "Grounded Earth Chi regen ({:.2}) must significantly outpace airborne regen ({:.2})",
        a_ground.benders[0].chi,
        a_air.benders[0].chi
    );

    // 2. Standing atop a non-ice EarthBlock in mid-air also grants grounded Chi regeneration!
    let mut a_blk = Arena::new(Element::Earth, Element::Fire, false);
    a_blk.blocks.push(EarthBlock::new(0, Vec2::new(560.0, 460.0), Vec2::ZERO, 72.0, 40.0, 220.0, false, false));
    a_blk.benders[0].pos = Vec2::new(560.0, 460.0 - 20.0 - BENDER_H * 0.5);
    a_blk.benders[0].chi = 20.0;
    for _ in 0..20 {
        a_blk.step([Action::default(), Action::default()]);
    }
    assert!(a_blk.benders[0].earth_grounded, "Standing on EarthBlock must count as earth_grounded");
    assert!(
        (a_blk.benders[0].chi - a_ground.benders[0].chi).abs() < 0.05,
        "EarthBlock Chi regen ({:.2}) should match arena terrain regen ({:.2})",
        a_blk.benders[0].chi,
        a_ground.benders[0].chi
    );

    // 3. Active bending on ground also regens faster than active bending in mid-air
    let mut a_act_g = Arena::new(Element::Earth, Element::Fire, false);
    a_act_g.blocks.push(EarthBlock::new(0, Vec2::new(660.0, FLOOR_Y - 24.0), Vec2::ZERO, 50.0, 44.0, 200.0, false, false));
    a_act_g.benders[0].chi = 20.0;

    let mut a_act_a = Arena::new(Element::Earth, Element::Fire, false);
    a_act_a.blocks.push(EarthBlock::new(0, Vec2::new(660.0, 200.0), Vec2::ZERO, 50.0, 44.0, 200.0, false, false));
    a_act_a.benders[0].pos = Vec2::new(560.0, 200.0);
    a_act_a.benders[0].chi = 20.0;

    let pull = Action { bend_mode: 2, cursor_angle: 0, cursor_range: 1, cursor_power: 1, ..Default::default() };
    for _ in 0..20 {
        a_act_g.step([pull, Action::default()]);
        a_act_a.step([pull, Action::default()]);
    }
    assert!(
        a_act_g.benders[0].chi > a_act_a.benders[0].chi + 2.0,
        "Active grounded Earth Chi ({:.2}) must exceed active airborne Chi ({:.2})",
        a_act_g.benders[0].chi,
        a_act_a.benders[0].chi
    );

    // 4. Air Temple floating platform & Ice block use base (air) regen, not earth_grounded bonus
    let mut a_plat = Arena::new(Element::Earth, Element::Fire, false);
    a_plat.biome = MapBiome::AirTemple;
    a_plat.reset(Element::Earth, Element::Fire);
    a_plat.benders[0].pos = Vec2::new(535.0, 650.0 - BENDER_H * 0.5);
    a_plat.benders[0].chi = 20.0;

    let mut a_ice = Arena::new(Element::Earth, Element::Water, false);
    a_ice.blocks.push(EarthBlock::new(1, Vec2::new(560.0, 460.0), Vec2::ZERO, 72.0, 40.0, 80.0, true, false));
    a_ice.benders[0].pos = Vec2::new(560.0, 460.0 - 20.0 - BENDER_H * 0.5);
    a_ice.benders[0].chi = 20.0;

    for _ in 0..20 {
        a_plat.step([Action::default(), Action::default()]);
        a_ice.step([Action::default(), Action::default()]);
    }
    assert!(!a_plat.benders[0].earth_grounded);
    assert!(!a_ice.benders[0].earth_grounded);
    assert!((a_plat.benders[0].chi - a_air.benders[0].chi).abs() < 0.05);
    assert!((a_ice.benders[0].chi - a_air.benders[0].chi).abs() < 0.05);
}

#[test]
fn earth_long_fight_never_exhausts_chi_and_fixes_sticky_drains() {
    use elementa_rl::sim::TeacherLevel;
    use std::path::Path;

    // 1. Sticky drain guards: Meteor Slam, Seismic Spike cd fallthrough, and full Stone Orbit Armor
    let mut ms = Arena::new(Element::Earth, Element::Fire, false);
    ms.benders[0].pos = Vec2::new(760.0, 260.0);
    ms.benders[0].crystal_armor = 2.0;
    ms.benders[0].chi = 80.0;
    for _ in 0..6 {
        ms.step([Action { bend_mode: 4, ..Default::default() }, Action::default()]);
    }
    assert!(ms.benders[0].meteor_slam);
    assert!(
        ms.benders[0].chi >= 76.0,
        "Meteor Slam must spend Chi ONCE instead of draining every airborne tick (chi={:.2})",
        ms.benders[0].chi
    );

    let mut sp = Arena::new(Element::Earth, Element::Fire, false);
    sp.benders[0].pos.x = 700.0;
    sp.benders[1].pos.x = 810.0;
    sp.benders[0].chi = 80.0;
    sp.step_repeated([
        Action { bend_mode: 4, cursor_range: 1, cursor_angle: 0, cursor_power: 2, ..Default::default() },
        Action::default(),
    ]);
    assert_eq!(sp.blocks.len(), 1, "Seismic Spike on cd must not fall through to Pillar spam in 4-tick step");
    assert!(
        sp.benders[0].chi > 74.0,
        "Seismic Spike held over ACTION_REPEAT must only pay spike cost once (chi={:.2})",
        sp.benders[0].chi
    );

    // 2. 25-second (1500 ticks) intense Sensei Grandmaster Earth vs Fire combat without chronic Chi starvation
    let mut arena = Arena::new(Element::Earth, Element::Fire, false);
    let mut rng = rand::thread_rng();
    let mut min_chi = 100.0f32;
    let mut low_chi_steps = 0usize;
    let mut sum_chi = 0.0f32;
    for _ in 0..375 {
        arena.benders[0].hp = arena.benders[0].max_hp;
        arena.benders[1].hp = arena.benders[1].max_hp;
        let a0 = arena.teacher_action(0, TeacherLevel::Grandmaster, &mut rng);
        let a1 = arena.teacher_action(1, TeacherLevel::Grandmaster, &mut rng);
        arena.step_repeated([a0, a1]);
        let c = arena.benders[0].chi;
        min_chi = min_chi.min(c);
        sum_chi += c;
        if c < 6.0 {
            low_chi_steps += 1;
        }
    }
    let avg_chi = sum_chi / 375.0;
    let active_casts: u64 = arena.benders[0].mode_uses[1..7].iter().sum();
    assert!(active_casts >= 250, "Earthbender must stay active across 25s fight (casts={})", active_casts);
    assert!(
        low_chi_steps < 10 && min_chi >= 8.0 && avg_chi >= 22.0,
        "Sensei Earth must not suffer chronic Chi exhaustion (avg_chi={:.1}, min_chi={:.1}, low_steps={})",
        avg_chi,
        min_chi,
        low_chi_steps
    );
    for _ in 0..120 {
        arena.step([Action::default(), Action::default()]);
    }
    assert!(arena.benders[0].chi > 80.0, "Earth must recover Chi rapidly when combat pauses (got {:.1})", arena.benders[0].chi);

    // 3. Real trained Everest neural network (`models/everest_earth.json`) 25s combat check
    let mut pool = BrainPool::new();
    let loaded = pool.load_dir(Path::new("models")).expect("load models dir");
    assert_eq!(loaded, 5);
    let mut nn_arena = Arena::new(Element::Earth, Element::Fire, false);
    let mut nn_sum_chi = 0.0f32;
    let mut nn_casts = 0u64;
    for _ in 0..375 {
        nn_arena.benders[0].hp = nn_arena.benders[0].max_hp;
        nn_arena.benders[1].hp = nn_arena.benders[1].max_hp;
        let (o0, o1) = nn_arena.observe_both_with_memory();
        let (ca0, _, _, m0) = pool.nets[Element::Earth.index()].sample_action_mem(&o0, &nn_arena.benders[0].mem, &mut rng);
        let (ca1, _, _, m1) = pool.nets[Element::Fire.index()].sample_action_mem(&o1, &nn_arena.benders[1].mem, &mut rng);
        nn_arena.benders[0].mem = m0;
        nn_arena.benders[1].mem = m1;
        let act0 = nn_arena.unmirror_action(0, ca0);
        if act0.bend_mode > 0 { nn_casts += 1; }
        let out = nn_arena.step_repeated([act0, nn_arena.unmirror_action(1, ca1)]);
        nn_sum_chi += nn_arena.benders[0].chi;
        if out.done {
            nn_arena = Arena::new(Element::Earth, Element::Fire, false);
        }
    }
    let nn_avg_chi = nn_sum_chi / 375.0;
    assert!(nn_casts >= 150, "Trained Everest NN must cast Earth techniques actively (casts={})", nn_casts);
    assert!(
        nn_avg_chi >= 4.5,
        "Trained Everest NN must keep functioning without hard Chi lock (avg_chi={:.1})",
        nn_avg_chi
    );
    // Pause after active combat: grounded Earth quickly refills Chi above 80
    nn_arena = Arena::new(Element::Earth, Element::Fire, false);
    nn_arena.benders[0].chi = 12.0;
    for _ in 0..120 {
        nn_arena.step([Action::default(), Action::default()]);
    }
    assert!(nn_arena.benders[0].chi > 80.0, "Everest NN grounded Chi recovery must pass 80 (got {:.1})", nn_arena.benders[0].chi);
}

#[test]
fn earth_shard_cursor_assembly_scales_proportionally_without_duplication() {
    let run_gather = |n_shards: usize, visual_fx: bool| -> Arena {
        let mut a = Arena::new(Element::Earth, Element::Fire, visual_fx);
        a.particles.clear();
        let cursor = a.benders[0].pos + Vec2::new(155.0, 0.0);
        for k in 0..n_shards {
            let ang = (k as f32 / n_shards as f32) * std::f32::consts::TAU;
            let dist = 85.0 + (k % 3) as f32 * 26.0;
            let pt = cursor + Vec2::new(ang.cos() * dist, ang.sin() * dist * 0.65 - 18.0);
            a.particles.push(ElemParticle::new(0, ParticleKind::EarthShard, pt, Vec2::ZERO, 7.8, 9999.0));
        }
        let pull = Action {
            bend_mode: 2,
            cursor_angle: 0,
            cursor_range: 2,
            cursor_power: 1,
            ..Default::default()
        };
        for _ in 0..55 {
            a.step([pull, Action::default()]);
            if !a.blocks.is_empty() && a.particles.iter().all(|p| p.kind != ParticleKind::EarthShard) {
                break;
            }
        }
        a
    };

    // 1. Normal Mode 2 cursor pull gathers scattered shards and fuses them proportionally with visual
    let a6 = run_gather(6, true);
    let a12 = run_gather(12, true);
    assert_eq!(a6.blocks.len(), 1, "6 gathered EarthShards must merge into 1 EarthBlock");
    assert_eq!(a12.blocks.len(), 1, "12 gathered EarthShards must merge into 1 large EarthBlock");
    assert_eq!(
        a6.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count(),
        0,
        "All merged shards must be consumed with zero duplication (6-shard test)"
    );
    assert_eq!(
        a12.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count(),
        0,
        "All merged shards must be consumed with zero duplication (12-shard test)"
    );
    assert!(!a6.earth_fusions.is_empty(), "Fusion visual pulse must be emitted when visual_fx=true");
    assert!(!a12.floating_texts.is_empty(), "Fusion floating label must be emitted when visual_fx=true");

    let area6 = a6.blocks[0].w * a6.blocks[0].h;
    let hp6 = a6.blocks[0].max_hp;
    let area12 = a12.blocks[0].w * a12.blocks[0].h;
    assert!(
        area12 > area6 * 1.65,
        "12-shard block area ({:.0}) must scale proportionally over 6-shard block ({:.0})",
        area12,
        area6
    );
    assert!(
        a12.blocks[0].max_hp > hp6 * 1.65,
        "12-shard block HP ({:.0}) must scale proportionally over 6-shard block ({:.0})",
        a12.blocks[0].max_hp,
        hp6
    );

    // 2. Accretion onto existing assembled block + no duplication under repeated Mode 2 & dual-cursor
    let mut acc = a6;
    let cur = acc.benders[0].pos + Vec2::new(155.0, 0.0);
    for k in 0..4 {
        let ang = k as f32 * std::f32::consts::FRAC_PI_2;
        let pt = cur + Vec2::new(ang.cos() * 115.0, ang.sin() * 65.0 - 15.0);
        acc.particles.push(ElemParticle::new(0, ParticleKind::EarthShard, pt, Vec2::ZERO, 7.8, 9999.0));
    }
    let accrete_pull = Action {
        bend_mode: 2,
        cursor_angle: 0,
        cursor_range: 2,
        cursor_power: 1,
        ..Default::default()
    };
    for _ in 0..40 {
        acc.step([accrete_pull, Action::default()]);
        if acc.particles.iter().all(|p| p.kind != ParticleKind::EarthShard) {
            break;
        }
    }
    assert_eq!(acc.blocks.len(), 1, "Extra shards should accrete into the held block rather than duplicating blocks");
    assert_eq!(acc.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count(), 0);
    let area_acc = acc.blocks[0].w * acc.blocks[0].h;
    let hp_acc = acc.blocks[0].max_hp;
    assert!(area_acc > area6 * 1.45 && hp_acc > hp6 * 1.45);

    // Hold pull with 0 shards left -> must NEVER spawn extra shards or blocks
    for _ in 0..12 {
        acc.step([
            Action { bend_mode: 2, cursor_angle: 0, cursor_range: 2, cursor_power: 1, ..Default::default() },
            Action::default(),
        ]);
    }
    assert_eq!(acc.blocks.len(), 1);
    assert_eq!(acc.particles.iter().filter(|p| p.kind == ParticleKind::EarthShard).count(), 0);
    assert!((acc.blocks[0].w * acc.blocks[0].h - area_acc).abs() < 1e-2);

    // 3. Headless zero-alloc check: visual_fx=false allocates zero EarthFusionFx entries
    let headless = run_gather(8, false);
    assert_eq!(headless.blocks.len(), 1);
    assert!(headless.earth_fusions.is_empty() && headless.earth_fusions.capacity() == 0);
    assert!(headless.vfx.is_empty() && headless.vfx.capacity() == 0);
}

#[test]
fn checkpoint_load_models_and_legacy_weight_surgery_migration() {
    use elementa_rl::rl::nn::{ActorCriticNet, LinearLayer, HIDDEN_1, HIDDEN_2, TOTAL_LOGITS};
    use elementa_rl::rl::trainer::SavedBrain;
    use elementa_rl::sim::{NET_IN, OBS_DIM};
    use std::path::Path;

    // 1. Load all current trained models in `models/` directly with 100% compatibility
    let mut pool = BrainPool::new();
    let loaded = pool.load_dir(Path::new("models")).expect("load current models/");
    assert_eq!(loaded, 5, "All 5 element checkpoints in models/ must load cleanly");
    for elem in Element::ALL {
        let idx = elem.index();
        assert!(pool.nets[idx].matches_current_arch(), "{:?} model must match current arch", elem);
        assert!(!pool.history_pool[idx].is_empty(), "{:?} HOF snapshots should load cleanly", elem);
    }
    let arena = Arena::new(Element::Earth, Element::Fire, false);
    let obs = arena.observe_with_memory(0);
    let probs = pool.nets[Element::Earth.index()].action_probs(&obs);
    assert!(probs.value.is_finite() && probs.mode_probs.iter().all(|p| p.is_finite()));

    // 2. Load & losslessly migrate legacy 100->31 checkpoints in `models/pretrain_backup/`
    let backup_dir = Path::new("models/pretrain_backup");
    if backup_dir.exists() {
        let mut leg_pool = BrainPool::new();
        let leg_loaded = leg_pool.load_dir(backup_dir).expect("load & migrate pretrain_backup/");
        assert_eq!(leg_loaded, 5, "All 5 legacy checkpoints must auto-migrate via Weight Surgery");
        for elem in Element::ALL {
            let idx = elem.index();
            assert!(leg_pool.nets[idx].matches_current_arch());
            let raw_text = std::fs::read_to_string(backup_dir.join(format!("{}.json", elem.slug()))).unwrap();
            let raw_saved: SavedBrain = serde_json::from_str(&raw_text).unwrap();
            assert_eq!(raw_saved.net.actor.out_dim, 31);
            assert_eq!(leg_pool.nets[idx].fc1.w, raw_saved.net.fc1.w);
            assert_eq!(leg_pool.nets[idx].fc2.w, raw_saved.net.fc2.w);
            assert_eq!(leg_pool.nets[idx].critic.w, raw_saved.net.critic.w);
            assert_eq!(&leg_pool.nets[idx].actor.b[0..31], &raw_saved.net.actor.b[0..31]);
            assert_eq!(
                &leg_pool.nets[idx].actor.w[0..31 * HIDDEN_2],
                &raw_saved.net.actor.w[0..31 * HIDDEN_2]
            );
        }
    }

    // 3. Lossless Weight Surgery from v0.7 (84-in -> 25-out) SavedBrain JSON roundtrip
    let mut rng = rand::thread_rng();
    let v07 = SavedBrain {
        element: Element::Earth,
        net: ActorCriticNet {
            fc1: LinearLayer::new_xavier(OBS_DIM, HIDDEN_1, 1.414, &mut rng),
            fc2: LinearLayer::new_xavier(HIDDEN_1, HIDDEN_2, 1.414, &mut rng),
            actor: LinearLayer::new_xavier(HIDDEN_2, 25, 0.05, &mut rng),
            critic: LinearLayer::new_xavier(HIDDEN_2, 1, 1.0, &mut rng),
        },
        stats: Default::default(),
    };
    let json = serde_json::to_string(&v07).expect("serialize v0.7 SavedBrain");
    let decoded: SavedBrain = serde_json::from_str(&json).expect("deserialize v0.7 SavedBrain");
    let mig = decoded.net.try_migrate_legacy().expect("migrate 84->25 to 100->60");
    assert_eq!(mig.fc1.in_dim, NET_IN);
    assert_eq!(mig.actor.out_dim, TOTAL_LOGITS);
    assert!(mig.matches_current_arch());
    for o in 0..HIDDEN_1 {
        assert_eq!(
            &mig.fc1.w[o * NET_IN..o * NET_IN + OBS_DIM],
            &v07.net.fc1.w[o * OBS_DIM..(o + 1) * OBS_DIM]
        );
    }
    assert_eq!(mig.fc2.w, v07.net.fc2.w);
    assert_eq!(mig.critic.w, v07.net.critic.w);
}
