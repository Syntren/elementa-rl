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
        is_ice: false, wet: 0.0, is_obsidian: false,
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
    use elementa_rl::sim::{Action, Arena, EarthBlock, ElemParticle, Element, ParticleKind, Vec2, FLOOR_Y, STAGE_LEFT, TERRAIN_COL_W};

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
        is_ice: false, wet: 0.0, is_obsidian: false,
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
        heat: 0.0, ttl: 8.0, is_ice: false, wet: 0.85, is_obsidian: false,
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
        heat: 0.90, ttl: 8.0, is_ice: false, wet: 0.0, is_obsidian: false,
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
        heat: 0.0, ttl: 8.0, is_ice: false, wet: 0.0, is_obsidian: false,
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
    use elementa_rl::sim::{Action, Arena, ElemParticle, Element, ParticleKind, Vec2};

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
