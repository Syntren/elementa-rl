use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use elementa_rl::rl::ppo::{bc_supervised_update, ppo_update, BcSample, PpoConfig, Transition};
use elementa_rl::rl::ActorCriticNet;
use elementa_rl::sim::{Action, Arena, CraterStyle, EarthBlock, Element, Vec2, FLOOR_Y, MEM_DIM, NET_IN};
use rayon::prelude::*;
use std::hint::black_box;

fn make_transitions(n: usize) -> Vec<Transition> {
    let arena = Arena::heavy_combat_fixture(false);
    let obs = arena.observe_with_memory(0);
    let act = Arena::heavy_combat_actions()[0];
    (0..n)
        .map(|i| Transition {
            obs,
            action: act,
            old_log_prob: -5.2,
            value: 0.15,
            reward: if i % 17 == 0 { 0.5 } else { -0.0014 },
            done: i % 256 == 255,
            advantage: ((i % 7) as f32 - 3.0) * 0.2,
            ret_target: 0.25,
        })
        .collect()
}

fn make_bc_samples(n: usize) -> Vec<BcSample> {
    let arena = Arena::heavy_combat_fixture(false);
    let obs = arena.observe_with_memory(0);
    let action = Arena::heavy_combat_actions()[0];
    vec![BcSample { obs, action }; n]
}

fn bench_sim_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("sim_step");

    group.bench_function("idle", |b| {
        b.iter_batched(
            || Arena::new(Element::Water, Element::Fire, false),
            |mut arena| black_box(arena.step([Action::default(), Action::default()])),
            BatchSize::SmallInput,
        );
    });

    let heavy_actions = Arena::heavy_combat_actions();
    group.bench_function("heavy_combat", |b| {
        b.iter_batched(
            || Arena::heavy_combat_fixture(false),
            |mut arena| black_box(arena.step(heavy_actions)),
            BatchSize::SmallInput,
        );
    });

    let v018_actions = Arena::v018_heavy_actions();
    group.bench_function("v018_sustain_earth_hydro", |b| {
        b.iter_batched(
            || Arena::v018_heavy_fixture(false),
            |mut arena| black_box(arena.step(v018_actions)),
            BatchSize::SmallInput,
        );
    });

    group.bench_function("v018_earth_cleave_spike", |b| {
        b.iter_batched(
            || {
                let mut a = Arena::new(Element::Earth, Element::Fire, false);
                a.blocks.push(EarthBlock::new(0, Vec2::new(720.0, FLOOR_Y - 50.0), Vec2::ZERO, 92.0, 74.0, 480.0, false, false));
                a
            },
            |mut a| {
                a.cleave_earth_block(0, 0, Vec2::new(1.0, 0.2));
                black_box(a.trigger_seismic_spike(0, 820.0));
                black_box(a.trigger_ground_shockwave(0, 720.0, 1.1));
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("v018_crater_smooth", |b| {
        b.iter_batched(
            || Arena::new(Element::Fire, Element::Earth, false),
            |mut a| {
                a.carve_crater(960.0, 1.5, 115.0, CraterStyle::Thermal);
                a.smooth_terrain_spikes();
                black_box(a.terrain_depth[18])
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_observe_84(c: &mut Criterion) {
    let mut group = c.benchmark_group("observe_84");
    let idle = Arena::new(Element::Water, Element::Fire, false);
    let heavy = Arena::heavy_combat_fixture(false);

    group.bench_function("idle_84", |b| {
        b.iter(|| black_box(idle.observe(black_box(0))));
    });
    group.bench_function("heavy_84", |b| {
        b.iter(|| black_box(heavy.observe(black_box(0))));
    });
    group.bench_function("heavy_100_mem", |b| {
        b.iter(|| black_box(heavy.observe_with_memory(black_box(0))));
    });

    group.finish();
}

fn bench_vec_env(c: &mut Criterion) {
    let mut group = c.benchmark_group("vec_env");
    let n_envs = 16usize;
    let steps_per_env = 64usize;
    group.throughput(Throughput::Elements((n_envs * steps_per_env) as u64));
    group.sample_size(20);

    let acts = Arena::heavy_combat_actions();
    group.bench_function(BenchmarkId::new("parallel_heavy", n_envs), |b| {
        b.iter_batched(
            || (0..n_envs).map(|_| Arena::heavy_combat_fixture(false)).collect::<Vec<_>>(),
            |mut arenas| {
                arenas.par_iter_mut().for_each(|arena| {
                    for _ in 0..steps_per_env {
                        let _ = black_box(arena.step(acts));
                    }
                });
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_rl_inference(c: &mut Criterion) {
    let mut group = c.benchmark_group("rl_inference");
    let mut rng = rand::thread_rng();
    let net = ActorCriticNet::new(&mut rng);
    let obs: [f32; NET_IN] = Arena::heavy_combat_fixture(false).observe_with_memory(0);
    let mem: [f32; MEM_DIM] = [0.1; MEM_DIM];

    group.throughput(Throughput::Elements(1));
    group.bench_function("single_forward", |b| {
        b.iter(|| black_box(net.forward(black_box(&obs))));
    });
    group.bench_function("single_sample_action_mem", |b| {
        b.iter(|| black_box(net.sample_action_mem(black_box(&obs), black_box(&mem), &mut rng)));
    });

    group.throughput(Throughput::Elements(4));
    group.bench_function("batch4_forward", |b| {
        b.iter(|| black_box(net.forward_batch_4([&obs, &obs, &obs, &obs])));
    });
    group.bench_function("batch4_sample_action_mem", |b| {
        b.iter(|| {
            black_box(net.sample_action_mem_batch_4(
                [&obs, &obs, &obs, &obs],
                [&mem, &mem, &mem, &mem],
                &mut rng,
            ))
        });
    });

    group.finish();
}

fn bench_rl_updates(c: &mut Criterion) {
    let mut group = c.benchmark_group("rl_update");
    group.sample_size(10);

    let trans_n = 2048usize;
    let epochs = 4usize;
    group.throughput(Throughput::Elements((trans_n * epochs) as u64));

    let cfg = PpoConfig {
        epochs,
        minibatch_size: 512,
        ..PpoConfig::default()
    };

    group.bench_function("ppo_cpu_2048x4", |b| {
        let mut rng = rand::thread_rng();
        let mut net = ActorCriticNet::new(&mut rng);
        let mut adam = net.new_adam();
        let mut transitions = make_transitions(trans_n);
        b.iter(|| {
            black_box(ppo_update(&mut net, &mut adam, &mut transitions, &cfg, 3e-4, 0.02, &mut rng));
        });
    });

    #[cfg(feature = "gpu")]
    if let Ok(gpu) = elementa_rl::rl::gpu::GpuPpoEngine::try_new(512) {
        group.bench_function("ppo_gpu_2048x4", |b| {
            let mut rng = rand::thread_rng();
            let mut net = ActorCriticNet::new(&mut rng);
            let mut adam = net.new_adam();
            let mut transitions = make_transitions(trans_n);
            b.iter(|| {
                black_box(elementa_rl::rl::ppo::ppo_update_gpu(
                    &gpu,
                    &mut net,
                    &mut adam,
                    &mut transitions,
                    &cfg,
                    3e-4,
                    0.02,
                    &mut rng,
                ));
            });
        });
    }

    let bc_n = 1024usize;
    let bc_epochs = 4usize;
    group.throughput(Throughput::Elements((bc_n * bc_epochs) as u64));
    group.bench_function("sensei_bc_1024x4", |b| {
        let mut rng = rand::thread_rng();
        let mut net = ActorCriticNet::new(&mut rng);
        let mut adam = net.new_adam();
        let mut samples = make_bc_samples(bc_n);
        b.iter(|| {
            black_box(bc_supervised_update(
                &mut net,
                &mut adam,
                &mut samples,
                1.5e-3,
                bc_epochs,
                128,
                &mut rng,
            ));
        });
    });

    group.finish();
}

#[cfg(feature = "gui")]
fn bench_gui_frame(c: &mut Criterion) {
    use elementa_rl::sim::{Bender, Vec2, BENDER_H, FLOOR_Y};
    use elementa_rl::ui::renderer::{draw_arena, draw_podium_ceremony, TimeOfDay};

    let mut group = c.benchmark_group("gui_frame");
    group.sample_size(30);

    let arena = Arena::heavy_combat_fixture(true);
    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 840.0))),
        ..Default::default()
    };

    group.bench_function("arena_heavy_night_tessellate", |b| {
        b.iter(|| {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_arena(
                        ui.painter(),
                        rect,
                        &arena,
                        2.5,
                        1.2,
                        2,
                        1,
                        Some("LIVE BENCH"),
                        TimeOfDay::Night,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        });
    });

    let v018_arena = Arena::v018_heavy_fixture(true);
    group.bench_function("arena_v018_night_tessellate", |b| {
        b.iter(|| {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_arena(
                        ui.painter(),
                        rect,
                        &v018_arena,
                        2.5,
                        1.2,
                        2,
                        1,
                        Some("V018 BENCH"),
                        TimeOfDay::Night,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        });
    });

    let medalists = [
        Bender::new(Element::Fire, Vec2::new(960.0, FLOOR_Y - 210.0 - BENDER_H * 0.5), 1.0),
        Bender::new(Element::Water, Vec2::new(765.0, FLOOR_Y - 140.0 - BENDER_H * 0.5), 1.0),
        Bender::new(Element::Air, Vec2::new(1155.0, FLOOR_Y - 100.0 - BENDER_H * 0.5), -1.0),
    ];

    group.bench_function("podium_ceremony_tessellate", |b| {
        b.iter(|| {
            let out = ctx.run(raw_input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    draw_podium_ceremony(
                        ui.painter(),
                        rect,
                        &arena,
                        &medalists,
                        "Fenix",
                        4.2,
                        4.2,
                        TimeOfDay::Evening,
                    );
                });
            });
            black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        });
    });

    group.finish();
}

#[cfg(feature = "gui")]
criterion_group!(
    benches,
    bench_sim_step,
    bench_observe_84,
    bench_vec_env,
    bench_rl_inference,
    bench_rl_updates,
    bench_gui_frame
);

#[cfg(not(feature = "gui"))]
criterion_group!(
    benches,
    bench_sim_step,
    bench_observe_84,
    bench_vec_env,
    bench_rl_inference,
    bench_rl_updates
);

criterion_main!(benches);
