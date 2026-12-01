use crate::rl::{BrainPool, ComputeDevice, PolicyProbs};
use crate::sim::{
    Action, Arena, Bender, CursorDir, EarthBlock, ElemParticle, Element, ParticleKind, Vec2,
    VfxSpark, ACTION_REPEAT, BENDER_H, DT, FLOOR_Y, GRAVITY,
};
use crate::tournament::{run_video_tournament, SeriesResult, VideoTournamentSummary};
use crate::ui::renderer::{draw_arena, draw_podium_ceremony};
use eframe::egui;
use rand::Rng;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Arena,
    Tournament,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimSpeed {
    Paused,
    Half,
    Normal,
    Fast2x,
    Fast5x,
    Fast20x,
}

impl SimSpeed {
    fn label(self) -> &'static str {
        match self {
            SimSpeed::Paused => "Pause",
            SimSpeed::Half => "0.5x",
            SimSpeed::Normal => "1x",
            SimSpeed::Fast2x => "2x",
            SimSpeed::Fast5x => "5x",
            SimSpeed::Fast20x => "20x",
        }
    }

    fn steps_per_frame(self) -> (usize, f32) {
        match self {
            SimSpeed::Paused => (0, 0.0),
            SimSpeed::Half => (1, 0.5),
            SimSpeed::Normal => (1, 1.0),
            SimSpeed::Fast2x => (2, 1.0),
            SimSpeed::Fast5x => (5, 1.0),
            SimSpeed::Fast20x => (20, 1.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveStage {
    Group(usize), // 0..6
    GrandFinal,
    GrandGrandFinal,
}

struct LiveTournament {
    stage: LiveStage,
    pairs: [(Element, Element); 6],
    group_results: Vec<SeriesResult>,
    grand_final_pair: Option<(Element, Element)>,
    grand_final_res: Option<SeriesResult>,
    elem_champ: Option<Element>,
    elem_runner_up: Option<Element>,
    current_a: Element,
    current_b: Element,
    first_to: u32,
    wins_a: u32,
    wins_b: u32,
    game_idx: u32,
}

impl LiveTournament {
    fn new() -> Self {
        let pairs = [
            (Element::Fire, Element::Air),
            (Element::Water, Element::Earth),
            (Element::Water, Element::Fire),
            (Element::Earth, Element::Air),
            (Element::Water, Element::Air),
            (Element::Earth, Element::Fire),
        ];
        Self {
            stage: LiveStage::Group(0),
            pairs,
            group_results: Vec::with_capacity(6),
            grand_final_pair: None,
            grand_final_res: None,
            elem_champ: None,
            elem_runner_up: None,
            current_a: pairs[0].0,
            current_b: pairs[0].1,
            first_to: 2, // Bo3
            wins_a: 0,
            wins_b: 0,
            game_idx: 0,
        }
    }

    fn banner(&self) -> String {
        match self.stage {
            LiveStage::Group(i) => format!(
                "GROUP STAGE {}/6 (Bo3)  —  {} {} - {} {}",
                i + 1,
                self.current_a.bender_name(),
                self.wins_a,
                self.wins_b,
                self.current_b.bender_name()
            ),
            LiveStage::GrandFinal => format!(
                "GRAND FINAL (Bo5)  —  {} {} - {} {}",
                self.current_a.bender_name(),
                self.wins_a,
                self.wins_b,
                self.current_b.bender_name()
            ),
            LiveStage::GrandGrandFinal => format!(
                "GRAND GRAND FINAL (Bo7)  —  {} {} - {} {}",
                self.current_a.bender_name(),
                self.wins_a,
                self.wins_b,
                self.current_b.bender_name()
            ),
        }
    }

    fn current_sides(&self) -> (Element, Element) {
        if self.game_idx % 2 == 1 {
            (self.current_b, self.current_a)
        } else {
            (self.current_a, self.current_b)
        }
    }

    /// Record a completed game winner (`Some(0)` = left, `Some(1)` = right).
    /// Returns `Some(VideoTournamentSummary)` when the entire championship completes!
    fn record_game(&mut self, winner: Option<usize>) -> Option<VideoTournamentSummary> {
        let swapped = self.game_idx % 2 == 1;
        match winner {
            Some(0) => {
                if swapped { self.wins_b += 1; } else { self.wins_a += 1; }
            }
            Some(1) => {
                if swapped { self.wins_a += 1; } else { self.wins_b += 1; }
            }
            _ => {}
        }
        self.game_idx += 1;

        let series_done = self.wins_a >= self.first_to
            || self.wins_b >= self.first_to
            || self.game_idx >= self.first_to * 3;
        if !series_done {
            return None;
        }
        self.finish_current_series()
    }

    fn finish_current_series(&mut self) -> Option<VideoTournamentSummary> {
        // Ensure a winner if skipped mid-series
        if self.wins_a == self.wins_b {
            self.wins_a += 1;
        }
        let res = SeriesResult {
            a: Some(self.current_a),
            b: Some(self.current_b),
            wins_a: self.wins_a,
            wins_b: self.wins_b,
            draws: 0,
        };

        match self.stage {
            LiveStage::Group(i) => {
                self.group_results.push(res);
                if i + 1 < 6 {
                    let next = i + 1;
                    self.stage = LiveStage::Group(next);
                    self.current_a = self.pairs[next].0;
                    self.current_b = self.pairs[next].1;
                    self.first_to = 2;
                    self.wins_a = 0;
                    self.wins_b = 0;
                    self.game_idx = 0;
                    None
                } else {
                    // Compute top 2 base elements for Grand Final (Bo5)
                    let mut sw = [0u32; 4];
                    let mut sl = [0u32; 4];
                    for m in &self.group_results {
                        let a = m.a.unwrap().index();
                        let b = m.b.unwrap().index();
                        if m.wins_a >= m.wins_b {
                            sw[a] += 1;
                            sl[b] += 1;
                        } else {
                            sw[b] += 1;
                            sl[a] += 1;
                        }
                    }
                    let mut standings: Vec<(Element, u32, u32)> = Element::BASE_FOUR
                        .iter()
                        .map(|&e| (e, sw[e.index()], sl[e.index()]))
                        .collect();
                    standings.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
                    let f1 = standings[0].0;
                    let f2 = standings[1].0;
                    self.grand_final_pair = Some((f1, f2));
                    self.stage = LiveStage::GrandFinal;
                    self.current_a = f1;
                    self.current_b = f2;
                    self.first_to = 3; // Bo5
                    self.wins_a = 0;
                    self.wins_b = 0;
                    self.game_idx = 0;
                    None
                }
            }
            LiveStage::GrandFinal => {
                let (f1, f2) = self.grand_final_pair.unwrap_or((self.current_a, self.current_b));
                let champ = res.winner().unwrap_or(f1);
                let runner = if champ == f1 { f2 } else { f1 };
                self.grand_final_res = Some(res);
                self.elem_champ = Some(champ);
                self.elem_runner_up = Some(runner);
                self.stage = LiveStage::GrandGrandFinal;
                self.current_a = champ;
                self.current_b = Element::Avatar;
                self.first_to = 4; // Bo7
                self.wins_a = 0;
                self.wins_b = 0;
                self.game_idx = 0;
                None
            }
            LiveStage::GrandGrandFinal => {
                let elem_champ = self.elem_champ.unwrap_or(self.current_a);
                let elem_runner_up = self.elem_runner_up.unwrap_or(Element::Water);
                let overall_champ = res.winner().unwrap_or(Element::Avatar);
                let overall_second = if overall_champ == Element::Avatar {
                    elem_champ
                } else {
                    Element::Avatar
                };
                Some(VideoTournamentSummary {
                    group_matches: self.group_results.clone(),
                    group_standings: Vec::new(),
                    grand_final: self.grand_final_res.clone().unwrap_or_default(),
                    grand_grand_final: res,
                    podium: [overall_champ, overall_second, elem_runner_up],
                })
            }
        }
    }
}

/// Animated Podium Ceremony where #3, #2, and #1 each use their signature element to ascend!
struct PodiumCeremony {
    podium: [Element; 3], // [1st, 2nd, 3rd]
    medalists: [Bender; 3],
    fx_arena: Arena,
    timer: f32,
    firework_accum: f32,
}

impl PodiumCeremony {
    fn new(podium: [Element; 3]) -> Self {
        let ground_y = FLOOR_Y - BENDER_H * 0.5;
        // Start #1 at far left-center, #2 at left, #3 at right on the grass stage!
        let medalists = [
            Bender::new(podium[0], Vec2::new(260.0, ground_y), 1.0),
            Bender::new(podium[1], Vec2::new(350.0, ground_y), 1.0),
            Bender::new(podium[2], Vec2::new(1000.0, ground_y), -1.0),
        ];
        Self {
            podium,
            medalists,
            fx_arena: Arena::new(podium[0], podium[1], true),
            timer: 0.0,
            firework_accum: 0.0,
        }
    }

    fn step(&mut self, dt: f32) {
        self.timer += dt;
        let t = self.timer;
        let mut rng = rand::thread_rng();

        // Target top centers: #1 Gold (640, 395), #2 Silver (490, 450), #3 Bronze (790, 482)
        let targets = [
            (2.4f32, 3.8f32, Vec2::new(260.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(640.0, 395.0 - BENDER_H * 0.5)),
            (1.1f32, 2.3f32, Vec2::new(350.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(490.0, 450.0 - BENDER_H * 0.5)),
            (0.1f32, 1.1f32, Vec2::new(1000.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(790.0, 482.0 - BENDER_H * 0.5)),
        ];

        self.fx_arena.blocks.clear();

        for (idx, &(t0, t1, start, end)) in targets.iter().enumerate() {
            let b = &mut self.medalists[idx];
            b.cursor_dir = CursorDir::None;
            if t < t0 {
                b.pos = start;
                continue;
            }
            let frac = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            let smooth = frac * frac * (3.0 - 2.0 * frac);
            // Parabolic elemental arc upward onto the pedestal
            let arc_lift = (frac * std::f32::consts::PI).sin() * 95.0;
            let cur = Vec2::new(
                start.x + (end.x - start.x) * smooth,
                start.y + (end.y - start.y) * smooth - arc_lift,
            );
            b.pos = cur;
            b.facing = if idx == 2 { -1.0 } else { 1.0 };

            if frac < 0.98 {
                // Actively using their signature element to ascend!
                b.cursor_pos = cur + Vec2::new(0.0, 48.0);
                b.cursor_dir = if matches!(b.element, Element::Water | Element::Earth) {
                    CursorDir::Pull
                } else {
                    CursorDir::Push
                };
                match b.element {
                    Element::Water => {
                        // Riding a rising SPH water cloud!
                        for _ in 0..2 {
                            self.fx_arena.particles.push(ElemParticle::new(
                                0,
                                ParticleKind::Water,
                                cur + Vec2::new(rng.gen_range(-20.0..20.0), BENDER_H * 0.5 + 6.0),
                                Vec2::new(rng.gen_range(-40.0..40.0), 40.0),
                                8.5,
                                0.55,
                            ));
                        }
                    }
                    Element::Earth => {
                        // Rising Earth pillar right underneath feet!
                        let pillar_top = cur.y + BENDER_H * 0.5;
                        let pillar_h = (FLOOR_Y - pillar_top).max(16.0);
                        self.fx_arena.blocks.push(EarthBlock {
                            owner: 0,
                            pos: Vec2::new(cur.x, pillar_top + pillar_h * 0.5),
                            vel: Vec2::ZERO,
                            w: 44.0,
                            h: pillar_h,
                            angle: 0.0,
                            ang_vel: 0.0,
                            hp: 100.0,
                            max_hp: 100.0,
                            heat: 0.0,
                            ttl: 1.0,
                        });
                    }
                    Element::Fire => {
                        // Blazing Blue Fire Jet flight exhaust!
                        for _ in 0..2 {
                            self.fx_arena.particles.push(ElemParticle::new(
                                0,
                                ParticleKind::BlueFire,
                                cur + Vec2::new(rng.gen_range(-8.0..8.0), BENDER_H * 0.5 + 4.0),
                                Vec2::new(rng.gen_range(-45.0..45.0), 340.0),
                                8.5,
                                0.38,
                            ));
                        }
                    }
                    Element::Air => {
                        // Swirling Air Gust lift!
                        for _ in 0..2 {
                            self.fx_arena.particles.push(ElemParticle::new(
                                0,
                                ParticleKind::AirWave,
                                cur + Vec2::new(rng.gen_range(-22.0..22.0), BENDER_H * 0.5 + 8.0),
                                Vec2::new(rng.gen_range(-80.0..80.0), 220.0),
                                12.0,
                                0.42,
                            ));
                        }
                    }
                    Element::Avatar => {
                        // Avatar State cosmic multi-element ascent!
                        b.avatar_state = 2.0;
                        let kinds = [ParticleKind::Water, ParticleKind::BlueFire, ParticleKind::AirWave];
                        let k = kinds[(self.timer * 30.0) as usize % kinds.len()];
                        self.fx_arena.particles.push(ElemParticle::new(
                            0,
                            k,
                            cur + Vec2::new(rng.gen_range(-20.0..20.0), BENDER_H * 0.5 + 6.0),
                            Vec2::new(rng.gen_range(-60.0..60.0), 220.0),
                            9.5,
                            0.45,
                        ));
                    }
                }
            } else if idx == 0 && b.element == Element::Avatar {
                b.avatar_state = 2.0;
            }
        }

        // Update ceremony particles & fireworks
        for p in &mut self.fx_arena.particles {
            p.ttl -= DT;
            p.pos += p.vel * DT;
            if p.kind == ParticleKind::Water {
                p.vel.y += GRAVITY * 0.45 * DT;
            }
        }
        self.fx_arena.particles.retain(|p| p.ttl > 0.0);

        if t > 3.7 {
            self.firework_accum += dt;
            if self.firework_accum >= 0.42 {
                self.firework_accum = 0.0;
                let fx_origin = Vec2::new(rng.gen_range(440.0..840.0), rng.gen_range(120.0..280.0));
                let col = self.podium[0].primary_rgb();
                for _ in 0..16 {
                    let ang = rng.gen_range(0.0..std::f32::consts::TAU);
                    let spd = rng.gen_range(80.0..260.0);
                    let life = rng.gen_range(0.45..0.95);
                    self.fx_arena.vfx.push(VfxSpark {
                        pos: fx_origin,
                        vel: Vec2::new(ang.cos() * spd, ang.sin() * spd),
                        color: col,
                        size: rng.gen_range(3.5..6.0),
                        life,
                        max_life: life,
                        gravity_scale: 0.25,
                    });
                }
            }
        }

        for sp in &mut self.fx_arena.vfx {
            sp.life -= DT;
            sp.vel.y += GRAVITY * sp.gravity_scale * DT;
            sp.vel = sp.vel * 0.96;
            sp.pos += sp.vel * DT;
        }
        self.fx_arena.vfx.retain(|s| s.life > 0.0);
    }
}

pub struct ElementaApp {
    pool: Arc<Mutex<BrainPool>>,
    turbo_flag: Arc<AtomicBool>,
    turbo_envs: usize,
    arena: Arena,
    p1_elem: Element,
    p2_elem: Element,
    score_p1: u32,
    score_p2: u32,
    ko_pause_timer: f32,
    human_p1: bool,
    auto_rotate: bool,
    speed: SimSpeed,
    half_accum: f32,
    active_tab: ActiveTab,
    last_probs: [PolicyProbs; 2],
    held_actions: [Action; 2],
    hold_ticks_left: usize,
    tournament: Option<VideoTournamentSummary>,
    live_tournament: Option<LiveTournament>,
    podium_ceremony: Option<PodiumCeremony>,
    status_msg: String,
    model_dir: PathBuf,
    last_steps_snapshot: u64,
    last_rate_time: Instant,
    steps_per_sec: f32,
}

impl ElementaApp {
    pub fn new(load_dir: Option<PathBuf>, device: ComputeDevice) -> Self {
        let mut pool = BrainPool::new_with_device(device, 512)
            .unwrap_or_else(|_| BrainPool::new_with_device(ComputeDevice::Cpu, 256).expect("CPU init"));
        let model_dir = load_dir.clone().unwrap_or_else(|| PathBuf::from("models"));
        let mut status_msg = format!("Backend: {} — press TURBO TRAIN to accelerate PPO!", pool.device_label);

        if let Some(dir) = load_dir {
            match pool.load_dir(&dir) {
                Ok(n) if n > 0 => {
                    status_msg = format!("Loaded {} trained brains from {}", n, dir.display());
                }
                Ok(_) => {
                    status_msg = format!("No checkpoints in {}; starting fresh v0.6 brains.", dir.display());
                }
                Err(e) => {
                    status_msg = format!("Load note: {}", e);
                }
            }
        }

        let p1_elem = Element::Water;
        let p2_elem = Element::Fire;
        let arena = Arena::new(p1_elem, p2_elem, true);

        Self {
            pool: Arc::new(Mutex::new(pool)),
            turbo_flag: Arc::new(AtomicBool::new(false)),
            turbo_envs: 12,
            arena,
            p1_elem,
            p2_elem,
            score_p1: 0,
            score_p2: 0,
            ko_pause_timer: 0.0,
            human_p1: false,
            auto_rotate: false,
            speed: SimSpeed::Normal,
            half_accum: 0.0,
            active_tab: ActiveTab::Arena,
            last_probs: [PolicyProbs::default(), PolicyProbs::default()],
            held_actions: [Action::default(), Action::default()],
            hold_ticks_left: 0,
            tournament: None,
            live_tournament: None,
            podium_ceremony: None,
            status_msg,
            model_dir,
            last_steps_snapshot: 0,
            last_rate_time: Instant::now(),
            steps_per_sec: 0.0,
        }
    }

    fn start_live_tournament(&mut self) {
        let lt = LiveTournament::new();
        let (e0, e1) = lt.current_sides();
        self.p1_elem = e0;
        self.p2_elem = e1;
        self.score_p1 = 0;
        self.score_p2 = 0;
        self.human_p1 = false;
        self.arena.reset(e0, e1);
        self.hold_ticks_left = 0;
        self.ko_pause_timer = 0.0;
        self.podium_ceremony = None;
        self.status_msg = format!("LIVE TOURNAMENT STARTED: {}", lt.banner());
        self.live_tournament = Some(lt);
        self.active_tab = ActiveTab::Arena;
    }

    fn start_podium_ceremony(&mut self, podium: [Element; 3]) {
        self.live_tournament = None;
        self.podium_ceremony = Some(PodiumCeremony::new(podium));
        self.active_tab = ActiveTab::Arena;
        self.status_msg = format!("Championship Podium Ceremony — #1 {}!", podium[0].display_title());
    }

    fn watch_matchup(&mut self, a: Element, b: Element) {
        self.live_tournament = None;
        self.podium_ceremony = None;
        self.p1_elem = a;
        self.p2_elem = b;
        self.score_p1 = 0;
        self.score_p2 = 0;
        self.arena.reset(a, b);
        self.hold_ticks_left = 0;
        self.active_tab = ActiveTab::Arena;
        self.status_msg = format!("Watching {} vs {}", a.display_title(), b.display_title());
    }

    fn toggle_turbo(&mut self) {
        let currently = self.turbo_flag.load(Ordering::Relaxed);
        if currently {
            self.turbo_flag.store(false, Ordering::Relaxed);
            self.status_msg = "Turbo background training paused.".to_string();
        } else {
            self.turbo_flag.store(true, Ordering::Relaxed);
            let flag = Arc::clone(&self.turbo_flag);
            let pool = Arc::clone(&self.pool);
            let envs = self.turbo_envs;
            self.status_msg = format!("TURBO League PPO active ({} parallel arenas, 4x Action Repeat)!", envs);

            thread::spawn(move || {
                while flag.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = pool.lock() {
                        guard.train_iteration(envs, 1024);
                    }
                    thread::sleep(Duration::from_millis(4));
                }
            });
        }
    }

    fn read_human_action(&self, ctx: &egui::Context) -> Action {
        let mut act = Action {
            move_dir: 1,
            jump: 0,
            cursor_angle: 0,
            cursor_range: 1,
            bend_mode: 0,
        };

        ctx.input(|i| {
            let left = i.key_down(egui::Key::A) || i.key_down(egui::Key::ArrowLeft);
            let right = i.key_down(egui::Key::D) || i.key_down(egui::Key::ArrowRight);
            if left && !right {
                act.move_dir = 0;
            } else if right && !left {
                act.move_dir = 2;
            }
            if i.key_down(egui::Key::W) || i.key_down(egui::Key::Space) {
                act.jump = 1;
            }

            if i.key_down(egui::Key::S) {
                act.cursor_angle = 9;
                act.cursor_range = if i.modifiers.shift { 1 } else { 0 };
            } else {
                let d = self.arena.benders[1].pos - self.arena.benders[0].pos;
                let deg = (-d.y.atan2(d.x).to_degrees()).rem_euclid(360.0);
                act.cursor_angle = ((deg + 15.0) / 30.0).floor() as usize % 12;
                act.cursor_range = if i.modifiers.shift { 0 } else { 1 };
            }

            if i.key_down(egui::Key::Num1) || i.key_down(egui::Key::J) {
                act.bend_mode = 1;
            } else if i.key_down(egui::Key::Num2) || i.key_down(egui::Key::K) {
                act.bend_mode = 2;
            } else if i.key_down(egui::Key::Num3) || i.key_down(egui::Key::L) {
                act.bend_mode = 3;
            } else if i.key_down(egui::Key::Num4) || i.key_down(egui::Key::U) {
                act.bend_mode = 4;
            } else if i.key_down(egui::Key::Num5) || i.key_down(egui::Key::I) {
                act.bend_mode = 5;
            }
        });
        act
    }

    fn step_watched_arena(&mut self, ctx: &egui::Context) {
        if let Some(ceremony) = &mut self.podium_ceremony {
            let dt = ctx.input(|i| i.unstable_dt).min(0.05);
            ceremony.step(dt);
            return;
        }

        if self.ko_pause_timer > 0.0 {
            self.ko_pause_timer -= ctx.input(|i| i.unstable_dt).min(0.05);
            if self.ko_pause_timer <= 0.0 {
                if let Some(lt) = &self.live_tournament {
                    let (e0, e1) = lt.current_sides();
                    self.p1_elem = e0;
                    self.p2_elem = e1;
                    let swapped = lt.game_idx % 2 == 1;
                    self.score_p1 = if swapped { lt.wins_b } else { lt.wins_a };
                    self.score_p2 = if swapped { lt.wins_a } else { lt.wins_b };
                    self.arena.reset(e0, e1);
                } else {
                    if self.auto_rotate {
                        let next1 = Element::from_index((self.p1_elem.index() + 1) % Element::COUNT);
                        let next2 = Element::from_index((self.p2_elem.index() + 2) % Element::COUNT);
                        self.p1_elem = next1;
                        self.p2_elem = if next2 == next1 {
                            Element::from_index((next2.index() + 1) % Element::COUNT)
                        } else {
                            next2
                        };
                        self.score_p1 = 0;
                        self.score_p2 = 0;
                    }
                    self.arena.reset(self.p1_elem, self.p2_elem);
                }
                self.hold_ticks_left = 0;
            }
            return;
        }

        let (steps, frac) = self.speed.steps_per_frame();
        if steps == 0 {
            return;
        }
        let actual_steps = if frac < 1.0 {
            self.half_accum += frac;
            if self.half_accum >= 1.0 {
                self.half_accum -= 1.0;
                1
            } else {
                0
            }
        } else {
            steps
        };

        let mut rng = rand::thread_rng();
        let (net0, net1) = {
            if let Ok(guard) = self.pool.try_lock() {
                (
                    guard.net(self.arena.benders[0].element).clone(),
                    guard.net(self.arena.benders[1].element).clone(),
                )
            } else {
                return;
            }
        };

        for _ in 0..actual_steps {
            if self.hold_ticks_left == 0 {
                let obs0 = self.arena.observe(0);
                let obs1 = self.arena.observe(1);

                let act0 = if self.human_p1 && self.live_tournament.is_none() {
                    self.read_human_action(ctx)
                } else {
                    let (ca, _, _) = net0.sample_action(&obs0, &mut rng);
                    self.arena.unmirror_action(0, ca)
                };
                let (ca1, _, _) = net1.sample_action(&obs1, &mut rng);
                let act1 = self.arena.unmirror_action(1, ca1);

                self.last_probs[0] = net0.action_probs(&obs0);
                self.last_probs[1] = net1.action_probs(&obs1);
                self.held_actions = [act0, act1];
                self.hold_ticks_left = ACTION_REPEAT;
            }

            if self.human_p1 && self.live_tournament.is_none() {
                self.held_actions[0] = self.read_human_action(ctx);
            }

            self.hold_ticks_left = self.hold_ticks_left.saturating_sub(1);
            let out = self.arena.step(self.held_actions);
            if out.done {
                if let Some(lt) = &mut self.live_tournament {
                    if let Some(summary) = lt.record_game(out.winner) {
                        let podium = summary.podium;
                        self.tournament = Some(summary);
                        self.start_podium_ceremony(podium);
                        break;
                    } else {
                        self.status_msg = format!("LIVE: {}", lt.banner());
                    }
                } else {
                    match out.winner {
                        Some(0) => self.score_p1 += 1,
                        Some(1) => self.score_p2 += 1,
                        _ => {}
                    }
                }
                self.ko_pause_timer = if self.speed == SimSpeed::Fast20x { 0.08 } else { 0.70 };
                self.hold_ticks_left = 0;
                break;
            }
        }
    }
}

impl Drop for ElementaApp {
    fn drop(&mut self) {
        self.turbo_flag.store(false, Ordering::Relaxed);
    }
}

impl eframe::App for ElementaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.set_visuals(egui::Visuals::dark());

        if self.active_tab == ActiveTab::Arena {
            self.step_watched_arena(ctx);
        }

        let elapsed = self.last_rate_time.elapsed().as_secs_f32();
        let mut sim_hours = 0.0f32;
        if let Ok(guard) = self.pool.try_lock() {
            sim_hours = guard.simulated_hours();
            if elapsed >= 0.5 {
                let delta = guard.total_env_steps.saturating_sub(self.last_steps_snapshot);
                self.steps_per_sec = delta as f32 / elapsed;
                self.last_steps_snapshot = guard.total_env_steps;
                self.last_rate_time = Instant::now();
            }
        }

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading(
                    egui::RichText::new("ElementaRL v0.6")
                        .color(egui::Color32::from_rgb(72, 204, 255))
                        .strong(),
                );
                ui.separator();

                if ui.selectable_label(self.active_tab == ActiveTab::Arena, "Arena & Training").clicked() {
                    self.active_tab = ActiveTab::Arena;
                }
                if ui.selectable_label(self.active_tab == ActiveTab::Tournament, "Tournament & Podium").clicked() {
                    self.active_tab = ActiveTab::Tournament;
                }

                ui.separator();
                let turbo_on = self.turbo_flag.load(Ordering::Relaxed);
                let turbo_btn = egui::Button::new(if turbo_on {
                    "STOP TURBO TRAIN"
                } else {
                    "TURBO TRAIN (League)"
                })
                .fill(if turbo_on {
                    egui::Color32::from_rgb(198, 40, 40)
                } else {
                    egui::Color32::from_rgb(0, 131, 143)
                });
                if ui.add(turbo_btn).clicked() {
                    self.toggle_turbo();
                }

                ui.separator();
                ui.label("Watch:");
                for s in [
                    SimSpeed::Paused,
                    SimSpeed::Half,
                    SimSpeed::Normal,
                    SimSpeed::Fast2x,
                    SimSpeed::Fast5x,
                    SimSpeed::Fast20x,
                ] {
                    if ui.selectable_label(self.speed == s, s.label()).clicked() {
                        self.speed = s;
                    }
                }

                if self.live_tournament.is_some() {
                    ui.separator();
                    if ui.button("Skip Match >>").clicked() {
                        if let Some(lt) = &mut self.live_tournament {
                            if let Some(summary) = lt.finish_current_series() {
                                let podium = summary.podium;
                                self.tournament = Some(summary);
                                self.start_podium_ceremony(podium);
                            } else {
                                let (e0, e1) = lt.current_sides();
                                self.p1_elem = e0;
                                self.p2_elem = e1;
                                self.score_p1 = 0;
                                self.score_p2 = 0;
                                self.arena.reset(e0, e1);
                                self.hold_ticks_left = 0;
                                self.status_msg = format!("LIVE: {}", lt.banner());
                            }
                        }
                    }
                    if ui.button("Exit Tournament").clicked() {
                        self.live_tournament = None;
                        self.status_msg = "Exited live tournament.".to_string();
                    }
                } else if self.podium_ceremony.is_some() {
                    ui.separator();
                    if ui.button("Back to Arena").clicked() {
                        self.podium_ceremony = None;
                        self.arena.reset(self.p1_elem, self.p2_elem);
                    }
                }

                ui.separator();
                if ui.button("Save Brains").clicked() {
                    if let Ok(guard) = self.pool.lock() {
                        match guard.save_dir(&self.model_dir) {
                            Ok(()) => self.status_msg = format!("Saved all 5 brains to {}/", self.model_dir.display()),
                            Err(e) => self.status_msg = format!("Save error: {}", e),
                        }
                    }
                }
                if ui.button("Load Brains").clicked() {
                    if let Ok(mut guard) = self.pool.lock() {
                        match guard.load_dir(&self.model_dir) {
                            Ok(n) => self.status_msg = format!("Loaded {} brains from {}/", n, self.model_dir.display()),
                            Err(e) => self.status_msg = format!("Load note: {}", e),
                        }
                    }
                }
            });
        });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!(
                        "Speed: {:.0} steps/s | Equivalent: {:.2}h",
                        self.steps_per_sec, sim_hours
                    ));
                });
            });
        });

        egui::SidePanel::right("telemetry_panel")
            .min_width(330.0)
            .max_width(370.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Benders Matchup");
                    ui.horizontal(|ui| {
                        ui.label("Left:");
                        egui::ComboBox::from_id_salt("p1_combo")
                            .selected_text(self.p1_elem.display_title())
                            .show_ui(ui, |ui| {
                                for e in Element::ALL {
                                    if ui.selectable_value(&mut self.p1_elem, e, e.display_title()).clicked() {
                                        self.live_tournament = None;
                                        self.podium_ceremony = None;
                                        self.score_p1 = 0;
                                        self.score_p2 = 0;
                                        self.arena.reset(self.p1_elem, self.p2_elem);
                                        self.hold_ticks_left = 0;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Right:");
                        egui::ComboBox::from_id_salt("p2_combo")
                            .selected_text(self.p2_elem.display_title())
                            .show_ui(ui, |ui| {
                                for e in Element::ALL {
                                    if ui.selectable_value(&mut self.p2_elem, e, e.display_title()).clicked() {
                                        self.live_tournament = None;
                                        self.podium_ceremony = None;
                                        self.score_p1 = 0;
                                        self.score_p2 = 0;
                                        self.arena.reset(self.p1_elem, self.p2_elem);
                                        self.hold_ticks_left = 0;
                                    }
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        if ui.button("Reset Stage").clicked() {
                            self.podium_ceremony = None;
                            self.arena.reset(self.p1_elem, self.p2_elem);
                            self.hold_ticks_left = 0;
                        }
                        ui.checkbox(&mut self.human_p1, "Play as Left");
                        ui.checkbox(&mut self.auto_rotate, "Auto-Rotate");
                    });
                    if self.human_p1 {
                        ui.small("A/D Move | W/Space Jump | S Aim Down (Fire Jet / Water Lift) | Shift Near/Shield | 1-5 Bend");
                    }

                    ui.separator();
                    ui.heading("Live Neural Policy");
                    for idx in 0..2 {
                        let b = &self.arena.benders[idx];
                        let probs = &self.last_probs[idx];
                        let col = b.element.primary_rgb();
                        ui.label(
                            egui::RichText::new(format!(
                                "{} (HP {:.0} | Chi {:.0} | V={:+.2})",
                                b.element.display_title(),
                                b.hp,
                                b.chi,
                                probs.value
                            ))
                            .color(egui::Color32::from_rgb(col[0], col[1], col[2]))
                            .strong(),
                        );

                        let mode_names = b.element.bend_mode_names();
                        for s in 0..6 {
                            let p = probs.mode_probs[s];
                            ui.horizontal(|ui| {
                                ui.add_sized([112.0, 14.0], egui::Label::new(mode_names[s]));
                                ui.add(
                                    egui::ProgressBar::new(p)
                                        .desired_height(11.0)
                                        .text(format!("{:.0}%", p * 100.0)),
                                );
                            });
                        }
                        ui.add_space(4.0);
                    }

                    ui.separator();
                    ui.heading("League PPO & Elo Ratings");
                    if let Ok(guard) = self.pool.try_lock() {
                        ui.label(format!("Total Steps: {} ({:.2}h eq.)", guard.total_env_steps, guard.simulated_hours()));
                        ui.label(format!("Episodes: {}", guard.total_episodes));
                        ui.label(format!(
                            "Loss (P/V): {:.4}/{:.4} | Ent: {:.2} | KL: {:.4}",
                            guard.last_metrics.policy_loss,
                            guard.last_metrics.value_loss,
                            guard.last_metrics.entropy,
                            guard.last_metrics.approx_kl
                        ));

                        ui.add_space(4.0);
                        for e in Element::ALL {
                            let st = &guard.stats[e.index()];
                            let c = e.primary_rgb();
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    egui::Color32::from_rgb(c[0], c[1], c[2]),
                                    format!("{:<8}", e.bender_name()),
                                );
                                ui.label(format!(
                                    "Elo {:4.0} | WR {:4.1}% ({}W/{}L)",
                                    st.elo,
                                    st.win_rate() * 100.0,
                                    st.wins,
                                    st.losses
                                ));
                            });
                        }

                        ui.add_space(6.0);
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 88.0),
                            egui::Sense::hover(),
                        );
                        let painter = ui.painter();
                        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(16, 20, 32));
                        painter.rect_stroke(
                            rect,
                            4.0,
                            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(50, 60, 88)),
                        );

                        for e in Element::ALL {
                            let hist = &guard.stats[e.index()].reward_history;
                            if hist.len() < 2 {
                                continue;
                            }
                            let c = e.primary_rgb();
                            let color = egui::Color32::from_rgb(c[0], c[1], c[2]);
                            let pts: Vec<egui::Pos2> = hist
                                .iter()
                                .enumerate()
                                .map(|(i, &val)| {
                                    let x = rect.left()
                                        + (i as f32 / (hist.len() - 1) as f32) * rect.width();
                                    let norm = ((val + 0.15) / 0.35).clamp(0.0, 1.0);
                                    let y = rect.bottom() - norm * rect.height();
                                    egui::pos2(x, y)
                                })
                                .collect();
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, color)));
                        }
                    }
                });
            });

        let mut watch_request: Option<(Element, Element)> = None;
        let mut start_live = false;
        let mut watch_podium: Option<[Element; 3]> = None;

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Arena => {
                let avail = ui.available_size();
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                let t_sec = ui.input(|i| i.time);
                if let Some(ceremony) = &self.podium_ceremony {
                    draw_podium_ceremony(
                        ui.painter(),
                        rect,
                        &ceremony.fx_arena,
                        &ceremony.medalists,
                        ceremony.podium[0].bender_name(),
                        t_sec,
                        ceremony.timer,
                    );
                } else {
                    let banner = self.live_tournament.as_ref().map(|lt| lt.banner());
                    draw_arena(
                        ui.painter(),
                        rect,
                        &self.arena,
                        t_sec,
                        sim_hours,
                        self.score_p1,
                        self.score_p2,
                        banner.as_deref(),
                    );
                }
            }
            ActiveTab::Tournament => {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("ElementaRL Championship (Exact Video Format)");
                    ui.label("Stage 1: 4-Element Round-Robin (Best of 3)  ->  Stage 2: Grand Final (Best of 5)  ->  Stage 3: Grand Grand Final vs Aaizen the Avatar (Best of 7)  ->  Elemental Podium Ceremony");
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let live_btn = egui::Button::new(
                            egui::RichText::new("▶ Watch Full Tournament Live").strong(),
                        )
                        .fill(egui::Color32::from_rgb(38, 138, 72));
                        if ui.add(live_btn).clicked() {
                            start_live = true;
                        }

                        let sim_btn = egui::Button::new(
                            egui::RichText::new("Instant Simulate Tournament").strong(),
                        )
                        .fill(egui::Color32::from_rgb(0, 122, 160));
                        if ui.add(sim_btn).clicked() {
                            if let Ok(guard) = self.pool.lock() {
                                self.tournament = Some(run_video_tournament(&guard));
                                self.status_msg = "Tournament simulated! Click 'Watch Podium Ceremony' or 'Watch Full Tournament Live'!".to_string();
                            }
                        }

                        if let Some(t) = &self.tournament {
                            let pod_btn = egui::Button::new(
                                egui::RichText::new("Watch Elemental Podium Ceremony").strong(),
                            )
                            .fill(egui::Color32::from_rgb(176, 124, 24));
                            if ui.add(pod_btn).clicked() {
                                watch_podium = Some(t.podium);
                            }
                        }
                    });
                    ui.separator();

                    if let Some(t) = &self.tournament {
                        ui.heading("Final Podium");
                        ui.add_space(6.0);

                        let podium_slots = [
                            (2usize, t.podium[1], 24.0f32, egui::Color32::from_rgb(186, 196, 210), "2nd Place"),
                            (1usize, t.podium[0], 0.0f32, egui::Color32::from_rgb(245, 198, 56), "CHAMPION"),
                            (3usize, t.podium[2], 36.0f32, egui::Color32::from_rgb(198, 128, 72), "3rd Place"),
                        ];
                        ui.columns(3, |cols| {
                            for (col_idx, (place, elem, top_pad, border_col, subtitle)) in
                                podium_slots.iter().enumerate()
                            {
                                cols[col_idx].add_space(*top_pad);
                                let c = elem.primary_rgb();
                                egui::Frame::none()
                                    .fill(egui::Color32::from_rgb(24, 28, 40))
                                    .stroke(egui::Stroke::new(2.0_f32, *border_col))
                                    .rounding(egui::Rounding::same(6.0))
                                    .inner_margin(egui::Margin::same(12.0))
                                    .show(&mut cols[col_idx], |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.vertical_centered(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!("#{}  {}", place, subtitle))
                                                    .color(*border_col)
                                                    .strong()
                                                    .size(16.0),
                                            );
                                            ui.add_space(4.0);
                                            ui.label(
                                                egui::RichText::new(elem.display_title())
                                                    .color(egui::Color32::from_rgb(c[0], c[1], c[2]))
                                                    .strong()
                                                    .size(18.0),
                                            );
                                        });
                                    });
                            }
                        });

                        ui.add_space(14.0);
                        ui.separator();

                        if let (Some(a), Some(b)) = (t.grand_grand_final.a, t.grand_grand_final.b) {
                            ui.heading("Grand Grand Final (Best of 7 — vs Aaizen the Avatar)");
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}   {} - {}   {}",
                                        a.display_title(),
                                        t.grand_grand_final.wins_a,
                                        t.grand_grand_final.wins_b,
                                        b.display_title()
                                    ))
                                    .strong()
                                    .size(15.0),
                                );
                                if ui.small_button("Watch").clicked() {
                                    watch_request = Some((a, b));
                                }
                            });
                        }

                        ui.add_space(8.0);
                        if let (Some(a), Some(b)) = (t.grand_final.a, t.grand_final.b) {
                            ui.heading("Grand Final (Best of 5)");
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}   {} - {}   {}",
                                        a.display_title(),
                                        t.grand_final.wins_a,
                                        t.grand_final.wins_b,
                                        b.display_title()
                                    ))
                                    .strong()
                                    .size(14.0),
                                );
                                if ui.small_button("Watch").clicked() {
                                    watch_request = Some((a, b));
                                }
                            });
                        }

                        ui.add_space(8.0);
                        ui.heading("4-Element Group Stage (Best of 3)");
                        for m in &t.group_matches {
                            if let (Some(a), Some(b)) = (m.a, m.b) {
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [280.0, 18.0],
                                        egui::Label::new(format!(
                                            "{}   {} - {}   {}",
                                            a.display_title(),
                                            m.wins_a,
                                            m.wins_b,
                                            b.display_title()
                                        )),
                                    );
                                    if ui.small_button("Watch").clicked() {
                                        watch_request = Some((a, b));
                                    }
                                });
                            }
                        }
                    } else {
                        ui.label("Click '▶ Watch Full Tournament Live' to watch every match live followed by the Elemental Podium Ceremony!");
                    }
                });
            }
        });

        if start_live {
            self.start_live_tournament();
        } else if let Some(pod) = watch_podium {
            self.start_podium_ceremony(pod);
        } else if let Some((a, b)) = watch_request {
            self.watch_matchup(a, b);
        }

        ctx.request_repaint();
    }
}

pub fn run_gui(load_dir: Option<PathBuf>, device: ComputeDevice) -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ElementaRL v0.6 — Winter • Everest • Fenix • Avian • Aaizen (Avatar)")
            .with_inner_size([1380.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ElementaRL",
        options,
        Box::new(move |_cc| Ok(Box::new(ElementaApp::new(load_dir, device)))),
    )
}
