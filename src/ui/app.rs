use crate::rl::{ActorCriticNet, BrainPool, ComputeDevice, ElementStats, ForwardTrace, PolicyProbs, UpdateMetrics};
use crate::sim::{
    Action, Arena, BattleMode, Bender, CursorDir, EarthBlock, ElemParticle, Element, MapBiome, ParticleKind, TeacherLevel, Vec2, Weather,
    VfxSpark, ACTION_REPEAT, BENDER_H, DT, FLOOR_Y, GRAVITY, WORLD_H, WORLD_W,
};
use crate::tournament::{run_video_tournament, SeriesResult, VideoTournamentSummary};
use crate::ui::audio::ProceduralAudio;
use crate::ui::renderer::{draw_arena, draw_podium_ceremony, TimeOfDay};
use eframe::egui;
use rand::Rng;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

// Modern Dark Slate / AI-Research Palette
const BG_CANVAS: egui::Color32 = egui::Color32::from_rgb(12, 16, 24);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(16, 21, 32);
const BG_CARD: egui::Color32 = egui::Color32::from_rgb(22, 28, 42);
const BG_SUBCARD: egui::Color32 = egui::Color32::from_rgb(17, 22, 34);
const BORDER_CARD: egui::Color32 = egui::Color32::from_rgb(40, 52, 76);
const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(56, 189, 248);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(148, 163, 184);

fn apply_modern_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_CANVAS;
    visuals.extreme_bg_color = BG_SUBCARD;
    visuals.faint_bg_color = BG_CARD;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_CARD);
    visuals.widgets.noninteractive.rounding = egui::Rounding::same(6.0);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(28, 36, 54);
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 62, 90));
    visuals.widgets.inactive.rounding = egui::Rounding::same(6.0);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(38, 50, 74);
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT_CYAN);
    visuals.widgets.hovered.rounding = egui::Rounding::same(6.0);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(24, 92, 134);
    visuals.widgets.active.rounding = egui::Rounding::same(6.0);
    visuals.selection.bg_fill = egui::Color32::from_rgb(20, 108, 152);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, ACCENT_CYAN);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(9.0, 4.5);
    ctx.set_style(style);
}

fn card_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(BG_CARD)
        .stroke(egui::Stroke::new(1.0_f32, BORDER_CARD))
        .rounding(egui::Rounding::same(8.0))
        .inner_margin(egui::Margin::same(8.0))
}

fn subcard_frame(accent: egui::Color32) -> egui::Frame {
    egui::Frame::none()
        .fill(BG_SUBCARD)
        .stroke(egui::Stroke::new(1.0_f32, accent.gamma_multiply(0.45)))
        .rounding(egui::Rounding::same(6.0))
        .inner_margin(egui::Margin::same(7.0))
}

fn pill_badge(ui: &mut egui::Ui, text: &str, bg: egui::Color32, fg: egui::Color32) {
    egui::Frame::none()
        .fill(bg)
        .rounding(egui::Rounding::same(4.0))
        .inner_margin(egui::Margin::symmetric(6.0, 2.0))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).color(fg).strong().size(11.0));
        });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Arena,
    NeuralBrain,
    Tournament,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum P2Controller {
    NeuralAi,
    SenseiLv1,
    SenseiLv2,
    SenseiLv3,
}

impl P2Controller {
    const ALL: [P2Controller; 4] = [
        P2Controller::NeuralAi,
        P2Controller::SenseiLv1,
        P2Controller::SenseiLv2,
        P2Controller::SenseiLv3,
    ];
    fn label(self) -> &'static str {
        match self {
            P2Controller::NeuralAi => "Neural AI",
            P2Controller::SenseiLv1 => "Sensei Lv.1",
            P2Controller::SenseiLv2 => "Sensei Lv.2",
            P2Controller::SenseiLv3 => "Sensei Lv.3",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimSpeed {
    Paused,
    Slow025x,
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
            SimSpeed::Slow025x => "0.25x",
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
            SimSpeed::Slow025x => (1, 0.25),
            SimSpeed::Half => (1, 0.5),
            SimSpeed::Normal => (1, 1.0),
            SimSpeed::Fast2x => (2, 1.0),
            SimSpeed::Fast5x => (5, 1.0),
            SimSpeed::Fast20x => (20, 1.0),
        }
    }
}

/// Lock-free / sub-millisecond snapshot published by the background TURBO thread
/// so the UI thread NEVER freezes waiting on `pool.lock()`!
#[derive(Clone)]
struct UiBrainSnapshot {
    nets: [ActorCriticNet; Element::COUNT],
    stats: [ElementStats; Element::COUNT],
    matchup_wins: [[u64; Element::COUNT]; Element::COUNT],
    matchup_games: [[u64; Element::COUNT]; Element::COUNT],
    hof_total: usize,
    total_env_steps: u64,
    total_episodes: u64,
    train_iters: u64,
    adaptive_lr: f32,
    last_metrics: UpdateMetrics,
    device_label: String,
    steps_per_sec: f32,
    version: u64,
}

impl UiBrainSnapshot {
    fn from_pool(pool: &BrainPool, steps_per_sec: f32, version: u64) -> Self {
        Self {
            nets: pool.nets.clone(),
            stats: pool.stats.clone(),
            matchup_wins: pool.matchup_wins,
            matchup_games: pool.matchup_games,
            hof_total: pool.history_pool.iter().map(|v| v.len()).sum(),
            total_env_steps: pool.total_env_steps,
            total_episodes: pool.total_episodes,
            train_iters: pool.train_iters,
            adaptive_lr: pool.adaptive_lr,
            last_metrics: pool.last_metrics.clone(),
            device_label: pool.device_label.clone(),
            steps_per_sec,
            version,
        }
    }

    fn simulated_hours(&self) -> f32 {
        self.total_env_steps as f32 / 216_000.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveStage {
    Group(usize),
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
            first_to: 2,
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
                    self.first_to = 3;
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
                self.first_to = 4;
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

struct PodiumCeremony {
    podium: [Element; 3],
    medalists: [Bender; 3],
    fx_arena: Arena,
    timer: f32,
    firework_accum: f32,
}

impl PodiumCeremony {
    fn new(podium: [Element; 3]) -> Self {
        let ground_y = FLOOR_Y - BENDER_H * 0.5;
        let medalists = [
            Bender::new(podium[0], Vec2::new(420.0, ground_y), 1.0),
            Bender::new(podium[1], Vec2::new(300.0, ground_y), 1.0),
            Bender::new(podium[2], Vec2::new(1520.0, ground_y), -1.0),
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

        // Exact center-top of the 1920x1080 pedestals (#1: x=960 h=210, #2: x=765 h=140, #3: x=1155 h=100)
        let targets = [
            (2.4f32, 3.8f32, Vec2::new(420.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(960.0, FLOOR_Y - 210.0 - BENDER_H * 0.5)),
            (1.1f32, 2.3f32, Vec2::new(300.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(765.0, FLOOR_Y - 140.0 - BENDER_H * 0.5)),
            (0.1f32, 1.1f32, Vec2::new(1520.0, FLOOR_Y - BENDER_H * 0.5), Vec2::new(1155.0, FLOOR_Y - 100.0 - BENDER_H * 0.5)),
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
            let arc_lift = (frac * std::f32::consts::PI).sin() * 95.0;
            let cur = Vec2::new(
                start.x + (end.x - start.x) * smooth,
                start.y + (end.y - start.y) * smooth - arc_lift,
            );
            b.pos = cur;
            b.facing = if idx == 2 { -1.0 } else { 1.0 };

            if frac < 0.98 {
                b.cursor_pos = cur + Vec2::new(0.0, 48.0);
                b.cursor_dir = if matches!(b.element, Element::Water | Element::Earth) {
                    CursorDir::Pull
                } else {
                    CursorDir::Push
                };
                match b.element {
                    Element::Water => {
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
                                                    is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
                        });
                    }
                    Element::Fire => {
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
                        // Avatar State removed in v0.16.0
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
                // Avatar State removed in v0.16.0
            }
        }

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
                let fx_origin = Vec2::new(rng.gen_range(620.0..1300.0), rng.gen_range(160.0..380.0));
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
    shared_snapshot: Arc<Mutex<UiBrainSnapshot>>,
    cached_snapshot: UiBrainSnapshot,
    turbo_flag: Arc<AtomicBool>,
    turbo_envs: usize,
    turbo_horizon: usize,
    show_arena_sim: bool,
    brain_focus_idx: usize, // 0 = P1, 1 = P2
    probe_frame_counter: u32,
    arena: Arena,
    p1_elem: Element,
    p2_elem: Element,
    score_p1: u32,
    score_p2: u32,
    ko_pause_timer: f32,
    human_p1: bool,
    human_cursor_range: usize,
    auto_rotate: bool,
    speed: SimSpeed,
    half_accum: f32,
    active_tab: ActiveTab,
    last_probs: [PolicyProbs; 2],
    last_traces: [ForwardTrace; 2],
    held_actions: Vec<Action>,
    audio: ProceduralAudio,
    selected_biome: MapBiome,
    selected_weather: Weather,
    selected_mode: BattleMode,
    p2_ctrl: P2Controller,
    show_elo_chart: bool,
    replay_buf: VecDeque<Arc<Arena>>,
    replay_playing: bool,
    replay_idx: usize,
    replay_accum: f32,
    highlights: VecDeque<(String, Vec<Arc<Arena>>)>,
    active_highlight: Option<(usize, usize)>,
    live_hparams: Arc<Mutex<(f32, f32, f32, bool)>>,
    hold_ticks_left: usize,
    tournament: Option<VideoTournamentSummary>,
    live_tournament: Option<LiveTournament>,
    podium_ceremony: Option<PodiumCeremony>,
    status_msg: String,
    model_dir: PathBuf,
    theme_applied: bool,
    time_of_day: TimeOfDay,
    last_arena_rect: Option<egui::Rect>,
}

impl ElementaApp {
    pub fn new(load_dir: Option<PathBuf>, device: ComputeDevice) -> Self {
        let mut pool = BrainPool::new_with_device(device, 512)
            .unwrap_or_else(|_| BrainPool::new_with_device(ComputeDevice::Cpu, 256).expect("CPU init"));
        let model_dir = load_dir.clone().unwrap_or_else(|| PathBuf::from("models"));
        let mut status_msg = format!("Backend: {} — 84-dim full tactical vision ready!", pool.device_label);

        if let Some(dir) = load_dir {
            match pool.load_dir(&dir) {
                Ok(n) if n > 0 => {
                    status_msg = format!("Loaded {} trained v0.18 brains from {}", n, dir.display());
                }
                Ok(_) => {
                    status_msg = format!("No v0.18 checkpoints in {}; initialized fresh 84->192->192 brains.", dir.display());
                }
                Err(e) => {
                    status_msg = format!("Note: {}", e);
                }
            }
        }

        let initial_snap = UiBrainSnapshot::from_pool(&pool, 0.0, 1);
        let p1_elem = Element::Water;
        let p2_elem = Element::Fire;
        let arena = Arena::new(p1_elem, p2_elem, true);

        let obs0 = arena.observe_with_memory(0);
        let obs1 = arena.observe_with_memory(1);
        let trace0 = initial_snap.nets[p1_elem.index()].forward_trace(&obs0);
        let trace1 = initial_snap.nets[p2_elem.index()].forward_trace(&obs1);
        let last_probs = [trace0.probs.clone(), trace1.probs.clone()];

        Self {
            pool: Arc::new(Mutex::new(pool)),
            shared_snapshot: Arc::new(Mutex::new(initial_snap.clone())),
            cached_snapshot: initial_snap,
            turbo_flag: Arc::new(AtomicBool::new(false)),
            turbo_envs: 12,
            turbo_horizon: 768,
            show_arena_sim: true,
            brain_focus_idx: 0,
            probe_frame_counter: 0,
            arena,
            p1_elem,
            p2_elem,
            score_p1: 0,
            score_p2: 0,
            ko_pause_timer: 0.0,
            human_p1: false,
            human_cursor_range: 2,
            auto_rotate: false,
            speed: SimSpeed::Normal,
            half_accum: 0.0,
            active_tab: ActiveTab::Arena,
            last_probs,
            last_traces: [trace0, trace1],
            held_actions: vec![Action::default(); 4],
            audio: ProceduralAudio::new(),
            selected_biome: MapBiome::MountainIsland,
            selected_weather: Weather::Clear,
            selected_mode: BattleMode::Duel1v1,
            p2_ctrl: P2Controller::NeuralAi,
            show_elo_chart: false,
            replay_buf: VecDeque::with_capacity(240),
            replay_playing: false,
            replay_idx: 0,
            replay_accum: 0.0,
            highlights: VecDeque::with_capacity(6),
            active_highlight: None,
            live_hparams: Arc::new(Mutex::new((3e-4, 0.020, 1.5, false))),
            hold_ticks_left: 0,
            tournament: None,
            live_tournament: None,
            podium_ceremony: None,
            status_msg,
            model_dir,
            theme_applied: false,
            time_of_day: TimeOfDay::Day,
            last_arena_rect: None,
        }
    }

    fn sync_snapshot_nonblocking(&mut self) {
        if let Ok(guard) = self.shared_snapshot.try_lock() {
            if guard.version != self.cached_snapshot.version {
                self.cached_snapshot = guard.clone();
            }
        }
    }

    fn reset_current_match(&mut self) {
        self.replay_playing = false;
        self.arena.biome = self.selected_biome;
        self.arena.weather = self.selected_weather;
        match self.selected_mode {
            BattleMode::Duel1v1 => self.arena.reset(self.p1_elem, self.p2_elem),
            BattleMode::KingOfTheHill => {
                self.arena.reset(self.p1_elem, self.p2_elem);
                self.arena.battle_mode = BattleMode::KingOfTheHill;
            }
            BattleMode::Sandbox => {
                self.arena.reset(self.p1_elem, self.p2_elem);
                self.arena.battle_mode = BattleMode::Sandbox;
            }
            BattleMode::Team2v2 => self.arena.reset_multi(
                BattleMode::Team2v2,
                [Element::Water, Element::Earth, Element::Fire, Element::Air],
            ),
            BattleMode::FreeForAll4 => self.arena.reset_multi(
                BattleMode::FreeForAll4,
                [Element::Water, Element::Earth, Element::Fire, Element::Air],
            ),
            BattleMode::Boss3v1 => self.arena.reset_multi(
                BattleMode::Boss3v1,
                [Element::Water, Element::Earth, Element::Fire, Element::Avatar],
            ),
        }
        self.hold_ticks_left = 0;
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
        self.show_arena_sim = true;
        self.status_msg = format!("LIVE TOURNAMENT: {}", lt.banner());
        self.live_tournament = Some(lt);
        self.active_tab = ActiveTab::Arena;
    }

    fn start_podium_ceremony(&mut self, podium: [Element; 3]) {
        self.live_tournament = None;
        self.podium_ceremony = Some(PodiumCeremony::new(podium));
        self.show_arena_sim = true;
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
        self.show_arena_sim = true;
        self.active_tab = ActiveTab::Arena;
        self.status_msg = format!("Watching {} vs {}", a.display_title(), b.display_title());
    }

    fn toggle_turbo(&mut self, ctx: &egui::Context) {
        let currently = self.turbo_flag.load(Ordering::Relaxed);
        if currently {
            self.turbo_flag.store(false, Ordering::Relaxed);
            self.status_msg = "Turbo background training paused (finishing current batch...).".to_string();
        } else {
            self.turbo_flag.store(true, Ordering::Relaxed);
            let flag = Arc::clone(&self.turbo_flag);
            let pool = Arc::clone(&self.pool);
            let snap = Arc::clone(&self.shared_snapshot);
            let hparams = Arc::clone(&self.live_hparams);
            let envs = self.turbo_envs;
            let horizon = self.turbo_horizon;
            let repaint_ctx = ctx.clone();
            self.status_msg = format!(
                "TURBO Decoupled Async PPO active ({} arenas × {} horizon, GPU-Resident Adam + Boss Rush)!",
                envs, horizon
            );

            thread::spawn(move || {
                let mut version = snap.lock().map(|g| g.version).unwrap_or(1);
                let init_rs = match pool.lock() {
                    Ok(g) => g.snapshot_for_rollout(),
                    Err(_) => return,
                };
                let shared_rs = Arc::new(std::sync::RwLock::new(Arc::new(init_rs)));
                let (tx, rx) = std::sync::mpsc::sync_channel(3);

                let per_prod_envs = (envs / 2).max(4);
                for _ in 0..2 {
                    let f_p = Arc::clone(&flag);
                    let rs_p = Arc::clone(&shared_rs);
                    let tx_p = tx.clone();
                    thread::spawn(move || {
                        while f_p.load(Ordering::Relaxed) {
                            let cur_rs = match rs_p.read() {
                                Ok(r) => Arc::clone(&*r),
                                Err(_) => break,
                            };
                            let pkg = BrainPool::collect_rollout_from_snapshot(&cur_rs, per_prod_envs, horizon);
                            if tx_p.send(pkg).is_err() {
                                break;
                            }
                        }
                    });
                }
                drop(tx);

                while flag.load(Ordering::Relaxed) {
                    let t0 = Instant::now();
                    let Ok(pkg) = rx.recv_timeout(Duration::from_millis(250)) else { continue; };
                    if let Ok(mut guard) = pool.lock() {
                        if let Ok(hp) = hparams.lock() {
                            guard.adaptive_lr = hp.0;
                            guard.ppo_cfg.ent_coef = hp.1;
                            guard.pfsp_strength = hp.2;
                            guard.ppo_cfg.use_muon = hp.3;
                        }
                        let steps_before = guard.total_env_steps;
                        guard.apply_rollout_and_update(pkg);
                        if let Ok(mut w) = shared_rs.write() {
                            *w = Arc::new(guard.snapshot_for_rollout());
                        }
                        let dt = t0.elapsed().as_secs_f32().max(0.001);
                        let delta = guard.total_env_steps.saturating_sub(steps_before);
                        version += 1;
                        let s = UiBrainSnapshot::from_pool(&guard, delta as f32 / dt, version);
                        if let Ok(mut sg) = snap.lock() {
                            *sg = s;
                        }
                        repaint_ctx.request_repaint();
                    }
                }
                // Reset steps_per_sec to 0 when paused
                if let Ok(mut sg) = snap.lock() {
                    sg.steps_per_sec = 0.0;
                    sg.version += 1;
                }
                repaint_ctx.request_repaint();
            });
        }
    }

    fn read_human_action(&mut self, ctx: &egui::Context) -> Action {
        let mut act = Action {
            move_dir: 1,
            jump: 0,
            cursor_angle: 0,
            cursor_range: self.human_cursor_range,
            cursor_power: 1,
            bend_mode: 0,
            left_angle: 0,
            left_range: 1,
            left_power: 1,
            left_mode: 0,
            shape_mode: 0,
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

            // Zoom cursor closer/farther with Q / E across 4 ranges (0..4)
            if i.key_pressed(egui::Key::Q) {
                self.human_cursor_range = self.human_cursor_range.saturating_sub(1);
            }
            if i.key_pressed(egui::Key::E) {
                self.human_cursor_range = (self.human_cursor_range + 1).min(3);
            }
            act.cursor_range = self.human_cursor_range;
            // Cursor magnetism / push power: Shift = Overdrive (2), Ctrl = Precise (0), Normal (1)
            act.cursor_power = if i.modifiers.shift {
                2
            } else if i.modifiers.ctrl {
                0
            } else {
                1
            };

            if i.key_down(egui::Key::S) {
                act.cursor_angle = 9;
            } else {
                let mut ptr_world: Option<Vec2> = None;
                if let (Some(rect), Some(pos)) = (self.last_arena_rect, i.pointer.latest_pos()) {
                    if rect.contains(pos) && rect.width() > 20.0 && rect.height() > 20.0 {
                        let scale = (rect.width() / WORLD_W).min(rect.height() / WORLD_H);
                        let ox = rect.center().x - WORLD_W * scale * 0.5;
                        let oy = rect.center().y - WORLD_H * scale * 0.5;
                        ptr_world = Some(Vec2::new((pos.x - ox) / scale, (pos.y - oy) / scale));
                    }
                }
                let p1_pos = self.arena.benders[0].pos;
                let d = if let Some(wp) = ptr_world {
                    if i.pointer.primary_down() || i.pointer.secondary_down() {
                        let dist = (wp - p1_pos).len();
                        act.cursor_range = if dist < 90.0 {
                            0
                        } else if dist < 180.0 {
                            1
                        } else if dist < 275.0 {
                            2
                        } else {
                            3
                        };
                    }
                    wp - p1_pos
                } else {
                    self.arena.benders[1].pos - p1_pos
                };
                let deg = (-d.y.atan2(d.x).to_degrees()).rem_euclid(360.0);
                act.cursor_angle = ((deg + 15.0) / 30.0).floor() as usize % 12;
            }

            let pointer_in_arena = matches!(
                (self.last_arena_rect, i.pointer.latest_pos()),
                (Some(r), Some(p)) if r.contains(p)
            );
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
            } else if i.key_down(egui::Key::Num6) || i.key_down(egui::Key::O) {
                act.bend_mode = 6;
            } else if i.key_down(egui::Key::B) {
                // Dedicated ergonomic key for Fire Sustain & Blue Fire Compression
                act.bend_mode = 2;
                act.cursor_power = 2;
            } else if i.key_down(egui::Key::X) {
                // Dedicated ergonomic key for EarthBlock Cleave (split in half) / Precise Phase Melt
                act.bend_mode = 3;
                act.cursor_power = 0;
            } else if pointer_in_arena && i.pointer.primary_down() {
                // Hold LMB inside arena viewport to magnetize / sustain element at mouse cursor
                act.bend_mode = 2;
            }
            // Full Symmetrical Left-Hand controls: Q/E/R/F/C/V = Modes 1..6, RMB = Dual-Cast (mirrors right mode or Mode 4)!
            act.left_angle = act.cursor_angle;
            act.left_range = act.cursor_range;
            act.left_power = act.cursor_power;
            if i.key_down(egui::Key::Q) {
                act.left_mode = 1;
            } else if i.key_down(egui::Key::E) {
                act.left_mode = 2;
            } else if i.key_down(egui::Key::R) {
                act.left_mode = 3;
            } else if i.key_down(egui::Key::F) {
                act.left_mode = 4;
            } else if i.key_down(egui::Key::C) {
                act.left_mode = 5;
            } else if i.key_down(egui::Key::V) {
                act.left_mode = 6;
            } else if pointer_in_arena && i.pointer.secondary_down() {
                act.left_mode = if act.bend_mode > 0 { act.bend_mode } else { 4 };
            }
            if i.key_down(egui::Key::G) {
                act.shape_mode = 1;
            } else if i.key_down(egui::Key::H) {
                act.shape_mode = 2;
            }
        });
        act
    }

    fn step_watched_arena(&mut self, ctx: &egui::Context, lightweight_probe: bool) {
        if let Some(ceremony) = &mut self.podium_ceremony {
            if !lightweight_probe {
                let dt = ctx.input(|i| i.unstable_dt).min(0.05);
                ceremony.step(dt);
            }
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
                    self.reset_current_match();
                }
                self.hold_ticks_left = 0;
            }
            return;
        }

        // In lightweight probe mode (Arena Sim OFF during TURBO), only step 1 tick every 6 frames
        // so the Neural Brain Visualizer stays alive & interactive without stealing CPU from training!
        let actual_steps = if lightweight_probe {
            self.probe_frame_counter = self.probe_frame_counter.wrapping_add(1);
            if self.probe_frame_counter % 6 != 0 {
                return;
            }
            1
        } else {
            let (steps, frac) = self.speed.steps_per_frame();
            if steps == 0 {
                return;
            }
            if frac < 1.0 {
                self.half_accum += frac;
                if self.half_accum >= 1.0 {
                    self.half_accum -= 1.0;
                    1
                } else {
                    0
                }
            } else {
                steps
            }
        };

        let mut rng = rand::thread_rng();
        let human_act = if self.human_p1 && self.live_tournament.is_none() && !lightweight_probe {
            Some(self.read_human_action(ctx))
        } else {
            None
        };
        let nb = self.arena.benders.len();
        if self.held_actions.len() < nb {
            self.held_actions.resize(nb, Action::default());
        }

        for _ in 0..actual_steps {
            if self.hold_ticks_left == 0 {
                let dual_obs = if nb == 2
                    && self.arena.benders[0].is_alive()
                    && self.arena.benders[1].is_alive()
                {
                    Some(self.arena.observe_both_with_memory())
                } else {
                    None
                };
                for bi in 0..nb {
                    if !self.arena.benders[bi].is_alive() {
                        self.held_actions[bi] = Action::default();
                        continue;
                    }
                    let obs = match &dual_obs {
                        Some((o0, _)) if bi == 0 => *o0,
                        Some((_, o1)) if bi == 1 => *o1,
                        _ => self.arena.observe_with_memory(bi),
                    };
                    let net = &self.cached_snapshot.nets[self.arena.benders[bi].element.index()];
                    let mut trace_opt = None;
                    let act = if bi == 0 && human_act.is_some() {
                        human_act.unwrap()
                    } else if bi == 1 && self.selected_mode == BattleMode::Sandbox {
                        Action::default()
                    } else if bi == 1 && self.live_tournament.is_none() && self.p2_ctrl != P2Controller::NeuralAi {
                        let lvl = match self.p2_ctrl {
                            P2Controller::SenseiLv1 => TeacherLevel::Novice,
                            P2Controller::SenseiLv2 => TeacherLevel::Tactician,
                            _ => TeacherLevel::Grandmaster,
                        };
                        self.arena.teacher_action(bi, lvl, &mut rng)
                    } else if bi < 2 {
                        let (ca, _, _, next_mem, trace) = net.sample_action_mem_with_trace(
                            &obs,
                            &self.arena.benders[bi].mem,
                            &mut rng,
                        );
                        self.arena.benders[bi].mem = next_mem;
                        trace_opt = Some(trace);
                        self.arena.unmirror_action(bi, ca)
                    } else {
                        let (ca, _, _, next_mem) = net.sample_action_mem(&obs, &self.arena.benders[bi].mem, &mut rng);
                        self.arena.benders[bi].mem = next_mem;
                        self.arena.unmirror_action(bi, ca)
                    };
                    self.held_actions[bi] = act;
                    if bi < 2 {
                        let trace = trace_opt.unwrap_or_else(|| net.forward_trace(&obs));
                        self.last_probs[bi] = trace.probs.clone();
                        self.last_traces[bi] = trace;
                    }
                }
                self.hold_ticks_left = ACTION_REPEAT;
            }

            if let Some(ha) = human_act {
                self.held_actions[0] = ha;
            }

            self.hold_ticks_left = self.hold_ticks_left.saturating_sub(1);
            let out = self.arena.step_multi(&self.held_actions[..nb]);
            let replay_stride = if self.speed == SimSpeed::Fast20x { 8 } else { 2 };
            if !lightweight_probe && self.arena.step_count % replay_stride == 0 {
                if self.replay_buf.len() >= 220 {
                    self.replay_buf.pop_front();
                }
                self.replay_buf.push_back(Arc::new(self.arena.clone()));
            }
            if !lightweight_probe {
                for ev in self.arena.sfx_events.drain(..) {
                    self.audio.play(ev);
                }
            } else {
                self.arena.sfx_events.clear();
            }
            if out.done {
                if !lightweight_probe && self.replay_buf.len() >= 30 {
                    let any_ringout = self.arena.benders.iter().any(|b| b.offstage_ko);
                    let comeback = out.winner.map(|w| self.arena.benders[w].hp < 32.0).unwrap_or(false);
                    if any_ringout || comeback || self.highlights.is_empty() {
                        let tag = if comeback {
                            "CLUTCH COMEBACK"
                        } else if any_ringout {
                            "RING-OUT KO"
                        } else {
                            "KO HIGHLIGHT"
                        };
                        let label = format!("{} ({} vs {})", tag, self.p1_elem.bender_name(), self.p2_elem.bender_name());
                        let skip = self.replay_buf.len().saturating_sub(140);
                        let clip: Vec<Arc<Arena>> = self.replay_buf.iter().skip(skip).cloned().collect();
                        if self.highlights.len() >= 5 {
                            self.highlights.pop_front();
                        }
                        self.highlights.push_back((label, clip));
                    }
                }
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
                self.ko_pause_timer = if lightweight_probe || self.speed == SimSpeed::Fast20x {
                    0.08
                } else {
                    0.65
                };
                self.hold_ticks_left = 0;
                break;
            }
        }
    }

    fn draw_neural_visualizer(&mut self, ui: &mut egui::Ui, turbo_on: bool) {
        let snap = &self.cached_snapshot;
        let idx = self.brain_focus_idx.min(1);
        let bender = &self.arena.benders[idx];
        let elem = bender.element;
        let c = elem.primary_rgb();
        let elem_col = egui::Color32::from_rgb(c[0], c[1], c[2]);
        let trace = &self.last_traces[idx];
        let net = &snap.nets[elem.index()];

        // Header status & controls bar
        card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                let pulse = ((ui.input(|i| i.time) * 4.0).sin() * 0.5 + 0.5) as f32;
                let (dot_col, mode_txt) = if turbo_on {
                    (
                        egui::Color32::from_rgb(34, (190.0 + 60.0 * pulse) as u8, 120),
                        format!(
                            "● TURBO TRAINING  •  Iter #{}  •  {:.0} steps/s",
                            snap.train_iters, snap.steps_per_sec
                        ),
                    )
                } else {
                    (ACCENT_CYAN, "● LIVE NEURAL MONITOR".to_string())
                };
                ui.label(egui::RichText::new(mode_txt).color(dot_col).strong().size(13.5));
                ui.add_space(8.0);

                // Focus toggle P1 / P2
                for (i, tag) in [(0usize, "P1"), (1usize, "P2")] {
                    let e = self.arena.benders[i].element;
                    let ec = e.primary_rgb();
                    let active = self.brain_focus_idx == i;
                    let btn = egui::Button::new(
                        egui::RichText::new(format!("{}: {}", tag, e.bender_name()))
                            .color(if active { egui::Color32::WHITE } else { egui::Color32::from_rgb(ec[0], ec[1], ec[2]) })
                            .strong()
                            .size(12.0),
                    )
                    .fill(if active {
                        egui::Color32::from_rgb(ec[0] / 2, ec[1] / 2, ec[2] / 2)
                    } else {
                        BG_SUBCARD
                    });
                    if ui.add(btn).clicked() {
                        self.brain_focus_idx = i;
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    pill_badge(
                        ui,
                        &format!("KL {:.4}", snap.last_metrics.approx_kl),
                        BG_SUBCARD,
                        TEXT_MUTED,
                    );
                    pill_badge(
                        ui,
                        &format!("Loss {:.3}/{:.2}", snap.last_metrics.policy_loss, snap.last_metrics.value_loss),
                        BG_SUBCARD,
                        egui::Color32::from_rgb(250, 204, 21),
                    );
                    pill_badge(
                        ui,
                        &format!("V {:+.2}", trace.probs.value),
                        BG_SUBCARD,
                        if trace.probs.value >= 0.0 {
                            egui::Color32::from_rgb(74, 222, 128)
                        } else {
                            egui::Color32::from_rgb(248, 113, 113)
                        },
                    );
                });
            });
            if !self.show_arena_sim {
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new("Arena rendering is OFF to maximize TURBO training speed — showing live synaptic activations & 84-dim sensors.")
                        .color(TEXT_MUTED)
                        .size(11.0),
                );
            }
        });

        ui.add_space(8.0);

        // Main Interactive 4-Layer Neural Graph Canvas
        let avail = ui.available_size();
        let graph_h = (avail.y - 118.0).max(260.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(avail.x, graph_h), egui::Sense::hover());
        let painter = ui.painter();

        painter.rect_filled(rect, 10.0, BG_SUBCARD);
        painter.rect_stroke(rect, 10.0, egui::Stroke::new(1.0_f32, BORDER_CARD));

        // 20 Semantic Sensor Groups from the 84-dim observation vector
        let obs = &trace.obs;
        let sensor_nodes: [(&str, f32, usize); 20] = [
            ("Self Vel", (obs[2].abs() + obs[3].abs()).clamp(0.0, 1.0), 2),
            ("Self HP", obs[4], 4),
            ("Self Chi", obs[5], 5),
            ("Ground/Ride", (obs[6] + obs[7]).clamp(0.0, 1.0), 6),
            ("Own Shield", obs[9], 9),
            ("Sustain/Blue", obs[10], 10),
            ("Cliff Dist", (obs[11] - obs[12]).clamp(-1.0, 1.0), 11),
            ("Opp Rel X/Y", obs[18].clamp(-1.0, 1.0), 18),
            ("Opp Dist", obs[22], 22),
            ("Opp HP/Chi", obs[25], 25),
            ("Opp Shield", obs[29], 29),
            ("Opp Cursor", (obs[31].abs() + obs[32].abs()).clamp(0.0, 1.0), 31),
            ("Opp Push/Pull", obs[33], 33),
            ("Terrain Pits", (obs[39] + obs[40] + obs[41]).clamp(0.0, 1.0), 40),
            ("2D Wind", (obs[43].hypot(obs[44])).clamp(0.0, 1.0), 43),
            ("Own Matter", (obs[45].abs() + obs[46].abs()).clamp(0.0, 1.0), 45),
            ("Earth Blk 1", (obs[52].abs() + obs[54].abs()).clamp(0.0, 1.0), 52),
            ("Earth Blk 2", (obs[57].abs() + obs[59].abs()).clamp(0.0, 1.0), 57),
            ("Hostile Proj", (obs[62].abs() + obs[64].abs() + obs[67]).clamp(0.0, 1.0), 62),
            ("Air Vortex", obs[80], 80),
        ];

        const H_VIS: usize = 24;
        let h1_stride = crate::rl::nn::HIDDEN_1 / H_VIS; // 8
        let h2_stride = crate::rl::nn::HIDDEN_2 / H_VIS; // 8

        let mode_names = elem.bend_mode_names();
        let output_nodes: [(&str, f32, usize); 13] = [
            ("Move <-", trace.probs.move_probs[0], 0),
            ("Move ->", trace.probs.move_probs[2], 2),
            ("Jump", trace.probs.jump_probs[1], 4),
            ("Far Range", trace.probs.range_probs[2] + trace.probs.range_probs[3], 20),
            ("Max Power", trace.probs.power_probs[2], 23),
            (mode_names[0], trace.probs.mode_probs[0], 24),
            (mode_names[1], trace.probs.mode_probs[1], 25),
            (mode_names[2], trace.probs.mode_probs[2], 26),
            (mode_names[3], trace.probs.mode_probs[3], 27),
            (mode_names[4], trace.probs.mode_probs[4], 28),
            (mode_names[5], trace.probs.mode_probs[5], 29),
            (mode_names[6], trace.probs.mode_probs[6], 30),
            ("Critic V(s)", (trace.probs.value * 0.15).tanh(), 31),
        ];

        let pad_top = 34.0;
        let pad_bot = 16.0;
        let usable_h = (rect.height() - pad_top - pad_bot).max(120.0);
        let x0 = rect.left() + 122.0;
        let x3 = rect.right() - 126.0;
        let x1 = x0 + (x3 - x0) * 0.34;
        let x2 = x0 + (x3 - x0) * 0.67;

        // Column Titles
        let titles = [
            (x0, "84 VISION + 16 MEM"),
            (x1, "HIDDEN 1 (192)"),
            (x2, "HIDDEN 2 (192)"),
            (x3, "POLICY & CRITIC"),
        ];
        for (tx, label) in titles {
            painter.text(
                egui::pos2(tx, rect.top() + 14.0),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(11.0),
                TEXT_MUTED,
            );
        }

        let pos_col = |x: f32, i: usize, n: usize| -> egui::Pos2 {
            let frac = if n <= 1 { 0.5 } else { i as f32 / (n - 1) as f32 };
            egui::pos2(x, rect.top() + pad_top + frac * usable_h)
        };

        let in_pos: [egui::Pos2; 20] = std::array::from_fn(|i| pos_col(x0, i, sensor_nodes.len()));
        let h1_pos: [egui::Pos2; H_VIS] = std::array::from_fn(|i| pos_col(x1, i, H_VIS));
        let h2_pos: [egui::Pos2; H_VIS] = std::array::from_fn(|i| pos_col(x2, i, H_VIS));
        let out_pos: [egui::Pos2; 13] = std::array::from_fn(|i| pos_col(x3, i, output_nodes.len()));

        // Draw Synaptic Edges: Input -> H1 (strongest active connections)
        for (hi, &hp) in h1_pos.iter().enumerate() {
            let h_idx = hi * h1_stride;
            let row_off = h_idx * net.fc1.in_dim;
            for (si, &(_, sval, oidx)) in sensor_nodes.iter().enumerate() {
                let w = net.fc1.w[row_off + oidx];
                let sig = w * sval;
                let mag = sig.abs();
                if mag > 0.14 {
                    let alpha = ((mag * 170.0).min(175.0)) as u8;
                    let col = if sig >= 0.0 {
                        egui::Color32::from_rgba_unmultiplied(56, 189, 248, alpha)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(248, 113, 113, alpha)
                    };
                    painter.line_segment(
                        [in_pos[si], hp],
                        egui::Stroke::new((0.7 + mag * 1.4).min(2.4), col),
                    );
                }
            }
        }

        // Draw Synaptic Edges: H1 -> H2
        for (h2i, &p2) in h2_pos.iter().enumerate() {
            let idx2 = h2i * h2_stride;
            let row_off = idx2 * net.fc2.in_dim;
            for (h1i, &p1) in h1_pos.iter().enumerate() {
                let idx1 = h1i * h1_stride;
                let sig = net.fc2.w[row_off + idx1] * trace.h1[idx1];
                let mag = sig.abs();
                if mag > 0.13 {
                    let alpha = ((mag * 165.0).min(170.0)) as u8;
                    let col = if sig >= 0.0 {
                        egui::Color32::from_rgba_unmultiplied(c[0], c[1], c[2], alpha)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(239, 68, 68, alpha)
                    };
                    painter.line_segment(
                        [p1, p2],
                        egui::Stroke::new((0.65 + mag * 1.4).min(2.3), col),
                    );
                }
            }
        }

        // Draw Synaptic Edges: H2 -> Policy & Critic
        for (oi, &(_, _, logit_idx)) in output_nodes.iter().enumerate() {
            let op = out_pos[oi];
            for (h2i, &p2) in h2_pos.iter().enumerate() {
                let idx2 = h2i * h2_stride;
                let w = if logit_idx < 31 {
                    net.actor.w[logit_idx * net.actor.in_dim + idx2]
                } else {
                    net.critic.w[idx2]
                };
                let sig = w * trace.h2[idx2];
                let mag = sig.abs();
                if mag > 0.10 {
                    let alpha = ((mag * 195.0).min(195.0)) as u8;
                    let col = if sig >= 0.0 {
                        egui::Color32::from_rgba_unmultiplied(74, 222, 128, alpha)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(251, 146, 60, alpha)
                    };
                    painter.line_segment(
                        [p2, op],
                        egui::Stroke::new((0.75 + mag * 1.8).min(2.6), col),
                    );
                }
            }
        }

        let act_color = |v: f32| -> egui::Color32 {
            let m = v.abs().clamp(0.0, 1.0);
            if v >= 0.0 {
                egui::Color32::from_rgb(
                    (24.0 + 36.0 * m) as u8,
                    (36.0 + 170.0 * m) as u8,
                    (58.0 + 190.0 * m) as u8,
                )
            } else {
                egui::Color32::from_rgb(
                    (36.0 + 205.0 * m) as u8,
                    (28.0 + 62.0 * m) as u8,
                    (42.0 + 50.0 * m) as u8,
                )
            }
        };

        // Draw Input Sensor Nodes + Labels
        for (i, &(label, val, _)) in sensor_nodes.iter().enumerate() {
            let p = in_pos[i];
            let r = 4.5 + val.abs().min(1.0) * 2.5;
            painter.circle_filled(p, r, act_color(val));
            painter.circle_stroke(p, r, egui::Stroke::new(1.0_f32, BORDER_CARD));
            painter.text(
                egui::pos2(p.x - 10.0, p.y),
                egui::Align2::RIGHT_CENTER,
                label,
                egui::FontId::proportional(10.5),
                if val.abs() > 0.25 { egui::Color32::WHITE } else { TEXT_MUTED },
            );
        }

        // Draw Hidden 1 & Hidden 2 Nodes
        for i in 0..H_VIS {
            let v1 = trace.h1[i * h1_stride];
            let r1 = 4.2 + v1.abs() * 2.8;
            painter.circle_filled(h1_pos[i], r1, act_color(v1));
            painter.circle_stroke(h1_pos[i], r1, egui::Stroke::new(1.0_f32, elem_col.gamma_multiply(0.5)));

            let v2 = trace.h2[i * h2_stride];
            let r2 = 4.2 + v2.abs() * 2.8;
            painter.circle_filled(h2_pos[i], r2, act_color(v2));
            painter.circle_stroke(h2_pos[i], r2, egui::Stroke::new(1.0_f32, elem_col.gamma_multiply(0.65)));
        }

        // Draw Output Nodes + Labels
        for (i, &(label, val, logit_idx)) in output_nodes.iter().enumerate() {
            let p = out_pos[i];
            let is_critic = logit_idx == 31;
            let r = if is_critic { 7.5 } else { 5.0 + val.clamp(0.0, 1.0) * 3.5 };
            let fill = if is_critic {
                if trace.probs.value >= 0.0 {
                    egui::Color32::from_rgb(52, 211, 153)
                } else {
                    egui::Color32::from_rgb(248, 113, 113)
                }
            } else if val > 0.28 {
                elem_col
            } else {
                act_color(val)
            };
            painter.circle_filled(p, r, fill);
            painter.circle_stroke(p, r, egui::Stroke::new(1.2_f32, egui::Color32::WHITE.gamma_multiply(0.5)));
            let txt = if is_critic {
                format!("V {:+.2}", trace.probs.value)
            } else {
                format!("{} {:2.0}%", label, val * 100.0)
            };
            painter.text(
                egui::pos2(p.x + 11.0, p.y),
                egui::Align2::LEFT_CENTER,
                txt,
                egui::FontId::proportional(11.0),
                if val > 0.28 || is_critic { egui::Color32::WHITE } else { TEXT_MUTED },
            );
        }

        ui.add_space(6.0);

        // Full 384-Neuron Activity Heatmaps (All 192 H1 + All 192 H2 neurons!)
        card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.columns(2, |cols| {
                for (ci, (title, acts)) in [
                    ("ALL 192 HIDDEN-1 NEURONS (tanh)", &trace.h1[..]),
                    ("ALL 192 HIDDEN-2 NEURONS (tanh)", &trace.h2[..]),
                ]
                .iter()
                .enumerate()
                {
                    cols[ci].label(egui::RichText::new(*title).color(TEXT_MUTED).strong().size(10.0));
                    let (hrect, _) = cols[ci].allocate_exact_size(
                        egui::vec2(cols[ci].available_width(), 54.0),
                        egui::Sense::hover(),
                    );
                    let hp = cols[ci].painter();
                    hp.rect_filled(hrect, 4.0, BG_SUBCARD);
                    let cols_n = 32usize;
                    let rows_n = 6usize;
                    let cw = hrect.width() / cols_n as f32;
                    let ch = hrect.height() / rows_n as f32;
                    for r in 0..rows_n {
                        for col_i in 0..cols_n {
                            let v = acts[r * cols_n + col_i];
                            let cell = egui::Rect::from_min_size(
                                egui::pos2(hrect.left() + col_i as f32 * cw + 1.0, hrect.top() + r as f32 * ch + 1.0),
                                egui::vec2((cw - 2.0).max(1.0), (ch - 2.0).max(1.0)),
                            );
                            hp.rect_filled(cell, 1.5, act_color(v));
                        }
                    }
                }
            });
        });
    }
}

impl Drop for ElementaApp {
    fn drop(&mut self) {
        self.turbo_flag.store(false, Ordering::Relaxed);
    }
}

impl eframe::App for ElementaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.theme_applied {
            apply_modern_theme(ctx);
            self.theme_applied = true;
        }

        // Always pull latest weights & metrics from background TURBO thread in <0.1ms (NEVER blocks!)
        self.sync_snapshot_nonblocking();

        let turbo_on = self.turbo_flag.load(Ordering::Relaxed);
        let sim_hours = self.cached_snapshot.simulated_hours();
        let steps_per_sec = self.cached_snapshot.steps_per_sec;

        if let Some((hi, mut fi)) = self.active_highlight {
            if let Some((_, clip)) = self.highlights.get(hi) {
                self.replay_accum += 0.25;
                if self.replay_accum >= 1.0 {
                    self.replay_accum -= 1.0;
                    fi += 1;
                    if fi >= clip.len() {
                        self.active_highlight = None;
                    } else {
                        self.active_highlight = Some((hi, fi));
                    }
                }
            } else {
                self.active_highlight = None;
            }
        } else if self.replay_playing {
            self.replay_accum += 0.25;
            if self.replay_accum >= 1.0 {
                self.replay_accum -= 1.0;
                self.replay_idx += 1;
                if self.replay_idx >= self.replay_buf.len() {
                    self.replay_playing = false;
                }
            }
        } else if self.active_tab == ActiveTab::Arena && self.show_arena_sim {
            self.step_watched_arena(ctx, false);
        } else if self.active_tab == ActiveTab::NeuralBrain || !self.show_arena_sim {
            // Keep neural activations pulsing with minimal CPU overhead when Arena rendering is hidden
            self.step_watched_arena(ctx, turbo_on && !self.show_arena_sim);
        }

        // === TOP NAVIGATION BAR ===
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_CARD))
                    .inner_margin(egui::Margin::symmetric(12.0, 7.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new("ElementaRL")
                            .color(egui::Color32::WHITE)
                            .strong()
                            .size(17.5),
                    );
                    pill_badge(ui, "v0.18", egui::Color32::from_rgb(18, 68, 98), ACCENT_CYAN);
                    ui.add_space(4.0);

                    // Segmented Tabs: Arena | Neural Brain | Tournament
                    for (tab, label) in [
                        (ActiveTab::Arena, "Arena"),
                        (ActiveTab::NeuralBrain, "Neural Brain"),
                        (ActiveTab::Tournament, "Tournament"),
                    ] {
                        let active = self.active_tab == tab;
                        let btn = egui::Button::new(
                            egui::RichText::new(label)
                                .color(if active { egui::Color32::WHITE } else { TEXT_MUTED })
                                .strong(),
                        )
                        .fill(if active {
                            egui::Color32::from_rgb(24, 96, 138)
                        } else {
                            BG_CARD
                        });
                        if ui.add(btn).clicked() {
                            self.active_tab = tab;
                        }
                    }

                    ui.add_space(5.0);
                    let turbo_btn = egui::Button::new(
                        egui::RichText::new(if turbo_on {
                            "■ STOP TURBO"
                        } else {
                            "▶ TURBO TRAIN"
                        })
                        .color(egui::Color32::WHITE)
                        .strong(),
                    )
                    .fill(if turbo_on {
                        egui::Color32::from_rgb(185, 38, 48)
                    } else {
                        egui::Color32::from_rgb(16, 132, 92)
                    });
                    if ui.add(turbo_btn).clicked() {
                        self.toggle_turbo(ctx);
                    }

                    // Toggle Arena Simulation Rendering ON / OFF
                    let sim_toggle = egui::Button::new(
                        egui::RichText::new(if self.show_arena_sim {
                            "Arena Sim: ON"
                        } else {
                            "Arena Sim: OFF"
                        })
                        .color(if self.show_arena_sim { ACCENT_CYAN } else { egui::Color32::from_rgb(250, 204, 21) })
                        .strong()
                        .size(12.0),
                    )
                    .fill(if self.show_arena_sim {
                        egui::Color32::from_rgb(20, 44, 68)
                    } else {
                        egui::Color32::from_rgb(56, 44, 18)
                    });
                    if ui.add(sim_toggle).on_hover_text("Turn OFF arena rendering during TURBO training for maximum speed & live Neural Brain view").clicked() {
                        self.show_arena_sim = !self.show_arena_sim;
                        if self.show_arena_sim && self.active_tab == ActiveTab::NeuralBrain {
                            self.active_tab = ActiveTab::Arena;
                        }
                    }

                    ui.add_space(4.0);
                    for tod in [TimeOfDay::Day, TimeOfDay::Evening, TimeOfDay::Night] {
                        let sel = self.time_of_day == tod;
                        let tb = egui::Button::new(
                            egui::RichText::new(tod.label())
                                .size(11.5)
                                .color(if sel { egui::Color32::WHITE } else { TEXT_MUTED }),
                        )
                        .fill(if sel {
                            match tod {
                                TimeOfDay::Day => egui::Color32::from_rgb(36, 114, 168),
                                TimeOfDay::Evening => egui::Color32::from_rgb(168, 84, 52),
                                TimeOfDay::Night => egui::Color32::from_rgb(42, 48, 108),
                            }
                        } else {
                            BG_SUBCARD
                        });
                        if ui.add(tb).on_hover_text("Visual-only sky & dynamic lighting preset").clicked() {
                            self.time_of_day = tod;
                        }
                    }

                    let sfx_btn = egui::Button::new(
                        egui::RichText::new(if self.audio.enabled { "SFX: ON" } else { "SFX: OFF" })
                            .size(11.5)
                            .color(if self.audio.enabled { egui::Color32::from_rgb(74, 222, 128) } else { TEXT_MUTED }),
                    )
                    .fill(BG_SUBCARD);
                    if ui.add(sfx_btn).on_hover_text("Toggle procedural elemental sound effects").clicked() {
                        self.audio.enabled = !self.audio.enabled;
                    }

                    ui.add_space(4.0);
                    for s in [
                        SimSpeed::Paused,
                        SimSpeed::Slow025x,
                        SimSpeed::Half,
                        SimSpeed::Normal,
                        SimSpeed::Fast2x,
                        SimSpeed::Fast5x,
                        SimSpeed::Fast20x,
                    ] {
                        let sel = self.speed == s;
                        let b = egui::Button::new(
                            egui::RichText::new(s.label())
                                .size(11.5)
                                .color(if sel { egui::Color32::WHITE } else { TEXT_MUTED }),
                        )
                        .fill(if sel {
                            egui::Color32::from_rgb(38, 86, 134)
                        } else {
                            BG_SUBCARD
                        });
                        if ui.add(b).clicked() {
                            self.speed = s;
                        }
                    }

                    if !self.replay_buf.is_empty() {
                        let rbtn = egui::Button::new(
                            egui::RichText::new(if self.replay_playing { "■ Exit Replay" } else { "⏪ Replay 0.25x" })
                                .size(11.5)
                                .color(egui::Color32::WHITE),
                        )
                        .fill(if self.replay_playing {
                            egui::Color32::from_rgb(168, 52, 64)
                        } else {
                            egui::Color32::from_rgb(48, 72, 118)
                        });
                        if ui.add(rbtn).clicked() {
                            self.active_highlight = None;
                            self.replay_playing = !self.replay_playing;
                            self.replay_idx = 0;
                            self.replay_accum = 0.0;
                        }
                    }
                    if !self.highlights.is_empty() {
                        let hl_on = self.active_highlight.is_some();
                        let hbtn = egui::Button::new(
                            egui::RichText::new(if hl_on {
                                "■ Exit Highlight".to_string()
                            } else {
                                format!("★ Highlights ({})", self.highlights.len())
                            })
                            .size(11.5)
                            .color(egui::Color32::WHITE),
                        )
                        .fill(if hl_on {
                            egui::Color32::from_rgb(168, 108, 24)
                        } else {
                            egui::Color32::from_rgb(86, 68, 28)
                        });
                        if ui.add(hbtn).clicked() {
                            if hl_on {
                                self.active_highlight = None;
                            } else {
                                self.replay_playing = false;
                                let last_i = self.highlights.len() - 1;
                                self.active_highlight = Some((last_i, 0));
                                self.replay_accum = 0.0;
                                self.status_msg = format!("Playing Highlight: {}", self.highlights[last_i].0);
                            }
                        }
                    }

                    if self.live_tournament.is_some() {
                        ui.add_space(4.0);
                        if ui.button("Skip >>").clicked() {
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
                        if ui.button("Exit").clicked() {
                            self.live_tournament = None;
                            self.status_msg = "Exited live tournament.".to_string();
                        }
                    } else if self.podium_ceremony.is_some() {
                        ui.add_space(4.0);
                        if ui.button("Back to Arena").clicked() {
                            self.podium_ceremony = None;
                            self.arena.reset(self.p1_elem, self.p2_elem);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Load").clicked() {
                            if turbo_on {
                                self.status_msg = "Stop TURBO before loading checkpoints.".to_string();
                            } else if let Ok(mut guard) = self.pool.try_lock() {
                                match guard.load_dir(&self.model_dir) {
                                    Ok(n) => {
                                        let ver = self.cached_snapshot.version + 1;
                                        let ns = UiBrainSnapshot::from_pool(&guard, 0.0, ver);
                                        if let Ok(mut sg) = self.shared_snapshot.lock() {
                                            *sg = ns.clone();
                                        }
                                        self.cached_snapshot = ns;
                                        self.status_msg = format!("Loaded {} brains from {}/", n, self.model_dir.display());
                                    }
                                    Err(e) => self.status_msg = format!("Load note: {}", e),
                                }
                            } else {
                                self.status_msg = "Background batch still finishing — try Load in a moment.".to_string();
                            }
                        }
                        if ui.button("Save").clicked() {
                            if turbo_on {
                                self.status_msg = "Stop TURBO first to save cleanly without blocking.".to_string();
                            } else if let Ok(guard) = self.pool.try_lock() {
                                match guard.save_dir(&self.model_dir) {
                                    Ok(()) => self.status_msg = format!("Saved all 5 brains + HoF to {}/", self.model_dir.display()),
                                    Err(e) => self.status_msg = format!("Save error: {}", e),
                                }
                            } else {
                                self.status_msg = "Background batch still finishing — try Save in a moment.".to_string();
                            }
                        }
                    });
                });
            });

        // === BOTTOM STATUS BAR ===
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_CARD))
                    .inner_margin(egui::Margin::symmetric(12.0, 5.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&self.status_msg).color(TEXT_MUTED).size(12.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let status_col = if turbo_on {
                            egui::Color32::from_rgb(74, 222, 128)
                        } else {
                            ACCENT_CYAN
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.0} steps/s  •  Iter #{}  •  {:.2}h eq.  •  {}",
                                steps_per_sec, self.cached_snapshot.train_iters, sim_hours, self.cached_snapshot.device_label
                            ))
                            .color(status_col)
                            .size(12.0),
                        );
                    });
                });
            });

        // === MODERN CARD-BASED RIGHT TELEMETRY SIDEBAR (100% NON-BLOCKING!) ===
        egui::SidePanel::right("telemetry_panel")
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_CARD))
                    .inner_margin(egui::Margin::same(8.0)),
            )
            .min_width(340.0)
            .max_width(380.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // CARD 1: Matchup & Controls
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(egui::RichText::new("MATCHUP & CONTROLS").color(TEXT_MUTED).strong().size(10.5));
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("P1").color(ACCENT_CYAN).strong());
                            egui::ComboBox::from_id_salt("p1_combo")
                                .width(122.0)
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
                            ui.label(egui::RichText::new("vs").color(TEXT_MUTED));
                            egui::ComboBox::from_id_salt("p2_combo")
                                .width(122.0)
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
                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("Reset").clicked() {
                                self.podium_ceremony = None;
                                self.reset_current_match();
                            }
                            ui.checkbox(&mut self.human_p1, "Play P1");
                            ui.checkbox(&mut self.auto_rotate, "Auto-Rotate");
                            let bc_btn = egui::Button::new(
                                egui::RichText::new("Sensei BC (Lv.3)")
                                    .color(egui::Color32::WHITE)
                                    .size(11.0),
                            )
                            .fill(egui::Color32::from_rgb(108, 62, 168));
                            if ui.add(bc_btn).on_hover_text("Behavioral Cloning: rapidly pre-train all 5 brains from Lv.3 Grandmaster Sensei").clicked() {
                                if turbo_on {
                                    self.status_msg = "Stop TURBO first before running Sensei BC Pretrain.".to_string();
                                } else if let Ok(mut guard) = self.pool.try_lock() {
                                    let (loss, acc) = guard.pretrain_from_sensei(1024, 6, TeacherLevel::Grandmaster);
                                    let ver = self.cached_snapshot.version + 1;
                                    let ns = UiBrainSnapshot::from_pool(&guard, 0.0, ver);
                                    if let Ok(mut sg) = self.shared_snapshot.lock() {
                                        *sg = ns.clone();
                                    }
                                    self.cached_snapshot = ns;
                                    self.status_msg = format!("Sensei Lv.3 BC done! Loss: {:.3} • Mode Acc: {:.1}%", loss, acc * 100.0);
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Mode").color(TEXT_MUTED).size(10.5));
                            for m in BattleMode::ALL {
                                let sel = self.selected_mode == m;
                                if ui.selectable_label(sel, egui::RichText::new(m.label()).size(11.0)).clicked() {
                                    self.selected_mode = m;
                                    self.live_tournament = None;
                                    self.podium_ceremony = None;
                                    self.reset_current_match();
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Map").color(TEXT_MUTED).size(10.5));
                            for bm in MapBiome::ALL {
                                let sel = self.selected_biome == bm;
                                if ui.selectable_label(sel, egui::RichText::new(bm.label()).size(11.0)).clicked() {
                                    self.selected_biome = bm;
                                    self.reset_current_match();
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Weather").color(TEXT_MUTED).size(10.5));
                            for w in Weather::ALL {
                                let sel = self.selected_weather == w;
                                if ui.selectable_label(sel, egui::RichText::new(w.label()).size(11.0)).clicked() {
                                    self.selected_weather = w;
                                    self.arena.weather = w;
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("P2 AI").color(TEXT_MUTED).size(10.5));
                            for ctrl in P2Controller::ALL {
                                if ui.selectable_label(self.p2_ctrl == ctrl, egui::RichText::new(ctrl.label()).size(10.5)).clicked() {
                                    self.p2_ctrl = ctrl;
                                }
                            }
                        });
                        if self.selected_mode == BattleMode::Sandbox {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new("Spawn").color(ACCENT_CYAN).size(10.5));
                                if ui.small_button("+Water").clicked() {
                                    for k in 0..14 {
                                        self.arena.particles.push(ElemParticle::new(0, ParticleKind::Water, Vec2::new(860.0 + k as f32 * 14.0, 680.0), Vec2::ZERO, 8.2, 9999.0));
                                    }
                                }
                                if ui.small_button("+Earth").clicked() {
                                    self.arena.blocks.push(EarthBlock {
                                        owner: 0, pos: Vec2::new(960.0, 720.0), vel: Vec2::ZERO, w: 54.0, h: 52.0,
                                        angle: 0.0, ang_vel: 0.0, hp: 180.0, max_hp: 180.0, heat: 0.0, ttl: 30.0, is_ice: false, wet: 0.0, is_obsidian: false, is_basalt: false,
                                    });
                                }
                                if ui.small_button("+Fire").clicked() {
                                    for k in 0..8 {
                                        self.arena.particles.push(ElemParticle::new(0, ParticleKind::Fire, Vec2::new(920.0 + k as f32 * 10.0, 740.0), Vec2::new(0.0, -40.0), 9.0, 2.5));
                                    }
                                }
                            });
                        }
                        if self.human_p1 {
                            ui.label(
                                egui::RichText::new("A/D Move • W/Space Jump • Mouse Aim + LMB Sustain • B Blue/Basalt • X Cleave • Shift Overdrive • 1-6/JKLUI Bend • G/H Shape • RMB Dual")
                                    .color(TEXT_MUTED)
                                    .size(10.5),
                            );
                        }
                    });

                    ui.add_space(6.0);

                    // CARD 2: League Elo Leaderboard & Training Telemetry (ALWAYS VISIBLE, NEVER FREEZES!)
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let snap = &self.cached_snapshot;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("LEAGUE ELO & TRAINING").color(TEXT_MUTED).strong().size(10.5));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if turbo_on {
                                    pill_badge(
                                        ui,
                                        &format!("LIVE {:.0}/s", snap.steps_per_sec),
                                        egui::Color32::from_rgb(18, 72, 48),
                                        egui::Color32::from_rgb(74, 222, 128),
                                    );
                                }
                            });
                        });
                        ui.add_space(3.0);

                        ui.horizontal_wrapped(|ui| {
                            pill_badge(ui, &format!("{:.1}h", snap.simulated_hours()), BG_SUBCARD, ACCENT_CYAN);
                            pill_badge(ui, &format!("Ep {}", snap.total_episodes), BG_SUBCARD, TEXT_MUTED);
                            pill_badge(ui, &format!("HoF {}", snap.hof_total), BG_SUBCARD, egui::Color32::from_rgb(250, 204, 21));
                            pill_badge(ui, &format!("LR {:.0e}", snap.adaptive_lr), BG_SUBCARD, egui::Color32::from_rgb(167, 139, 250));
                            pill_badge(ui, &format!("KL {:.4}", snap.last_metrics.approx_kl), BG_SUBCARD, TEXT_MUTED);
                        });
                        if let Ok(mut hp) = self.live_hparams.lock() {
                            ui.add_space(2.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new("LR").color(TEXT_MUTED).size(10.0));
                                ui.add(egui::DragValue::new(&mut hp.0).speed(1e-5).range(4e-5..=1e-3).max_decimals(5));
                                ui.label(egui::RichText::new("Ent").color(TEXT_MUTED).size(10.0));
                                ui.add(egui::DragValue::new(&mut hp.1).speed(0.001).range(0.005..=0.06).max_decimals(3));
                                ui.label(egui::RichText::new("PFSP").color(TEXT_MUTED).size(10.0));
                                ui.add(egui::DragValue::new(&mut hp.2).speed(0.1).range(0.0..=3.0).max_decimals(1));
                                ui.checkbox(&mut hp.3, egui::RichText::new("Muon").size(10.0));
                            });
                        }
                        ui.add_space(4.0);

                        let mut ranked: Vec<Element> = Element::ALL.to_vec();
                        ranked.sort_by(|a, b| {
                            snap.stats[b.index()]
                                .elo
                                .partial_cmp(&snap.stats[a.index()].elo)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });

                        for (rank, e) in ranked.iter().enumerate() {
                            let st = &snap.stats[e.index()];
                            let c = e.primary_rgb();
                            let col = egui::Color32::from_rgb(c[0], c[1], c[2]);
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [20.0, 14.0],
                                    egui::Label::new(
                                        egui::RichText::new(format!("#{}", rank + 1))
                                            .color(if rank == 0 { egui::Color32::from_rgb(250, 204, 21) } else { TEXT_MUTED })
                                            .strong()
                                            .size(11.0),
                                    ),
                                );
                                ui.add_sized(
                                    [60.0, 14.0],
                                    egui::Label::new(egui::RichText::new(e.bender_name()).color(col).strong().size(11.5)),
                                );
                                let elo_norm = ((st.elo - 600.0) / 900.0).clamp(0.05, 1.0);
                                ui.add(
                                    egui::ProgressBar::new(elo_norm)
                                        .desired_width(92.0)
                                        .desired_height(10.0)
                                        .fill(col.gamma_multiply(0.75))
                                        .text(format!("{:.0}", st.elo)),
                                );
                                ui.label(
                                    egui::RichText::new(format!("{:4.1}%", st.win_rate() * 100.0))
                                        .color(TEXT_MUTED)
                                        .size(11.0),
                                );
                            });
                        }

                        ui.add_space(5.0);
                        ui.horizontal(|ui| {
                            if ui.selectable_label(!self.show_elo_chart, egui::RichText::new("Reward Curve").size(10.0)).clicked() {
                                self.show_elo_chart = false;
                            }
                            if ui.selectable_label(self.show_elo_chart, egui::RichText::new("Elo Curve").size(10.0)).clicked() {
                                self.show_elo_chart = true;
                            }
                        });
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 64.0),
                            egui::Sense::hover(),
                        );
                        let painter = ui.painter();
                        painter.rect_filled(rect, 5.0, BG_SUBCARD);
                        for g in 1..4 {
                            let gy = rect.top() + rect.height() * (g as f32 / 4.0);
                            painter.line_segment(
                                [egui::pos2(rect.left(), gy), egui::pos2(rect.right(), gy)],
                                egui::Stroke::new(0.8_f32, egui::Color32::from_rgb(28, 36, 54)),
                            );
                        }
                        painter.rect_stroke(rect, 5.0, egui::Stroke::new(1.0_f32, BORDER_CARD));

                        for e in Element::ALL {
                            let hist = if self.show_elo_chart {
                                &snap.stats[e.index()].elo_history
                            } else {
                                &snap.stats[e.index()].reward_history
                            };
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
                                    let norm = if self.show_elo_chart {
                                        ((val - 600.0) / 900.0).clamp(0.0, 1.0)
                                    } else {
                                        ((val + 0.15) / 0.35).clamp(0.0, 1.0)
                                    };
                                    let y = rect.bottom() - norm * rect.height();
                                    egui::pos2(x, y)
                                })
                                .collect();
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, color)));
                        }

                        // 5x5 Matchup Win-Rate Heatmap (row vs col)
                        ui.add_space(6.0);
                        ui.label(egui::RichText::new("5×5 MATCHUP WIN-RATE HEATMAP").color(TEXT_MUTED).strong().size(10.0));
                        let short = ["Wat", "Ear", "Fir", "Air", "Ava"];
                        egui::Grid::new("matchup_heatmap_grid").spacing([3.0, 3.0]).show(ui, |ui| {
                            ui.label(egui::RichText::new("vs").color(TEXT_MUTED).size(9.5));
                            for s in short {
                                ui.label(egui::RichText::new(s).color(TEXT_MUTED).strong().size(9.5));
                            }
                            ui.end_row();
                            for r_i in 0..Element::COUNT {
                                let c = Element::from_index(r_i).primary_rgb();
                                ui.label(egui::RichText::new(short[r_i]).color(egui::Color32::from_rgb(c[0], c[1], c[2])).strong().size(9.5));
                                for c_i in 0..Element::COUNT {
                                    if r_i == c_i {
                                        ui.label(egui::RichText::new("—").color(TEXT_MUTED).size(9.5));
                                    } else {
                                        let g = snap.matchup_games[r_i][c_i];
                                        let w = snap.matchup_wins[r_i][c_i];
                                        let (txt, bg) = if g == 0 {
                                            ("--".to_string(), BG_SUBCARD)
                                        } else {
                                            let wr = w as f32 / g as f32;
                                            let col = if wr >= 0.56 {
                                                egui::Color32::from_rgb(22, 92, 54)
                                            } else if wr <= 0.44 {
                                                egui::Color32::from_rgb(108, 34, 42)
                                            } else {
                                                egui::Color32::from_rgb(42, 52, 72)
                                            };
                                            (format!("{:.0}%", wr * 100.0), col)
                                        };
                                        egui::Frame::none()
                                            .fill(bg)
                                            .rounding(egui::Rounding::same(3.0))
                                            .inner_margin(egui::Margin::symmetric(4.0, 1.5))
                                            .show(ui, |ui| {
                                                ui.label(egui::RichText::new(txt).color(egui::Color32::WHITE).size(9.5));
                                            });
                                    }
                                }
                                ui.end_row();
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // CARD 3: Live Neural Brain Inspector
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("LIVE NEURAL POLICY").color(TEXT_MUTED).strong().size(10.5));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Open Neurons").clicked() {
                                    self.active_tab = ActiveTab::NeuralBrain;
                                }
                            });
                        });
                        ui.add_space(3.0);

                        for idx in 0..2 {
                            let b = &self.arena.benders[idx];
                            let probs = &self.last_probs[idx];
                            let c = b.element.primary_rgb();
                            let elem_col = egui::Color32::from_rgb(c[0], c[1], c[2]);

                            subcard_frame(elem_col).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(b.element.display_title())
                                            .color(elem_col)
                                            .strong()
                                            .size(12.5),
                                    );
                                    if b.shield_timer > 0.0 {
                                        pill_badge(ui, "SHIELD", egui::Color32::from_rgb(30, 74, 110), egui::Color32::from_rgb(160, 230, 255));
                                    }
                                    if b.avatar_state > 0.0 {
                                        pill_badge(ui, "AVATAR", egui::Color32::from_rgb(20, 100, 130), egui::Color32::WHITE);
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let v_col = if probs.value >= 0.0 {
                                            egui::Color32::from_rgb(74, 222, 128)
                                        } else {
                                            egui::Color32::from_rgb(248, 113, 113)
                                        };
                                        pill_badge(
                                            ui,
                                            &format!("V {:+.2}", probs.value),
                                            egui::Color32::from_rgb(26, 34, 52),
                                            v_col,
                                        );
                                    });
                                });

                                let hp_frac = (b.hp / b.max_hp).clamp(0.0, 1.0);
                                let chi_frac = (b.chi / 100.0).clamp(0.0, 1.0);
                                ui.horizontal(|ui| {
                                    ui.add_sized([24.0, 10.0], egui::Label::new(egui::RichText::new("HP").color(TEXT_MUTED).size(10.0)));
                                    ui.add(
                                        egui::ProgressBar::new(hp_frac)
                                            .desired_height(8.5)
                                            .fill(egui::Color32::from_rgb(52, 199, 102))
                                            .text(format!("{:.0}", b.hp)),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.add_sized([24.0, 10.0], egui::Label::new(egui::RichText::new("Chi").color(TEXT_MUTED).size(10.0)));
                                    ui.add(
                                        egui::ProgressBar::new(chi_frac)
                                            .desired_height(7.5)
                                            .fill(egui::Color32::from_rgb(56, 172, 245))
                                            .text(format!("{:.0}", b.chi)),
                                    );
                                });
                                ui.add_space(2.0);

                                let best_s = probs
                                    .mode_probs
                                    .iter()
                                    .enumerate()
                                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                                    .map(|(i, _)| i)
                                    .unwrap_or(0);
                                let mode_names = b.element.bend_mode_names();
                                for s in 0..7 {
                                    let p = probs.mode_probs[s];
                                    let is_top = s == best_s && p > 0.20;
                                    ui.horizontal(|ui| {
                                        ui.add_sized(
                                            [102.0, 12.0],
                                            egui::Label::new(
                                                egui::RichText::new(mode_names[s])
                                                    .size(10.5)
                                                    .color(if is_top { egui::Color32::WHITE } else { TEXT_MUTED }),
                                            ),
                                        );
                                        let bar_fill = if is_top {
                                            elem_col
                                        } else {
                                            egui::Color32::from_rgb(44, 62, 92)
                                        };
                                        ui.add(
                                            egui::ProgressBar::new(p)
                                                .desired_height(9.0)
                                                .fill(bar_fill)
                                                .text(format!("{:.0}%", p * 100.0)),
                                        );
                                    });
                                }
                            });
                            if idx == 0 {
                                ui.add_space(4.0);
                            }
                        }
                    });
                });
            });

        let mut watch_request: Option<(Element, Element)> = None;
        let mut start_live = false;
        let mut watch_podium: Option<[Element; 3]> = None;

        // === MAIN CENTER PANEL ===
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_CANVAS).inner_margin(egui::Margin::same(10.0)))
            .show(ctx, |ui| match self.active_tab {
                ActiveTab::Arena if self.show_arena_sim => {
                    let avail = ui.available_size();
                    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                    self.last_arena_rect = Some(rect);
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
                            self.time_of_day,
                        );
                    } else {
                        let replay_frame = if let Some((hi, fi)) = self.active_highlight {
                            self.highlights.get(hi).and_then(|(_, clip)| clip.get(fi)).map(|a| a.as_ref())
                        } else if self.replay_playing {
                            self.replay_buf.get(self.replay_idx).map(|a| a.as_ref())
                        } else {
                            None
                        };
                        let banner = if replay_frame.is_some() {
                            Some(format!("⏪ SLOW-MO REPLAY (0.25x)  [{}/{}]", self.replay_idx + 1, self.replay_buf.len()))
                        } else {
                            self.live_tournament.as_ref().map(|lt| lt.banner())
                        };
                        draw_arena(
                            ui.painter(),
                            rect,
                            replay_frame.unwrap_or(&self.arena),
                            t_sec,
                            sim_hours,
                            self.score_p1,
                            self.score_p2,
                            banner.as_deref(),
                            self.time_of_day,
                        );
                    }
                }
                ActiveTab::Arena | ActiveTab::NeuralBrain => {
                    // When Arena Sim is OFF or user selected the Neural Brain tab, render the live Neural Network Visualizer!
                    self.draw_neural_visualizer(ui, turbo_on);
                }
                ActiveTab::Tournament => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        card_frame().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                egui::RichText::new("ElementaRL Championship")
                                    .color(egui::Color32::WHITE)
                                    .strong()
                                    .size(22.0),
                            );
                            ui.label(
                                egui::RichText::new("4-Element Round-Robin (Bo3)  →  Grand Final (Bo5)  →  Grand Grand Final vs Aaizen (Bo7)  →  Elemental Podium Ceremony")
                                    .color(TEXT_MUTED)
                                    .size(12.5),
                            );
                            ui.add_space(10.0);
                            ui.horizontal_wrapped(|ui| {
                                let live_btn = egui::Button::new(
                                    egui::RichText::new("▶  Watch Full Tournament Live")
                                        .color(egui::Color32::WHITE)
                                        .strong()
                                        .size(14.0),
                                )
                                .fill(egui::Color32::from_rgb(16, 132, 92));
                                if ui.add(live_btn).clicked() {
                                    start_live = true;
                                }

                                let sim_btn = egui::Button::new(
                                    egui::RichText::new("⚡ Instant Simulate")
                                        .color(egui::Color32::WHITE)
                                        .strong()
                                        .size(14.0),
                                )
                                .fill(egui::Color32::from_rgb(24, 96, 148));
                                if ui.add(sim_btn).clicked() {
                                    if turbo_on {
                                        self.status_msg = "Stop TURBO first before running Instant Simulate.".to_string();
                                    } else if let Ok(guard) = self.pool.try_lock() {
                                        self.tournament = Some(run_video_tournament(&guard));
                                        self.status_msg = "Tournament simulated! Watch the Elemental Podium Ceremony or any matchup!".to_string();
                                    }
                                }

                                if let Some(t) = &self.tournament {
                                    let pod_btn = egui::Button::new(
                                        egui::RichText::new("🏆 Watch Elemental Podium Ceremony")
                                            .color(egui::Color32::WHITE)
                                            .strong()
                                            .size(14.0),
                                    )
                                    .fill(egui::Color32::from_rgb(180, 120, 24));
                                    if ui.add(pod_btn).clicked() {
                                        watch_podium = Some(t.podium);
                                    }
                                }
                            });
                        });

                        ui.add_space(12.0);

                        if let Some(t) = &self.tournament {
                            let podium_slots = [
                                (2usize, t.podium[1], 24.0f32, egui::Color32::from_rgb(192, 202, 218), "2ND PLACE"),
                                (1usize, t.podium[0], 0.0f32, egui::Color32::from_rgb(250, 204, 21), "CHAMPION"),
                                (3usize, t.podium[2], 36.0f32, egui::Color32::from_rgb(205, 132, 74), "3RD PLACE"),
                            ];
                            ui.columns(3, |cols| {
                                for (col_idx, (place, elem, top_pad, border_col, subtitle)) in
                                    podium_slots.iter().enumerate()
                                {
                                    cols[col_idx].add_space(*top_pad);
                                    let c = elem.primary_rgb();
                                    egui::Frame::none()
                                        .fill(BG_CARD)
                                        .stroke(egui::Stroke::new(2.0_f32, *border_col))
                                        .rounding(egui::Rounding::same(10.0))
                                        .inner_margin(egui::Margin::same(14.0))
                                        .show(&mut cols[col_idx], |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.vertical_centered(|ui| {
                                                ui.label(
                                                    egui::RichText::new(format!("#{}  {}", place, subtitle))
                                                        .color(*border_col)
                                                        .strong()
                                                        .size(14.0),
                                                );
                                                ui.add_space(4.0);
                                                ui.label(
                                                    egui::RichText::new(elem.display_title())
                                                        .color(egui::Color32::from_rgb(c[0], c[1], c[2]))
                                                        .strong()
                                                        .size(19.0),
                                                );
                                            });
                                        });
                                }
                            });

                            ui.add_space(14.0);

                            ui.columns(2, |cols| {
                                if let (Some(a), Some(b)) = (t.grand_grand_final.a, t.grand_grand_final.b) {
                                    card_frame().show(&mut cols[0], |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(egui::RichText::new("GRAND GRAND FINAL (Bo7 vs Aaizen)").color(egui::Color32::from_rgb(250, 204, 21)).strong().size(11.5));
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{}  {} - {}  {}",
                                                    a.bender_name(),
                                                    t.grand_grand_final.wins_a,
                                                    t.grand_grand_final.wins_b,
                                                    b.bender_name()
                                                ))
                                                .color(egui::Color32::WHITE)
                                                .strong()
                                                .size(16.0),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ui.button("▶ Watch").clicked() {
                                                    watch_request = Some((a, b));
                                                }
                                            });
                                        });
                                    });
                                }
                                if let (Some(a), Some(b)) = (t.grand_final.a, t.grand_final.b) {
                                    card_frame().show(&mut cols[1], |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(egui::RichText::new("GRAND FINAL (Bo5)").color(ACCENT_CYAN).strong().size(11.5));
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{}  {} - {}  {}",
                                                    a.bender_name(),
                                                    t.grand_final.wins_a,
                                                    t.grand_final.wins_b,
                                                    b.bender_name()
                                                ))
                                                .color(egui::Color32::WHITE)
                                                .strong()
                                                .size(16.0),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ui.button("▶ Watch").clicked() {
                                                    watch_request = Some((a, b));
                                                }
                                            });
                                        });
                                    });
                                }
                            });

                            ui.add_space(12.0);
                            ui.label(egui::RichText::new("4-ELEMENT GROUP STAGE (BEST OF 3)").color(TEXT_MUTED).strong().size(11.5));
                            ui.add_space(4.0);

                            for pair_chunk in t.group_matches.chunks(2) {
                                ui.columns(2, |cols| {
                                    for (ci, m) in pair_chunk.iter().enumerate() {
                                        if let (Some(a), Some(b)) = (m.a, m.b) {
                                            card_frame().show(&mut cols[ci], |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.horizontal(|ui| {
                                                    let ca = a.primary_rgb();
                                                    let cb = b.primary_rgb();
                                                    ui.label(egui::RichText::new(a.bender_name()).color(egui::Color32::from_rgb(ca[0], ca[1], ca[2])).strong());
                                                    ui.label(egui::RichText::new(format!("{} - {}", m.wins_a, m.wins_b)).color(egui::Color32::WHITE).strong());
                                                    ui.label(egui::RichText::new(b.bender_name()).color(egui::Color32::from_rgb(cb[0], cb[1], cb[2])).strong());
                                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                        if ui.small_button("▶ Watch").clicked() {
                                                            watch_request = Some((a, b));
                                                        }
                                                    });
                                                });
                                            });
                                        }
                                    }
                                });
                                ui.add_space(6.0);
                            }
                        } else {
                            card_frame().show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    egui::RichText::new("Click '▶ Watch Full Tournament Live' to watch every Bo3/Bo5/Bo7 series live followed by the Elemental Podium Ceremony, or '⚡ Instant Simulate' for an immediate bracket!")
                                        .color(TEXT_MUTED),
                                );
                            });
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
            .with_title("ElementaRL v0.18 — 84-Dim Tactical Vision • Live Neural Lab")
            .with_inner_size([1440.0, 840.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ElementaRL",
        options,
        Box::new(move |_cc| Ok(Box::new(ElementaApp::new(load_dir, device)))),
    )
}
