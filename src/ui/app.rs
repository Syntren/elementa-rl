use crate::rl::{BrainPool, ComputeDevice, PolicyProbs};
use crate::sim::{Action, Arena, Element, ACTION_REPEAT};
use crate::tournament::{run_video_tournament, VideoTournamentSummary};
use crate::ui::renderer::draw_arena;
use eframe::egui;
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
                    status_msg = format!("Loaded {} trained v0.5 brains from {}", n, dir.display());
                }
                Ok(_) => {
                    status_msg = format!("No checkpoints in {}; starting fresh v0.5 brains.", dir.display());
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
            status_msg,
            model_dir,
            last_steps_snapshot: 0,
            last_rate_time: Instant::now(),
            steps_per_sec: 0.0,
        }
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
                act.cursor_range = 0;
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
        if self.ko_pause_timer > 0.0 {
            self.ko_pause_timer -= ctx.input(|i| i.unstable_dt).min(0.05);
            if self.ko_pause_timer <= 0.0 {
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

                let act0 = if self.human_p1 {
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

            if self.human_p1 {
                self.held_actions[0] = self.read_human_action(ctx);
            }

            self.hold_ticks_left = self.hold_ticks_left.saturating_sub(1);
            let out = self.arena.step(self.held_actions);
            if out.done {
                match out.winner {
                    Some(0) => self.score_p1 += 1,
                    Some(1) => self.score_p2 += 1,
                    _ => {}
                }
                self.ko_pause_timer = if self.speed == SimSpeed::Fast20x { 0.05 } else { 0.65 };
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
                    egui::RichText::new("ElementaRL v0.5")
                        .color(egui::Color32::from_rgb(72, 188, 255))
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
                            self.arena.reset(self.p1_elem, self.p2_elem);
                            self.hold_ticks_left = 0;
                        }
                        ui.checkbox(&mut self.human_p1, "Play as Left");
                        ui.checkbox(&mut self.auto_rotate, "Auto-Rotate");
                    });
                    if self.human_p1 {
                        ui.small("A/D Move | W/Space Jump | S Aim Down (Ride) | 1-5 or J/K/L/U/I Bend");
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
                                ui.add_sized([108.0, 14.0], egui::Label::new(mode_names[s]));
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

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Arena => {
                let avail = ui.available_size();
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                draw_arena(
                    ui.painter(),
                    rect,
                    &self.arena,
                    ui.input(|i| i.time),
                    sim_hours,
                    self.score_p1,
                    self.score_p2,
                );
            }
            ActiveTab::Tournament => {
                ui.heading("ElementaRL Championship (Exact Video Format)");
                ui.label("Stage 1: 4-Element Round-Robin (Best of 3)  ->  Stage 2: Grand Final (Best of 5)  ->  Stage 3: Grand Grand Final vs Aaizen the Avatar (Best of 7)");
                ui.add_space(6.0);
                if ui.button("Run Full Video Tournament").clicked() {
                    if let Ok(guard) = self.pool.lock() {
                        self.tournament = Some(run_video_tournament(&guard));
                        self.status_msg = "Tournament finished! Check the Podium!".to_string();
                    }
                }
                ui.separator();

                if let Some(t) = &self.tournament {
                    ui.heading("Final Podium");
                    ui.horizontal(|ui| {
                        for (place, elem) in [(2, t.podium[1]), (1, t.podium[0]), (3, t.podium[2])] {
                            let c = elem.primary_rgb();
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.vertical_centered(|ui| {
                                    ui.heading(format!("#{}", place));
                                    ui.colored_label(
                                        egui::Color32::from_rgb(c[0], c[1], c[2]),
                                        egui::RichText::new(elem.display_title()).strong(),
                                    );
                                });
                            });
                        }
                    });

                    ui.add_space(10.0);
                    ui.heading("Grand Grand Final (Best of 7 — vs Aaizen the Avatar)");
                    ui.label(format!(
                        "{}  {} - {}  {}",
                        t.grand_grand_final.a.unwrap().display_title(),
                        t.grand_grand_final.wins_a,
                        t.grand_grand_final.wins_b,
                        t.grand_grand_final.b.unwrap().display_title()
                    ));

                    ui.add_space(8.0);
                    ui.heading("Grand Final (Best of 5)");
                    ui.label(format!(
                        "{}  {} - {}  {}",
                        t.grand_final.a.unwrap().display_title(),
                        t.grand_final.wins_a,
                        t.grand_final.wins_b,
                        t.grand_final.b.unwrap().display_title()
                    ));

                    ui.add_space(8.0);
                    ui.heading("4-Element Group Stage (Best of 3)");
                    for m in &t.group_matches {
                        ui.label(format!(
                            "  {}  {} - {}  {}",
                            m.a.unwrap().display_title(),
                            m.wins_a,
                            m.wins_b,
                            m.b.unwrap().display_title()
                        ));
                    }
                } else {
                    ui.label("Click 'Run Full Video Tournament' to pit Winter, Everest, Fenix, Avian, and Aaizen (Avatar) against each other!");
                }
            }
        });

        ctx.request_repaint();
    }
}

pub fn run_gui(load_dir: Option<PathBuf>, device: ComputeDevice) -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ElementaRL v0.5 — Winter • Everest • Fenix • Avian • Aaizen (Avatar)")
            .with_inner_size([1380.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ElementaRL",
        options,
        Box::new(move |_cc| Ok(Box::new(ElementaApp::new(load_dir, device)))),
    )
}
