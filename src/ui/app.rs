use crate::rl::{BrainPool, PolicyProbs};
use crate::sim::{Action, Arena, Element};
use crate::tournament::{run_round_robin, TournamentSummary};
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
    human_p1: bool,
    auto_rotate: bool,
    speed: SimSpeed,
    half_accum: f32,
    active_tab: ActiveTab,
    last_probs: [PolicyProbs; 2],
    tournament: Option<TournamentSummary>,
    tournament_rounds: u32,
    status_msg: String,
    model_dir: PathBuf,
    last_steps_snapshot: u64,
    last_rate_time: Instant,
    steps_per_sec: f32,
}

impl ElementaApp {
    pub fn new(load_dir: Option<PathBuf>) -> Self {
        let mut pool = BrainPool::new();
        let model_dir = load_dir.clone().unwrap_or_else(|| PathBuf::from("models"));
        let mut status_msg = "Ready — press Turbo Train to start multi-core PPO training!".to_string();

        if let Some(dir) = load_dir {
            match pool.load_dir(&dir) {
                Ok(n) if n > 0 => {
                    status_msg = format!("Loaded {} trained element brains from {}", n, dir.display());
                }
                Ok(_) => {
                    status_msg = format!("No checkpoints found in {}; initialized fresh brains.", dir.display());
                }
                Err(e) => {
                    status_msg = format!("Load warning: {}", e);
                }
            }
        }

        let p1_elem = Element::Avatar;
        let p2_elem = Element::Fire;
        let arena = Arena::new(p1_elem, p2_elem, true);

        Self {
            pool: Arc::new(Mutex::new(pool)),
            turbo_flag: Arc::new(AtomicBool::new(false)),
            turbo_envs: 12,
            arena,
            p1_elem,
            p2_elem,
            human_p1: false,
            auto_rotate: false,
            speed: SimSpeed::Normal,
            half_accum: 0.0,
            active_tab: ActiveTab::Arena,
            last_probs: [PolicyProbs::default(), PolicyProbs::default()],
            tournament: None,
            tournament_rounds: 16,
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
            self.status_msg = format!("TURBO PPO Training active ({} parallel arenas)!", envs);

            thread::spawn(move || {
                while flag.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = pool.lock() {
                        guard.train_iteration(envs, 384);
                    }
                    // Yield briefly so the UI thread always gets smooth frame locks
                    thread::sleep(Duration::from_millis(4));
                }
            });
        }
    }

    fn read_human_action(&self, ctx: &egui::Context) -> Action {
        let mut act = Action {
            move_dir: 1,
            jump: 0,
            aim: if self.arena.benders[1].pos.x >= self.arena.benders[0].pos.x {
                0
            } else {
                4
            },
            ability: 0,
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

            // Aim toward opponent by default, or override with S (downward recoil flight!)
            if i.key_down(egui::Key::S) {
                act.aim = 6;
            } else {
                let d = self.arena.benders[1].pos - self.arena.benders[0].pos;
                let ang = d.y.atan2(d.x); // -pi..pi
                // Map angle to 8 compass bins (0=E, 1=NE(-45), 2=N(-90)...)
                let deg = (-ang.to_degrees()).rem_euclid(360.0);
                act.aim = ((deg + 22.5) / 45.0).floor() as usize % 8;
            }

            if i.key_down(egui::Key::Num1) || i.key_down(egui::Key::J) {
                act.ability = 1;
            } else if i.key_down(egui::Key::Num2) || i.key_down(egui::Key::K) {
                act.ability = 2;
            } else if i.key_down(egui::Key::Num3) || i.key_down(egui::Key::L) {
                act.ability = 3;
            } else if i.key_down(egui::Key::Num4) || i.key_down(egui::Key::U) {
                act.ability = 4;
            }
        });
        act
    }

    fn step_watched_arena(&mut self, ctx: &egui::Context) {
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
            let obs0 = self.arena.observe(0);
            let obs1 = self.arena.observe(1);

            let act0 = if self.human_p1 {
                self.read_human_action(ctx)
            } else {
                let (a, _, _) = net0.sample_action(&obs0, &mut rng);
                a
            };
            let (act1, _, _) = net1.sample_action(&obs1, &mut rng);

            self.last_probs[0] = net0.action_probs(&obs0);
            self.last_probs[1] = net1.action_probs(&obs1);

            let out = self.arena.step([act0, act1]);
            if out.done {
                if self.auto_rotate {
                    let next1 = Element::from_index((self.p1_elem.index() + 1) % Element::COUNT);
                    let next2 = Element::from_index((self.p2_elem.index() + 2) % Element::COUNT);
                    self.p1_elem = next1;
                    self.p2_elem = if next2 == next1 {
                        Element::from_index((next2.index() + 1) % Element::COUNT)
                    } else {
                        next2
                    };
                }
                self.arena.reset(self.p1_elem, self.p2_elem);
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
        // Dark sleek visual styling
        ctx.set_visuals(egui::Visuals::dark());

        // Step live watched arena
        if self.active_tab == ActiveTab::Arena {
            self.step_watched_arena(ctx);
        }

        // Update steps/sec metric
        let elapsed = self.last_rate_time.elapsed().as_secs_f32();
        if elapsed >= 0.5 {
            if let Ok(guard) = self.pool.try_lock() {
                let delta = guard.total_env_steps.saturating_sub(self.last_steps_snapshot);
                self.steps_per_sec = delta as f32 / elapsed;
                self.last_steps_snapshot = guard.total_env_steps;
                self.last_rate_time = Instant::now();
            }
        }

        // TOP CONTROL BAR
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading(egui::RichText::new("ElementaRL").color(egui::Color32::from_rgb(0, 229, 255)).strong());
                ui.separator();

                if ui.selectable_label(self.active_tab == ActiveTab::Arena, "Arena & Training").clicked() {
                    self.active_tab = ActiveTab::Arena;
                }
                if ui.selectable_label(self.active_tab == ActiveTab::Tournament, "Tournament").clicked() {
                    self.active_tab = ActiveTab::Tournament;
                }

                ui.separator();

                let turbo_on = self.turbo_flag.load(Ordering::Relaxed);
                let turbo_btn = egui::Button::new(if turbo_on {
                    "STOP TURBO TRAIN"
                } else {
                    "TURBO TRAIN (Multi-Core)"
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
                ui.label("Watch Speed:");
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
                            Err(e) => self.status_msg = format!("Load error: {}", e),
                        }
                    }
                }
            });
        });

        // BOTTOM STATUS BAR
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("Training Throughput: {:.0} steps/s", self.steps_per_sec));
                });
            });
        });

        // RIGHT TELEMETRY & NEURAL INSPECTOR PANEL
        egui::SidePanel::right("telemetry_panel")
            .min_width(310.0)
            .max_width(350.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Matchup Controls");
                    ui.horizontal(|ui| {
                        ui.label("P1:");
                        egui::ComboBox::from_id_salt("p1_combo")
                            .selected_text(self.p1_elem.name())
                            .show_ui(ui, |ui| {
                                for e in Element::ALL {
                                    if ui.selectable_value(&mut self.p1_elem, e, e.name()).clicked() {
                                        self.arena.reset(self.p1_elem, self.p2_elem);
                                    }
                                }
                            });
                        ui.label("vs P2:");
                        egui::ComboBox::from_id_salt("p2_combo")
                            .selected_text(self.p2_elem.name())
                            .show_ui(ui, |ui| {
                                for e in Element::ALL {
                                    if ui.selectable_value(&mut self.p2_elem, e, e.name()).clicked() {
                                        self.arena.reset(self.p1_elem, self.p2_elem);
                                    }
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        if ui.button("Reset Match").clicked() {
                            self.arena.reset(self.p1_elem, self.p2_elem);
                        }
                        ui.checkbox(&mut self.human_p1, "Play as P1");
                        ui.checkbox(&mut self.auto_rotate, "Auto-Rotate");
                    });
                    if self.human_p1 {
                        ui.small("Controls: A/D Move, W/Space Jump, S Aim Down, 1-4 or J/K/L/U Bend");
                    }

                    ui.separator();
                    ui.heading("Live Neural Network Policy");
                    for idx in 0..2 {
                        let b = &self.arena.benders[idx];
                        let probs = &self.last_probs[idx];
                        let col = b.element.primary_rgb();
                        ui.label(
                            egui::RichText::new(format!(
                                "P{} {} (HP {:.0}/{:.0} | V={:+.2})",
                                idx + 1,
                                b.element.name(),
                                b.hp,
                                b.max_hp,
                                probs.value
                            ))
                            .color(egui::Color32::from_rgb(col[0], col[1], col[2]))
                            .strong(),
                        );

                        let ab_names = b.element.ability_names();
                        let labels = ["Idle", ab_names[0], ab_names[1], ab_names[2], ab_names[3]];
                        let slots = if b.element == Element::Avatar { 5 } else { 4 };
                        for s in 0..slots {
                            let p = probs.ability_probs[s];
                            ui.horizontal(|ui| {
                                ui.add_sized([92.0, 14.0], egui::Label::new(labels[s]));
                                ui.add(
                                    egui::ProgressBar::new(p)
                                        .desired_height(12.0)
                                        .text(format!("{:.0}%", p * 100.0)),
                                );
                            });
                        }
                        ui.add_space(4.0);
                    }

                    ui.separator();
                    ui.heading("PPO Training Telemetry");
                    if let Ok(guard) = self.pool.try_lock() {
                        ui.label(format!("Total Env Steps: {}", guard.total_env_steps));
                        ui.label(format!("Completed Episodes: {}", guard.total_episodes));
                        ui.label(format!(
                            "Policy Loss: {:.4} | Value Loss: {:.4}",
                            guard.last_metrics.policy_loss, guard.last_metrics.value_loss
                        ));
                        ui.label(format!("Policy Entropy: {:.3}", guard.last_metrics.entropy));

                        ui.add_space(6.0);
                        ui.label(egui::RichText::new("Win Rates & Reward Curves").strong());
                        for e in Element::ALL {
                            let st = &guard.stats[e.index()];
                            let c = e.primary_rgb();
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    egui::Color32::from_rgb(c[0], c[1], c[2]),
                                    format!("{:<7}", e.name()),
                                );
                                ui.label(format!(
                                    "WR: {:5.1}% ({}W/{}L)",
                                    st.win_rate() * 100.0,
                                    st.wins,
                                    st.losses
                                ));
                            });
                        }

                        // Mini sparkline plot of mean rewards across elements
                        ui.add_space(6.0);
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 95.0),
                            egui::Sense::hover(),
                        );
                        let painter = ui.painter();
                        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(16, 20, 32));
                        painter.rect_stroke(rect, 4.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(50, 60, 88)));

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
                                    let norm = ((val + 0.05) / 0.12).clamp(0.0, 1.0);
                                    let y = rect.bottom() - norm * rect.height();
                                    egui::pos2(x, y)
                                })
                                .collect();
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, color)));
                        }
                    }
                });
            });

        // CENTER VIEWPORT (Arena or Tournament)
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Arena => {
                let avail = ui.available_size();
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                draw_arena(ui.painter(), rect, &self.arena, ui.input(|i| i.time));
            }
            ActiveTab::Tournament => {
                ui.heading("5-Element Bending Tournament (Fire • Water • Earth • Air • Avatar)");
                ui.horizontal(|ui| {
                    ui.label("Rounds per pair:");
                    ui.add(egui::DragValue::new(&mut self.tournament_rounds).range(4..=100));
                    if ui.button("Run Round-Robin Tournament").clicked() {
                        if let Ok(guard) = self.pool.lock() {
                            self.tournament = Some(run_round_robin(&guard, self.tournament_rounds));
                            self.status_msg = "Tournament completed!".to_string();
                        }
                    }
                });
                ui.separator();

                if let Some(summary) = &self.tournament {
                    ui.heading("Leaderboard");
                    for (rank, (elem, wins, games, wr)) in summary.leaderboard.iter().enumerate() {
                        let c = elem.primary_rgb();
                        ui.horizontal(|ui| {
                            ui.label(format!("#{}", rank + 1));
                            ui.colored_label(
                                egui::Color32::from_rgb(c[0], c[1], c[2]),
                                egui::RichText::new(elem.name()).strong(),
                            );
                            ui.label(format!("— {:.1}% Win Rate ({}/{} wins)", wr * 100.0, wins, games));
                        });
                    }

                    ui.add_space(12.0);
                    ui.heading("Head-to-Head Matchup Matrix (Row vs Column)");
                    egui::Grid::new("tournament_grid").striped(true).spacing([14.0, 8.0]).show(ui, |ui| {
                        ui.label("");
                        for e in Element::ALL {
                            ui.strong(e.name());
                        }
                        ui.end_row();

                        for row_e in Element::ALL {
                            let c = row_e.primary_rgb();
                            ui.colored_label(egui::Color32::from_rgb(c[0], c[1], c[2]), row_e.name());
                            for col_e in Element::ALL {
                                if row_e == col_e {
                                    ui.label("—");
                                } else {
                                    let m = &summary.matrix[row_e.index()][col_e.index()];
                                    ui.label(format!("{}W - {}L", m.wins_a, m.wins_b));
                                }
                            }
                            ui.end_row();
                        }
                    });
                } else {
                    ui.label("Click 'Run Round-Robin Tournament' to pit Fire, Water, Earth, Air, and Avatar against each other.");
                }
            }
        });

        ctx.request_repaint();
    }
}

pub fn run_gui(load_dir: Option<PathBuf>) -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ElementaRL — Deep RL Bending Simulation (Fire • Water • Earth • Air • Avatar)")
            .with_inner_size([1360.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ElementaRL",
        options,
        Box::new(move |_cc| Ok(Box::new(ElementaApp::new(load_dir)))),
    )
}
