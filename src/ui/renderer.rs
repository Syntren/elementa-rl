use crate::sim::arena::BENDER_RADIUS;
use crate::sim::{Arena, Element, ProjectileKind, Vec2, FLOOR_Y, WORLD_H, WORLD_W};
use egui::{Color32, FontId, Painter, Pos2, Rect as EguiRect, Rounding, Stroke, Vec2 as EguiVec2};

fn rgb(c: [u8; 3], alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], alpha)
}

/// Render the entire 2D physics bending arena into an `egui` rect.
pub fn draw_arena(painter: &Painter, viewport: EguiRect, arena: &Arena, time_sec: f64) {
    // Letterboxed uniform scale preserving 1200x680 aspect ratio
    let scale_x = viewport.width() / WORLD_W;
    let scale_y = viewport.height() / WORLD_H;
    let scale = scale_x.min(scale_y);
    let draw_w = WORLD_W * scale;
    let draw_h = WORLD_H * scale;
    let ox = viewport.left() + (viewport.width() - draw_w) * 0.5;
    let oy = viewport.top() + (viewport.height() - draw_h) * 0.5;

    let to_screen = |p: Vec2| Pos2::new(ox + p.x * scale, oy + p.y * scale);
    let arena_rect = EguiRect::from_min_size(Pos2::new(ox, oy), EguiVec2::new(draw_w, draw_h));

    // 1. Background sky/dojo gradient feel
    painter.rect_filled(arena_rect, Rounding::same(8.0), Color32::from_rgb(13, 17, 29));
    painter.rect_stroke(
        arena_rect,
        Rounding::same(8.0),
        Stroke::new(1.5_f32, Color32::from_rgb(45, 55, 84)),
    );

    // Subtle background grid
    let grid_color = Color32::from_rgba_unmultiplied(55, 70, 110, 32);
    for gx in (100..WORLD_W as i32).step_by(100) {
        let p0 = to_screen(Vec2::new(gx as f32, 0.0));
        let p1 = to_screen(Vec2::new(gx as f32, FLOOR_Y));
        painter.line_segment([p0, p1], Stroke::new(1.0_f32, grid_color));
    }
    for gy in (100..FLOOR_Y as i32).step_by(100) {
        let p0 = to_screen(Vec2::new(0.0, gy as f32));
        let p1 = to_screen(Vec2::new(WORLD_W, gy as f32));
        painter.line_segment([p0, p1], Stroke::new(1.0_f32, grid_color));
    }

    // 2. Main stone floor
    let floor_rect = EguiRect::from_min_max(
        to_screen(Vec2::new(0.0, FLOOR_Y)),
        to_screen(Vec2::new(WORLD_W, WORLD_H)),
    );
    painter.rect_filled(floor_rect, Rounding::ZERO, Color32::from_rgb(28, 34, 52));
    painter.line_segment(
        [
            to_screen(Vec2::new(0.0, FLOOR_Y)),
            to_screen(Vec2::new(WORLD_W, FLOOR_Y)),
        ],
        Stroke::new(2.5_f32, Color32::from_rgb(90, 108, 148)),
    );

    // 3. Elevated stone platforms
    for plat in &arena.platforms {
        let r = EguiRect::from_min_max(
            to_screen(Vec2::new(plat.left(), plat.top())),
            to_screen(Vec2::new(plat.right(), plat.bottom())),
        );
        painter.rect_filled(r, Rounding::same(4.0), Color32::from_rgb(46, 54, 78));
        painter.rect_stroke(
            r,
            Rounding::same(4.0),
            Stroke::new(1.5_f32, Color32::from_rgb(104, 120, 160)),
        );
    }

    // 4. Rising / solid Earth Pillars
    for pillar in &arena.pillars {
        let r = EguiRect::from_min_max(
            to_screen(Vec2::new(pillar.rect.left(), pillar.rect.top())),
            to_screen(Vec2::new(pillar.rect.right(), pillar.rect.bottom())),
        );
        painter.rect_filled(r, Rounding::same(3.0), Color32::from_rgb(109, 76, 65));
        painter.rect_stroke(
            r,
            Rounding::same(3.0),
            Stroke::new(2.0_f32, Color32::from_rgb(188, 170, 164)),
        );
        // Inner stone strata lines
        let mid_y = r.center().y;
        painter.line_segment(
            [Pos2::new(r.left() + 4.0, mid_y), Pos2::new(r.right() - 4.0, mid_y)],
            Stroke::new(1.0_f32, Color32::from_rgb(78, 52, 46)),
        );
    }

    // 5. Tornadoes
    for t in &arena.tornadoes {
        let c = to_screen(t.pos);
        let rad = t.radius * scale;
        for ring in 0..4 {
            let phase = (time_sec as f32 * 8.0 + ring as f32 * 1.5).sin();
            let rr = rad * (0.35 + ring as f32 * 0.22);
            let offset_y = (ring as f32 - 1.5) * 10.0 * scale;
            painter.circle_stroke(
                Pos2::new(c.x + phase * 6.0 * scale, c.y + offset_y),
                rr,
                Stroke::new(
                    2.0_f32,
                    Color32::from_rgba_unmultiplied(178, 235, 242, 145 - ring * 25),
                ),
            );
        }
    }

    // 6. Particles
    for pt in &arena.particles {
        let alpha = ((pt.life / pt.max_life).clamp(0.0, 1.0) * 210.0) as u8;
        painter.circle_filled(to_screen(pt.pos), pt.radius * scale, rgb(pt.color, alpha));
    }

    // 7. Projectiles
    for p in &arena.projectiles {
        let c = to_screen(p.pos);
        let r = p.radius * scale;
        match p.kind {
            ProjectileKind::Fireball | ProjectileKind::FlameWave => {
                painter.circle_filled(c, r * 1.55, Color32::from_rgba_unmultiplied(255, 87, 34, 75));
                painter.circle_filled(c, r, Color32::from_rgb(255, 112, 67));
                painter.circle_filled(c, r * 0.5, Color32::from_rgb(255, 238, 88));
            }
            ProjectileKind::HydroBolt => {
                painter.circle_filled(c, r * 1.4, Color32::from_rgba_unmultiplied(41, 182, 246, 80));
                painter.circle_filled(c, r, Color32::from_rgb(79, 195, 247));
            }
            ProjectileKind::IceLance => {
                let dir = p.vel.normalized();
                let tip = to_screen(p.pos + dir * (p.radius * 2.2));
                let tail = to_screen(p.pos - dir * (p.radius * 2.0));
                painter.line_segment([tail, tip], Stroke::new(r * 0.85, Color32::from_rgb(179, 229, 252)));
                painter.circle_filled(tip, r * 0.45, Color32::WHITE);
            }
            ProjectileKind::EarthBoulder => {
                painter.circle_filled(c, r, Color32::from_rgb(121, 85, 72));
                painter.circle_stroke(c, r, Stroke::new(2.0_f32, Color32::from_rgb(188, 170, 164)));
            }
            ProjectileKind::AirGust => {
                painter.circle_stroke(c, r * 1.25, Stroke::new(2.5_f32, Color32::from_rgb(224, 247, 250)));
                painter.circle_filled(c, r * 0.7, Color32::from_rgba_unmultiplied(178, 235, 242, 90));
            }
        }
        if p.deflected {
            painter.circle_stroke(c, r * 1.6, Stroke::new(1.5_f32, Color32::from_rgb(0, 229, 255)));
        }
    }

    // 8. Benders (including Avatar State 4-element orbit!)
    for (idx, b) in arena.benders.iter().enumerate() {
        let c = to_screen(b.pos);
        let r = BENDER_RADIUS * scale;
        let prim = b.element.primary_rgb();
        let acc = b.element.accent_rgb();

        // Avatar State orbiting 4-element rings & radiant glow
        if b.avatar_state_timer > 0.0 {
            painter.circle_filled(c, r * 2.2, Color32::from_rgba_unmultiplied(0, 229, 255, 55));
            painter.circle_stroke(c, r * 1.8, Stroke::new(2.5_f32, Color32::from_rgb(0, 229, 255)));
            let orbit_colors = [
                [255, 92, 43],
                [41, 182, 246],
                [161, 136, 127],
                [224, 247, 250],
            ];
            for (k, oc) in orbit_colors.iter().enumerate() {
                let ang = time_sec as f32 * 5.0 + k as f32 * std::f32::consts::FRAC_PI_2;
                let op = Pos2::new(c.x + ang.cos() * r * 1.9, c.y + ang.sin() * r * 1.9);
                painter.circle_filled(op, 5.5 * scale, rgb(*oc, 240));
            }
        } else if b.element == Element::Avatar {
            // Subtle passive 4-element ring for Avatar
            painter.circle_stroke(
                c,
                r * 1.35,
                Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(224, 64, 251, 130)),
            );
        }

        // Water Barrier dome
        if b.shield_timer > 0.0 {
            painter.circle_filled(c, r * 1.65, Color32::from_rgba_unmultiplied(41, 182, 246, 65));
            painter.circle_stroke(c, r * 1.65, Stroke::new(2.5_f32, Color32::from_rgb(129, 212, 250)));
        }

        // Slowed frost tint / Burn ember aura
        if b.slow_timer > 0.0 {
            painter.circle_stroke(c, r * 1.25, Stroke::new(2.0_f32, Color32::from_rgb(128, 216, 255)));
        }
        if b.burn_timer > 0.0 {
            painter.circle_stroke(c, r * 1.2, Stroke::new(2.0_f32, Color32::from_rgb(255, 138, 101)));
        }

        // Aim direction indicator
        let aim_tip = to_screen(b.pos + b.aim_dir.normalized() * (BENDER_RADIUS + 20.0));
        painter.line_segment([c, aim_tip], Stroke::new(2.2_f32, rgb(acc, 200)));
        painter.circle_filled(aim_tip, 3.2 * scale, rgb(acc, 240));

        // Core bender body
        painter.circle_filled(c, r, rgb(prim, 235));
        painter.circle_stroke(
            c,
            r,
            Stroke::new(
                2.5_f32,
                if b.avatar_state_timer > 0.0 {
                    Color32::WHITE
                } else {
                    rgb(acc, 255)
                },
            ),
        );

        // Eyes (glowing white/cyan in Avatar State)
        let eye_x = c.x + b.facing * r * 0.35;
        let eye_y = c.y - r * 0.18;
        let eye_color = if b.avatar_state_timer > 0.0 {
            Color32::from_rgb(200, 255, 255)
        } else {
            Color32::from_rgb(15, 20, 30)
        };
        painter.circle_filled(Pos2::new(eye_x, eye_y), 3.8 * scale, eye_color);

        // Overhead HP & Chi bars + label
        let bar_w = 56.0 * scale;
        let hp_h = 6.0 * scale;
        let chi_h = 3.5 * scale;
        let bar_x = c.x - bar_w * 0.5;
        let bar_y = c.y - r - 20.0 * scale;

        let hp_bg = EguiRect::from_min_size(Pos2::new(bar_x, bar_y), EguiVec2::new(bar_w, hp_h));
        painter.rect_filled(hp_bg, Rounding::same(2.0), Color32::from_rgb(30, 34, 48));
        let hp_frac = (b.hp / b.max_hp).clamp(0.0, 1.0);
        let hp_fill = EguiRect::from_min_size(
            Pos2::new(bar_x, bar_y),
            EguiVec2::new(bar_w * hp_frac, hp_h),
        );
        let hp_col = if hp_frac > 0.5 {
            Color32::from_rgb(102, 187, 106)
        } else if hp_frac > 0.25 {
            Color32::from_rgb(255, 193, 7)
        } else {
            Color32::from_rgb(239, 83, 80)
        };
        painter.rect_filled(hp_fill, Rounding::same(2.0), hp_col);

        let chi_y = bar_y + hp_h + 2.0 * scale;
        let chi_bg = EguiRect::from_min_size(Pos2::new(bar_x, chi_y), EguiVec2::new(bar_w, chi_h));
        painter.rect_filled(chi_bg, Rounding::same(1.5), Color32::from_rgb(22, 26, 38));
        let chi_fill = EguiRect::from_min_size(
            Pos2::new(bar_x, chi_y),
            EguiVec2::new(bar_w * (b.chi / 100.0).clamp(0.0, 1.0), chi_h),
        );
        painter.rect_filled(chi_fill, Rounding::same(1.5), Color32::from_rgb(79, 195, 247));

        let label = format!("P{} {}", idx + 1, b.element.name());
        painter.text(
            Pos2::new(c.x, bar_y - 4.0 * scale),
            egui::Align2::CENTER_BOTTOM,
            label,
            FontId::proportional((12.0 * scale).clamp(9.0, 15.0)),
            Color32::from_rgb(225, 232, 245),
        );
    }

    // 9. Floating damage & Avatar State callouts
    for ft in &arena.floating_texts {
        let alpha = (ft.life.clamp(0.0, 1.0) * 255.0) as u8;
        painter.text(
            to_screen(ft.pos),
            egui::Align2::CENTER_CENTER,
            &ft.text,
            FontId::proportional((14.0 * scale).clamp(10.0, 18.0)),
            rgb(ft.color, alpha),
        );
    }
}
