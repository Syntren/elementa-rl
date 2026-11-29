use crate::sim::{
    Arena, Bender, CursorDir, Element, ParticleKind, Vec2, BENDER_H, BENDER_W, FLOOR_Y,
    STAGE_LEFT, TERRAIN_COLS, TERRAIN_COL_W, WORLD_H, WORLD_W,
};
use egui::{Color32, FontId, Painter, Pos2, Rect as EguiRect, Rounding, Shape, Stroke, Vec2 as EguiVec2};

fn rgb(c: [u8; 3], a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

/// 1-to-1 pixel-art style renderer matching the video:
/// misty blue-grey mountains, flat excavatable grass/dirt island stage with open ledges,
/// rectangular pixel benders (Winter, Everest, Fenix, Avian, Aaizen), and `> > > O` / `< < < O` cursors.
#[allow(clippy::too_many_arguments)]
pub fn draw_arena(
    painter: &Painter,
    viewport: EguiRect,
    arena: &Arena,
    time_sec: f64,
    sim_hours: f32,
    score_p1: u32,
    score_p2: u32,
) {
    let scale = (viewport.width() / WORLD_W).min(viewport.height() / WORLD_H);
    let draw_w = WORLD_W * scale;
    let draw_h = WORLD_H * scale;
    let ox = viewport.left() + (viewport.width() - draw_w) * 0.5;
    let oy = viewport.top() + (viewport.height() - draw_h) * 0.5;

    let to_s = |p: Vec2| Pos2::new(ox + p.x * scale, oy + p.y * scale);
    let rect_s = |x: f32, y: f32, w: f32, h: f32| {
        EguiRect::from_min_size(Pos2::new(ox + x * scale, oy + y * scale), EguiVec2::new(w * scale, h * scale))
    };
    let arena_rect = rect_s(0.0, 0.0, WORLD_W, WORLD_H);

    // 1. Crisp misty sky backdrop
    painter.rect_filled(arena_rect, Rounding::same(6.0), Color32::from_rgb(154, 174, 198));

    // Pixel-art clouds
    let cloud_col = Color32::from_rgb(220, 232, 245);
    let cloud_shadow = Color32::from_rgb(186, 202, 222);
    for (cx, cy, cw) in [(160.0, 82.0, 130.0), (540.0, 128.0, 105.0), (960.0, 74.0, 145.0)] {
        let drift = ((time_sec as f32 * 4.0) % (WORLD_W + 200.0)) - 100.0;
        let x = (cx + drift * 0.15) % (WORLD_W - 120.0);
        painter.rect_filled(rect_s(x, cy, cw, 16.0), Rounding::ZERO, cloud_col);
        painter.rect_filled(rect_s(x + 22.0, cy - 12.0, cw * 0.55, 12.0), Rounding::ZERO, cloud_col);
        painter.rect_filled(rect_s(x, cy + 16.0, cw, 5.0), Rounding::ZERO, cloud_shadow);
    }

    // 2. Layered misty mountain silhouettes + central snowy peak
    let far_mtn = vec![
        to_s(Vec2::new(0.0, WORLD_H)),
        to_s(Vec2::new(0.0, 340.0)),
        to_s(Vec2::new(190.0, 240.0)),
        to_s(Vec2::new(390.0, 330.0)),
        to_s(Vec2::new(660.0, 145.0)),
        to_s(Vec2::new(920.0, 315.0)),
        to_s(Vec2::new(1110.0, 235.0)),
        to_s(Vec2::new(WORLD_W, 310.0)),
        to_s(Vec2::new(WORLD_W, WORLD_H)),
    ];
    painter.add(Shape::convex_polygon(far_mtn, Color32::from_rgb(122, 139, 162), Stroke::NONE));

    // Snow cap on central mountain peak
    let snow_cap = vec![
        to_s(Vec2::new(660.0, 145.0)),
        to_s(Vec2::new(626.0, 190.0)),
        to_s(Vec2::new(648.0, 184.0)),
        to_s(Vec2::new(665.0, 196.0)),
        to_s(Vec2::new(694.0, 188.0)),
    ];
    painter.add(Shape::convex_polygon(snow_cap, Color32::from_rgb(232, 240, 250), Stroke::NONE));

    let near_mtn = vec![
        to_s(Vec2::new(0.0, WORLD_H)),
        to_s(Vec2::new(0.0, 445.0)),
        to_s(Vec2::new(260.0, 355.0)),
        to_s(Vec2::new(520.0, 460.0)),
        to_s(Vec2::new(830.0, 365.0)),
        to_s(Vec2::new(1080.0, 430.0)),
        to_s(Vec2::new(WORLD_W, 395.0)),
        to_s(Vec2::new(WORLD_W, WORLD_H)),
    ];
    painter.add(Shape::convex_polygon(near_mtn, Color32::from_rgb(98, 114, 138), Stroke::NONE));

    // 3. Excavatable Grass-Topped Dirt Island Stage (open ring-out ledges on left & right!)
    for col in 0..TERRAIN_COLS {
        let depth = arena.terrain_depth[col];
        if depth >= 145.0 {
            continue; // Dug all the way through!
        }
        let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
        let top_y = FLOOR_Y + depth;
        let h = (WORLD_H - top_y).max(0.0);
        if h <= 1.0 {
            continue;
        }

        // Brown rocky dirt column
        painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, h), Rounding::ZERO, Color32::from_rgb(112, 82, 58));

        // Pixel stone tile lines inside dirt
        let tile_h = 26.0;
        let mut ty = top_y + 12.0;
        let mut row_i = 0;
        while ty < WORLD_H {
            painter.line_segment(
                [to_s(Vec2::new(x, ty)), to_s(Vec2::new(x + TERRAIN_COL_W, ty))],
                Stroke::new(1.2_f32, Color32::from_rgb(76, 54, 38)),
            );
            let vx = x + if (col + row_i) % 2 == 0 { TERRAIN_COL_W * 0.5 } else { TERRAIN_COL_W * 0.25 };
            painter.line_segment(
                [to_s(Vec2::new(vx, ty)), to_s(Vec2::new(vx, (ty + tile_h).min(WORLD_H)))],
                Stroke::new(1.2_f32, Color32::from_rgb(76, 54, 38)),
            );
            ty += tile_h;
            row_i += 1;
        }

        // Crisp green pixel grass cap (only on untouched ground)
        if depth < 5.0 {
            painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, 9.0), Rounding::ZERO, Color32::from_rgb(92, 168, 62));
            painter.rect_filled(rect_s(x, top_y + 9.0, TERRAIN_COL_W + 0.5, 4.0), Rounding::ZERO, Color32::from_rgb(64, 126, 44));
        }

        // Dark vertical edge shading on ledges & carved pit walls
        let left_open = col == 0 || arena.terrain_depth[col - 1] > depth + 10.0;
        let right_open = col + 1 == TERRAIN_COLS || arena.terrain_depth[col + 1] > depth + 10.0;
        if left_open {
            painter.line_segment(
                [to_s(Vec2::new(x, top_y)), to_s(Vec2::new(x, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(56, 38, 26)),
            );
        }
        if right_open {
            painter.line_segment(
                [to_s(Vec2::new(x + TERRAIN_COL_W, top_y)), to_s(Vec2::new(x + TERRAIN_COL_W, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(56, 38, 26)),
            );
        }
    }

    // 4. Swirling Air Vortices
    for v in &arena.vortices {
        let c = to_s(v.pos);
        let r = v.radius * scale;
        let spin = time_sec as f32 * if v.pull { -6.0 } else { 6.0 };
        for arm in 0..5 {
            let a0 = spin + arm as f32 * (std::f32::consts::TAU / 5.0);
            let p0 = Pos2::new(c.x + a0.cos() * r * 0.25, c.y + a0.sin() * r * 0.25);
            let p1 = Pos2::new(c.x + (a0 + 0.9).cos() * r * 0.85, c.y + (a0 + 0.9).sin() * r * 0.85);
            painter.line_segment([p0, p1], Stroke::new(2.5_f32, Color32::from_rgba_unmultiplied(220, 242, 255, 165)));
        }
    }

    // 5. Elemental Matter Particles (Water, Ice, Fire, BlueFire, AirWave, Steam)
    for p in &arena.particles {
        let c = to_s(p.pos);
        let r = p.radius * scale;
        match p.kind {
            ParticleKind::Water => {
                let col = if p.electrified > 0.0 {
                    Color32::from_rgb(130, 245, 255)
                } else {
                    Color32::from_rgb(30, 128, 228)
                };
                painter.circle_filled(c, r * 1.3, Color32::from_rgba_unmultiplied(24, 108, 212, 160));
                painter.circle_filled(c, r, col);
                painter.circle_filled(Pos2::new(c.x - r * 0.25, c.y - r * 0.25), r * 0.35, Color32::from_rgb(144, 212, 255));
                if p.electrified > 0.0 {
                    painter.circle_stroke(c, r * 1.4, Stroke::new(1.5_f32, Color32::from_rgb(255, 238, 88)));
                }
            }
            ParticleKind::Ice => {
                // Sharp crystal shard
                let pts = vec![
                    Pos2::new(c.x, c.y - r * 1.35),
                    Pos2::new(c.x + r * 1.1, c.y + r * 0.4),
                    Pos2::new(c.x, c.y + r * 1.1),
                    Pos2::new(c.x - r * 1.1, c.y + r * 0.4),
                ];
                painter.add(Shape::convex_polygon(pts, Color32::from_rgb(148, 224, 255), Stroke::new(1.2_f32, Color32::from_rgb(230, 250, 255))));
            }
            ParticleKind::Fire => {
                painter.circle_filled(c, r * 1.35, Color32::from_rgba_unmultiplied(235, 75, 20, 150));
                painter.circle_filled(c, r, Color32::from_rgb(255, 138, 28));
                painter.circle_filled(c, r * 0.55, Color32::from_rgb(255, 234, 96));
            }
            ParticleKind::BlueFire => {
                painter.circle_filled(c, r * 1.35, Color32::from_rgba_unmultiplied(20, 140, 255, 160));
                painter.circle_filled(c, r, Color32::from_rgb(56, 204, 255));
                painter.circle_filled(c, r * 0.5, Color32::from_rgb(225, 250, 255));
            }
            ParticleKind::AirWave => {
                painter.circle_stroke(c, r * 1.15, Stroke::new(2.2_f32, Color32::from_rgba_unmultiplied(230, 244, 255, 185)));
                painter.circle_filled(c, r * 0.75, Color32::from_rgba_unmultiplied(205, 228, 245, 90));
            }
            ParticleKind::Steam => {
                painter.circle_filled(c, r * 1.3, Color32::from_rgba_unmultiplied(215, 222, 232, 130));
            }
        }
    }

    // 6. Rigid Earth Blocks (glowing orange when heated by Fenix's fire!)
    for blk in &arena.blocks {
        let h_t = blk.heat.clamp(0.0, 1.0);
        let fill = Color32::from_rgb(
            lerp_u8(136, 255, h_t),
            lerp_u8(98, 118, h_t),
            lerp_u8(68, 24, h_t),
        );
        let border = Color32::from_rgb(
            lerp_u8(78, 255, h_t),
            lerp_u8(54, 195, h_t),
            lerp_u8(38, 60, h_t),
        );
        let r = rect_s(blk.pos.x - blk.w * 0.5, blk.pos.y - blk.h * 0.5, blk.w, blk.h);
        painter.rect_filled(r, Rounding::same(2.0), fill);
        painter.rect_stroke(r, Rounding::same(2.0), Stroke::new(2.0_f32, border));
    }

    // 7. Jagged Lightning Bolts
    for bolt in &arena.bolts {
        if bolt.points.len() >= 2 {
            let pts: Vec<Pos2> = bolt.points.iter().map(|&p| to_s(p)).collect();
            painter.add(Shape::line(pts.clone(), Stroke::new(4.5_f32, Color32::from_rgba_unmultiplied(255, 215, 40, 140))));
            painter.add(Shape::line(pts, Stroke::new(2.2_f32, Color32::from_rgb(255, 252, 175))));
        }
    }

    // 8. Rectangular Pixel-Art Benders + `> > > O` / `< < < O` Bending Cursors
    for b in &arena.benders {
        draw_bender(painter, b, scale, &to_s, &rect_s, time_sec);
    }

    // 9. Floating Damage Numbers
    for ft in &arena.floating_texts {
        let a = (ft.life.clamp(0.0, 1.0) * 255.0) as u8;
        let p = to_s(ft.pos);
        painter.text(
            Pos2::new(p.x + 1.0, p.y + 1.0),
            egui::Align2::CENTER_CENTER,
            &ft.text,
            FontId::monospace((16.0 * scale).clamp(11.0, 20.0)),
            Color32::from_rgba_unmultiplied(20, 20, 25, a),
        );
        painter.text(
            p,
            egui::Align2::CENTER_CENTER,
            &ft.text,
            FontId::monospace((16.0 * scale).clamp(11.0, 20.0)),
            rgb(ft.color, a),
        );
    }

    // 10. Top-Right Video-Style HUD Overlay (Matchup Score + Training Hours)
    let e0 = arena.benders[0].element;
    let e1 = arena.benders[1].element;
    let hud_pos = Pos2::new(arena_rect.right() - 16.0, arena_rect.top() + 14.0);
    let score_text = format!(
        "{} vs {}   {} - {}   |   {:.1}h Training",
        e0.bender_name(),
        e1.bender_name(),
        score_p1,
        score_p2,
        sim_hours
    );
    painter.text(
        Pos2::new(hud_pos.x + 1.5, hud_pos.y + 1.5),
        egui::Align2::RIGHT_TOP,
        &score_text,
        FontId::proportional((16.0 * scale).clamp(12.0, 20.0)),
        Color32::from_rgb(20, 24, 34),
    );
    painter.text(
        hud_pos,
        egui::Align2::RIGHT_TOP,
        score_text,
        FontId::proportional((16.0 * scale).clamp(12.0, 20.0)),
        Color32::WHITE,
    );

    // Crisp outer frame
    painter.rect_stroke(arena_rect, Rounding::same(6.0), Stroke::new(1.5_f32, Color32::from_rgb(48, 58, 82)));
}

fn draw_bender(
    painter: &Painter,
    b: &Bender,
    scale: f32,
    to_s: &impl Fn(Vec2) -> Pos2,
    rect_s: &impl Fn(f32, f32, f32, f32) -> EguiRect,
    time_sec: f64,
) {
    let dead = !b.is_alive();
    let x = b.pos.x - BENDER_W * 0.5;
    let y = b.pos.y - BENDER_H * 0.5;

    // Air Shield bubble (Avian & Aaizen)
    if b.shield_timer > 0.0 && !dead {
        let c = to_s(b.pos);
        painter.circle_filled(c, 42.0 * scale, Color32::from_rgba_unmultiplied(210, 236, 252, 70));
        painter.circle_stroke(c, 42.0 * scale, Stroke::new(2.5_f32, Color32::from_rgb(235, 248, 255)));
    }

    // Pixel-art rectangular body (turns greyscale when KO'd, just like the video!)
    let (robe_col, trim_col, skin_col, hair_col) = if dead {
        (
            Color32::from_rgb(130, 134, 140),
            Color32::from_rgb(210, 214, 220),
            Color32::from_rgb(175, 178, 182),
            Color32::from_rgb(70, 74, 78),
        )
    } else {
        match b.element {
            Element::Water => (
                Color32::from_rgb(38, 108, 196),   // Winter: Water Tribe blue coat
                Color32::from_rgb(232, 242, 255),  // White fur trim
                Color32::from_rgb(218, 174, 138),
                Color32::from_rgb(92, 58, 36),
            ),
            Element::Earth => (
                Color32::from_rgb(66, 114, 58),    // Everest: Earth Kingdom green
                Color32::from_rgb(206, 178, 88),   // Gold trim
                Color32::from_rgb(228, 190, 152),
                Color32::from_rgb(38, 36, 34),
            ),
            Element::Fire => (
                Color32::from_rgb(152, 34, 30),    // Fenix: Fire Nation crimson/dark
                Color32::from_rgb(245, 192, 52),   // Gold armor chevron
                Color32::from_rgb(232, 194, 156),
                Color32::from_rgb(34, 28, 28),
            ),
            Element::Air => (
                Color32::from_rgb(216, 132, 48),   // Avian: Air Nomad saffron robes
                Color32::from_rgb(248, 206, 78),   // Yellow sash
                Color32::from_rgb(234, 196, 156),
                Color32::from_rgb(234, 196, 156),  // Bald monk head
            ),
            Element::Avatar => (
                Color32::from_rgb(218, 128, 44),   // Aaizen: Air Nomad orange robes
                Color32::from_rgb(248, 206, 78),   // Yellow sash
                Color32::from_rgb(234, 196, 156),
                Color32::from_rgb(234, 196, 156),
            ),
        }
    };

    // Full rectangular silhouette + dark pixel outline
    let body_rect = rect_s(x, y, BENDER_W, BENDER_H);
    painter.rect_filled(body_rect, Rounding::ZERO, robe_col);
    // Head / Face region (top 40%)
    painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 20.0), Rounding::ZERO, skin_col);
    // Hair / Headband / Avatar Blue Arrow
    match b.element {
        Element::Avatar => {
            // Iconic Blue Avatar Forehead Arrow!
            let arrow_col = if dead { Color32::from_rgb(110, 115, 120) } else { Color32::from_rgb(42, 178, 255) };
            painter.rect_filled(rect_s(x + 7.0, y + 2.0, BENDER_W - 14.0, 7.0), Rounding::ZERO, arrow_col);
            painter.rect_filled(rect_s(x + 10.0, y + 9.0, BENDER_W - 20.0, 4.0), Rounding::ZERO, arrow_col);
        }
        Element::Air => {
            // Bald Air Nomad head (subtle top shine)
        }
        Element::Water => {
            // Hair + back braid + Water Pouch on hip!
            painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 7.0), Rounding::ZERO, hair_col);
            let pouch_x = if b.facing >= 0.0 { x - 7.0 } else { x + BENDER_W - 1.0 };
            painter.rect_filled(
                rect_s(pouch_x, y + 32.0, 8.0, 12.0),
                Rounding::same(1.5),
                if dead { Color32::GRAY } else { Color32::from_rgb(42, 148, 245) },
            );
            painter.rect_stroke(rect_s(pouch_x, y + 32.0, 8.0, 12.0), Rounding::same(1.5), Stroke::new(1.2_f32, Color32::from_rgb(30, 34, 42)));
        }
        _ => {
            painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 7.0), Rounding::ZERO, hair_col);
        }
    }
    // Sash / trim stripe on torso
    painter.rect_filled(rect_s(x + 3.0, y + 24.0, BENDER_W - 6.0, 5.0), Rounding::ZERO, trim_col);
    painter.rect_filled(rect_s(x + 3.0, y + BENDER_H - 9.0, BENDER_W - 6.0, 4.0), Rounding::ZERO, trim_col);

    // Pixel eye
    let eye_x = if b.facing >= 0.0 { x + BENDER_W - 8.0 } else { x + 5.0 };
    painter.rect_filled(rect_s(eye_x, y + 12.0, 3.5, 3.5), Rounding::ZERO, Color32::from_rgb(20, 22, 28));

    // Crisp black pixel outline around bender
    painter.rect_stroke(body_rect, Rounding::ZERO, Stroke::new(2.0_f32, Color32::from_rgb(24, 26, 32)));

    // Extended pointing arm toward cursor
    let hand_base = Vec2::new(b.pos.x + b.facing * (BENDER_W * 0.45), b.pos.y + 2.0);
    let arm_dir = (b.cursor_pos - hand_base).normalized();
    let hand_tip = hand_base + arm_dir * 13.0;
    painter.line_segment([to_s(hand_base), to_s(hand_tip)], Stroke::new(3.5_f32, skin_col));

    // Visible ice chunks stuck to body (Winter's weight-slowing ice!)
    if b.stuck_ice > 0.5 && !dead {
        let ice_col = Color32::from_rgba_unmultiplied(150, 228, 255, 200);
        let h_ice = (b.stuck_ice * 4.5).min(BENDER_H * 0.7);
        painter.rect_filled(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), ice_col);
    }

    // Signature Bending Cursor `O` + `> > >` (Push) or `< < <` (Pull) chevrons!
    if !dead && b.cursor_dir != CursorDir::None {
        let cur_s = to_s(b.cursor_pos);
        let col = rgb(b.element.primary_rgb(), 230);
        painter.circle_stroke(cur_s, 6.5 * scale, Stroke::new(2.0_f32, Color32::from_rgb(24, 28, 36)));
        painter.circle_stroke(cur_s, 5.5 * scale, Stroke::new(1.8_f32, col));

        let delta = b.cursor_pos - hand_tip;
        let dist = delta.len();
        if dist > 26.0 {
            let dir = delta.normalized();
            let perp = Vec2::new(-dir.y, dir.x);
            let sign = if b.cursor_dir == CursorDir::Push { 1.0 } else { -1.0 };
            let phase = (time_sec as f32 * 4.0).fract();
            for k in 0..3 {
                let frac = ((k as f32 + phase * sign).rem_euclid(3.0) + 0.45) / 3.6;
                let center = hand_tip + delta * frac;
                let tip = center + dir * (5.5 * sign);
                let wing1 = center - dir * (4.0 * sign) + perp * 5.0;
                let wing2 = center - dir * (4.0 * sign) - perp * 5.0;
                painter.line_segment([to_s(wing1), to_s(tip)], Stroke::new(1.8_f32, col));
                painter.line_segment([to_s(wing2), to_s(tip)], Stroke::new(1.8_f32, col));
            }
        }
    }

    // Overhead HP bar (green->yellow->red) + thin blue Chi bar (exact video look!)
    let bar_w = 42.0;
    let bar_x = b.pos.x - bar_w * 0.5;
    let bar_y = y - 16.0;
    let hp_frac = (b.hp / b.max_hp).clamp(0.0, 1.0);
    let hp_col = if hp_frac > 0.5 {
        Color32::from_rgb(92, 214, 112)
    } else if hp_frac > 0.25 {
        Color32::from_rgb(248, 196, 62)
    } else {
        Color32::from_rgb(236, 76, 68)
    };
    painter.rect_filled(rect_s(bar_x, bar_y, bar_w, 7.0), Rounding::ZERO, Color32::from_rgb(46, 50, 62));
    painter.rect_filled(rect_s(bar_x, bar_y, bar_w * hp_frac, 7.0), Rounding::ZERO, hp_col);
    painter.rect_stroke(rect_s(bar_x, bar_y, bar_w, 7.0), Rounding::ZERO, Stroke::new(1.5_f32, Color32::from_rgb(22, 24, 30)));

    // Thin blue Chi bar right below HP
    let chi_frac = (b.chi / 100.0).clamp(0.0, 1.0);
    painter.rect_filled(rect_s(bar_x, bar_y + 8.5, bar_w, 3.0), Rounding::ZERO, Color32::from_rgb(30, 36, 48));
    painter.rect_filled(rect_s(bar_x, bar_y + 8.5, bar_w * chi_frac, 3.0), Rounding::ZERO, Color32::from_rgb(76, 184, 255));
}
