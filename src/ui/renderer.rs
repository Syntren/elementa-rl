use crate::sim::{
    Arena, Bender, CursorDir, Element, ParticleKind, Vec2, BENDER_H, BENDER_W, FLOOR_Y,
    STAGE_LEFT, TERRAIN_COLS, TERRAIN_COL_W, WORLD_H, WORLD_W,
};
use egui::{Color32, FontId, Painter, Pos2, Rect as EguiRect, Rounding, Shape, Stroke, Vec2 as EguiVec2};

/// Coarse pixel-art metaball grid (160 x 90 cells of 8x8 world px) for authentic 1-to-1 video rendering!
const META_W: usize = 160;
const META_H: usize = 90;
const META_CELL: f32 = WORLD_W / META_W as f32; // 8.0

fn rgb(c: [u8; 3], a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

/// Rotate a local offset `(lx, ly)` around `center` by `angle` radians.
#[inline]
fn rot_pt(center: Vec2, lx: f32, ly: f32, cos_a: f32, sin_a: f32) -> Vec2 {
    Vec2::new(
        center.x + lx * cos_a - ly * sin_a,
        center.y + lx * sin_a + ly * cos_a,
    )
}

/// Splat a circular scalar kernel onto a `META_W x META_H` metaball grid.
#[inline]
fn splat_field(grid: &mut [f32], pos: Vec2, radius: f32, weight: f32) {
    let cx = pos.x / META_CELL;
    let cy = pos.y / META_CELL;
    let r_cells = (radius / META_CELL).ceil() as i32;
    let ix = cx.floor() as i32;
    let iy = cy.floor() as i32;
    let inv_r2 = 1.0 / (radius * radius).max(1.0);

    let x0_i = (ix - r_cells).max(0);
    let x1_i = (ix + r_cells).min(META_W as i32 - 1);
    let y0_i = (iy - r_cells).max(0);
    let y1_i = (iy + r_cells).min(META_H as i32 - 1);
    if x0_i > x1_i || y0_i > y1_i {
        return;
    }
    let x0 = x0_i as usize;
    let x1 = x1_i as usize;
    let y0 = y0_i as usize;
    let y1 = y1_i as usize;

    for gy in y0..=y1 {
        let wy = (gy as f32 + 0.5) * META_CELL;
        let dy = wy - pos.y;
        let dy2 = dy * dy;
        let row = gy * META_W;
        for gx in x0..=x1 {
            let wx = (gx as f32 + 0.5) * META_CELL;
            let dx = wx - pos.x;
            let d2 = dx * dx + dy2;
            let t = 1.0 - d2 * inv_r2;
            if t > 0.0 {
                grid[row + gx] += t * t * weight;
            }
        }
    }
}

/// Horizontal run-length merged pixel-art metaball renderer (fast, crisp, 1-to-1 video look!).
#[allow(clippy::too_many_arguments)]
fn draw_metaball_layer(
    painter: &Painter,
    grid: &[f32],
    ox: f32,
    oy: f32,
    scale: f32,
    t1: f32,
    t2: f32,
    t3: f32,
    c1: Color32,
    c2: Color32,
    c3: Color32,
) {
    let cs = META_CELL * scale;
    for gy in 0..META_H {
        let row = gy * META_W;
        let py = oy + gy as f32 * cs;
        let mut gx = 0;
        while gx < META_W {
            let v = grid[row + gx];
            let tier = if v >= t3 {
                3u8
            } else if v >= t2 {
                2u8
            } else if v >= t1 {
                1u8
            } else {
                0u8
            };
            if tier == 0 {
                gx += 1;
                continue;
            }
            let start = gx;
            gx += 1;
            while gx < META_W {
                let v2 = grid[row + gx];
                let t_next = if v2 >= t3 {
                    3u8
                } else if v2 >= t2 {
                    2u8
                } else if v2 >= t1 {
                    1u8
                } else {
                    0u8
                };
                if t_next != tier {
                    break;
                }
                gx += 1;
            }
            let col = match tier {
                3 => c3,
                2 => c2,
                _ => c1,
            };
            let rect = EguiRect::from_min_size(
                Pos2::new(ox + start as f32 * cs, py),
                EguiVec2::new((gx - start) as f32 * cs + 0.4, cs + 0.4),
            );
            painter.rect_filled(rect, Rounding::ZERO, col);
        }
    }
}

/// 1-to-1 video-accurate pixel-art renderer:
/// - Cohesive pixel-art metaball Water, Ice glaciers, Fire/BlueFire streams & swirling fireballs
/// - Curved pixel-art Air crescent waves, Air Shield ring, 6-arm Air Vortex pinwheels
/// - True rotated beveled Earth polygons (glowing molten orange when heated)
/// - True rotated greyscale KO benders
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

    // 3. Excavatable Grass-Topped Dirt Island Stage
    for col in 0..TERRAIN_COLS {
        let depth = arena.terrain_depth[col];
        if depth >= 145.0 {
            continue;
        }
        let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
        let top_y = FLOOR_Y + depth;
        let h = (WORLD_H - top_y).max(0.0);
        if h <= 1.0 {
            continue;
        }

        painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, h), Rounding::ZERO, Color32::from_rgb(112, 82, 58));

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

        if depth < 5.0 {
            painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, 9.0), Rounding::ZERO, Color32::from_rgb(92, 168, 62));
            painter.rect_filled(rect_s(x, top_y + 9.0, TERRAIN_COL_W + 0.5, 4.0), Rounding::ZERO, Color32::from_rgb(64, 126, 44));
        }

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

    // 4. Pixel-Art Metaball Rasterization for Water, Ice, Fire, BlueFire, Air & Steam!
    let n_cells = META_W * META_H;
    let mut f_water = vec![0.0f32; n_cells];
    let mut f_ice = vec![0.0f32; n_cells];
    let mut f_fire = vec![0.0f32; n_cells];
    let mut f_bfire = vec![0.0f32; n_cells];
    let mut f_air = vec![0.0f32; n_cells];
    let mut f_steam = vec![0.0f32; n_cells];

    let mut has_water = false;
    let mut has_ice = false;
    let mut has_fire = false;
    let mut has_bfire = false;
    let mut has_air = false;
    let mut has_steam = false;

    for p in &arena.particles {
        match p.kind {
            ParticleKind::Water => {
                has_water = true;
                splat_field(&mut f_water, p.pos, 23.0, 1.0);
            }
            ParticleKind::Ice => {
                has_ice = true;
                splat_field(&mut f_ice, p.pos, 22.0, 1.15);
            }
            ParticleKind::Fire => {
                has_fire = true;
                splat_field(&mut f_fire, p.pos, 21.0, 1.05);
            }
            ParticleKind::BlueFire => {
                has_bfire = true;
                splat_field(&mut f_bfire, p.pos, 21.0, 1.10);
            }
            ParticleKind::AirWave => {
                has_air = true;
                splat_field(&mut f_air, p.pos, p.radius * 1.85, 0.85);
            }
            ParticleKind::Steam => {
                has_steam = true;
                splat_field(&mut f_steam, p.pos, 20.0, 0.8);
            }
        }
    }

    // Splat swirling Air Shield rings and 6-arm Air Vortex tentacles directly into the pixel-art Air grid!
    for b in &arena.benders {
        if b.shield_timer > 0.0 && b.is_alive() {
            has_air = true;
            let spin = time_sec as f32 * 9.0;
            for k in 0..14 {
                let a = spin + k as f32 * (std::f32::consts::TAU / 14.0);
                let pt = b.pos + Vec2::new(a.cos() * 42.0, a.sin() * 42.0);
                splat_field(&mut f_air, pt, 15.0, 0.9);
            }
        }
    }
    for v in &arena.vortices {
        has_air = true;
        let spin = time_sec as f32 * if v.pull { -6.5 } else { 6.5 };
        for arm in 0..6 {
            let base_a = spin + arm as f32 * (std::f32::consts::TAU / 6.0);
            for seg in 1..=6 {
                let frac = seg as f32 / 6.0;
                let a = base_a + frac * 1.15 * if v.pull { 1.0 } else { -1.0 };
                let r = v.radius * frac;
                let pt = v.pos + Vec2::new(a.cos() * r, a.sin() * r);
                splat_field(&mut f_air, pt, 13.0, 0.78);
            }
        }
    }

    // Render Steam (soft grey-white pixel puffs)
    if has_steam {
        draw_metaball_layer(
            painter, &f_steam, ox, oy, scale,
            0.35, 0.75, 1.25,
            Color32::from_rgba_unmultiplied(190, 200, 212, 110),
            Color32::from_rgba_unmultiplied(212, 222, 232, 155),
            Color32::from_rgba_unmultiplied(232, 240, 248, 190),
        );
    }

    // Render Air (video-accurate translucent pixel-art mist/crescent waves!)
    if has_air {
        draw_metaball_layer(
            painter, &f_air, ox, oy, scale,
            0.34, 0.72, 1.28,
            Color32::from_rgba_unmultiplied(165, 190, 212, 125),
            Color32::from_rgba_unmultiplied(198, 220, 238, 175),
            Color32::from_rgba_unmultiplied(228, 242, 252, 215),
        );
    }

    // Render Water (video-accurate cohesive liquid: bright cyan rim -> royal blue -> deep navy core!)
    if has_water {
        draw_metaball_layer(
            painter, &f_water, ox, oy, scale,
            0.40, 0.78, 1.48,
            Color32::from_rgb(70, 184, 255),
            Color32::from_rgb(28, 124, 236),
            Color32::from_rgb(18, 90, 194),
        );
        // Electrified water crackle highlight
        for p in &arena.particles {
            if p.kind == ParticleKind::Water && p.electrified > 0.0 {
                let c = to_s(p.pos);
                painter.rect_filled(
                    EguiRect::from_center_size(c, EguiVec2::splat(7.0 * scale)),
                    Rounding::ZERO,
                    Color32::from_rgb(255, 242, 92),
                );
            }
        }
    }

    // Render Ice (video-accurate frosty crystalline glacier chunks: white-cyan rim -> sky ice -> glacier core!)
    if has_ice {
        draw_metaball_layer(
            painter, &f_ice, ox, oy, scale,
            0.38, 0.78, 1.45,
            Color32::from_rgb(220, 246, 255),
            Color32::from_rgb(138, 214, 250),
            Color32::from_rgb(86, 178, 230),
        );
    }

    // Render Orange Fire (video-accurate dark red-orange outline -> bright orange -> blazing yellow core!)
    if has_fire {
        draw_metaball_layer(
            painter, &f_fire, ox, oy, scale,
            0.38, 0.76, 1.35,
            Color32::from_rgb(204, 52, 18),
            Color32::from_rgb(255, 142, 24),
            Color32::from_rgb(255, 234, 88),
        );
    }

    // Render Blue Fire (video-accurate royal blue outline -> electric cyan -> white-cyan core!)
    if has_bfire {
        draw_metaball_layer(
            painter, &f_bfire, ox, oy, scale,
            0.38, 0.76, 1.35,
            Color32::from_rgb(22, 98, 220),
            Color32::from_rgb(60, 200, 255),
            Color32::from_rgb(224, 250, 255),
        );
    }

    // 5. True Rotated Rigid-Body Earth Blocks (beveled pixel-art shading + molten orange heat glow!)
    for blk in &arena.blocks {
        let h_t = blk.heat.clamp(0.0, 1.0);
        let fill = Color32::from_rgb(
            lerp_u8(136, 255, h_t),
            lerp_u8(98, 108, h_t),
            lerp_u8(68, 22, h_t),
        );
        let hi = Color32::from_rgb(
            lerp_u8(162, 255, h_t),
            lerp_u8(122, 168, h_t),
            lerp_u8(88, 52, h_t),
        );
        let border = Color32::from_rgb(
            lerp_u8(62, 230, h_t),
            lerp_u8(42, 72, h_t),
            lerp_u8(28, 18, h_t),
        );

        let (sin_a, cos_a) = blk.angle.sin_cos();
        let hw = blk.w * 0.5;
        let hh = blk.h * 0.5;
        let corners = vec![
            to_s(rot_pt(blk.pos, -hw, -hh, cos_a, sin_a)),
            to_s(rot_pt(blk.pos, hw, -hh, cos_a, sin_a)),
            to_s(rot_pt(blk.pos, hw, hh, cos_a, sin_a)),
            to_s(rot_pt(blk.pos, -hw, hh, cos_a, sin_a)),
        ];
        painter.add(Shape::convex_polygon(corners.clone(), fill, Stroke::new(2.0_f32, border)));

        // Top-left bevel highlight edge for crisp 3D pixel block look
        let inner_tl = to_s(rot_pt(blk.pos, -hw + 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_tr = to_s(rot_pt(blk.pos, hw - 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_bl = to_s(rot_pt(blk.pos, -hw + 3.0, hh - 3.0, cos_a, sin_a));
        painter.line_segment([inner_tl, inner_tr], Stroke::new(2.0_f32, hi));
        painter.line_segment([inner_tl, inner_bl], Stroke::new(2.0_f32, hi));
    }

    // 6. Jagged Golden-Yellow Lightning Bolts (dark outline + blazing yellow core)
    for bolt in &arena.bolts {
        if bolt.points.len() >= 2 {
            let pts: Vec<Pos2> = bolt.points.iter().map(|&p| to_s(p)).collect();
            painter.add(Shape::line(pts.clone(), Stroke::new(6.0_f32, Color32::from_rgba_unmultiplied(180, 120, 10, 175))));
            painter.add(Shape::line(pts.clone(), Stroke::new(3.6_f32, Color32::from_rgb(255, 224, 52))));
            painter.add(Shape::line(pts, Stroke::new(1.6_f32, Color32::from_rgb(255, 254, 215))));
        }
    }

    // 7. Rectangular Pixel-Art Benders + `> > > O` / `< < < O` Bending Cursors
    for b in &arena.benders {
        draw_bender(painter, b, scale, &to_s, &rect_s, time_sec);
    }

    // 8. Floating Damage Numbers
    for ft in &arena.floating_texts {
        let a = (ft.life.clamp(0.0, 1.0) * 255.0) as u8;
        let p = to_s(ft.pos);
        painter.text(
            Pos2::new(p.x + 1.5, p.y + 1.5),
            egui::Align2::CENTER_CENTER,
            &ft.text,
            FontId::monospace((17.0 * scale).clamp(12.0, 22.0)),
            Color32::from_rgba_unmultiplied(18, 20, 26, a),
        );
        painter.text(
            p,
            egui::Align2::CENTER_CENTER,
            &ft.text,
            FontId::monospace((17.0 * scale).clamp(12.0, 22.0)),
            rgb(ft.color, a),
        );
    }

    // 9. Top-Right Video-Style HUD Overlay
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

    // If KO'd, render true rotated greyscale tumbling rectangular body!
    if dead {
        let (sin_a, cos_a) = b.ko_angle.sin_cos();
        let hw = BENDER_W * 0.5;
        let hh = BENDER_H * 0.5;
        let body = vec![
            to_s(rot_pt(b.pos, -hw, -hh, cos_a, sin_a)),
            to_s(rot_pt(b.pos, hw, -hh, cos_a, sin_a)),
            to_s(rot_pt(b.pos, hw, hh, cos_a, sin_a)),
            to_s(rot_pt(b.pos, -hw, hh, cos_a, sin_a)),
        ];
        painter.add(Shape::convex_polygon(
            body,
            Color32::from_rgb(128, 132, 138),
            Stroke::new(2.0_f32, Color32::from_rgb(28, 30, 36)),
        ));
        let face = vec![
            to_s(rot_pt(b.pos, -hw + 2.0, -hh + 2.0, cos_a, sin_a)),
            to_s(rot_pt(b.pos, hw - 2.0, -hh + 2.0, cos_a, sin_a)),
            to_s(rot_pt(b.pos, hw - 2.0, -hh + 20.0, cos_a, sin_a)),
            to_s(rot_pt(b.pos, -hw + 2.0, -hh + 20.0, cos_a, sin_a)),
        ];
        painter.add(Shape::convex_polygon(face, Color32::from_rgb(178, 182, 188), Stroke::NONE));
        return;
    }

    let x = b.pos.x - BENDER_W * 0.5;
    let y = b.pos.y - BENDER_H * 0.5;

    // Avatar State cosmic cyan-white aura!
    if b.avatar_state > 0.0 {
        let c = to_s(b.pos);
        let pulse = 1.0 + (time_sec as f32 * 8.0).sin() * 0.08;
        painter.circle_filled(c, 46.0 * scale * pulse, Color32::from_rgba_unmultiplied(120, 232, 255, 55));
        painter.circle_stroke(c, 46.0 * scale * pulse, Stroke::new(2.5_f32, Color32::from_rgb(185, 246, 255)));
    }

    let (robe_col, trim_col, skin_col, hair_col) = match b.element {
        Element::Water => (
            Color32::from_rgb(38, 108, 196),
            Color32::from_rgb(232, 242, 255),
            Color32::from_rgb(218, 174, 138),
            Color32::from_rgb(92, 58, 36),
        ),
        Element::Earth => (
            Color32::from_rgb(66, 114, 58),
            Color32::from_rgb(206, 178, 88),
            Color32::from_rgb(228, 190, 152),
            Color32::from_rgb(38, 36, 34),
        ),
        Element::Fire => (
            Color32::from_rgb(152, 34, 30),
            Color32::from_rgb(245, 192, 52),
            Color32::from_rgb(232, 194, 156),
            Color32::from_rgb(34, 28, 28),
        ),
        Element::Air => (
            Color32::from_rgb(216, 132, 48),
            Color32::from_rgb(248, 206, 78),
            Color32::from_rgb(234, 196, 156),
            Color32::from_rgb(234, 196, 156),
        ),
        Element::Avatar => (
            Color32::from_rgb(218, 128, 44),
            Color32::from_rgb(248, 206, 78),
            Color32::from_rgb(234, 196, 156),
            Color32::from_rgb(234, 196, 156),
        ),
    };

    let body_rect = rect_s(x, y, BENDER_W, BENDER_H);
    painter.rect_filled(body_rect, Rounding::ZERO, robe_col);
    painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 20.0), Rounding::ZERO, skin_col);

    match b.element {
        Element::Avatar => {
            let arrow_col = if b.avatar_state > 0.0 {
                Color32::from_rgb(210, 250, 255)
            } else {
                Color32::from_rgb(42, 178, 255)
            };
            painter.rect_filled(rect_s(x + 7.0, y + 2.0, BENDER_W - 14.0, 7.0), Rounding::ZERO, arrow_col);
            painter.rect_filled(rect_s(x + 10.0, y + 9.0, BENDER_W - 20.0, 4.0), Rounding::ZERO, arrow_col);
        }
        Element::Air => {}
        Element::Water => {
            painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 7.0), Rounding::ZERO, hair_col);
            let pouch_x = if b.facing >= 0.0 { x - 7.0 } else { x + BENDER_W - 1.0 };
            painter.rect_filled(
                rect_s(pouch_x, y + 32.0, 8.0, 12.0),
                Rounding::same(1.5),
                Color32::from_rgb(42, 148, 245),
            );
            painter.rect_stroke(rect_s(pouch_x, y + 32.0, 8.0, 12.0), Rounding::same(1.5), Stroke::new(1.2_f32, Color32::from_rgb(30, 34, 42)));
        }
        _ => {
            painter.rect_filled(rect_s(x + 2.0, y + 2.0, BENDER_W - 4.0, 7.0), Rounding::ZERO, hair_col);
        }
    }

    painter.rect_filled(rect_s(x + 3.0, y + 24.0, BENDER_W - 6.0, 5.0), Rounding::ZERO, trim_col);
    painter.rect_filled(rect_s(x + 3.0, y + BENDER_H - 9.0, BENDER_W - 6.0, 4.0), Rounding::ZERO, trim_col);

    let eye_x = if b.facing >= 0.0 { x + BENDER_W - 8.0 } else { x + 5.0 };
    let eye_col = if b.avatar_state > 0.0 {
        Color32::from_rgb(210, 252, 255)
    } else {
        Color32::from_rgb(20, 22, 28)
    };
    painter.rect_filled(rect_s(eye_x, y + 12.0, 3.5, 3.5), Rounding::ZERO, eye_col);
    painter.rect_stroke(body_rect, Rounding::ZERO, Stroke::new(2.0_f32, Color32::from_rgb(24, 26, 32)));

    let hand_base = Vec2::new(b.pos.x + b.facing * (BENDER_W * 0.45), b.pos.y + 2.0);
    let arm_dir = (b.cursor_pos - hand_base).normalized();
    let hand_tip = hand_base + arm_dir * 13.0;
    painter.line_segment([to_s(hand_base), to_s(hand_tip)], Stroke::new(3.5_f32, skin_col));

    // Ice chunks stuck to body (Winter's weight-slowing ice!)
    if b.stuck_ice > 0.5 {
        let ice_col = Color32::from_rgba_unmultiplied(150, 228, 255, 210);
        let h_ice = (b.stuck_ice * 4.5).min(BENDER_H * 0.7);
        painter.rect_filled(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), ice_col);
        painter.rect_stroke(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), Stroke::new(1.2_f32, Color32::from_rgb(225, 248, 255)));
    }

    if b.cursor_dir != CursorDir::None {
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

    // Overhead HP & Chi bars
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

    let chi_frac = (b.chi / 100.0).clamp(0.0, 1.0);
    painter.rect_filled(rect_s(bar_x, bar_y + 8.5, bar_w, 3.0), Rounding::ZERO, Color32::from_rgb(30, 36, 48));
    painter.rect_filled(rect_s(bar_x, bar_y + 8.5, bar_w * chi_frac, 3.0), Rounding::ZERO, Color32::from_rgb(76, 184, 255));
}
