use crate::sim::{
    Arena, Bender, CursorDir, Element, ParticleKind, Vec2, BENDER_H, BENDER_W, FLOOR_Y,
    STAGE_LEFT, TERRAIN_COLS, TERRAIN_COL_W, WIND_CELL, WIND_COLS, WIND_ROWS, WORLD_H, WORLD_W,
};
use egui::{Color32, FontId, Painter, Pos2, Rect as EguiRect, Rounding, Shape, Stroke, Vec2 as EguiVec2};

/// High-res pixel-art metaball grid (240 x 135 cells of ~5.33 world px) for crisp 4-tier elemental rendering!
const META_W: usize = 240;
const META_H: usize = 135;
const META_CELL: f32 = WORLD_W / META_W as f32;

fn rgb(c: [u8; 3], a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

#[inline]
fn rot_pt(center: Vec2, lx: f32, ly: f32, cos_a: f32, sin_a: f32) -> Vec2 {
    Vec2::new(
        center.x + lx * cos_a - ly * sin_a,
        center.y + lx * sin_a + ly * cos_a,
    )
}

/// Safe bounded scalar splat onto the `META_W x META_H` metaball grid (zero underflow!).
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

/// 4-tier horizontal run-length merged pixel-art metaball renderer (crisp 60 FPS!).
#[allow(clippy::too_many_arguments)]
fn draw_metaball_layer_4(
    painter: &Painter,
    grid: &[f32],
    ox: f32,
    oy: f32,
    scale: f32,
    t1: f32,
    t2: f32,
    t3: f32,
    t4: f32,
    c1: Color32,
    c2: Color32,
    c3: Color32,
    c4: Color32,
) {
    let cs = META_CELL * scale;
    let classify = |v: f32| -> u8 {
        if v >= t4 {
            4
        } else if v >= t3 {
            3
        } else if v >= t2 {
            2
        } else if v >= t1 {
            1
        } else {
            0
        }
    };
    for gy in 0..META_H {
        let row = gy * META_W;
        let py = oy + gy as f32 * cs;
        let mut gx = 0;
        while gx < META_W {
            let tier = classify(grid[row + gx]);
            if tier == 0 {
                gx += 1;
                continue;
            }
            let start = gx;
            gx += 1;
            while gx < META_W && classify(grid[row + gx]) == tier {
                gx += 1;
            }
            let col = match tier {
                4 => c4,
                3 => c3,
                2 => c2,
                _ => c1,
            };
            let rect = EguiRect::from_min_size(
                Pos2::new(ox + start as f32 * cs, py),
                EguiVec2::new((gx - start) as f32 * cs + 0.35, cs + 0.35),
            );
            painter.rect_filled(rect, Rounding::ZERO, col);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_arena(
    painter: &Painter,
    viewport: EguiRect,
    arena: &Arena,
    time_sec: f64,
    sim_hours: f32,
    score_p1: u32,
    score_p2: u32,
    live_banner: Option<&str>,
) {
    let scale = (viewport.width() / WORLD_W).min(viewport.height() / WORLD_H);
    let draw_w = WORLD_W * scale;
    let draw_h = WORLD_H * scale;
    let shake_x = if arena.screen_shake > 0.1 {
        ((time_sec * 67.0).sin() as f32) * arena.screen_shake * scale
    } else {
        0.0
    };
    let shake_y = if arena.screen_shake > 0.1 {
        ((time_sec * 53.0).cos() as f32) * arena.screen_shake * 0.7 * scale
    } else {
        0.0
    };
    let ox = viewport.left() + (viewport.width() - draw_w) * 0.5 + shake_x;
    let oy = viewport.top() + (viewport.height() - draw_h) * 0.5 + shake_y;

    let to_s = |p: Vec2| Pos2::new(ox + p.x * scale, oy + p.y * scale);
    let rect_s = |x: f32, y: f32, w: f32, h: f32| {
        EguiRect::from_min_size(Pos2::new(ox + x * scale, oy + y * scale), EguiVec2::new(w * scale, h * scale))
    };
    let arena_rect = rect_s(0.0, 0.0, WORLD_W, WORLD_H);

    // 1. Atmospheric 5-band misty alpine sky gradient + subtle sun glow
    let sky_bands = [
        (0.0, 150.0, Color32::from_rgb(128, 154, 186)),
        (150.0, 150.0, Color32::from_rgb(144, 168, 196)),
        (300.0, 140.0, Color32::from_rgb(158, 180, 206)),
        (440.0, 140.0, Color32::from_rgb(170, 190, 212)),
        (580.0, 140.0, Color32::from_rgb(138, 158, 184)),
    ];
    for (y0, h, col) in sky_bands {
        painter.rect_filled(rect_s(0.0, y0, WORLD_W, h + 1.0), Rounding::ZERO, col);
    }

    // Soft alpine sun behind the central peak
    let sun_c = to_s(Vec2::new(660.0, 130.0));
    painter.circle_filled(sun_c, 92.0 * scale, Color32::from_rgba_unmultiplied(242, 246, 255, 22));
    painter.circle_filled(sun_c, 52.0 * scale, Color32::from_rgba_unmultiplied(250, 252, 255, 42));

    // Pixel-art drifting clouds
    let cloud_col = Color32::from_rgb(226, 236, 248);
    let cloud_shadow = Color32::from_rgb(188, 204, 224);
    for (cx, cy, cw, spd) in [
        (150.0, 78.0, 136.0, 3.5),
        (520.0, 124.0, 108.0, 2.2),
        (940.0, 70.0, 152.0, 4.1),
        (1140.0, 150.0, 96.0, 2.8),
    ] {
        let drift = ((time_sec as f32 * spd) % (WORLD_W + 220.0)) - 110.0;
        let x = (cx + drift * 0.25).rem_euclid(WORLD_W - 80.0);
        painter.rect_filled(rect_s(x, cy, cw, 16.0), Rounding::ZERO, cloud_col);
        painter.rect_filled(rect_s(x + 22.0, cy - 12.0, cw * 0.56, 12.0), Rounding::ZERO, cloud_col);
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
    painter.add(Shape::convex_polygon(far_mtn, Color32::from_rgb(118, 136, 160), Stroke::NONE));

    let snow_cap = vec![
        to_s(Vec2::new(660.0, 145.0)),
        to_s(Vec2::new(626.0, 190.0)),
        to_s(Vec2::new(648.0, 184.0)),
        to_s(Vec2::new(665.0, 196.0)),
        to_s(Vec2::new(694.0, 188.0)),
    ];
    painter.add(Shape::convex_polygon(snow_cap, Color32::from_rgb(236, 244, 252), Stroke::NONE));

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
    painter.add(Shape::convex_polygon(near_mtn, Color32::from_rgb(94, 110, 134), Stroke::NONE));

    // Subtle wind streamlines wherever gas velocity is active
    for cy in 0..WIND_ROWS {
        for cx in 0..WIND_COLS {
            let v = arena.wind.vel[cy * WIND_COLS + cx];
            let spd = v.len();
            if spd > 65.0 {
                let wx = (cx as f32 + 0.5) * WIND_CELL;
                let wy = (cy as f32 + 0.5) * WIND_CELL;
                let dir = v * (1.0 / spd);
                let len = (spd * 0.045).clamp(7.0, 24.0);
                let alpha = ((spd - 65.0) * 0.32).clamp(22.0, 115.0) as u8;
                let p0 = to_s(Vec2::new(wx - dir.x * len * 0.5, wy - dir.y * len * 0.5));
                let p1 = to_s(Vec2::new(wx + dir.x * len * 0.5, wy + dir.y * len * 0.5));
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(232, 246, 255, alpha)),
                );
            }
        }
    }

    // 3. Excavatable Grass-Topped Dirt Island Stage with grass tufts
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

        painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, h), Rounding::ZERO, Color32::from_rgb(110, 80, 56));
        // Deeper darker bedrock band near bottom
        if WORLD_H - top_y > 80.0 {
            painter.rect_filled(rect_s(x, top_y + 76.0, TERRAIN_COL_W + 0.5, WORLD_H - (top_y + 76.0)), Rounding::ZERO, Color32::from_rgb(92, 66, 46));
        }

        let tile_h = 26.0;
        let mut ty = top_y + 12.0;
        let mut row_i = 0;
        while ty < WORLD_H {
            painter.line_segment(
                [to_s(Vec2::new(x, ty)), to_s(Vec2::new(x + TERRAIN_COL_W, ty))],
                Stroke::new(1.2_f32, Color32::from_rgb(72, 50, 34)),
            );
            let vx = x + if (col + row_i) % 2 == 0 { TERRAIN_COL_W * 0.5 } else { TERRAIN_COL_W * 0.25 };
            painter.line_segment(
                [to_s(Vec2::new(vx, ty)), to_s(Vec2::new(vx, (ty + tile_h).min(WORLD_H)))],
                Stroke::new(1.2_f32, Color32::from_rgb(72, 50, 34)),
            );
            ty += tile_h;
            row_i += 1;
        }

        if depth < 5.0 {
            painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, 9.0), Rounding::ZERO, Color32::from_rgb(94, 174, 62));
            painter.rect_filled(rect_s(x, top_y + 9.0, TERRAIN_COL_W + 0.5, 4.0), Rounding::ZERO, Color32::from_rgb(64, 126, 44));
            // Crisp pixel grass tufts
            painter.rect_filled(rect_s(x + 8.0, top_y - 3.0, 4.0, 3.0), Rounding::ZERO, Color32::from_rgb(114, 194, 78));
            painter.rect_filled(rect_s(x + 26.0, top_y - 2.0, 4.0, 2.0), Rounding::ZERO, Color32::from_rgb(94, 174, 62));
        }

        let left_open = col == 0 || arena.terrain_depth[col - 1] > depth + 10.0;
        let right_open = col + 1 == TERRAIN_COLS || arena.terrain_depth[col + 1] > depth + 10.0;
        if left_open {
            painter.line_segment(
                [to_s(Vec2::new(x, top_y)), to_s(Vec2::new(x, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(52, 36, 24)),
            );
        }
        if right_open {
            painter.line_segment(
                [to_s(Vec2::new(x + TERRAIN_COL_W, top_y)), to_s(Vec2::new(x + TERRAIN_COL_W, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(52, 36, 24)),
            );
        }
    }

    // 4. High-Res 240x135 4-Tier Pixel-Art Metaball Rasterization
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
                splat_field(&mut f_water, p.pos, 22.0, 1.05);
            }
            ParticleKind::Ice => {
                has_ice = true;
                splat_field(&mut f_ice, p.pos, 21.0, 1.15);
            }
            ParticleKind::Fire => {
                has_fire = true;
                splat_field(&mut f_fire, p.pos, 20.0, 1.10);
            }
            ParticleKind::BlueFire => {
                has_bfire = true;
                splat_field(&mut f_bfire, p.pos, 20.0, 1.15);
            }
            ParticleKind::AirWave => {
                has_air = true;
                let r = if p.shield_orbit > 0.0 { 16.0 } else { p.radius * 1.75 };
                splat_field(&mut f_air, p.pos, r, 0.88);
            }
            ParticleKind::Steam => {
                has_steam = true;
                splat_field(&mut f_steam, p.pos, 19.0, 0.82);
            }
            ParticleKind::EarthShard => {} // Drawn as crisp beveled pixel boulders below!
        }
    }

    // Splat 6-arm Air Vortex tentacles into the pixel-art Air grid!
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
                splat_field(&mut f_air, pt, 12.5, 0.80);
            }
        }
    }

    if has_steam {
        draw_metaball_layer_4(
            painter, &f_steam, ox, oy, scale,
            0.32, 0.68, 1.15, 1.75,
            Color32::from_rgba_unmultiplied(186, 198, 212, 95),
            Color32::from_rgba_unmultiplied(210, 220, 232, 145),
            Color32::from_rgba_unmultiplied(228, 236, 246, 185),
            Color32::from_rgba_unmultiplied(244, 248, 254, 210),
        );
    }

    if has_air {
        draw_metaball_layer_4(
            painter, &f_air, ox, oy, scale,
            0.32, 0.65, 1.12, 1.70,
            Color32::from_rgba_unmultiplied(162, 190, 214, 110),
            Color32::from_rgba_unmultiplied(196, 222, 242, 165),
            Color32::from_rgba_unmultiplied(226, 242, 254, 205),
            Color32::from_rgba_unmultiplied(246, 252, 255, 235),
        );
    }

    if has_water {
        draw_metaball_layer_4(
            painter, &f_water, ox, oy, scale,
            0.38, 0.74, 1.32, 2.05,
            Color32::from_rgb(122, 216, 255), // bright aqua surface crest
            Color32::from_rgb(46, 162, 250),  // vivid liquid rim
            Color32::from_rgb(24, 114, 228),  // rich ocean blue body
            Color32::from_rgb(14, 78, 178),   // deep dense core
        );
        for p in &arena.particles {
            if p.kind == ParticleKind::Water && p.electrified > 0.0 {
                let c = to_s(p.pos);
                painter.rect_filled(
                    EguiRect::from_center_size(c, EguiVec2::splat(6.0 * scale)),
                    Rounding::ZERO,
                    Color32::from_rgb(255, 244, 96),
                );
            }
        }
    }

    if has_ice {
        draw_metaball_layer_4(
            painter, &f_ice, ox, oy, scale,
            0.36, 0.72, 1.30, 1.95,
            Color32::from_rgb(236, 250, 255),
            Color32::from_rgb(164, 228, 255),
            Color32::from_rgb(104, 192, 242),
            Color32::from_rgb(66, 152, 216),
        );
    }

    if has_fire {
        draw_metaball_layer_4(
            painter, &f_fire, ox, oy, scale,
            0.36, 0.70, 1.22, 1.85,
            Color32::from_rgb(198, 46, 16),   // dark crimson outline
            Color32::from_rgb(255, 128, 20),  // vivid orange flame
            Color32::from_rgb(255, 214, 58),  // bright yellow inner
            Color32::from_rgb(255, 250, 196), // white-hot core
        );
    }

    if has_bfire {
        draw_metaball_layer_4(
            painter, &f_bfire, ox, oy, scale,
            0.36, 0.70, 1.22, 1.85,
            Color32::from_rgb(18, 86, 212),
            Color32::from_rgb(48, 186, 255),
            Color32::from_rgb(156, 236, 255),
            Color32::from_rgb(240, 252, 255),
        );
    }

    // 4.5 Physical Earth Shards (shattered rock chunks & orbiting rock armor!)
    for p in &arena.particles {
        if p.kind == ParticleKind::EarthShard {
            let r = p.radius * scale;
            let c = to_s(p.pos);
            let rect = EguiRect::from_center_size(c, EguiVec2::new(r * 1.9, r * 1.65));
            painter.rect_filled(rect, Rounding::same(1.5), Color32::from_rgb(138, 100, 68));
            painter.rect_stroke(rect, Rounding::same(1.5), Stroke::new(1.6_f32, Color32::from_rgb(56, 38, 26)));
            // Highlight pixel
            painter.rect_filled(
                EguiRect::from_min_size(rect.min + EguiVec2::splat(1.5), EguiVec2::splat((r * 0.65).max(2.0))),
                Rounding::ZERO,
                Color32::from_rgb(174, 134, 96),
            );
        }
    }

    // 5. True Rotated Rigid-Body Earth Blocks (beveled shading, damage cracks, molten glow!)
    for blk in &arena.blocks {
        let h_t = blk.heat.clamp(0.0, 1.0);
        let fill = Color32::from_rgb(
            lerp_u8(136, 255, h_t),
            lerp_u8(98, 108, h_t),
            lerp_u8(68, 22, h_t),
        );
        let hi = Color32::from_rgb(
            lerp_u8(168, 255, h_t),
            lerp_u8(128, 174, h_t),
            lerp_u8(92, 54, h_t),
        );
        let border = Color32::from_rgb(
            lerp_u8(58, 230, h_t),
            lerp_u8(38, 72, h_t),
            lerp_u8(24, 18, h_t),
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
        painter.add(Shape::convex_polygon(corners, fill, Stroke::new(2.0_f32, border)));

        let inner_tl = to_s(rot_pt(blk.pos, -hw + 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_tr = to_s(rot_pt(blk.pos, hw - 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_bl = to_s(rot_pt(blk.pos, -hw + 3.0, hh - 3.0, cos_a, sin_a));
        painter.line_segment([inner_tl, inner_tr], Stroke::new(2.0_f32, hi));
        painter.line_segment([inner_tl, inner_bl], Stroke::new(2.0_f32, hi));

        // Crack lines when damaged or superheated
        if blk.hp < blk.max_hp * 0.65 || h_t > 0.4 {
            let crack_col = if h_t > 0.4 {
                Color32::from_rgb(255, 224, 88)
            } else {
                Color32::from_rgb(48, 32, 20)
            };
            let c0 = to_s(rot_pt(blk.pos, -hw * 0.4, -hh * 0.35, cos_a, sin_a));
            let c1 = to_s(rot_pt(blk.pos, 0.0, 2.0, cos_a, sin_a));
            let c2 = to_s(rot_pt(blk.pos, hw * 0.45, hh * 0.3, cos_a, sin_a));
            painter.line_segment([c0, c1], Stroke::new(1.6_f32, crack_col));
            painter.line_segment([c1, c2], Stroke::new(1.6_f32, crack_col));
        }
    }

    // 6. Jagged Golden-Yellow Lightning Bolts
    for bolt in &arena.bolts {
        if bolt.points.len() >= 2 {
            let pts: Vec<Pos2> = bolt.points.iter().map(|&p| to_s(p)).collect();
            painter.add(Shape::line(pts.clone(), Stroke::new(6.5_f32, Color32::from_rgba_unmultiplied(190, 128, 12, 160))));
            painter.add(Shape::line(pts.clone(), Stroke::new(3.6_f32, Color32::from_rgb(255, 226, 56))));
            painter.add(Shape::line(pts, Stroke::new(1.6_f32, Color32::from_rgb(255, 254, 220))));
        }
    }

    // 7. Rectangular Pixel-Art Benders + Magnetic `O` Bending Cursors
    for b in &arena.benders {
        draw_bender(painter, b, scale, &to_s, &rect_s, time_sec);
    }

    // 8. VFX Sparks, Droplets, Embers & Rock Dust!
    for sp in &arena.vfx {
        let a = ((sp.life / sp.max_life.max(0.01)).clamp(0.0, 1.0) * 235.0) as u8;
        let sz = sp.size * scale;
        painter.rect_filled(
            EguiRect::from_center_size(to_s(sp.pos), EguiVec2::splat(sz)),
            Rounding::ZERO,
            rgb(sp.color, a),
        );
    }

    // 9. Floating Damage Numbers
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

    // 10. Top-Right HUD Overlay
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

    if let Some(banner) = live_banner {
        let bp = Pos2::new(arena_rect.center().x, arena_rect.top() + 14.0);
        let font = FontId::proportional((18.0 * scale).clamp(13.0, 22.0));
        painter.text(
            Pos2::new(bp.x + 1.5, bp.y + 1.5),
            egui::Align2::CENTER_TOP,
            banner,
            font.clone(),
            Color32::from_rgb(16, 20, 28),
        );
        painter.text(
            bp,
            egui::Align2::CENTER_TOP,
            banner,
            font,
            Color32::from_rgb(255, 224, 96),
        );
    }

    painter.rect_stroke(arena_rect, Rounding::same(6.0), Stroke::new(1.5_f32, Color32::from_rgb(48, 58, 82)));
}

/// Renders the epic animated Championship Podium Ceremony using the real 240x135 metaball
/// particle engine, rotated earth blocks, and all 3 medalists ascending with their elements!
#[allow(clippy::too_many_arguments)]
pub fn draw_podium_ceremony(
    painter: &Painter,
    viewport: EguiRect,
    fx_arena: &Arena,
    medalists: &[Bender; 3],
    champion_name: &str,
    time_sec: f64,
    ceremony_t: f32,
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

    // 1. Sky + Sun + Clouds + Mountains
    let sky_bands = [
        (0.0, 150.0, Color32::from_rgb(122, 148, 182)),
        (150.0, 150.0, Color32::from_rgb(140, 164, 194)),
        (300.0, 140.0, Color32::from_rgb(156, 178, 204)),
        (440.0, 140.0, Color32::from_rgb(168, 188, 212)),
        (580.0, 140.0, Color32::from_rgb(138, 158, 184)),
    ];
    for (y0, h, col) in sky_bands {
        painter.rect_filled(rect_s(0.0, y0, WORLD_W, h + 1.0), Rounding::ZERO, col);
    }
    let sun_c = to_s(Vec2::new(640.0, 130.0));
    painter.circle_filled(sun_c, 108.0 * scale, Color32::from_rgba_unmultiplied(255, 244, 196, 30));
    painter.circle_filled(sun_c, 58.0 * scale, Color32::from_rgba_unmultiplied(255, 250, 224, 52));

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
    painter.add(Shape::convex_polygon(far_mtn, Color32::from_rgb(118, 136, 160), Stroke::NONE));
    let snow_cap = vec![
        to_s(Vec2::new(660.0, 145.0)),
        to_s(Vec2::new(626.0, 190.0)),
        to_s(Vec2::new(648.0, 184.0)),
        to_s(Vec2::new(665.0, 196.0)),
        to_s(Vec2::new(694.0, 188.0)),
    ];
    painter.add(Shape::convex_polygon(snow_cap, Color32::from_rgb(236, 244, 252), Stroke::NONE));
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
    painter.add(Shape::convex_polygon(near_mtn, Color32::from_rgb(94, 110, 134), Stroke::NONE));

    // 2. Grass Island Stage
    for col in 0..TERRAIN_COLS {
        let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
        let top_y = FLOOR_Y;
        let h = WORLD_H - top_y;
        painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, h), Rounding::ZERO, Color32::from_rgb(110, 80, 56));
        painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.5, 9.0), Rounding::ZERO, Color32::from_rgb(94, 174, 62));
        painter.rect_filled(rect_s(x, top_y + 9.0, TERRAIN_COL_W + 0.5, 4.0), Rounding::ZERO, Color32::from_rgb(64, 126, 44));
    }

    // 3. The 3 Stepped Championship Pedestals (#2 Silver, #1 Gold, #3 Bronze)
    let pedestals = [
        (420.0f32, 110.0f32, 140.0f32, "2", Color32::from_rgb(168, 178, 194), Color32::from_rgb(220, 228, 240)),
        (570.0f32, 165.0f32, 140.0f32, "1", Color32::from_rgb(214, 164, 42), Color32::from_rgb(255, 220, 96)),
        (720.0f32, 78.0f32, 140.0f32, "3", Color32::from_rgb(174, 108, 60), Color32::from_rgb(218, 152, 98)),
    ];
    for (px, ph, pw, label, fill, rim) in pedestals {
        let top_y = FLOOR_Y - ph;
        let r = rect_s(px, top_y, pw, ph);
        painter.rect_filled(r, Rounding::same(2.0), fill);
        painter.rect_filled(rect_s(px, top_y, pw, 8.0), Rounding::ZERO, rim);
        painter.rect_stroke(r, Rounding::same(2.0), Stroke::new(2.5_f32, Color32::from_rgb(38, 36, 42)));
        painter.text(
            to_s(Vec2::new(px + pw * 0.5, top_y + ph * 0.52)),
            egui::Align2::CENTER_CENTER,
            label,
            FontId::proportional((38.0 * scale).clamp(22.0, 48.0)),
            Color32::from_rgb(250, 250, 252),
        );
    }

    // 4. Real 240x135 Elemental Metaballs (Water waves, Blue Fire jets, Air gusts, Ice!)
    let n_cells = META_W * META_H;
    let mut f_water = vec![0.0f32; n_cells];
    let mut f_fire = vec![0.0f32; n_cells];
    let mut f_bfire = vec![0.0f32; n_cells];
    let mut f_air = vec![0.0f32; n_cells];
    let (mut hw, mut hf, mut hb, mut ha) = (false, false, false, false);
    for p in &fx_arena.particles {
        match p.kind {
            ParticleKind::Water => { hw = true; splat_field(&mut f_water, p.pos, 22.0, 1.05); }
            ParticleKind::Fire => { hf = true; splat_field(&mut f_fire, p.pos, 20.0, 1.10); }
            ParticleKind::BlueFire => { hb = true; splat_field(&mut f_bfire, p.pos, 20.0, 1.15); }
            ParticleKind::AirWave => { ha = true; splat_field(&mut f_air, p.pos, 18.0, 0.90); }
            _ => {}
        }
    }
    if ha {
        draw_metaball_layer_4(
            painter, &f_air, ox, oy, scale, 0.32, 0.65, 1.12, 1.70,
            Color32::from_rgba_unmultiplied(162, 190, 214, 110),
            Color32::from_rgba_unmultiplied(196, 222, 242, 165),
            Color32::from_rgba_unmultiplied(226, 242, 254, 205),
            Color32::from_rgba_unmultiplied(246, 252, 255, 235),
        );
    }
    if hw {
        draw_metaball_layer_4(
            painter, &f_water, ox, oy, scale, 0.38, 0.74, 1.32, 2.05,
            Color32::from_rgb(122, 216, 255), Color32::from_rgb(46, 162, 250),
            Color32::from_rgb(24, 114, 228), Color32::from_rgb(14, 78, 178),
        );
    }
    if hf {
        draw_metaball_layer_4(
            painter, &f_fire, ox, oy, scale, 0.36, 0.70, 1.22, 1.85,
            Color32::from_rgb(198, 46, 16), Color32::from_rgb(255, 128, 20),
            Color32::from_rgb(255, 214, 58), Color32::from_rgb(255, 250, 196),
        );
    }
    if hb {
        draw_metaball_layer_4(
            painter, &f_bfire, ox, oy, scale, 0.36, 0.70, 1.22, 1.85,
            Color32::from_rgb(18, 86, 212), Color32::from_rgb(48, 186, 255),
            Color32::from_rgb(156, 236, 255), Color32::from_rgb(240, 252, 255),
        );
    }

    // 5. Rising Earth Pillars / Blocks during Earthbender ascent
    for blk in &fx_arena.blocks {
        let r = rect_s(blk.pos.x - blk.w * 0.5, blk.pos.y - blk.h * 0.5, blk.w, blk.h);
        painter.rect_filled(r, Rounding::same(2.0), Color32::from_rgb(136, 98, 68));
        painter.rect_stroke(r, Rounding::same(2.0), Stroke::new(2.0_f32, Color32::from_rgb(58, 38, 24)));
    }

    // 6. Draw all 3 Medalists!
    for b in medalists {
        draw_bender(painter, b, scale, &to_s, &rect_s, time_sec);
    }

    // 7. Celebratory VFX Fireworks & Elemental Sparks!
    for sp in &fx_arena.vfx {
        let a = ((sp.life / sp.max_life.max(0.01)).clamp(0.0, 1.0) * 245.0) as u8;
        painter.rect_filled(
            EguiRect::from_center_size(to_s(sp.pos), EguiVec2::splat(sp.size * scale)),
            Rounding::ZERO,
            rgb(sp.color, a),
        );
    }

    // 8. Champion Title Banner
    let title = if ceremony_t > 3.8 {
        format!("{} IS THE CHAMPION!", champion_name.to_uppercase())
    } else {
        "CHAMPIONSHIP PODIUM CEREMONY".to_string()
    };
    let tp = Pos2::new(arena_rect.center().x, arena_rect.top() + 34.0);
    let font = FontId::proportional((28.0 * scale).clamp(18.0, 36.0));
    painter.text(Pos2::new(tp.x + 2.0, tp.y + 2.0), egui::Align2::CENTER_TOP, &title, font.clone(), Color32::from_rgb(18, 20, 28));
    painter.text(tp, egui::Align2::CENTER_TOP, title, font, Color32::from_rgb(255, 224, 92));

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

    if b.stuck_ice > 0.5 {
        let ice_col = Color32::from_rgba_unmultiplied(150, 228, 255, 210);
        let h_ice = (b.stuck_ice * 4.5).min(BENDER_H * 0.7);
        painter.rect_filled(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), ice_col);
        painter.rect_stroke(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), Stroke::new(1.2_f32, Color32::from_rgb(225, 248, 255)));
    }

    if b.cursor_dir != CursorDir::None {
        let cur_s = to_s(b.cursor_pos);
        let col = rgb(b.element.primary_rgb(), 235);
        // Magnetic attraction pulse ring when pulling/magnetizing element around cursor `O`!
        if b.cursor_dir == CursorDir::Pull {
            let pulse = 1.0 + (time_sec as f32 * 9.0).sin() * 0.16;
            painter.circle_stroke(
                cur_s,
                14.5 * scale * pulse,
                Stroke::new(1.6_f32, rgb(b.element.primary_rgb(), 125)),
            );
        }
        painter.circle_stroke(cur_s, 7.0 * scale, Stroke::new(2.2_f32, Color32::from_rgb(22, 26, 34)));
        painter.circle_stroke(cur_s, 5.8 * scale, Stroke::new(1.8_f32, col));

        let delta = b.cursor_pos - hand_tip;
        let dist = delta.len();
        if dist > 26.0 {
            let dir = delta.normalized();
            let perp = Vec2::new(-dir.y, dir.x);
            let sign = if b.cursor_dir == CursorDir::Push { 1.0 } else { -1.0 };
            let phase = (time_sec as f32 * 4.2).fract();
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
