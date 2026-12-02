use crate::sim::{
    Arena, BattleMode, Bender, CursorDir, Element, MapBiome, ParticleKind, Vec2, Weather, BEDROCK_Y, BENDER_H, BENDER_W, FLOOR_Y, MAX_DIG_DEPTH, STAGE_RIGHT,
    STAGE_LEFT, TERRAIN_COLS, TERRAIN_COL_W, WIND_CELL, WIND_COLS, WIND_ROWS, WORLD_H, WORLD_W,
};
use egui::{Color32, FontId, Painter, Pos2, Rect as EguiRect, Rounding, Shape, Stroke, Vec2 as EguiVec2};

/// High-res pixel-art metaball grid (240 x 135 cells of ~5.33 world px) for crisp 4-tier elemental rendering!
const META_W: usize = 240;
const META_H: usize = 135;
const META_CELL: f32 = WORLD_W / META_W as f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeOfDay {
    Day,
    Evening,
    Night,
}

impl TimeOfDay {
    pub fn label(self) -> &'static str {
        match self {
            TimeOfDay::Day => "Day",
            TimeOfDay::Evening => "Evening",
            TimeOfDay::Night => "Night",
        }
    }
}

fn draw_scenic_background(
    painter: &Painter,
    time_of_day: TimeOfDay,
    time_sec: f64,
    scale: f32,
    to_s: &impl Fn(Vec2) -> Pos2,
    rect_s: &impl Fn(f32, f32, f32, f32) -> EguiRect,
) {
    // 1. Multi-band atmospheric sky gradient tailored to Day / Evening / Night
    let sky_bands: [(f32, f32, Color32); 6] = match time_of_day {
        TimeOfDay::Day => [
            (0.0, 180.0, Color32::from_rgb(76, 126, 186)),
            (180.0, 180.0, Color32::from_rgb(106, 152, 206)),
            (360.0, 180.0, Color32::from_rgb(138, 178, 222)),
            (540.0, 180.0, Color32::from_rgb(168, 202, 232)),
            (720.0, 180.0, Color32::from_rgb(186, 212, 234)),
            (900.0, 180.0, Color32::from_rgb(132, 162, 192)),
        ],
        TimeOfDay::Evening => [
            (0.0, 180.0, Color32::from_rgb(38, 28, 72)),
            (180.0, 180.0, Color32::from_rgb(84, 42, 94)),
            (360.0, 180.0, Color32::from_rgb(154, 66, 88)),
            (540.0, 180.0, Color32::from_rgb(218, 108, 72)),
            (720.0, 180.0, Color32::from_rgb(244, 158, 86)),
            (900.0, 180.0, Color32::from_rgb(122, 74, 84)),
        ],
        TimeOfDay::Night => [
            (0.0, 180.0, Color32::from_rgb(8, 12, 28)),
            (180.0, 180.0, Color32::from_rgb(12, 18, 42)),
            (360.0, 180.0, Color32::from_rgb(18, 26, 56)),
            (540.0, 180.0, Color32::from_rgb(24, 34, 68)),
            (720.0, 180.0, Color32::from_rgb(28, 40, 76)),
            (900.0, 180.0, Color32::from_rgb(16, 22, 44)),
        ],
    };
    for (y0, h, col) in sky_bands {
        painter.rect_filled(rect_s(0.0, y0, WORLD_W, h + 1.5), Rounding::ZERO, col);
    }

    // 2. Celestial body: Bright Sun (Day), Low Sunset Sun (Evening), or Twinkling Stars + Crescent Moon (Night)
    match time_of_day {
        TimeOfDay::Day => {
            let sun_c = to_s(Vec2::new(1020.0, 185.0));
            painter.circle_filled(sun_c, 165.0 * scale, Color32::from_rgba_unmultiplied(255, 250, 226, 20));
            painter.circle_filled(sun_c, 98.0 * scale, Color32::from_rgba_unmultiplied(255, 252, 234, 44));
            painter.circle_filled(sun_c, 52.0 * scale, Color32::from_rgba_unmultiplied(255, 254, 244, 180));
        }
        TimeOfDay::Evening => {
            let sun_c = to_s(Vec2::new(980.0, 520.0));
            painter.circle_filled(sun_c, 260.0 * scale, Color32::from_rgba_unmultiplied(255, 138, 62, 28));
            painter.circle_filled(sun_c, 155.0 * scale, Color32::from_rgba_unmultiplied(255, 178, 84, 52));
            painter.circle_filled(sun_c, 86.0 * scale, Color32::from_rgba_unmultiplied(255, 220, 128, 195));
        }
        TimeOfDay::Night => {
            // 54 deterministic twinkling pixel stars
            for i in 0..54usize {
                let sx = ((i * 197 + 73) % 1880) as f32 + 20.0;
                let sy = ((i * 113 + 31) % 440) as f32 + 18.0;
                let tw = (time_sec as f32 * (1.8 + (i % 5) as f32 * 0.5) + i as f32).sin() * 0.5 + 0.5;
                let alpha = (90.0 + tw * 160.0) as u8;
                let sz = if i % 6 == 0 { 3.5 } else { 2.2 };
                painter.rect_filled(
                    rect_s(sx, sy, sz, sz),
                    Rounding::ZERO,
                    Color32::from_rgba_unmultiplied(226, 238, 255, alpha),
                );
            }
            let moon_c = to_s(Vec2::new(1420.0, 180.0));
            painter.circle_filled(moon_c, 128.0 * scale, Color32::from_rgba_unmultiplied(164, 196, 255, 20));
            painter.circle_filled(moon_c, 74.0 * scale, Color32::from_rgba_unmultiplied(206, 226, 255, 38));
            painter.circle_filled(moon_c, 40.0 * scale, Color32::from_rgb(236, 244, 255));
            // Crescent cutout
            painter.circle_filled(
                to_s(Vec2::new(1438.0, 168.0)),
                34.0 * scale,
                Color32::from_rgb(12, 18, 42),
            );
        }
    }

    // 3. Multi-layer drifting pixel clouds
    let (cloud_col, cloud_shadow) = match time_of_day {
        TimeOfDay::Day => (Color32::from_rgb(238, 244, 252), Color32::from_rgb(190, 208, 228)),
        TimeOfDay::Evening => (Color32::from_rgb(252, 184, 134), Color32::from_rgb(154, 84, 108)),
        TimeOfDay::Night => (Color32::from_rgba_unmultiplied(64, 82, 122, 130), Color32::from_rgba_unmultiplied(30, 42, 72, 140)),
    };
    for (cx, cy, cw, spd) in [
        (140.0, 110.0, 210.0, 5.2),
        (580.0, 175.0, 165.0, 3.4),
        (1060.0, 95.0, 235.0, 6.0),
        (1480.0, 215.0, 175.0, 4.1),
        (1780.0, 130.0, 150.0, 3.0),
    ] {
        let drift = ((time_sec as f32 * spd) % (WORLD_W + 320.0)) - 160.0;
        let x = (cx + drift * 0.25).rem_euclid(WORLD_W - 100.0);
        painter.rect_filled(rect_s(x, cy, cw, 22.0), Rounding::ZERO, cloud_col);
        painter.rect_filled(rect_s(x + 32.0, cy - 16.0, cw * 0.54, 16.0), Rounding::ZERO, cloud_col);
        painter.rect_filled(rect_s(x, cy + 22.0, cw, 7.0), Rounding::ZERO, cloud_shadow);
    }

    // 4. Three Layered Alpine Mountain Ranges + Snowy Peaks + Distant Temple Pagoda Silhouette
    let (far_col, snow_col, mid_col, near_col) = match time_of_day {
        TimeOfDay::Day => (
            Color32::from_rgb(118, 142, 172),
            Color32::from_rgb(242, 248, 255),
            Color32::from_rgb(88, 110, 138),
            Color32::from_rgb(64, 84, 108),
        ),
        TimeOfDay::Evening => (
            Color32::from_rgb(108, 62, 96),
            Color32::from_rgb(252, 206, 172),
            Color32::from_rgb(76, 44, 76),
            Color32::from_rgb(48, 30, 56),
        ),
        TimeOfDay::Night => (
            Color32::from_rgb(24, 34, 62),
            Color32::from_rgb(138, 162, 198),
            Color32::from_rgb(18, 26, 48),
            Color32::from_rgb(13, 19, 36),
        ),
    };

    let far_mtn = vec![
        to_s(Vec2::new(0.0, WORLD_H)),
        to_s(Vec2::new(0.0, 520.0)),
        to_s(Vec2::new(260.0, 350.0)),
        to_s(Vec2::new(540.0, 480.0)),
        to_s(Vec2::new(960.0, 220.0)),
        to_s(Vec2::new(1340.0, 465.0)),
        to_s(Vec2::new(1640.0, 330.0)),
        to_s(Vec2::new(WORLD_W, 470.0)),
        to_s(Vec2::new(WORLD_W, WORLD_H)),
    ];
    painter.add(Shape::convex_polygon(far_mtn, far_col, Stroke::NONE));

    // Snow caps on the 3 highest distant peaks
    for (px, py) in [(960.0f32, 220.0f32), (260.0, 350.0), (1640.0, 330.0)] {
        let cap = vec![
            to_s(Vec2::new(px, py)),
            to_s(Vec2::new(px - 46.0, py + 62.0)),
            to_s(Vec2::new(px - 16.0, py + 52.0)),
            to_s(Vec2::new(px + 8.0, py + 68.0)),
            to_s(Vec2::new(px + 48.0, py + 58.0)),
        ];
        painter.add(Shape::convex_polygon(cap, snow_col, Stroke::NONE));
    }

    let mid_mtn = vec![
        to_s(Vec2::new(0.0, WORLD_H)),
        to_s(Vec2::new(0.0, 650.0)),
        to_s(Vec2::new(380.0, 505.0)),
        to_s(Vec2::new(720.0, 665.0)),
        to_s(Vec2::new(1180.0, 520.0)),
        to_s(Vec2::new(1520.0, 625.0)),
        to_s(Vec2::new(WORLD_W, 560.0)),
        to_s(Vec2::new(WORLD_W, WORLD_H)),
    ];
    painter.add(Shape::convex_polygon(mid_mtn, mid_col, Stroke::NONE));

    // Distant Air-Temple Pagoda silhouette perched on the left ridge (x=380, y=505)
    let tx = 362.0;
    let ty = 468.0;
    painter.rect_filled(rect_s(tx + 8.0, ty + 14.0, 20.0, 26.0), Rounding::ZERO, near_col);
    painter.rect_filled(rect_s(tx, ty + 10.0, 36.0, 6.0), Rounding::ZERO, near_col);
    painter.rect_filled(rect_s(tx + 5.0, ty + 2.0, 26.0, 5.0), Rounding::ZERO, near_col);
    painter.rect_filled(rect_s(tx + 15.0, ty - 7.0, 6.0, 10.0), Rounding::ZERO, near_col);
    if time_of_day != TimeOfDay::Day {
        // Warm glowing temple lantern at Evening / Night!
        let lc = to_s(Vec2::new(tx + 18.0, ty + 24.0));
        painter.circle_filled(lc, 16.0 * scale, Color32::from_rgba_unmultiplied(255, 196, 86, 48));
        painter.rect_filled(rect_s(tx + 16.0, ty + 22.0, 4.0, 5.0), Rounding::ZERO, Color32::from_rgb(255, 224, 128));
    }

    let near_mtn = vec![
        to_s(Vec2::new(0.0, WORLD_H)),
        to_s(Vec2::new(0.0, 745.0)),
        to_s(Vec2::new(310.0, 650.0)),
        to_s(Vec2::new(660.0, 770.0)),
        to_s(Vec2::new(1040.0, 680.0)),
        to_s(Vec2::new(1460.0, 745.0)),
        to_s(Vec2::new(WORLD_W, 690.0)),
        to_s(Vec2::new(WORLD_W, WORLD_H)),
    ];
    painter.add(Shape::convex_polygon(near_mtn, near_col, Stroke::NONE));

    // Pine tree silhouettes along the lower ridges
    for px in [110.0, 155.0, 240.0, 285.0, 1680.0, 1745.0, 1815.0] {
        let base_y = 740.0;
        let tree = vec![
            to_s(Vec2::new(px, base_y - 46.0)),
            to_s(Vec2::new(px - 15.0, base_y)),
            to_s(Vec2::new(px + 15.0, base_y)),
        ];
        painter.add(Shape::convex_polygon(tree, near_col, Stroke::NONE));
    }
}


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
    time_of_day: TimeOfDay,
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

    // 1. Rich Multi-Layer Scenic Alpine Background (Day / Evening / Night)
    draw_scenic_background(painter, time_of_day, time_sec, scale, &to_s, &rect_s);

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

    // 3. Excavatable Grass-Topped Dirt Island Stage + INDESTRUCTIBLE BASALT BEDROCK LAYER!
    let (dirt_top_col, dirt_deep_col, brick_line_col, grass_hi, grass_lo, bedrock_col, bedrock_dark) = match time_of_day {
        TimeOfDay::Day => (
            Color32::from_rgb(118, 86, 58),
            Color32::from_rgb(92, 66, 46),
            Color32::from_rgb(68, 48, 32),
            Color32::from_rgb(94, 178, 62),
            Color32::from_rgb(62, 126, 42),
            Color32::from_rgb(44, 50, 62),
            Color32::from_rgb(28, 32, 42),
        ),
        TimeOfDay::Evening => (
            Color32::from_rgb(104, 68, 52),
            Color32::from_rgb(78, 52, 42),
            Color32::from_rgb(54, 34, 28),
            Color32::from_rgb(112, 134, 52),
            Color32::from_rgb(72, 92, 38),
            Color32::from_rgb(40, 38, 52),
            Color32::from_rgb(24, 24, 36),
        ),
        TimeOfDay::Night => (
            Color32::from_rgb(52, 44, 48),
            Color32::from_rgb(38, 34, 42),
            Color32::from_rgb(24, 22, 30),
            Color32::from_rgb(42, 86, 54),
            Color32::from_rgb(28, 58, 38),
            Color32::from_rgb(22, 26, 38),
            Color32::from_rgb(14, 17, 26),
        ),
    };

    for col in 0..TERRAIN_COLS {
        let depth = arena.terrain_depth[col].min(MAX_DIG_DEPTH);
        let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
        let top_y = FLOOR_Y + depth;

        // Excavatable soil down to BEDROCK_Y
        let soil_h = (BEDROCK_Y - top_y).max(0.0);
        if soil_h > 0.5 {
            painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.6, soil_h), Rounding::ZERO, dirt_top_col);
            if soil_h > 64.0 {
                painter.rect_filled(
                    rect_s(x, top_y + 64.0, TERRAIN_COL_W + 0.6, soil_h - 64.0),
                    Rounding::ZERO,
                    dirt_deep_col,
                );
            }
            let tile_h = 28.0;
            let mut ty = top_y + 14.0;
            let mut row_i = 0;
            while ty < BEDROCK_Y {
                painter.line_segment(
                    [to_s(Vec2::new(x, ty)), to_s(Vec2::new(x + TERRAIN_COL_W, ty))],
                    Stroke::new(1.2_f32, brick_line_col),
                );
                let vx = x + if (col + row_i) % 2 == 0 { TERRAIN_COL_W * 0.5 } else { TERRAIN_COL_W * 0.25 };
                painter.line_segment(
                    [to_s(Vec2::new(vx, ty)), to_s(Vec2::new(vx, (ty + tile_h).min(BEDROCK_Y)))],
                    Stroke::new(1.2_f32, brick_line_col),
                );
                ty += tile_h;
                row_i += 1;
            }
        }

        // Indestructible Basalt Bedrock Layer (BEDROCK_Y .. WORLD_H) — Earthbender CANNOT dig through this!
        let bed_h = WORLD_H - BEDROCK_Y;
        painter.rect_filled(rect_s(x, BEDROCK_Y, TERRAIN_COL_W + 0.6, bed_h), Rounding::ZERO, bedrock_col);
        painter.rect_filled(rect_s(x, BEDROCK_Y + 42.0, TERRAIN_COL_W + 0.6, (bed_h - 42.0).max(0.0)), Rounding::ZERO, bedrock_dark);
        // Metallic slate cap line showing bedrock boundary
        painter.rect_filled(rect_s(x, BEDROCK_Y, TERRAIN_COL_W + 0.6, 5.0), Rounding::ZERO, Color32::from_rgb(84, 96, 118));
        // Heavy basalt blocks + subtle mineral flecks
        for r_i in 0..4usize {
            let by = BEDROCK_Y + 5.0 + r_i as f32 * 30.0;
            painter.line_segment(
                [to_s(Vec2::new(x, by)), to_s(Vec2::new(x + TERRAIN_COL_W, by))],
                Stroke::new(1.4_f32, Color32::from_rgb(18, 20, 28)),
            );
            let bvx = x + if (col + r_i) % 2 == 0 { TERRAIN_COL_W * 0.6 } else { TERRAIN_COL_W * 0.3 };
            painter.line_segment(
                [to_s(Vec2::new(bvx, by)), to_s(Vec2::new(bvx, (by + 30.0).min(WORLD_H)))],
                Stroke::new(1.4_f32, Color32::from_rgb(18, 20, 28)),
            );
        }
        if col % 3 == 0 {
            painter.rect_filled(rect_s(x + 12.0, BEDROCK_Y + 18.0, 5.0, 4.0), Rounding::ZERO, Color32::from_rgb(76, 118, 146));
        }

        // Lush grass + Scorched (charred by Fire) / Frosted (iced by Water/Snow) overlay!
        if depth < 5.0 {
            let sc = arena.surface_scorch[col].clamp(0.0, 1.0);
            let fr = arena.surface_frost[col].clamp(0.0, 1.0);
            let wt = arena.surface_wet[col].clamp(0.0, 1.0);
            let g_col = if fr > 0.25 {
                Color32::from_rgb(
                    lerp_u8(grass_hi.r(), 210, fr),
                    lerp_u8(grass_hi.g(), 242, fr),
                    lerp_u8(grass_hi.b(), 255, fr),
                )
            } else if sc > 0.15 {
                Color32::from_rgb(
                    lerp_u8(grass_hi.r(), 46, sc),
                    lerp_u8(grass_hi.g(), 32, sc),
                    lerp_u8(grass_hi.b(), 28, sc),
                )
            } else if wt > 0.20 {
                Color32::from_rgb(
                    lerp_u8(grass_hi.r(), 42, wt * 0.78),
                    lerp_u8(grass_hi.g(), 124, wt * 0.78),
                    lerp_u8(grass_hi.b(), 196, wt * 0.78),
                )
            } else {
                grass_hi
            };
            painter.rect_filled(rect_s(x, top_y, TERRAIN_COL_W + 0.6, 10.0), Rounding::ZERO, g_col);
            painter.rect_filled(rect_s(x, top_y + 10.0, TERRAIN_COL_W + 0.6, 4.5), Rounding::ZERO, grass_lo);
            if sc > 0.45 {
                // Glowing ember flecks on charred earth
                painter.rect_filled(rect_s(x + 12.0, top_y + 2.0, 6.0, 3.0), Rounding::ZERO, Color32::from_rgb(255, 118, 32));
            }
            painter.rect_filled(rect_s(x + 7.0, top_y - 4.0, 4.0, 4.0), Rounding::ZERO, grass_hi);
            painter.rect_filled(rect_s(x + 25.0, top_y - 3.0, 4.0, 3.0), Rounding::ZERO, grass_hi);
            if col % 5 == 2 && time_of_day != TimeOfDay::Night {
                painter.rect_filled(rect_s(x + 17.0, top_y - 5.0, 3.5, 3.5), Rounding::ZERO, Color32::from_rgb(248, 220, 96));
            }
        }

        let left_open = col == 0 || arena.terrain_depth[col - 1] > depth + 10.0;
        let right_open = col + 1 == TERRAIN_COLS || arena.terrain_depth[col + 1] > depth + 10.0;
        if left_open {
            painter.line_segment(
                [to_s(Vec2::new(x, top_y)), to_s(Vec2::new(x, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(30, 24, 22)),
            );
        }
        if right_open {
            painter.line_segment(
                [to_s(Vec2::new(x + TERRAIN_COL_W, top_y)), to_s(Vec2::new(x + TERRAIN_COL_W, WORLD_H))],
                Stroke::new(2.0_f32, Color32::from_rgb(30, 24, 22)),
            );
        }
    }

    // 3b. Air Temple Floating Stone Platforms
    for plat in &arena.platforms {
        let pr = rect_s(plat.x, plat.y, plat.w, plat.h);
        painter.rect_filled(pr, Rounding::same(3.0), Color32::from_rgb(132, 144, 162));
        painter.rect_filled(rect_s(plat.x, plat.y, plat.w, 5.0), Rounding::ZERO, Color32::from_rgb(232, 198, 102));
        painter.rect_stroke(pr, Rounding::same(3.0), Stroke::new(2.0_f32, Color32::from_rgb(44, 52, 68)));
    }

    // 3c. Volcanic Crater Glowing Lava Sea at Bottom Ledges!
    if arena.biome == MapBiome::VolcanicCrater {
        let lava_y = FLOOR_Y + 105.0;
        let pulse = (time_sec as f32 * 4.5).sin() * 0.5 + 0.5;
        for (lx, lw) in [(0.0f32, STAGE_LEFT), (STAGE_RIGHT, WORLD_W - STAGE_RIGHT)] {
            painter.rect_filled(rect_s(lx, lava_y, lw, WORLD_H - lava_y), Rounding::ZERO, Color32::from_rgb(205, 52, 16));
            painter.rect_filled(rect_s(lx, lava_y, lw, 12.0), Rounding::ZERO, Color32::from_rgb(255, (150.0 + pulse * 65.0) as u8, 36));
            painter.circle_filled(
                to_s(Vec2::new(lx + lw * 0.5, lava_y)),
                140.0 * scale,
                Color32::from_rgba_unmultiplied(255, 108, 24, 34),
            );
            // Rising glowing volcanic lava embers!
            for e_i in 0..5usize {
                let ex = lx + ((e_i as f32 * 43.0 + time_sec as f32 * 18.0) % lw.max(10.0));
                let ey = lava_y - ((time_sec as f32 * (38.0 + e_i as f32 * 9.0) + e_i as f32 * 27.0) % 130.0);
                painter.rect_filled(rect_s(ex, ey, 4.0, 4.0), Rounding::ZERO, Color32::from_rgb(255, 210, 68));
            }
        }
    }

    // 3d. Air Temple drifting under-island sky clouds + King of the Hill golden capture zone!
    if arena.biome == MapBiome::AirTemple {
        for c_i in 0..4usize {
            let cx = ((c_i as f32 * 480.0 + time_sec as f32 * 26.0) % (WORLD_W + 200.0)) - 100.0;
            let cy = 945.0 + (c_i % 2) as f32 * 48.0;
            painter.rect_filled(rect_s(cx, cy, 210.0, 20.0), Rounding::same(6.0), Color32::from_rgba_unmultiplied(232, 242, 255, 72));
        }
    }
    if arena.battle_mode == BattleMode::KingOfTheHill {
        let pulse = (time_sec as f32 * 3.5).sin() * 0.5 + 0.5;
        let kz = rect_s(780.0, FLOOR_Y - 190.0, 360.0, 190.0);
        painter.rect_filled(kz, Rounding::ZERO, Color32::from_rgba_unmultiplied(250, 204, 21, (14.0 + pulse * 14.0) as u8));
        painter.rect_filled(rect_s(780.0, FLOOR_Y - 5.0, 360.0, 5.0), Rounding::ZERO, Color32::from_rgb(250, 204, 21));
        painter.text(
            to_s(Vec2::new(960.0, FLOOR_Y - 198.0)),
            egui::Align2::CENTER_BOTTOM,
            "KING OF THE HILL (+CHI)",
            FontId::proportional((13.0 * scale).clamp(10.0, 16.0)),
            Color32::from_rgba_unmultiplied(255, 224, 96, 195),
        );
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
                if p.shield_orbit > 0.0 {
                    // Continuous swirling wind ring: splat main node + tangent arc segments so ring NEVER breaks into dots!
                    let center = arena.benders[p.owner].pos;
                    let orbit_r = 45.0;
                    for d_ang in [-0.26f32, -0.13, 0.0, 0.13, 0.26] {
                        let a = p.orbit_angle + d_ang;
                        let pt = center + Vec2::new(a.cos() * orbit_r, a.sin() * orbit_r);
                        splat_field(&mut f_air, pt, 24.0, 0.62);
                    }
                } else {
                    // Cohesive gas cloud + velocity-stretched wind ribbon trail!
                    let r = (p.radius * 2.55).clamp(24.0, 38.0);
                    splat_field(&mut f_air, p.pos, r, 0.92);
                    let spd = p.vel.len();
                    if spd > 120.0 {
                        let back = p.vel * (-1.0 / spd);
                        splat_field(&mut f_air, p.pos + back * 14.0, r * 0.82, 0.65);
                        splat_field(&mut f_air, p.pos + back * 28.0, r * 0.65, 0.42);
                    }
                }
            }
            ParticleKind::Steam => {
                has_steam = true;
                splat_field(&mut f_steam, p.pos, 19.0, 0.82);
            }
            ParticleKind::EarthShard | ParticleKind::Mud => {} // Drawn as crisp boulders / mud blobs below!
        }
    }

    // Splat 6-arm Air Vortex (or blazing FIRE TORNADO!) tentacles into the metaball grids!
    for v in &arena.vortices {
        has_air = true;
        if v.on_fire {
            has_fire = true;
        }
        let spin = time_sec as f32 * if v.pull { -6.5 } else { 6.5 };
        for arm in 0..6 {
            let base_a = spin + arm as f32 * (std::f32::consts::TAU / 6.0);
            for seg in 1..=6 {
                let frac = seg as f32 / 6.0;
                let a = base_a + frac * 1.15 * if v.pull { 1.0 } else { -1.0 };
                let r = v.radius * frac;
                let pt = v.pos + Vec2::new(a.cos() * r, a.sin() * r);
                if v.on_fire {
                    splat_field(&mut f_fire, pt, 18.0, 1.05);
                } else {
                    splat_field(&mut f_air, pt, 17.0, 0.85);
                }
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

    // 4.2 DYNAMIC LIGHTING PASS (Fire, BlueFire, Molten Lava, Lightning & Avatar glow — dramatic at Evening/Night!)
    let light_boost = match time_of_day {
        TimeOfDay::Day => 0.35f32,
        TimeOfDay::Evening => 0.72f32,
        TimeOfDay::Night => 1.15f32,
    };
    for (idx, p) in arena.particles.iter().enumerate() {
        if idx % 2 != 0 && arena.particles.len() > 80 {
            continue;
        }
        match p.kind {
            ParticleKind::Fire => {
                let c = to_s(p.pos);
                painter.circle_filled(c, 58.0 * scale, Color32::from_rgba_unmultiplied(255, 118, 28, (30.0 * light_boost) as u8));
                painter.circle_filled(c, 28.0 * scale, Color32::from_rgba_unmultiplied(255, 186, 62, (42.0 * light_boost) as u8));
            }
            ParticleKind::BlueFire => {
                let c = to_s(p.pos);
                painter.circle_filled(c, 64.0 * scale, Color32::from_rgba_unmultiplied(44, 178, 255, (34.0 * light_boost) as u8));
                painter.circle_filled(c, 30.0 * scale, Color32::from_rgba_unmultiplied(142, 232, 255, (48.0 * light_boost) as u8));
            }
            ParticleKind::EarthShard if p.temp > 220.0 => {
                let c = to_s(p.pos);
                painter.circle_filled(c, 42.0 * scale, Color32::from_rgba_unmultiplied(255, 96, 24, (36.0 * light_boost) as u8));
            }
            _ => {}
        }
    }
    for blk in &arena.blocks {
        if blk.heat > 0.35 {
            let c = to_s(blk.pos);
            let a = (blk.heat.clamp(0.0, 1.0) * 48.0 * light_boost) as u8;
            painter.circle_filled(c, (blk.w.max(blk.h) * 1.4) * scale, Color32::from_rgba_unmultiplied(255, 112, 24, a));
        }
    }
    for bolt in &arena.bolts {
        for pt in bolt.points.iter().step_by(2) {
            painter.circle_filled(
                to_s(*pt),
                82.0 * scale,
                Color32::from_rgba_unmultiplied(255, 238, 120, (46.0 * light_boost) as u8),
            );
        }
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
            let (s_fill, s_stroke, s_hi) = if p.temp > 220.0 {
                (Color32::from_rgb(245, 96, 24), Color32::from_rgb(120, 26, 14), Color32::from_rgb(255, 214, 72))
            } else {
                (Color32::from_rgb(138, 100, 68), Color32::from_rgb(56, 38, 26), Color32::from_rgb(174, 134, 96))
            };
            painter.rect_filled(rect, Rounding::same(1.5), s_fill);
            painter.rect_stroke(rect, Rounding::same(1.5), Stroke::new(1.6_f32, s_stroke));
            painter.rect_filled(
                EguiRect::from_min_size(rect.min + EguiVec2::splat(1.5), EguiVec2::splat((r * 0.65).max(2.0))),
                Rounding::ZERO,
                s_hi,
            );
        } else if p.kind == ParticleKind::Mud {
            let r = p.radius * scale;
            let c = to_s(p.pos);
            painter.circle_filled(c, r * 1.15, Color32::from_rgb(92, 64, 38));
            painter.circle_stroke(c, r * 1.15, Stroke::new(1.2_f32, Color32::from_rgb(52, 34, 20)));
        }
    }

    // 5. True Rotated Rigid-Body Earth Blocks (beveled shading, damage cracks, molten glow!)
    for blk in &arena.blocks {
        let h_t = blk.heat.clamp(0.0, 1.0);
        let (fill, hi, border) = if blk.is_obsidian {
            (
                Color32::from_rgb(36, 26, 56),
                Color32::from_rgb(138, 92, 224),
                Color32::from_rgb(16, 10, 26),
            )
        } else if blk.is_ice {
            (
                Color32::from_rgba_unmultiplied(154, 228, 255, 215),
                Color32::from_rgb(240, 252, 255),
                Color32::from_rgb(76, 172, 228),
            )
        } else {
            (
                Color32::from_rgb(lerp_u8(136, 255, h_t), lerp_u8(98, 108, h_t), lerp_u8(68, 22, h_t)),
                Color32::from_rgb(lerp_u8(168, 255, h_t), lerp_u8(128, 174, h_t), lerp_u8(92, 54, h_t)),
                Color32::from_rgb(lerp_u8(58, 230, h_t), lerp_u8(38, 72, h_t), lerp_u8(24, 18, h_t)),
            )
        };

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

    // 6b. Solar Beams (Plasma Lasers), Fire Mines & Mist / Sandstorm Clouds
    for sb in &arena.solar_beams {
        let p0 = to_s(sb.start);
        let p1 = to_s(sb.end);
        painter.line_segment([p0, p1], Stroke::new(14.0_f32 * scale, Color32::from_rgba_unmultiplied(44, 186, 255, 95)));
        painter.line_segment([p0, p1], Stroke::new(6.5_f32 * scale, Color32::from_rgb(138, 236, 255)));
        painter.line_segment([p0, p1], Stroke::new(2.5_f32 * scale, Color32::WHITE));
    }
    for mine in &arena.fire_mines {
        let pulse = (time_sec as f32 * 10.0).sin() * 0.5 + 0.5;
        let c = to_s(mine.pos);
        painter.circle_stroke(c, (24.0 + pulse * 8.0) * scale, Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(255, 118, 36, 110)));
        painter.circle_filled(c, 18.0 * scale, Color32::from_rgba_unmultiplied(255, 96, 24, 52));
        painter.circle_filled(c, 7.5 * scale, Color32::from_rgb(255, 168, 42));
        painter.circle_filled(c, 3.8 * scale, Color32::from_rgb(255, 248, 196));
    }
    for sc in &arena.storm_clouds {
        let c = to_s(sc.pos);
        let r = sc.radius * scale;
        let pulse = 1.0 + (time_sec as f32 * 8.0).sin() * 0.06;
        painter.circle_filled(c, r * pulse, Color32::from_rgba_unmultiplied(36, 48, 76, 155));
        painter.circle_filled(Pos2::new(c.x - r * 0.42, c.y + r * 0.10), r * 0.65, Color32::from_rgba_unmultiplied(28, 38, 62, 165));
        painter.circle_filled(Pos2::new(c.x + r * 0.42, c.y + r * 0.08), r * 0.62, Color32::from_rgba_unmultiplied(28, 38, 62, 165));
        painter.circle_stroke(c, r * 0.92, Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(150, 224, 255, 160)));
    }
    for mc in &arena.mist_clouds {
        let c = to_s(mc.pos);
        let alpha = (mc.ttl.min(1.0) * 72.0) as u8;
        painter.circle_filled(c, mc.radius * scale, Color32::from_rgba_unmultiplied(206, 222, 236, alpha));
        painter.circle_filled(
            to_s(mc.pos + Vec2::new(mc.radius * 0.25, -mc.radius * 0.15)),
            mc.radius * 0.72 * scale,
            Color32::from_rgba_unmultiplied(226, 238, 248, alpha),
        );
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

    // 9b. Dynamic Weather Visual Overlay (Rain, Snow, Storm)
    match arena.weather {
        Weather::Rain | Weather::Storm => {
            let count = if arena.weather == Weather::Storm { 95 } else { 55 };
            let slant = if arena.weather == Weather::Storm { 14.0 } else { 5.0 };
            for i in 0..count {
                let rx = (i as f32 * 97.3 + time_sec as f32 * (260.0 + slant * 25.0)) % WORLD_W;
                let ry = (i as f32 * 131.7 + time_sec as f32 * 820.0) % WORLD_H;
                painter.line_segment(
                    [to_s(Vec2::new(rx, ry)), to_s(Vec2::new(rx + slant, ry + 20.0))],
                    Stroke::new(1.3_f32, Color32::from_rgba_unmultiplied(178, 216, 255, 115)),
                );
            }
        }
        Weather::Snow => {
            for i in 0..65 {
                let sx = (i as f32 * 113.1 + (time_sec as f32 * 45.0) + (time_sec as f32 * 2.0 + i as f32).sin() * 22.0).rem_euclid(WORLD_W);
                let sy = (i as f32 * 89.7 + time_sec as f32 * 110.0) % WORLD_H;
                painter.rect_filled(
                    rect_s(sx, sy, 4.0, 4.0),
                    Rounding::ZERO,
                    Color32::from_rgba_unmultiplied(240, 248, 255, 195),
                );
            }
        }
        Weather::Clear => {}
    }

    // 10. Top-Right HUD Overlay
    let hud_pos = Pos2::new(arena_rect.right() - 16.0, arena_rect.top() + 14.0);
    let score_text = match arena.battle_mode {
        BattleMode::Team2v2 => format!("2v2 TEAM BATTLE  |  {}  |  {:.1}h", arena.biome.label(), sim_hours),
        BattleMode::FreeForAll4 => format!("4-ELEMENT FREE-FOR-ALL  |  {}  |  {:.1}h", arena.biome.label(), sim_hours),
        BattleMode::Boss3v1 => format!("BOSS FIGHT 3v1 (vs 240 HP Aaizen)  |  {}", arena.biome.label()),
        BattleMode::KingOfTheHill => format!("KING OF THE HILL  |  {} vs {}  {} - {}", arena.benders[0].element.bender_name(), arena.benders[1].element.bender_name(), score_p1, score_p2),
        BattleMode::Sandbox => format!("SANDBOX TRAINING ROOM  |  {}", arena.biome.label()),
        BattleMode::Duel1v1 => format!(
            "{} vs {}   {} - {}   |   {:.1}h Training",
            arena.benders[0].element.bender_name(),
            arena.benders[1].element.bender_name(),
            score_p1,
            score_p2,
            sim_hours
        ),
    };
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
    time_of_day: TimeOfDay,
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

    draw_scenic_background(painter, time_of_day, time_sec, scale, &to_s, &rect_s);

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
        (680.0f32, 140.0f32, 170.0f32, "2", Color32::from_rgb(168, 178, 194), Color32::from_rgb(220, 228, 240)),
        (875.0f32, 210.0f32, 170.0f32, "1", Color32::from_rgb(214, 164, 42), Color32::from_rgb(255, 220, 96)),
        (1070.0f32, 100.0f32, 170.0f32, "3", Color32::from_rgb(174, 108, 60), Color32::from_rgb(218, 152, 98)),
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

    // ALWAYS draw Left-Hand arm + distinct Diamond Left Cursor ('L') + Dual-Cast resonance ring!
    let left_base = Vec2::new(b.pos.x - b.facing * (BENDER_W * 0.42), b.pos.y + 3.0);
    let left_dir = (b.cursor2_pos - left_base).normalized();
    let left_tip = left_base + left_dir * 12.5;
    painter.line_segment([to_s(left_base), to_s(left_tip)], Stroke::new(3.2_f32, skin_col));
    if b.cursor_dir != CursorDir::None && b.cursor2_dir != CursorDir::None {
        let pulse = 1.0 + (time_sec as f32 * 10.0).sin() * 0.08;
        painter.circle_stroke(
            to_s(b.pos),
            33.0 * scale * pulse,
            Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(180, 240, 255, 110)),
        );
    }
    if b.cursor2_dir != CursorDir::None {
        let cur2_s = to_s(b.cursor2_pos);
        let pwr2 = b.cursor2_power.clamp(0.6, 1.8);
        let is_od2 = pwr2 > 1.3;
        let l_col = Color32::from_rgba_unmultiplied(216, 132, 255, 240); // Distinct vivid magenta-cyan for Left Hand!
        if b.cursor2_dir == CursorDir::Pull || is_od2 {
            let pulse = 1.0 + (time_sec as f32 * 9.0).sin() * 0.15;
            let ring_col = if is_od2 {
                Color32::from_rgba_unmultiplied(255, 220, 86, 175)
            } else {
                Color32::from_rgba_unmultiplied(216, 132, 255, 145)
            };
            painter.circle_stroke(cur2_s, (12.5 * pwr2) * scale * pulse, Stroke::new(1.7_f32, ring_col));
        }
        // Diamond crosshair for Left Cursor so it never visually blends into the circular Right Cursor!
        let dr = (7.2 * pwr2.sqrt()) * scale;
        let diamond = vec![
            Pos2::new(cur2_s.x, cur2_s.y - dr),
            Pos2::new(cur2_s.x + dr, cur2_s.y),
            Pos2::new(cur2_s.x, cur2_s.y + dr),
            Pos2::new(cur2_s.x - dr, cur2_s.y),
        ];
        painter.add(Shape::closed_line(diamond, Stroke::new(2.0_f32, l_col)));
        painter.text(
            Pos2::new(cur2_s.x, cur2_s.y - dr - 7.0 * scale),
            egui::Align2::CENTER_CENTER,
            "L",
            FontId::proportional((9.5 * scale).max(8.0)),
            l_col,
        );
        let delta2 = b.cursor2_pos - left_tip;
        if delta2.len() > 26.0 {
            let d2 = delta2.normalized();
            let perp2 = Vec2::new(-d2.y, d2.x);
            let sign2 = if b.cursor2_dir == CursorDir::Push { 1.0 } else { -1.0 };
            let phase2 = (time_sec as f32 * 4.2 + 0.5).fract();
            for k in 0..3 {
                let frac = ((k as f32 + phase2 * sign2).rem_euclid(3.0) + 0.45) / 3.6;
                let c = left_tip + delta2 * frac;
                let tip = c + d2 * (5.2 * sign2);
                let w1 = c - d2 * (3.8 * sign2) + perp2 * 4.8;
                let w2 = c - d2 * (3.8 * sign2) - perp2 * 4.8;
                painter.line_segment([to_s(w1), to_s(tip)], Stroke::new(1.8_f32, l_col));
                painter.line_segment([to_s(w2), to_s(tip)], Stroke::new(1.8_f32, l_col));
            }
        }
    }

    if b.stuck_ice > 0.5 {
        let ice_col = Color32::from_rgba_unmultiplied(150, 228, 255, 210);
        let h_ice = (b.stuck_ice * 4.5).min(BENDER_H * 0.7);
        painter.rect_filled(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), ice_col);
        painter.rect_stroke(rect_s(x - 3.0, y + BENDER_H - h_ice, BENDER_W + 6.0, h_ice), Rounding::same(2.0), Stroke::new(1.2_f32, Color32::from_rgb(225, 248, 255)));
    }
    if b.scooter_timer > 0.05 {
        let sc = to_s(Vec2::new(b.pos.x, b.foot_y() + 2.0));
        let spin = (time_sec as f32 * 16.0).sin() * 3.0;
        painter.circle_filled(sc, (17.0 + spin * 0.4) * scale, Color32::from_rgba_unmultiplied(210, 240, 255, 145));
        painter.circle_stroke(sc, 17.0 * scale, Stroke::new(2.2_f32, Color32::from_rgb(242, 252, 255)));
    }
    if b.dash_iframes > 0.02 {
        let dc = to_s(b.pos);
        painter.circle_stroke(dc, 34.0 * scale, Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(255, 224, 120, 170)));
    }
    if b.crystal_armor > 0.05 {
        let cr = rect_s(x - 4.0, y - 4.0, BENDER_W + 8.0, BENDER_H + 8.0);
        painter.rect_filled(cr, Rounding::same(3.0), Color32::from_rgba_unmultiplied(110, 236, 180, 48));
        painter.rect_stroke(cr, Rounding::same(3.0), Stroke::new(2.2_f32, Color32::from_rgb(138, 255, 206)));
    }
    if b.stuck_mud > 0.3 {
        let h_mud = (b.stuck_mud * 5.0).min(BENDER_H * 0.55);
        painter.rect_filled(rect_s(x - 2.0, y + BENDER_H - h_mud, BENDER_W + 4.0, h_mud), Rounding::same(2.0), Color32::from_rgba_unmultiplied(92, 64, 38, 215));
    }
    if b.wet_timer > 0.1 {
        let wc = to_s(b.pos);
        painter.circle_stroke(wc, 26.0 * scale, Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(72, 196, 255, 130)));
        for k in 0..3 {
            let dx = x + 5.0 + k as f32 * 9.0;
            let dy = y + 8.0 + ((time_sec as f32 * 14.0 + k as f32 * 1.9).sin().abs() * 28.0);
            painter.rect_filled(rect_s(dx, dy, 3.2, 4.5), Rounding::same(1.5), Color32::from_rgba_unmultiplied(96, 212, 255, 210));
        }
    }
    if b.burn_timer > 0.05 {
        let flicker = (time_sec as f32 * 16.0).sin() * 0.5 + 0.5;
        let c = to_s(b.pos);
        painter.circle_filled(c, (34.0 + flicker * 8.0) * scale, Color32::from_rgba_unmultiplied(255, 118, 24, 52));
        for k in 0..3 {
            let ex = x + 4.0 + k as f32 * 10.0;
            let ey = y + 4.0 - ((time_sec as f32 * 22.0 + k as f32 * 2.1).sin().abs() * 12.0);
            painter.rect_filled(rect_s(ex, ey, 4.5, 4.5), Rounding::ZERO, Color32::from_rgb(255, 192, 48));
        }
    }

    if b.cursor_dir != CursorDir::None {
        let cur_s = to_s(b.cursor_pos);
        let col = rgb(b.element.primary_rgb(), 235);
        let pwr = b.cursor_power.clamp(0.6, 1.8);
        let is_overdrive = pwr > 1.3;
        if b.cursor_dir == CursorDir::Pull || is_overdrive {
            let pulse = 1.0 + (time_sec as f32 * 9.0).sin() * 0.16;
            let ring_col = if is_overdrive {
                Color32::from_rgba_unmultiplied(255, 220, 86, 170)
            } else {
                rgb(b.element.primary_rgb(), 130)
            };
            painter.circle_stroke(cur_s, (13.0 * pwr) * scale * pulse, Stroke::new(1.8_f32, ring_col));
        }
        painter.circle_stroke(cur_s, (6.5 * pwr.sqrt()) * scale, Stroke::new(2.2_f32, Color32::from_rgb(22, 26, 34)));
        painter.circle_stroke(cur_s, (5.4 * pwr.sqrt()) * scale, Stroke::new(1.8_f32, col));
        painter.text(
            Pos2::new(cur_s.x, cur_s.y - (8.5 * pwr.sqrt()) * scale - 5.0 * scale),
            egui::Align2::CENTER_CENTER,
            "R",
            FontId::proportional((9.5 * scale).max(8.0)),
            col,
        );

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
