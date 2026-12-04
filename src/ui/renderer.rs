use crate::sim::{
    Arena, BattleMode, Bender, CursorDir, Element, MapBiome, ParticleKind, Vec2, Weather, BEDROCK_Y, BENDER_H, BENDER_W, FLOOR_Y, MAX_DIG_DEPTH, STAGE_RIGHT,
    STAGE_LEFT, TERRAIN_COLS, TERRAIN_COL_W, WORLD_H, WORLD_W,
};
use egui::epaint::{Vertex, WHITE_UV};
use egui::{Color32, FontId, Mesh, Painter, Pos2, Rect as EguiRect, Rounding, Shape, Stroke, Vec2 as EguiVec2};
use std::cell::RefCell;

/// High-res pixel-art metaball grid (240 x 135 cells of ~8 world px) for crisp 4-tier elemental rendering!
const META_W: usize = 240;
const META_H: usize = 135;
const META_CELL: f32 = WORLD_W / META_W as f32;
const META_CELLS: usize = META_W * META_H;

struct MetaLayer {
    grid: Vec<f32>,
    x_min: usize,
    x_max: usize,
    y_min: usize,
    y_max: usize,
    dirty: bool,
}

impl MetaLayer {
    fn new() -> Self {
        Self {
            grid: vec![0.0f32; META_CELLS],
            x_min: META_W,
            x_max: 0,
            y_min: META_H,
            y_max: 0,
            dirty: false,
        }
    }

    fn prepare(&mut self) {
        if self.dirty {
            if self.y_min <= self.y_max && self.y_max < META_H {
                let start = self.y_min * META_W;
                let end = (self.y_max + 1) * META_W;
                self.grid[start..end].fill(0.0);
            } else {
                self.grid.fill(0.0);
            }
            self.x_min = META_W;
            self.x_max = 0;
            self.y_min = META_H;
            self.y_max = 0;
            self.dirty = false;
        }
    }
}

struct BgCache {
    key: (TimeOfDay, u32, u32, u32, u32),
    sky_mesh: Mesh,
    mtn_mesh: Mesh,
}

struct BedrockCache {
    key: (TimeOfDay, u32, u32, u32),
    mesh: Mesh,
}

struct SoilCache {
    key: (TimeOfDay, u32, u32, u32),
    depth: [f32; TERRAIN_COLS],
    scorch: [f32; TERRAIN_COLS],
    frost: [f32; TERRAIN_COLS],
    wet: [f32; TERRAIN_COLS],
    glow: [f32; TERRAIN_COLS],
    mesh: Mesh,
}

struct RenderScratch {
    layers: [MetaLayer; 6], // 0:water, 1:ice, 2:fire, 3:bfire, 4:air, 5:steam
    pts: Vec<Pos2>,
    bg_cache: Option<BgCache>,
    bedrock_cache: Option<BedrockCache>,
    soil_cache: Option<SoilCache>,
}

impl RenderScratch {
    fn new() -> Self {
        Self {
            layers: std::array::from_fn(|_| MetaLayer::new()),
            pts: Vec::with_capacity(32),
            bg_cache: None,
            bedrock_cache: None,
            soil_cache: None,
        }
    }

    fn prepare(&mut self) {
        for layer in &mut self.layers {
            layer.prepare();
        }
    }
}

thread_local! {
    static RENDER_SCRATCH: RefCell<RenderScratch> = RefCell::new(RenderScratch::new());
}

#[inline]
fn alloc_mesh(vert_cap: usize, idx_cap: usize) -> Mesh {
    Mesh {
        vertices: Vec::with_capacity(vert_cap),
        indices: Vec::with_capacity(idx_cap),
        ..Default::default()
    }
}

const DISC12: [(f32, f32); 12] = [
    (1.0000000, 0.0000000),
    (0.8660254, 0.5000000),
    (0.5000000, 0.8660254),
    (0.0000000, 1.0000000),
    (-0.5000000, 0.8660254),
    (-0.8660254, 0.5000000),
    (-1.0000000, 0.0000000),
    (-0.8660254, -0.5000000),
    (-0.5000000, -0.8660254),
    (0.0000000, -1.0000000),
    (0.5000000, -0.8660254),
    (0.8660254, -0.5000000),
];

#[inline(always)]
fn mesh_disc(mesh: &mut Mesh, c: Pos2, r: f32, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: c, uv: WHITE_UV, color });
    for &(dx, dy) in &DISC12 {
        mesh.vertices.push(Vertex {
            pos: Pos2::new(c.x + dx * r, c.y + dy * r),
            uv: WHITE_UV,
            color,
        });
    }
    for k in 0..12u32 {
        let next = if k == 11 { 1 } else { k + 2 };
        mesh.indices.extend_from_slice(&[base, base + k + 1, base + next]);
    }
}

#[inline(always)]
fn mesh_tri(mesh: &mut Mesh, p0: Pos2, p1: Pos2, p2: Pos2, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: p0, uv: WHITE_UV, color });
    mesh.vertices.push(Vertex { pos: p1, uv: WHITE_UV, color });
    mesh.vertices.push(Vertex { pos: p2, uv: WHITE_UV, color });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
}

#[inline(always)]
fn mesh_quad(mesh: &mut Mesh, p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, color: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: p0, uv: WHITE_UV, color });
    mesh.vertices.push(Vertex { pos: p1, uv: WHITE_UV, color });
    mesh.vertices.push(Vertex { pos: p2, uv: WHITE_UV, color });
    mesh.vertices.push(Vertex { pos: p3, uv: WHITE_UV, color });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[inline(always)]
fn mesh_vgrad_rect(mesh: &mut Mesh, r: EguiRect, top: Color32, bot: Color32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: r.left_top(), uv: WHITE_UV, color: top });
    mesh.vertices.push(Vertex { pos: r.right_top(), uv: WHITE_UV, color: top });
    mesh.vertices.push(Vertex { pos: r.right_bottom(), uv: WHITE_UV, color: bot });
    mesh.vertices.push(Vertex { pos: r.left_bottom(), uv: WHITE_UV, color: bot });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[inline(always)]
fn mesh_segment(mesh: &mut Mesh, a: Pos2, b: Pos2, width: f32, color: Color32) {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-4 {
        return;
    }
    let inv = (width * 0.5) / len2.sqrt();
    let nx = -dy * inv;
    let ny = dx * inv;
    mesh_quad(
        mesh,
        Pos2::new(a.x + nx, a.y + ny),
        Pos2::new(b.x + nx, b.y + ny),
        Pos2::new(b.x - nx, b.y - ny),
        Pos2::new(a.x - nx, a.y - ny),
        color,
    );
}

#[inline]
fn mesh_ridge(
    mesh: &mut Mesh,
    pts: &[Vec2],
    bottom_y: f32,
    fill: Color32,
    rim: Option<(f32, Color32)>,
    to_s: &impl Fn(Vec2) -> Pos2,
) {
    for w in pts.windows(2) {
        let a = to_s(w[0]);
        let b = to_s(w[1]);
        let br = to_s(Vec2::new(w[1].x, bottom_y));
        let bl = to_s(Vec2::new(w[0].x, bottom_y));
        mesh_quad(mesh, a, b, br, bl, fill);
        if let Some((width, col)) = rim {
            mesh_segment(mesh, a, b, width, col);
        }
    }
}

#[inline(always)]
fn mesh_rect_outline(mesh: &mut Mesh, r: EguiRect, width: f32, color: Color32) {
    let hw = width * 0.5;
    mesh.add_colored_rect(EguiRect::from_min_max(Pos2::new(r.min.x - hw, r.min.y - hw), Pos2::new(r.max.x + hw, r.min.y + hw)), color);
    mesh.add_colored_rect(EguiRect::from_min_max(Pos2::new(r.min.x - hw, r.max.y - hw), Pos2::new(r.max.x + hw, r.max.y + hw)), color);
    mesh.add_colored_rect(EguiRect::from_min_max(Pos2::new(r.min.x - hw, r.min.y + hw), Pos2::new(r.min.x + hw, r.max.y - hw)), color);
    mesh.add_colored_rect(EguiRect::from_min_max(Pos2::new(r.max.x - hw, r.min.y + hw), Pos2::new(r.max.x + hw, r.max.y - hw)), color);
}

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

#[allow(clippy::too_many_arguments)]
fn draw_scenic_background(
    painter: &Painter,
    time_of_day: TimeOfDay,
    time_sec: f64,
    ox: f32,
    oy: f32,
    scale: f32,
    cam_offset_x: f32,
    to_s: &impl Fn(Vec2) -> Pos2,
    rect_s: &impl Fn(f32, f32, f32, f32) -> EguiRect,
) {
    let cache_key = (time_of_day, ox.to_bits(), oy.to_bits(), scale.to_bits(), cam_offset_x.to_bits());
    RENDER_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let hit = sc.bg_cache.as_ref().is_some_and(|c| c.key == cache_key);
        if !hit {
            // 1. Static smooth vertex-interpolated atmospheric sky gradient
            let stops: [(f32, Color32); 5] = match time_of_day {
                TimeOfDay::Day => [
                    (0.0, Color32::from_rgb(56, 108, 174)),
                    (260.0, Color32::from_rgb(94, 146, 206)),
                    (540.0, Color32::from_rgb(144, 190, 232)),
                    (780.0, Color32::from_rgb(198, 224, 244)),
                    (WORLD_H, Color32::from_rgb(138, 170, 204)),
                ],
                TimeOfDay::Evening => [
                    (0.0, Color32::from_rgb(28, 20, 62)),
                    (250.0, Color32::from_rgb(84, 38, 92)),
                    (520.0, Color32::from_rgb(174, 72, 86)),
                    (770.0, Color32::from_rgb(248, 148, 82)),
                    (WORLD_H, Color32::from_rgb(104, 58, 76)),
                ],
                TimeOfDay::Night => [
                    (0.0, Color32::from_rgb(6, 10, 26)),
                    (260.0, Color32::from_rgb(12, 18, 44)),
                    (540.0, Color32::from_rgb(20, 30, 64)),
                    (780.0, Color32::from_rgb(30, 44, 84)),
                    (WORLD_H, Color32::from_rgb(14, 20, 40)),
                ],
            };
            let mut sky_mesh = alloc_mesh(16, 24);
            for s in 0..stops.len() - 1 {
                let (y0, c0) = stops[s];
                let (y1, c1) = stops[s + 1];
                mesh_vgrad_rect(&mut sky_mesh, rect_s(0.0, y0, WORLD_W, y1 - y0 + 1.0), c0, c1);
            }

            // 4. Static Parallax Multi-Layered Alpine Ranges, Snow Caps, Mist Fog, Pagoda & Pines
            let (far_col, far_rim, snow_col, snow_shade, mid_col, mid_rim, near_col, haze_col) = match time_of_day {
                TimeOfDay::Day => (
                    Color32::from_rgb(122, 148, 180),
                    Color32::from_rgb(176, 202, 232),
                    Color32::from_rgb(246, 250, 255),
                    Color32::from_rgb(198, 218, 240),
                    Color32::from_rgb(86, 110, 140),
                    Color32::from_rgb(128, 156, 188),
                    Color32::from_rgb(56, 76, 102),
                    Color32::from_rgba_unmultiplied(186, 212, 236, 56),
                ),
                TimeOfDay::Evening => (
                    Color32::from_rgb(112, 64, 98),
                    Color32::from_rgb(224, 134, 116),
                    Color32::from_rgb(255, 214, 176),
                    Color32::from_rgb(184, 124, 134),
                    Color32::from_rgb(74, 42, 76),
                    Color32::from_rgb(176, 94, 104),
                    Color32::from_rgb(44, 28, 54),
                    Color32::from_rgba_unmultiplied(244, 148, 96, 48),
                ),
                TimeOfDay::Night => (
                    Color32::from_rgb(24, 35, 64),
                    Color32::from_rgb(64, 88, 136),
                    Color32::from_rgb(154, 178, 214),
                    Color32::from_rgb(92, 116, 154),
                    Color32::from_rgb(17, 25, 48),
                    Color32::from_rgb(44, 62, 98),
                    Color32::from_rgb(12, 18, 34),
                    Color32::from_rgba_unmultiplied(36, 54, 94, 64),
                ),
            };

            let mut mtn_mesh = alloc_mesh(256, 384);
            let p_far = -cam_offset_x * 0.025;
            let p_mid = -cam_offset_x * 0.055;
            let p_near = -cam_offset_x * 0.095;

            let far_pts = [
                Vec2::new(0.0, 520.0),
                Vec2::new(260.0 + p_far, 345.0),
                Vec2::new(540.0 + p_far, 478.0),
                Vec2::new(960.0 + p_far, 215.0),
                Vec2::new(1340.0 + p_far, 460.0),
                Vec2::new(1640.0 + p_far, 326.0),
                Vec2::new(WORLD_W, 470.0),
            ];
            mesh_ridge(&mut mtn_mesh, &far_pts, WORLD_H, far_col, Some((2.0 * scale, far_rim)), to_s);

            for (px, py) in [(960.0f32 + p_far, 215.0f32), (260.0 + p_far, 345.0), (1640.0 + p_far, 326.0)] {
                let p_top = to_s(Vec2::new(px, py));
                let p_bot = to_s(Vec2::new(px + 2.0, py + 68.0));
                mesh_quad(
                    &mut mtn_mesh,
                    p_top,
                    to_s(Vec2::new(px - 48.0, py + 64.0)),
                    to_s(Vec2::new(px - 12.0, py + 52.0)),
                    p_bot,
                    snow_col,
                );
                mesh_quad(
                    &mut mtn_mesh,
                    p_top,
                    p_bot,
                    to_s(Vec2::new(px + 22.0, py + 56.0)),
                    to_s(Vec2::new(px + 48.0, py + 60.0)),
                    snow_shade,
                );
            }

            mesh_vgrad_rect(&mut mtn_mesh, rect_s(0.0, 490.0, WORLD_W, 180.0), Color32::TRANSPARENT, haze_col);

            let mid_pts = [
                Vec2::new(0.0, 650.0),
                Vec2::new(380.0 + p_mid, 502.0),
                Vec2::new(720.0 + p_mid, 662.0),
                Vec2::new(1180.0 + p_mid, 518.0),
                Vec2::new(1520.0 + p_mid, 622.0),
                Vec2::new(WORLD_W, 560.0),
            ];
            mesh_ridge(&mut mtn_mesh, &mid_pts, WORLD_H, mid_col, Some((1.8 * scale, mid_rim)), to_s);

            let tx = 362.0 + p_mid;
            let ty = 466.0;
            mtn_mesh.add_colored_rect(rect_s(tx + 8.0, ty + 14.0, 20.0, 26.0), near_col);
            mtn_mesh.add_colored_rect(rect_s(tx, ty + 10.0, 36.0, 6.0), near_col);
            mtn_mesh.add_colored_rect(rect_s(tx + 5.0, ty + 2.0, 26.0, 5.0), near_col);
            mtn_mesh.add_colored_rect(rect_s(tx + 15.0, ty - 7.0, 6.0, 10.0), near_col);
            if time_of_day != TimeOfDay::Day {
                mesh_disc(&mut mtn_mesh, to_s(Vec2::new(tx + 18.0, ty + 24.0)), 18.0 * scale, Color32::from_rgba_unmultiplied(255, 196, 86, 56));
                mtn_mesh.add_colored_rect(rect_s(tx + 16.0, ty + 22.0, 4.0, 5.0), Color32::from_rgb(255, 224, 128));
            }

            let near_pts = [
                Vec2::new(0.0, 745.0),
                Vec2::new(310.0 + p_near, 648.0),
                Vec2::new(660.0 + p_near, 770.0),
                Vec2::new(1040.0 + p_near, 676.0),
                Vec2::new(1460.0 + p_near, 742.0),
                Vec2::new(WORLD_W, 690.0),
            ];
            mesh_ridge(&mut mtn_mesh, &near_pts, WORLD_H, near_col, None, to_s);

            for px in [110.0, 155.0, 240.0, 285.0, 1680.0, 1745.0, 1815.0] {
                let pxx = px + p_near;
                let base_y = 740.0;
                for (h_off, w_half) in [(48.0, 12.0), (28.0, 16.0)] {
                    mesh_tri(
                        &mut mtn_mesh,
                        to_s(Vec2::new(pxx, base_y - h_off)),
                        to_s(Vec2::new(pxx - w_half, base_y - (h_off - 28.0).max(0.0))),
                        to_s(Vec2::new(pxx + w_half, base_y - (h_off - 28.0).max(0.0))),
                        near_col,
                    );
                }
            }

            sc.bg_cache = Some(BgCache {
                key: cache_key,
                sky_mesh,
                mtn_mesh,
            });
        }

        let cache = sc.bg_cache.as_ref().unwrap();
        painter.add(Shape::mesh(cache.sky_mesh.clone()));

        // 2 & 3. Dynamic aurora, twinkling stars, solar/lunar halo, drifting clouds & motes batched into 1 Mesh
        let t = time_sec as f32;
        let mut sky_fx_mesh = alloc_mesh(600, 960);
        if time_of_day == TimeOfDay::Night {
            let wave = (t * 0.45).sin() * 26.0;
            mesh_vgrad_rect(
                &mut sky_fx_mesh,
                rect_s(0.0, 90.0 + wave * 0.3, WORLD_W, 130.0),
                Color32::from_rgba_unmultiplied(36, 148, 132, 0),
                Color32::from_rgba_unmultiplied(54, 186, 158, 22),
            );
            mesh_vgrad_rect(
                &mut sky_fx_mesh,
                rect_s(0.0, 220.0 + wave * 0.3, WORLD_W, 90.0),
                Color32::from_rgba_unmultiplied(54, 186, 158, 22),
                Color32::from_rgba_unmultiplied(36, 148, 132, 0),
            );
            for i in 0..84usize {
                let sx = ((i * 197 + 73) % 1880) as f32 + 20.0;
                let sy = ((i * 113 + 31) % 470) as f32 + 16.0;
                let tw = (t * (1.5 + (i % 5) as f32 * 0.55) + i as f32).sin() * 0.5 + 0.5;
                let alpha = (75.0 + tw * 175.0) as u8;
                let sz = if i % 7 == 0 { 3.6 } else if i % 3 == 0 { 2.6 } else { 1.8 };
                let col = match i % 4 {
                    0 => Color32::from_rgba_unmultiplied(255, 238, 196, alpha),
                    1 => Color32::from_rgba_unmultiplied(192, 226, 255, alpha),
                    _ => Color32::from_rgba_unmultiplied(232, 242, 255, alpha),
                };
                sky_fx_mesh.add_colored_rect(rect_s(sx, sy, sz, sz), col);
            }
        }

        let par_sun = cam_offset_x * 0.015;
        match time_of_day {
            TimeOfDay::Day => {
                let sun_c = to_s(Vec2::new(1020.0 - par_sun, 182.0));
                mesh_disc(&mut sky_fx_mesh, sun_c, 220.0 * scale, Color32::from_rgba_unmultiplied(255, 252, 228, 14));
                mesh_disc(&mut sky_fx_mesh, sun_c, 138.0 * scale, Color32::from_rgba_unmultiplied(255, 252, 232, 32));
                mesh_disc(&mut sky_fx_mesh, sun_c, 84.0 * scale, Color32::from_rgba_unmultiplied(255, 254, 242, 68));
                mesh_disc(&mut sky_fx_mesh, sun_c, 48.0 * scale, Color32::from_rgba_unmultiplied(255, 255, 248, 220));
            }
            TimeOfDay::Evening => {
                let sun_c = to_s(Vec2::new(980.0 - par_sun, 515.0));
                mesh_disc(&mut sky_fx_mesh, sun_c, 310.0 * scale, Color32::from_rgba_unmultiplied(255, 118, 52, 22));
                mesh_disc(&mut sky_fx_mesh, sun_c, 185.0 * scale, Color32::from_rgba_unmultiplied(255, 162, 72, 46));
                mesh_disc(&mut sky_fx_mesh, sun_c, 110.0 * scale, Color32::from_rgba_unmultiplied(255, 210, 112, 110));
                mesh_disc(&mut sky_fx_mesh, sun_c, 68.0 * scale, Color32::from_rgba_unmultiplied(255, 238, 176, 225));
            }
            TimeOfDay::Night => {
                let moon_c = to_s(Vec2::new(1420.0 - par_sun, 176.0));
                mesh_disc(&mut sky_fx_mesh, moon_c, 160.0 * scale, Color32::from_rgba_unmultiplied(146, 188, 255, 16));
                mesh_disc(&mut sky_fx_mesh, moon_c, 86.0 * scale, Color32::from_rgba_unmultiplied(192, 220, 255, 36));
                mesh_disc(&mut sky_fx_mesh, moon_c, 42.0 * scale, Color32::from_rgb(236, 244, 255));
                mesh_disc(&mut sky_fx_mesh, to_s(Vec2::new(1438.0 - par_sun, 164.0)), 35.0 * scale, Color32::from_rgb(10, 15, 38));
            }
        }

        let (cloud_hi, cloud_mid, cloud_shadow, speck_col) = match time_of_day {
            TimeOfDay::Day => (
                Color32::from_rgba_unmultiplied(252, 254, 255, 230),
                Color32::from_rgba_unmultiplied(226, 236, 248, 210),
                Color32::from_rgba_unmultiplied(176, 198, 224, 185),
                Color32::from_rgba_unmultiplied(255, 252, 220, 95),
            ),
            TimeOfDay::Evening => (
                Color32::from_rgba_unmultiplied(255, 216, 158, 215),
                Color32::from_rgba_unmultiplied(238, 152, 118, 195),
                Color32::from_rgba_unmultiplied(134, 72, 102, 180),
                Color32::from_rgba_unmultiplied(255, 196, 110, 135),
            ),
            TimeOfDay::Night => (
                Color32::from_rgba_unmultiplied(84, 106, 148, 130),
                Color32::from_rgba_unmultiplied(54, 70, 108, 135),
                Color32::from_rgba_unmultiplied(26, 36, 64, 145),
                Color32::from_rgba_unmultiplied(154, 245, 178, 145),
            ),
        };
        for (cx, cy, cw, spd) in [
            (140.0, 108.0, 235.0, 5.2),
            (560.0, 178.0, 185.0, 3.4),
            (1040.0, 92.0, 265.0, 6.0),
            (1460.0, 210.0, 195.0, 4.1),
            (1780.0, 128.0, 170.0, 3.0),
        ] {
            let drift = ((t * spd) % (WORLD_W + 320.0)) - 160.0;
            let x = (cx + drift * 0.28 - cam_offset_x * 0.025).rem_euclid(WORLD_W - 100.0);
            sky_fx_mesh.add_colored_rect(rect_s(x + cw * 0.16, cy - 22.0, cw * 0.56, 14.0), cloud_hi);
            sky_fx_mesh.add_colored_rect(rect_s(x + cw * 0.06, cy - 10.0, cw * 0.84, 16.0), cloud_mid);
            sky_fx_mesh.add_colored_rect(rect_s(x, cy + 4.0, cw, 16.0), cloud_mid);
            sky_fx_mesh.add_colored_rect(rect_s(x + 8.0, cy + 20.0, cw - 12.0, 7.0), cloud_shadow);
        }
        for i in 0..26usize {
            let sx = ((i as f32 * 73.1 + t * (14.0 + (i % 4) as f32 * 4.5)).rem_euclid(WORLD_W - 80.0)) + 40.0;
            let sy = 460.0 + ((i * 59) % 320) as f32 + (t * (1.4 + (i % 3) as f32 * 0.6) + i as f32).sin() * 16.0;
            let sz = if time_of_day == TimeOfDay::Night { 3.5 } else { 2.5 };
            sky_fx_mesh.add_colored_rect(rect_s(sx, sy, sz, sz), speck_col);
        }
        painter.add(Shape::mesh(sky_fx_mesh));
        painter.add(Shape::mesh(cache.mtn_mesh.clone()));
    });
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

/// Safe bounded scalar splat onto the `META_W x META_H` metaball grid (zero underflow!) + Y-bounds tracking.
#[inline]
fn splat_field(layer: &mut MetaLayer, pos: Vec2, radius: f32, weight: f32) {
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
    layer.dirty = true;
    layer.x_min = layer.x_min.min(x0);
    layer.x_max = layer.x_max.max(x1);
    layer.y_min = layer.y_min.min(y0);
    layer.y_max = layer.y_max.max(y1);

    let x0_world = (x0 as f32 + 0.5) * META_CELL - pos.x;
    for gy in y0..=y1 {
        let wy = (gy as f32 + 0.5) * META_CELL;
        let dy = wy - pos.y;
        let dy2 = dy * dy;
        let row = gy * META_W;
        let row_slice = &mut layer.grid[row + x0..=row + x1];
        let mut dx = x0_world;
        for cell in row_slice.iter_mut() {
            let d2 = dx * dx + dy2;
            let t = 1.0 - d2 * inv_r2;
            if t > 0.0 {
                *cell += t * t * weight;
            }
            dx += META_CELL;
        }
    }
}

/// 4-tier horizontal run-length merged pixel-art metaball renderer appended into a batched `egui::Mesh`!
#[allow(clippy::too_many_arguments)]
fn draw_metaball_layer_4(
    mesh: &mut Mesh,
    layer: &MetaLayer,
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
    if !layer.dirty || layer.y_min > layer.y_max || layer.y_max >= META_H || layer.x_min > layer.x_max {
        return;
    }
    let grid = &layer.grid;
    let cs = META_CELL * scale;
    let gx0 = layer.x_min & !7;
    let gx1 = ((layer.x_max + 8) & !7).min(META_W);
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
    let v_t1 = wide::f32x8::splat(t1);
    for gy in layer.y_min..=layer.y_max {
        let row = gy * META_W;
        let row_slice = &grid[row + gx0..row + gx1];
        // Fast SIMD empty-row skip bounded strictly to splatted horizontal span
        let mut row_active = false;
        for chunk in row_slice.chunks_exact(8) {
            let v = wide::f32x8::new([
                chunk[0], chunk[1], chunk[2], chunk[3],
                chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if v.simd_ge(v_t1).any() {
                row_active = true;
                break;
            }
        }
        if !row_active {
            continue;
        }
        let py = oy + gy as f32 * cs;
        let mut gx = gx0;
        let end_gx = (layer.x_max + 1).min(META_W);
        while gx < end_gx {
            let tier = classify(grid[row + gx]);
            if tier == 0 {
                gx += 1;
                continue;
            }
            let start = gx;
            gx += 1;
            while gx < end_gx && classify(grid[row + gx]) == tier {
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
            mesh.add_colored_rect(rect, col);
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

    // 1. Rich Multi-Layer Scenic Alpine Background with subtle camera parallax
    let cam_offset_x = if arena.benders.len() >= 2 {
        (arena.benders[0].pos.x + arena.benders[1].pos.x) * 0.5 - WORLD_W * 0.5
    } else if let Some(b0) = arena.benders.first() {
        b0.pos.x - WORLD_W * 0.5
    } else {
        0.0
    };
    draw_scenic_background(painter, time_of_day, time_sec, ox, oy, scale, cam_offset_x, &to_s, &rect_s);

    // 3. Cached Indestructible Basalt Bedrock + Stratified Soil/Surface Layer
    let (dirt_top_col, dirt_mid_col, dirt_deep_col, brick_line_col, grass_hi, grass_lo, bedrock_col, bedrock_dark) = match time_of_day {
        TimeOfDay::Day => (
            Color32::from_rgb(124, 90, 60),
            Color32::from_rgb(104, 74, 50),
            Color32::from_rgb(84, 58, 40),
            Color32::from_rgb(62, 42, 28),
            Color32::from_rgb(96, 184, 62),
            Color32::from_rgb(60, 126, 40),
            Color32::from_rgb(44, 50, 64),
            Color32::from_rgb(26, 30, 42),
        ),
        TimeOfDay::Evening => (
            Color32::from_rgb(108, 70, 54),
            Color32::from_rgb(90, 58, 46),
            Color32::from_rgb(72, 46, 38),
            Color32::from_rgb(48, 30, 24),
            Color32::from_rgb(116, 138, 52),
            Color32::from_rgb(72, 92, 36),
            Color32::from_rgb(40, 38, 54),
            Color32::from_rgb(22, 22, 36),
        ),
        TimeOfDay::Night => (
            Color32::from_rgb(56, 48, 52),
            Color32::from_rgb(44, 38, 46),
            Color32::from_rgb(34, 30, 38),
            Color32::from_rgb(22, 20, 28),
            Color32::from_rgb(44, 92, 58),
            Color32::from_rgb(26, 58, 36),
            Color32::from_rgb(22, 26, 40),
            Color32::from_rgb(12, 16, 26),
        ),
    };

    let t_key = (time_of_day, ox.to_bits(), oy.to_bits(), scale.to_bits());
    RENDER_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let inv_scale = 1.0 / scale.max(0.1);
        let basalt_t = 1.4 * inv_scale;
        let bedrock_hit = sc.bedrock_cache.as_ref().is_some_and(|c| c.key == t_key);
        if !bedrock_hit {
            let mut b_mesh = alloc_mesh(1600, 2400);
            let basalt_line_col = Color32::from_rgb(16, 18, 26);
            let slate_cap_col = Color32::from_rgb(92, 106, 130);
            let fleck_col = Color32::from_rgb(84, 132, 164);
            let bed_h = WORLD_H - BEDROCK_Y;
            for col in 0..TERRAIN_COLS {
                let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
                mesh_vgrad_rect(&mut b_mesh, rect_s(x, BEDROCK_Y, TERRAIN_COL_W + 0.6, bed_h), bedrock_col, bedrock_dark);
                b_mesh.add_colored_rect(rect_s(x, BEDROCK_Y, TERRAIN_COL_W + 0.6, 5.5), slate_cap_col);
                for r_i in 0..4usize {
                    let by = BEDROCK_Y + 5.5 + r_i as f32 * 30.0;
                    b_mesh.add_colored_rect(rect_s(x, by - basalt_t * 0.5, TERRAIN_COL_W, basalt_t), basalt_line_col);
                    let bvx = x + if (col + r_i) % 2 == 0 { TERRAIN_COL_W * 0.6 } else { TERRAIN_COL_W * 0.3 };
                    let bvh = (by + 30.0).min(WORLD_H) - by;
                    if bvh > 0.0 {
                        b_mesh.add_colored_rect(rect_s(bvx - basalt_t * 0.5, by, basalt_t, bvh), basalt_line_col);
                    }
                }
                if col % 3 == 0 {
                    b_mesh.add_colored_rect(rect_s(x + 12.0, BEDROCK_Y + 18.0, 5.5, 4.0), fleck_col);
                }
            }
            sc.bedrock_cache = Some(BedrockCache { key: t_key, mesh: b_mesh });
        }

        let soil_hit = sc.soil_cache.as_ref().is_some_and(|c| {
            c.key == t_key
                && c.depth == arena.terrain_depth
                && c.scorch == arena.surface_scorch
                && c.frost == arena.surface_frost
                && c.wet == arena.surface_wet
                && c.glow == arena.crater_glow
        });
        if !soil_hit {
            let mut terrain_mesh = alloc_mesh(2048, 3072);
            let cliff_col = Color32::from_rgb(28, 22, 20);
            let ember_col = Color32::from_rgb(255, 118, 32);
            let flower_col = Color32::from_rgb(248, 220, 96);
            let brick_t = 1.2 * inv_scale;
            let cliff_t = 2.0 * inv_scale;

            for col in 0..TERRAIN_COLS {
                let depth = arena.terrain_depth[col].min(MAX_DIG_DEPTH);
                let x = STAGE_LEFT + col as f32 * TERRAIN_COL_W;
                let top_y = FLOOR_Y + depth;

                let soil_h = (BEDROCK_Y - top_y).max(0.0);
                if soil_h > 0.5 {
                    let h1 = soil_h.min(34.0);
                    mesh_vgrad_rect(&mut terrain_mesh, rect_s(x, top_y, TERRAIN_COL_W + 0.6, h1), dirt_top_col, dirt_mid_col);
                    if soil_h > 34.0 {
                        let h2 = (soil_h - 34.0).min(42.0);
                        terrain_mesh.add_colored_rect(rect_s(x, top_y + 34.0, TERRAIN_COL_W + 0.6, h2), dirt_mid_col);
                        if col % 2 == 0 {
                            terrain_mesh.add_colored_rect(rect_s(x + 3.0, top_y + 42.0, TERRAIN_COL_W - 6.0, 3.0), dirt_top_col);
                        }
                    }
                    if soil_h > 76.0 {
                        mesh_vgrad_rect(&mut terrain_mesh, rect_s(x, top_y + 76.0, TERRAIN_COL_W + 0.6, soil_h - 76.0), dirt_mid_col, dirt_deep_col);
                    }
                    let tile_h = 28.0;
                    let mut ty = top_y + 16.0;
                    let mut row_i = 0;
                    while ty < BEDROCK_Y {
                        terrain_mesh.add_colored_rect(rect_s(x, ty - brick_t * 0.5, TERRAIN_COL_W, brick_t), brick_line_col);
                        let vx = x + if (col + row_i) % 2 == 0 { TERRAIN_COL_W * 0.5 } else { TERRAIN_COL_W * 0.25 };
                        let vh = (ty + tile_h).min(BEDROCK_Y) - ty;
                        if vh > 0.0 {
                            terrain_mesh.add_colored_rect(rect_s(vx - brick_t * 0.5, ty, brick_t, vh), brick_line_col);
                        }
                        ty += tile_h;
                        row_i += 1;
                    }
                }

                let sc_v = arena.surface_scorch[col].clamp(0.0, 1.0);
                let fr = arena.surface_frost[col].clamp(0.0, 1.0);
                let wt = arena.surface_wet[col].clamp(0.0, 1.0);
                let gl = arena.crater_glow[col].clamp(0.0, 1.0);
                if depth < 5.0 {
                    let g_col = if fr > 0.25 {
                        Color32::from_rgb(
                            lerp_u8(grass_hi.r(), 210, fr),
                            lerp_u8(grass_hi.g(), 242, fr),
                            lerp_u8(grass_hi.b(), 255, fr),
                        )
                    } else if sc_v > 0.15 {
                        Color32::from_rgb(
                            lerp_u8(grass_hi.r(), 46, sc_v),
                            lerp_u8(grass_hi.g(), 32, sc_v),
                            lerp_u8(grass_hi.b(), 28, sc_v),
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
                    terrain_mesh.add_colored_rect(rect_s(x, top_y, TERRAIN_COL_W + 0.6, 9.5), g_col);
                    terrain_mesh.add_colored_rect(rect_s(x, top_y + 9.5, TERRAIN_COL_W + 0.6, 5.0), grass_lo);
                    if fr > 0.35 {
                        terrain_mesh.add_colored_rect(rect_s(x + 2.0, top_y - 2.0, TERRAIN_COL_W - 4.0, 3.0), Color32::from_rgb(230, 248, 255));
                    } else if wt > 0.35 {
                        terrain_mesh.add_colored_rect(rect_s(x + 4.0, top_y + 1.0, TERRAIN_COL_W - 8.0, 2.5), Color32::from_rgba_unmultiplied(150, 224, 255, 195));
                    }
                    if sc_v > 0.45 || gl > 0.25 {
                        let emb = Color32::from_rgb(
                            lerp_u8(ember_col.r(), 255, gl),
                            lerp_u8(ember_col.g(), 150, gl),
                            lerp_u8(ember_col.b(), 42, gl),
                        );
                        terrain_mesh.add_colored_rect(rect_s(x + 10.0, top_y + 2.0, 9.0, 3.5), emb);
                    }
                    if sc_v < 0.35 && wt < 0.35 && gl < 0.25 {
                        terrain_mesh.add_colored_rect(rect_s(x + 5.0, top_y - 5.0, 4.0, 5.0), grass_hi);
                        terrain_mesh.add_colored_rect(rect_s(x + 14.0, top_y - 3.5, 3.5, 3.5), grass_lo);
                        terrain_mesh.add_colored_rect(rect_s(x + 25.0, top_y - 4.5, 4.0, 4.5), grass_hi);
                        if col % 5 == 2 && time_of_day != TimeOfDay::Night {
                            terrain_mesh.add_colored_rect(rect_s(x + 17.0, top_y - 6.5, 4.0, 3.5), flower_col);
                        }
                    }
                } else {
                    let base_cap = if fr > 0.25 {
                        Color32::from_rgb(lerp_u8(dirt_top_col.r(), 175, fr), lerp_u8(dirt_top_col.g(), 224, fr), lerp_u8(dirt_top_col.b(), 250, fr))
                    } else if wt > 0.20 {
                        Color32::from_rgb(lerp_u8(dirt_top_col.r(), 42, wt * 0.72), lerp_u8(dirt_top_col.g(), 96, wt * 0.72), lerp_u8(dirt_top_col.b(), 148, wt * 0.72))
                    } else if sc_v > 0.12 {
                        Color32::from_rgb(lerp_u8(dirt_top_col.r(), 36, sc_v), lerp_u8(dirt_top_col.g(), 26, sc_v), lerp_u8(dirt_top_col.b(), 22, sc_v))
                    } else {
                        dirt_deep_col
                    };
                    terrain_mesh.add_colored_rect(rect_s(x, top_y, TERRAIN_COL_W + 0.6, 8.5), base_cap);
                    if gl > 0.12 {
                        let glow_c = Color32::from_rgba_unmultiplied(255, lerp_u8(120, 210, gl), 36, (gl * 235.0) as u8);
                        terrain_mesh.add_colored_rect(rect_s(x + 7.0, top_y + 1.5, 11.0, 3.0), glow_c);
                        terrain_mesh.add_colored_rect(rect_s(x + 24.0, top_y + 3.0, 7.0, 2.5), glow_c);
                    }
                }

                let left_open = col == 0 || arena.terrain_depth[col - 1] > depth + 10.0;
                let right_open = col + 1 == TERRAIN_COLS || arena.terrain_depth[col + 1] > depth + 10.0;
                if left_open {
                    terrain_mesh.add_colored_rect(rect_s(x - cliff_t * 0.5, top_y, cliff_t, WORLD_H - top_y), cliff_col);
                }
                if right_open {
                    terrain_mesh.add_colored_rect(rect_s(x + TERRAIN_COL_W - cliff_t * 0.5, top_y, cliff_t, WORLD_H - top_y), cliff_col);
                }
            }
            sc.soil_cache = Some(SoilCache {
                key: t_key,
                depth: arena.terrain_depth,
                scorch: arena.surface_scorch,
                frost: arena.surface_frost,
                wet: arena.surface_wet,
                glow: arena.crater_glow,
                mesh: terrain_mesh,
            });
        }

        if let Some(bc) = sc.bedrock_cache.as_ref() {
            if !bc.mesh.indices.is_empty() {
                painter.add(Shape::mesh(bc.mesh.clone()));
            }
        }
        if let Some(tc) = sc.soil_cache.as_ref() {
            if !tc.mesh.indices.is_empty() {
                painter.add(Shape::mesh(tc.mesh.clone()));
            }
        }
    });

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

    // 4. High-Res 240x135 4-Tier Pixel-Art Metaball Rasterization (zero-alloc reused layers)
    RENDER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare();
        let [ref mut f_water, ref mut f_ice, ref mut f_fire, ref mut f_bfire, ref mut f_air, ref mut f_steam] =
            scratch.layers;

        for p in &arena.particles {
            match p.kind {
                ParticleKind::Water => splat_field(f_water, p.pos, 22.0, 1.05),
                ParticleKind::Ice => splat_field(f_ice, p.pos, 21.0, 1.15),
                ParticleKind::Fire => splat_field(f_fire, p.pos, 20.0, 1.10),
                ParticleKind::BlueFire => splat_field(f_bfire, p.pos, 20.0, 1.15),
                ParticleKind::AirWave => {
                    if p.shield_orbit > 0.0 {
                        let center = arena.benders[p.owner].pos;
                        let orbit_r = 45.0;
                        for d_ang in [-0.26f32, -0.13, 0.0, 0.13, 0.26] {
                            let a = p.orbit_angle + d_ang;
                            let pt = center + Vec2::new(a.cos() * orbit_r, a.sin() * orbit_r);
                            splat_field(f_air, pt, 16.0, 0.62);
                        }
                    } else {
                        // Exact same metaball fluid splatting as Water, rendered as translucent white air!
                        splat_field(f_air, p.pos, 22.0, 1.05);
                    }
                }
                ParticleKind::Steam => splat_field(f_steam, p.pos, 19.0, 0.82),
                ParticleKind::EarthShard | ParticleKind::IceShard | ParticleKind::Mud => {} // Drawn as crisp boulders / ice crystals / mud blobs below!
            }
        }

        // Splat 6-arm Air Vortex (or blazing FIRE TORNADO!) tentacles into the metaball grids!
        for v in &arena.vortices {
            let spin = time_sec as f32 * if v.pull { -6.5 } else { 6.5 };
            for arm in 0..6 {
                let base_a = spin + arm as f32 * (std::f32::consts::TAU / 6.0);
                for seg in 1..=6 {
                    let frac = seg as f32 / 6.0;
                    let a = base_a + frac * 1.15 * if v.pull { 1.0 } else { -1.0 };
                    let r = v.radius * frac;
                    let pt = v.pos + Vec2::new(a.cos() * r, a.sin() * r);
                    if v.on_fire {
                        splat_field(f_fire, pt, 18.0, 1.05);
                    } else {
                        splat_field(f_air, pt, 14.0, 0.78);
                    }
                }
            }
        }

        let mut cool_mesh = alloc_mesh(1024, 1536);
        if f_steam.dirty {
            draw_metaball_layer_4(
                &mut cool_mesh, f_steam, ox, oy, scale,
                0.32, 0.68, 1.15, 1.75,
                Color32::from_rgba_unmultiplied(186, 198, 212, 95),
                Color32::from_rgba_unmultiplied(210, 220, 232, 145),
                Color32::from_rgba_unmultiplied(228, 236, 246, 185),
                Color32::from_rgba_unmultiplied(244, 248, 254, 210),
            );
        }

        if f_air.dirty {
            draw_metaball_layer_4(
                &mut cool_mesh, f_air, ox, oy, scale,
                0.38, 0.74, 1.32, 2.05,
                Color32::from_rgba_unmultiplied(255, 255, 255, 95),  // bright translucent white crest (water-style)
                Color32::from_rgba_unmultiplied(242, 248, 255, 135), // translucent white rim
                Color32::from_rgba_unmultiplied(226, 236, 248, 165), // translucent white body
                Color32::from_rgba_unmultiplied(208, 222, 238, 190), // denser translucent white core
            );
        }

        if f_water.dirty {
            draw_metaball_layer_4(
                &mut cool_mesh, f_water, ox, oy, scale,
                0.38, 0.74, 1.32, 2.05,
                Color32::from_rgb(138, 224, 255), // bright aqua foam crest
                Color32::from_rgb(48, 168, 252),  // vivid liquid rim
                Color32::from_rgb(24, 114, 228),  // rich ocean blue body
                Color32::from_rgb(12, 74, 174),   // deep dense core
            );
            let sz = EguiVec2::splat(6.0 * scale);
            let elec_col = Color32::from_rgb(255, 244, 96);
            let foam_col = Color32::from_rgba_unmultiplied(228, 248, 255, 185);
            for (idx, p) in arena.particles.iter().enumerate() {
                if p.kind == ParticleKind::Water {
                    if p.electrified > 0.0 {
                        cool_mesh.add_colored_rect(EguiRect::from_center_size(to_s(p.pos), sz), elec_col);
                    } else if p.vel.len_sq() > 240.0 * 240.0 && idx % 2 == 0 {
                        cool_mesh.add_colored_rect(
                            EguiRect::from_center_size(to_s(p.pos + Vec2::new(-1.5, -2.0)), EguiVec2::splat(3.4 * scale)),
                            foam_col,
                        );
                    }
                }
            }
        }

        if f_ice.dirty {
            draw_metaball_layer_4(
                &mut cool_mesh, f_ice, ox, oy, scale,
                0.36, 0.72, 1.30, 1.95,
                Color32::from_rgb(236, 250, 255),
                Color32::from_rgb(164, 228, 255),
                Color32::from_rgb(104, 192, 242),
                Color32::from_rgb(66, 152, 216),
            );
        }
        if !cool_mesh.indices.is_empty() {
            painter.add(Shape::mesh(cool_mesh));
        }

        // 4.2 DYNAMIC LIGHTING PASS (batched into 1 Mesh with precomputed 12-gon discs!)
        let light_boost = match time_of_day {
            TimeOfDay::Day => 0.35f32,
            TimeOfDay::Evening => 0.72f32,
            TimeOfDay::Night => 1.15f32,
        };
        let mut light_mesh = alloc_mesh(1024, 3072);
        let fire_outer_a = (30.0 * light_boost) as u8;
        let fire_inner_a = (42.0 * light_boost) as u8;
        let bfire_outer_a = (46.0 * light_boost).min(200.0) as u8;
        let bfire_inner_a = (68.0 * light_boost).min(230.0) as u8;
        let fire_outer_c = Color32::from_rgba_unmultiplied(255, 118, 28, fire_outer_a);
        let fire_inner_c = Color32::from_rgba_unmultiplied(255, 186, 62, fire_inner_a);
        let bfire_outer_c = Color32::from_rgba_unmultiplied(26, 128, 255, bfire_outer_a);
        let bfire_inner_c = Color32::from_rgba_unmultiplied(164, 240, 255, bfire_inner_a);
        let lava_c = Color32::from_rgba_unmultiplied(255, 96, 24, (36.0 * light_boost) as u8);
        let bolt_c = Color32::from_rgba_unmultiplied(255, 238, 120, (46.0 * light_boost) as u8);
        for (idx, p) in arena.particles.iter().enumerate() {
            if idx % 2 != 0 && arena.particles.len() > 80 {
                continue;
            }
            match p.kind {
                ParticleKind::Fire => {
                    let c = to_s(p.pos);
                    mesh_disc(&mut light_mesh, c, 58.0 * scale, fire_outer_c);
                    mesh_disc(&mut light_mesh, c, 28.0 * scale, fire_inner_c);
                }
                ParticleKind::BlueFire => {
                    let c = to_s(p.pos);
                    mesh_disc(&mut light_mesh, c, 82.0 * scale, bfire_outer_c);
                    mesh_disc(&mut light_mesh, c, 36.0 * scale, bfire_inner_c);
                }
                ParticleKind::EarthShard if p.temp > 220.0 => {
                    mesh_disc(&mut light_mesh, to_s(p.pos), 42.0 * scale, lava_c);
                }
                _ => {}
            }
        }
        for b in &arena.benders {
            if b.fire_sustain_active {
                let c = to_s(b.fire_sustain_pos);
                let ct = b.fire_compress_charge.clamp(0.0, 1.0);
                let col = Color32::from_rgba_unmultiplied(
                    lerp_u8(255, 64, ct),
                    lerp_u8(156, 210, ct),
                    lerp_u8(48, 255, ct),
                    (36.0 * light_boost).min(180.0) as u8,
                );
                mesh_disc(&mut light_mesh, c, (b.fire_sustain_radius * 0.95) * scale, col);
            }
            if b.air_sustain_active {
                let c = to_s(b.air_sustain_pos);
                mesh_disc(
                    &mut light_mesh,
                    c,
                    (b.air_sustain_radius * 0.85) * scale,
                    Color32::from_rgba_unmultiplied(168, 232, 255, (28.0 * light_boost).min(150.0) as u8),
                );
            }
        }
        for sb in &arena.solar_beams {
            let mid = to_s((sb.start + sb.end) * 0.5);
            mesh_disc(&mut light_mesh, mid, 92.0 * scale, Color32::from_rgba_unmultiplied(64, 208, 255, (42.0 * light_boost).min(170.0) as u8));
        }
        for blk in &arena.blocks {
            if blk.heat > 0.35 {
                let a = (blk.heat.clamp(0.0, 1.0) * 48.0 * light_boost) as u8;
                mesh_disc(
                    &mut light_mesh,
                    to_s(blk.pos),
                    (blk.w.max(blk.h) * 1.4) * scale,
                    Color32::from_rgba_unmultiplied(255, 112, 24, a),
                );
            }
        }
        for bolt in &arena.bolts {
            for pt in bolt.points.iter().step_by(2) {
                mesh_disc(&mut light_mesh, to_s(*pt), 82.0 * scale, bolt_c);
            }
        }
        for col in 0..TERRAIN_COLS {
            let gl = arena.crater_glow[col];
            if gl > 0.20 {
                let cx = STAGE_LEFT + (col as f32 + 0.5) * TERRAIN_COL_W;
                let cy = FLOOR_Y + arena.terrain_depth[col].min(MAX_DIG_DEPTH);
                let a = (gl * 54.0 * light_boost).min(180.0) as u8;
                mesh_disc(&mut light_mesh, to_s(Vec2::new(cx, cy)), 64.0 * scale, Color32::from_rgba_unmultiplied(255, 118, 32, a));
            }
        }
        if !light_mesh.indices.is_empty() {
            painter.add(Shape::mesh(light_mesh));
        }

        let mut fire_mesh = alloc_mesh(512, 768);
        if f_fire.dirty {
            draw_metaball_layer_4(
                &mut fire_mesh, f_fire, ox, oy, scale,
                0.36, 0.70, 1.22, 1.85,
                Color32::from_rgb(198, 46, 16),   // dark crimson outline
                Color32::from_rgb(255, 128, 20),  // vivid orange flame
                Color32::from_rgb(255, 214, 58),  // bright yellow inner
                Color32::from_rgb(255, 250, 196), // white-hot core
            );
        }

        if f_bfire.dirty {
            draw_metaball_layer_4(
                &mut fire_mesh, f_bfire, ox, oy, scale,
                0.34, 0.68, 1.20, 1.82,
                Color32::from_rgb(14, 66, 198),   // deep royal blue aura
                Color32::from_rgb(36, 164, 255),  // vivid electric blue halo
                Color32::from_rgb(148, 234, 255), // radiant cyan body
                Color32::from_rgb(245, 253, 255), // white-blue plasma core
            );
        }
        if !fire_mesh.indices.is_empty() {
            painter.add(Shape::mesh(fire_mesh));
        }
    });

    // 4.5 Physical Earth Shards, Ice Shards/Cracks, Air Streamlines & Beveled Stratified Blocks batched into one Mesh!
    let mut rock_mesh = alloc_mesh(512, 768);
    for p in &arena.particles {
        if p.kind == ParticleKind::EarthShard {
            let r = p.radius * scale;
            let c = to_s(p.pos);
            let rect = EguiRect::from_center_size(c, EguiVec2::new(r * 2.0, r * 1.7));
            let (s_fill, s_stroke, s_hi, s_shadow) = if p.temp > 220.0 {
                (Color32::from_rgb(245, 96, 24), Color32::from_rgb(120, 26, 14), Color32::from_rgb(255, 224, 92), Color32::from_rgb(168, 42, 14))
            } else {
                (Color32::from_rgb(142, 102, 68), Color32::from_rgb(52, 34, 22), Color32::from_rgb(184, 144, 104), Color32::from_rgb(92, 64, 42))
            };
            rock_mesh.add_colored_rect(rect, s_fill);
            rock_mesh.add_colored_rect(EguiRect::from_min_max(Pos2::new(rect.min.x, rect.max.y - (r * 0.45).max(2.0)), rect.max), s_shadow);
            mesh_rect_outline(&mut rock_mesh, rect, 1.5_f32, s_stroke);
            rock_mesh.add_colored_rect(
                EguiRect::from_min_size(rect.min + EguiVec2::splat(1.5), EguiVec2::splat((r * 0.65).max(2.0))),
                s_hi,
            );
        } else if p.kind == ParticleKind::AirWave && (p.is_scythe || p.vel.len_sq() > 260.0 * 260.0) {
            let tail = to_s(p.pos - p.vel.normalized() * if p.is_scythe { 28.0 } else { 18.0 });
            let head = to_s(p.pos);
            let col = if p.is_scythe {
                Color32::from_rgba_unmultiplied(245, 254, 255, 225)
            } else {
                Color32::from_rgba_unmultiplied(216, 242, 255, 125)
            };
            mesh_segment(&mut rock_mesh, tail, head, if p.is_scythe { 2.6 * scale } else { 1.4 * scale }, col);
        } else if p.kind == ParticleKind::IceShard {
            let ang = if p.vel.len_sq() > 25.0 { p.vel.y.atan2(p.vel.x) } else { 0.45 };
            let (sa, ca) = ang.sin_cos();
            let hw = p.radius * 1.55;
            let hh = p.radius * 0.72;
            let q0 = to_s(rot_pt(p.pos, hw, 0.0, ca, sa));
            let q1 = to_s(rot_pt(p.pos, -hw * 0.25, hh, ca, sa));
            let q2 = to_s(rot_pt(p.pos, -hw, 0.0, ca, sa));
            let q3 = to_s(rot_pt(p.pos, -hw * 0.25, -hh, ca, sa));
            mesh_quad(&mut rock_mesh, q0, q1, q2, q3, Color32::from_rgba_unmultiplied(156, 234, 255, 232));
            let edge = Color32::from_rgb(42, 138, 216);
            mesh_segment(&mut rock_mesh, q0, q1, 1.4, edge);
            mesh_segment(&mut rock_mesh, q1, q2, 1.4, edge);
            mesh_segment(&mut rock_mesh, q2, q3, 1.4, edge);
            mesh_segment(&mut rock_mesh, q3, q0, 1.4, edge);
            mesh_segment(&mut rock_mesh, q0, q3, 1.2, Color32::from_rgb(242, 253, 255));
        } else if p.kind == ParticleKind::Ice && p.stress > 0.22 {
            let r = p.radius * 0.95;
            let c0 = to_s(p.pos + Vec2::new(-r, -r * 0.6));
            let c1 = to_s(p.pos + Vec2::new(r * 0.15, r * 0.25));
            let c2 = to_s(p.pos + Vec2::new(r * 0.9, -r * 0.35));
            let crack_c = Color32::from_rgb(240, 252, 255);
            mesh_segment(&mut rock_mesh, c0, c1, 1.4, crack_c);
            if p.stress > 0.55 {
                mesh_segment(&mut rock_mesh, c1, c2, 1.4, crack_c);
            }
        } else if p.kind == ParticleKind::Mud {
            let r = p.radius * scale;
            let c = to_s(p.pos);
            painter.circle_filled(c, r * 1.15, Color32::from_rgb(92, 64, 38));
            painter.circle_stroke(c, r * 1.15, Stroke::new(1.2_f32, Color32::from_rgb(52, 34, 20)));
        }
    }

    // 5. True Rotated Rigid-Body Earth/Basalt/Obsidian/Ice Blocks with Strata, Bevels & Progressive Cracks!
    for blk in &arena.blocks {
        let h_t = blk.heat.clamp(0.0, 1.0);
        let (fill, hi, shade, border) = if blk.is_basalt {
            (
                Color32::from_rgb(lerp_u8(52, 210, h_t), lerp_u8(60, 102, h_t), lerp_u8(74, 46, h_t)),
                Color32::from_rgb(lerp_u8(136, 255, h_t), lerp_u8(162, 184, h_t), lerp_u8(194, 96, h_t)),
                Color32::from_rgb(30, 36, 48),
                Color32::from_rgb(16, 20, 30),
            )
        } else if blk.is_obsidian {
            (
                Color32::from_rgb(36, 26, 56),
                Color32::from_rgb(148, 98, 232),
                Color32::from_rgb(22, 14, 38),
                Color32::from_rgb(14, 8, 24),
            )
        } else if blk.is_ice {
            (
                Color32::from_rgba_unmultiplied(154, 228, 255, 218),
                Color32::from_rgb(242, 253, 255),
                Color32::from_rgba_unmultiplied(84, 178, 232, 220),
                Color32::from_rgb(56, 152, 218),
            )
        } else {
            (
                Color32::from_rgb(lerp_u8(136, 255, h_t), lerp_u8(98, 108, h_t), lerp_u8(68, 22, h_t)),
                Color32::from_rgb(lerp_u8(176, 255, h_t), lerp_u8(136, 174, h_t), lerp_u8(98, 54, h_t)),
                Color32::from_rgb(lerp_u8(94, 195, h_t), lerp_u8(66, 62, h_t), lerp_u8(44, 16, h_t)),
                Color32::from_rgb(lerp_u8(54, 230, h_t), lerp_u8(36, 72, h_t), lerp_u8(22, 18, h_t)),
            )
        };

        let (sin_a, cos_a) = blk.angle.sin_cos();
        let hw = blk.w * 0.5;
        let hh = blk.h * 0.5;
        let q0 = to_s(rot_pt(blk.pos, -hw, -hh, cos_a, sin_a));
        let q1 = to_s(rot_pt(blk.pos, hw, -hh, cos_a, sin_a));
        let q2 = to_s(rot_pt(blk.pos, hw, hh, cos_a, sin_a));
        let q3 = to_s(rot_pt(blk.pos, -hw, hh, cos_a, sin_a));
        mesh_quad(&mut rock_mesh, q0, q1, q2, q3, fill);

        // Geological lower-half strata band / metallic basalt grain / ice refraction sheen
        let s0 = to_s(rot_pt(blk.pos, -hw + 2.0, 0.0, cos_a, sin_a));
        let s1 = to_s(rot_pt(blk.pos, hw - 2.0, 0.0, cos_a, sin_a));
        let s2 = to_s(rot_pt(blk.pos, hw - 2.0, hh - 2.0, cos_a, sin_a));
        let s3 = to_s(rot_pt(blk.pos, -hw + 2.0, hh - 2.0, cos_a, sin_a));
        mesh_quad(&mut rock_mesh, s0, s1, s2, s3, shade);

        if blk.is_basalt || blk.is_obsidian || blk.is_ice {
            let g0 = to_s(rot_pt(blk.pos, -hw * 0.65, -hh * 0.65, cos_a, sin_a));
            let g1 = to_s(rot_pt(blk.pos, hw * 0.45, hh * 0.45, cos_a, sin_a));
            mesh_segment(&mut rock_mesh, g0, g1, 2.2 * scale, Color32::from_rgba_unmultiplied(hi.r(), hi.g(), hi.b(), 145));
        } else if blk.w >= 46.0 {
            let v0 = to_s(rot_pt(blk.pos, -hw * 0.72, -hh * 0.15, cos_a, sin_a));
            let v1 = to_s(rot_pt(blk.pos, hw * 0.68, hh * 0.18, cos_a, sin_a));
            mesh_segment(&mut rock_mesh, v0, v1, 2.2 * scale, hi);
        }

        mesh_segment(&mut rock_mesh, q0, q1, 2.0, border);
        mesh_segment(&mut rock_mesh, q1, q2, 2.0, border);
        mesh_segment(&mut rock_mesh, q2, q3, 2.0, border);
        mesh_segment(&mut rock_mesh, q3, q0, 2.0, border);

        let inner_tl = to_s(rot_pt(blk.pos, -hw + 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_tr = to_s(rot_pt(blk.pos, hw - 3.0, -hh + 3.0, cos_a, sin_a));
        let inner_bl = to_s(rot_pt(blk.pos, -hw + 3.0, hh - 3.0, cos_a, sin_a));
        mesh_segment(&mut rock_mesh, inner_tl, inner_tr, 2.0, hi);
        mesh_segment(&mut rock_mesh, inner_tl, inner_bl, 2.0, hi);

        let dmg_frac = if blk.max_hp > 0.0 { (1.0 - blk.hp / blk.max_hp).clamp(0.0, 1.0) } else { 0.0 };
        if blk.is_ice {
            let ice_stress = dmg_frac.max(h_t);
            if ice_stress > 0.16 {
                let ice_crack = Color32::from_rgb(244, 254, 255);
                let deep_crack = Color32::from_rgb(42, 112, 178);
                let c0 = to_s(rot_pt(blk.pos, -hw * 0.55, -hh * 0.42, cos_a, sin_a));
                let c1 = to_s(rot_pt(blk.pos, -hw * 0.05, 0.0, cos_a, sin_a));
                let c2 = to_s(rot_pt(blk.pos, hw * 0.55, hh * 0.36, cos_a, sin_a));
                mesh_segment(&mut rock_mesh, c0, c1, 2.0, deep_crack);
                mesh_segment(&mut rock_mesh, c0, c1, 1.2, ice_crack);
                mesh_segment(&mut rock_mesh, c1, c2, 1.8, ice_crack);
                if ice_stress > 0.45 {
                    let b0 = to_s(rot_pt(blk.pos, hw * 0.42, -hh * 0.38, cos_a, sin_a));
                    let b1 = to_s(rot_pt(blk.pos, -hw * 0.36, hh * 0.45, cos_a, sin_a));
                    mesh_segment(&mut rock_mesh, c1, b0, 1.6, ice_crack);
                    mesh_segment(&mut rock_mesh, c1, b1, 1.6, deep_crack);
                }
            }
        } else if dmg_frac > 0.14 || h_t > 0.38 {
            let crack_col = if h_t > 0.38 {
                Color32::from_rgb(255, 224, 88)
            } else {
                Color32::from_rgb(38, 24, 16)
            };
            let c0 = to_s(rot_pt(blk.pos, -hw * 0.42, -hh * 0.36, cos_a, sin_a));
            let c1 = to_s(rot_pt(blk.pos, 0.0, 2.0, cos_a, sin_a));
            let c2 = to_s(rot_pt(blk.pos, hw * 0.46, hh * 0.32, cos_a, sin_a));
            let width = if dmg_frac > 0.55 { 2.2 } else { 1.5 };
            mesh_segment(&mut rock_mesh, c0, c1, width, crack_col);
            mesh_segment(&mut rock_mesh, c1, c2, width, crack_col);
            if dmg_frac > 0.36 {
                let d0 = to_s(rot_pt(blk.pos, hw * 0.38, -hh * 0.42, cos_a, sin_a));
                let d1 = to_s(rot_pt(blk.pos, -hw * 0.34, hh * 0.42, cos_a, sin_a));
                mesh_segment(&mut rock_mesh, c1, d0, 1.4, crack_col);
                mesh_segment(&mut rock_mesh, c1, d1, 1.4, crack_col);
            }
        }
    }
    if !rock_mesh.indices.is_empty() {
        painter.add(Shape::mesh(rock_mesh));
    }

    // 5b. EarthShard -> EarthBlock Magnetic Gathering Tethers & Fusion Shockwave Pulses!
    for b in &arena.benders {
        if b.earth_sustain_active && b.is_alive() {
            let center = b.earth_sustain_pos;
            let r2 = (b.earth_sustain_radius * 2.4).powi(2);
            let sc = to_s(center);
            let tether_col = Color32::from_rgba_unmultiplied(224, 186, 108, 125);
            for p in &arena.particles {
                if p.kind == ParticleKind::EarthShard && p.shield_orbit <= 0.0 && (p.pos - center).len_sq() <= r2 {
                    painter.line_segment([to_s(p.pos), sc], Stroke::new(1.3_f32 * scale, tether_col));
                }
            }
        }
    }
    for fx in &arena.earth_fusions {
        let t = (1.0 - fx.life / fx.max_life.max(0.01)).clamp(0.0, 1.0);
        let alpha = ((1.0 - t) * 230.0) as u8;
        let c = to_s(fx.pos);
        let (ring_col, core_col) = if fx.is_basalt {
            (
                Color32::from_rgba_unmultiplied(136, 206, 255, alpha),
                Color32::from_rgba_unmultiplied(164, 224, 255, (alpha as f32 * 0.35) as u8),
            )
        } else {
            (
                Color32::from_rgba_unmultiplied(238, 196, 112, alpha),
                Color32::from_rgba_unmultiplied(214, 168, 88, (alpha as f32 * 0.35) as u8),
            )
        };
        let impl_r = (fx.radius * (1.35 - 0.85 * t)).max(8.0) * scale;
        let exp_r = (fx.radius * (0.45 + 1.05 * t)) * scale;
        painter.circle_filled(c, exp_r * 0.65, core_col);
        painter.circle_stroke(c, impl_r, Stroke::new(2.4_f32 * scale, ring_col));
        painter.circle_stroke(c, exp_r, Stroke::new(1.8_f32 * scale, ring_col));
        let rays = 6usize;
        for k in 0..rays {
            let ang = k as f32 * (std::f32::consts::TAU / rays as f32) + t * 0.6;
            let (sa, ca) = ang.sin_cos();
            let p0 = Pos2::new(c.x + ca * (impl_r * 0.55), c.y + sa * (impl_r * 0.55));
            let p1 = Pos2::new(c.x + ca * (exp_r * 1.05), c.y + sa * (exp_r * 1.05));
            painter.line_segment([p0, p1], Stroke::new(2.0_f32 * scale, ring_col));
        }
    }

    // 6. Forked Multi-Branch Golden Lightning Bolts + Impact Flash
    if !arena.bolts.is_empty() {
        RENDER_SCRATCH.with(|cell| {
            let pts = &mut cell.borrow_mut().pts;
            for (bi, bolt) in arena.bolts.iter().enumerate() {
                if bolt.points.len() >= 2 {
                    pts.clear();
                    pts.extend(bolt.points.iter().map(|&p| to_s(p)));
                    painter.add(Shape::line(pts.clone(), Stroke::new(7.5_f32 * scale, Color32::from_rgba_unmultiplied(190, 128, 12, 155))));
                    painter.add(Shape::line(pts.clone(), Stroke::new(3.8_f32 * scale, Color32::from_rgb(255, 226, 56))));
                    painter.add(Shape::line(pts.clone(), Stroke::new(1.6_f32 * scale, Color32::from_rgb(255, 254, 224))));
                    if bolt.points.len() >= 4 {
                        let mid = bolt.points[bolt.points.len() / 2];
                        let side = if bi % 2 == 0 { 1.0 } else { -1.0 };
                        let fork = mid + Vec2::new(side * 34.0, 28.0);
                        painter.line_segment([to_s(mid), to_s(fork)], Stroke::new(2.0 * scale, Color32::from_rgb(255, 232, 118)));
                    }
                    if let Some(&end) = bolt.points.last() {
                        painter.circle_filled(to_s(end), 18.0 * scale, Color32::from_rgba_unmultiplied(255, 240, 132, 130));
                    }
                }
            }
        });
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

    // 8. VFX Sparks & Dynamic Weather Batched in a Single Mesh
    let mut fx_mesh = alloc_mesh(256, 384);
    for sp in &arena.vfx {
        let a = ((sp.life / sp.max_life.max(0.01)).clamp(0.0, 1.0) * 235.0) as u8;
        let sz = sp.size * scale;
        fx_mesh.add_colored_rect(EguiRect::from_center_size(to_s(sp.pos), EguiVec2::splat(sz)), rgb(sp.color, a));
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

    // 9b. Dynamic Weather Visual Overlay (Rain, Snow, Storm) batched into fx_mesh
    match arena.weather {
        Weather::Rain | Weather::Storm => {
            let count = if arena.weather == Weather::Storm { 95 } else { 55 };
            let slant = if arena.weather == Weather::Storm { 14.0 } else { 5.0 };
            let rcol = Color32::from_rgba_unmultiplied(178, 216, 255, 115);
            for i in 0..count {
                let rx = (i as f32 * 97.3 + time_sec as f32 * (260.0 + slant * 25.0)) % WORLD_W;
                let ry = (i as f32 * 131.7 + time_sec as f32 * 820.0) % WORLD_H;
                mesh_segment(
                    &mut fx_mesh,
                    to_s(Vec2::new(rx, ry)),
                    to_s(Vec2::new(rx + slant, ry + 20.0)),
                    1.3_f32,
                    rcol,
                );
            }
        }
        Weather::Snow => {
            let scol = Color32::from_rgba_unmultiplied(240, 248, 255, 195);
            for i in 0..65 {
                let sx = (i as f32 * 113.1 + (time_sec as f32 * 45.0) + (time_sec as f32 * 2.0 + i as f32).sin() * 22.0).rem_euclid(WORLD_W);
                let sy = (i as f32 * 89.7 + time_sec as f32 * 110.0) % WORLD_H;
                fx_mesh.add_colored_rect(rect_s(sx, sy, 4.0, 4.0), scol);
            }
        }
        Weather::Clear => {}
    }
    if !fx_mesh.indices.is_empty() {
        painter.add(Shape::mesh(fx_mesh));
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

    draw_scenic_background(painter, time_of_day, time_sec, ox, oy, scale, 0.0, &to_s, &rect_s);

    // 2. Grass Island Stage (batched into 1 Mesh)
    {
        let mut stage_mesh = alloc_mesh(12, 18);
        let w = TERRAIN_COLS as f32 * TERRAIN_COL_W + 0.5;
        let top_y = FLOOR_Y;
        let h = WORLD_H - top_y;
        stage_mesh.add_colored_rect(rect_s(STAGE_LEFT, top_y, w, h), Color32::from_rgb(110, 80, 56));
        stage_mesh.add_colored_rect(rect_s(STAGE_LEFT, top_y, w, 9.0), Color32::from_rgb(94, 174, 62));
        stage_mesh.add_colored_rect(rect_s(STAGE_LEFT, top_y + 9.0, w, 4.0), Color32::from_rgb(64, 126, 44));
        painter.add(Shape::mesh(stage_mesh));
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

    // 4. Real 240x135 Elemental Metaballs (zero-alloc reused layers + 1 batched Mesh)
    RENDER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare();
        let [ref mut f_water, _, ref mut f_fire, ref mut f_bfire, ref mut f_air, _] = scratch.layers;
        for p in &fx_arena.particles {
            match p.kind {
                ParticleKind::Water => splat_field(f_water, p.pos, 22.0, 1.05),
                ParticleKind::Fire => splat_field(f_fire, p.pos, 20.0, 1.10),
                ParticleKind::BlueFire => splat_field(f_bfire, p.pos, 20.0, 1.15),
                ParticleKind::AirWave => splat_field(f_air, p.pos, 18.0, 0.90),
                _ => {}
            }
        }
        let mut meta_mesh = alloc_mesh(1024, 1536);
        if f_air.dirty {
            draw_metaball_layer_4(
                &mut meta_mesh, f_air, ox, oy, scale, 0.32, 0.65, 1.12, 1.70,
                Color32::from_rgba_unmultiplied(162, 190, 214, 110),
                Color32::from_rgba_unmultiplied(196, 222, 242, 165),
                Color32::from_rgba_unmultiplied(226, 242, 254, 205),
                Color32::from_rgba_unmultiplied(246, 252, 255, 235),
            );
        }
        if f_water.dirty {
            draw_metaball_layer_4(
                &mut meta_mesh, f_water, ox, oy, scale, 0.38, 0.74, 1.32, 2.05,
                Color32::from_rgb(122, 216, 255), Color32::from_rgb(46, 162, 250),
                Color32::from_rgb(24, 114, 228), Color32::from_rgb(14, 78, 178),
            );
        }
        if f_fire.dirty {
            draw_metaball_layer_4(
                &mut meta_mesh, f_fire, ox, oy, scale, 0.36, 0.70, 1.22, 1.85,
                Color32::from_rgb(198, 46, 16), Color32::from_rgb(255, 128, 20),
                Color32::from_rgb(255, 214, 58), Color32::from_rgb(255, 250, 196),
            );
        }
        if f_bfire.dirty {
            draw_metaball_layer_4(
                &mut meta_mesh, f_bfire, ox, oy, scale, 0.36, 0.70, 1.22, 1.85,
                Color32::from_rgb(18, 86, 212), Color32::from_rgb(48, 186, 255),
                Color32::from_rgb(156, 236, 255), Color32::from_rgb(240, 252, 255),
            );
        }
        if !meta_mesh.indices.is_empty() {
            painter.add(Shape::mesh(meta_mesh));
        }
    });

    // 5. Rising Earth Pillars / Blocks during Earthbender ascent (batched Mesh)
    if !fx_arena.blocks.is_empty() {
        let mut blk_mesh = Mesh::default();
        let fill = Color32::from_rgb(136, 98, 68);
        let stroke_col = Color32::from_rgb(58, 38, 24);
        for blk in &fx_arena.blocks {
            let r = rect_s(blk.pos.x - blk.w * 0.5, blk.pos.y - blk.h * 0.5, blk.w, blk.h);
            blk_mesh.add_colored_rect(r, fill);
            mesh_rect_outline(&mut blk_mesh, r, 2.0, stroke_col);
        }
        painter.add(Shape::mesh(blk_mesh));
    }

    // 6. Draw all 3 Medalists!
    for b in medalists {
        draw_bender(painter, b, scale, &to_s, &rect_s, time_sec);
    }

    // 7. Celebratory VFX Fireworks & Elemental Sparks! (batched Mesh)
    if !fx_arena.vfx.is_empty() {
        let mut vfx_mesh = Mesh::default();
        for sp in &fx_arena.vfx {
            let a = ((sp.life / sp.max_life.max(0.01)).clamp(0.0, 1.0) * 245.0) as u8;
            vfx_mesh.add_colored_rect(
                EguiRect::from_center_size(to_s(sp.pos), EguiVec2::splat(sp.size * scale)),
                rgb(sp.color, a),
            );
        }
        if !vfx_mesh.indices.is_empty() {
            painter.add(Shape::mesh(vfx_mesh));
        }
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
        let b0 = to_s(rot_pt(b.pos, -hw, -hh, cos_a, sin_a));
        let b1 = to_s(rot_pt(b.pos, hw, -hh, cos_a, sin_a));
        let b2 = to_s(rot_pt(b.pos, hw, hh, cos_a, sin_a));
        let b3 = to_s(rot_pt(b.pos, -hw, hh, cos_a, sin_a));
        let f0 = to_s(rot_pt(b.pos, -hw + 2.0, -hh + 2.0, cos_a, sin_a));
        let f1 = to_s(rot_pt(b.pos, hw - 2.0, -hh + 2.0, cos_a, sin_a));
        let f2 = to_s(rot_pt(b.pos, hw - 2.0, -hh + 20.0, cos_a, sin_a));
        let f3 = to_s(rot_pt(b.pos, -hw + 2.0, -hh + 20.0, cos_a, sin_a));
        let mut mesh = Mesh::default();
        mesh_quad(&mut mesh, b0, b1, b2, b3, Color32::from_rgb(128, 132, 138));
        let border = Color32::from_rgb(28, 30, 36);
        mesh_segment(&mut mesh, b0, b1, 2.0, border);
        mesh_segment(&mut mesh, b1, b2, 2.0, border);
        mesh_segment(&mut mesh, b2, b3, 2.0, border);
        mesh_segment(&mut mesh, b3, b0, 2.0, border);
        mesh_quad(&mut mesh, f0, f1, f2, f3, Color32::from_rgb(178, 182, 188));
        painter.add(Shape::mesh(mesh));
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
        let top = Pos2::new(cur2_s.x, cur2_s.y - dr);
        let right = Pos2::new(cur2_s.x + dr, cur2_s.y);
        let bottom = Pos2::new(cur2_s.x, cur2_s.y + dr);
        let left = Pos2::new(cur2_s.x - dr, cur2_s.y);
        let d_stroke = Stroke::new(2.0_f32, l_col);
        painter.line_segment([top, right], d_stroke);
        painter.line_segment([right, bottom], d_stroke);
        painter.line_segment([bottom, left], d_stroke);
        painter.line_segment([left, top], d_stroke);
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

    if b.fire_sustain_active {
        let fc = to_s(b.fire_sustain_pos);
        let ct = b.fire_compress_charge.clamp(0.0, 1.0);
        let pulse = 1.0 + (time_sec as f32 * (if b.fire_compressing { 14.0 } else { 6.5 })).sin() * 0.06;
        let field_r = if b.fire_compressing {
            (b.fire_sustain_radius * (1.0 - 0.48 * ct)).max(24.0)
        } else {
            b.fire_sustain_radius * 0.56
        };
        let outer_col = Color32::from_rgba_unmultiplied(
            lerp_u8(255, 64, ct),
            lerp_u8(152, 218, ct),
            lerp_u8(48, 255, ct),
            if b.fire_compressing { 165 } else { 105 },
        );
        let fill_col = Color32::from_rgba_unmultiplied(
            lerp_u8(255, 56, ct),
            lerp_u8(120, 188, ct),
            lerp_u8(24, 255, ct),
            if b.fire_compressing { 34 } else { 18 },
        );
        painter.circle_filled(fc, field_r * scale * pulse, fill_col);
        painter.circle_stroke(fc, field_r * scale * pulse, Stroke::new(1.6_f32, outer_col));
        // Magnetic orbital containment ticks
        let spin = time_sec as f32 * if b.fire_compressing { 5.5 } else { 2.4 };
        for k in 0..4usize {
            let a = spin + k as f32 * std::f32::consts::FRAC_PI_2;
            let (sa, ca) = a.sin_cos();
            let p0 = Pos2::new(fc.x + ca * (field_r * 0.86 * scale), fc.y + sa * (field_r * 0.86 * scale));
            let p1 = Pos2::new(fc.x + ca * (field_r * 1.04 * scale), fc.y + sa * (field_r * 1.04 * scale));
            painter.line_segment([p0, p1], Stroke::new(2.0_f32, outer_col));
        }
        if ct > 0.05 {
            painter.circle_stroke(
                fc,
                (field_r * (0.28 + 0.5 * (1.0 - ct))) * scale,
                Stroke::new(2.2_f32, Color32::from_rgb(138, 238, 255)),
            );
        }
    }

    if b.air_sustain_active {
        let ac = to_s(b.air_sustain_pos);
        let field_r = b.air_sustain_radius.max(70.0) * 0.68;
        let pulse = 1.0 + (time_sec as f32 * 8.0).sin() * 0.05;
        let outer_col = Color32::from_rgba_unmultiplied(186, 240, 255, 195);
        let fill_col = Color32::from_rgba_unmultiplied(150, 224, 255, 22);
        painter.circle_filled(ac, field_r * scale * pulse, fill_col);
        painter.circle_stroke(ac, field_r * scale * pulse, Stroke::new(1.5_f32, outer_col));
        let spin = time_sec as f32 * 4.8;
        for k in 0..4usize {
            let a0 = spin + k as f32 * std::f32::consts::FRAC_PI_2;
            let a1 = a0 + 0.72;
            let r_arc = field_r * 0.78 * scale;
            let p0 = Pos2::new(ac.x + a0.cos() * r_arc, ac.y + a0.sin() * r_arc);
            let p1 = Pos2::new(ac.x + a1.cos() * (r_arc * 0.92), ac.y + a1.sin() * (r_arc * 0.92));
            painter.line_segment([p0, p1], Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(220, 250, 255, 210)));
        }
    }

    if b.earth_sustain_active {
        let ec = to_s(b.earth_sustain_pos);
        let frac = (b.earth_cluster_count as f32 / 6.0).clamp(0.0, 1.0);
        let field_r = (b.earth_sustain_radius * (0.72 - 0.22 * frac)).max(32.0);
        let outer_col = Color32::from_rgba_unmultiplied(
            lerp_u8(192, 248, frac),
            lerp_u8(152, 214, frac),
            lerp_u8(94, 112, frac),
            180,
        );
        let fill_col = Color32::from_rgba_unmultiplied(186, 146, 86, if frac > 0.65 { 34 } else { 18 });
        painter.circle_filled(ec, field_r * scale, fill_col);
        painter.circle_stroke(ec, field_r * scale, Stroke::new(1.7_f32, outer_col));
        let spin = time_sec as f32 * (2.6 + frac * 3.0);
        for k in 0..4usize {
            let a = spin + k as f32 * std::f32::consts::FRAC_PI_2;
            let (sa, ca) = a.sin_cos();
            let p0 = Pos2::new(ec.x + ca * (field_r * 0.68 * scale), ec.y + sa * (field_r * 0.68 * scale));
            let p1 = Pos2::new(ec.x + ca * (field_r * 1.02 * scale), ec.y + sa * (field_r * 1.02 * scale));
            painter.line_segment([p0, p1], Stroke::new(2.0_f32, outer_col));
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
    let chi_col = if b.element == Element::Earth && b.earth_grounded {
        Color32::from_rgb(134, 224, 128)
    } else {
        Color32::from_rgb(76, 184, 255)
    };
    painter.rect_filled(rect_s(bar_x, bar_y + 8.5, bar_w * chi_frac, 3.0), Rounding::ZERO, chi_col);
}
