//! Procedural Pure-Rust Sound Effects Synthesizer (zero external audio files!).
//! Synthesizes crisp elemental waveforms (Fire crackle, Water splash, Earth rumble,
//! Air whoosh, Lightning zap, Combustion boom) played non-blockingly via `rodio`.

use crate::sim::SfxEvent;
use std::time::Instant;

#[cfg(feature = "audio")]
use rodio::{buffer::SamplesBuffer, OutputStream, OutputStreamHandle};

pub struct ProceduralAudio {
    pub enabled: bool,
    #[cfg(feature = "audio")]
    _stream: Option<OutputStream>,
    #[cfg(feature = "audio")]
    handle: Option<OutputStreamHandle>,
    last_played: [Instant; 6],
    clips: [Vec<f32>; 6],
}

impl ProceduralAudio {
    pub fn new() -> Self {
        let clips = [
            synth_fire(),
            synth_water(),
            synth_earth(),
            synth_air(),
            synth_lightning(),
            synth_explosion(),
        ];
        #[cfg(feature = "audio")]
        let (_stream, handle) = match OutputStream::try_default() {
            Ok((s, h)) => (Some(s), Some(h)),
            Err(_) => (None, None),
        };
        let now = Instant::now();
        Self {
            enabled: true,
            #[cfg(feature = "audio")]
            _stream,
            #[cfg(feature = "audio")]
            handle,
            last_played: [now; 6],
            clips,
        }
    }

    pub fn play(&mut self, ev: SfxEvent) {
        if !self.enabled {
            return;
        }
        let idx = match ev {
            SfxEvent::Fire => 0,
            SfxEvent::Water => 1,
            SfxEvent::Earth => 2,
            SfxEvent::Air => 3,
            SfxEvent::Lightning => 4,
            SfxEvent::Explosion => 5,
        };
        let cooldown_ms = match idx {
            4 | 5 => 140,
            _ => 95,
        };
        if self.last_played[idx].elapsed().as_millis() < cooldown_ms {
            return;
        }
        self.last_played[idx] = Instant::now();

        #[cfg(feature = "audio")]
        if let Some(ref handle) = self.handle {
            let src = SamplesBuffer::new(1, 22_050, self.clips[idx].clone());
            let _ = handle.play_raw(src);
        }
        #[cfg(not(feature = "audio"))]
        let _ = &self.clips[idx];
    }
}

const SR: f32 = 22_050.0;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 9) as f32 / ((1u32 << 23) as f32)) * 2.0 - 1.0
}

fn synth_fire() -> Vec<f32> {
    let n = (SR * 0.14) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0x12345678u32;
    let mut lp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (t * 8.0).min(1.0) * (1.0 - t).powf(1.4);
        let noise = lcg(&mut s);
        lp += (noise - lp) * 0.18;
        let crackle = if noise.abs() > 0.92 { noise * 0.6 } else { 0.0 };
        out.push((lp * 0.9 + crackle * 0.4) * env * 0.14);
    }
    out
}

fn synth_water() -> Vec<f32> {
    let n = (SR * 0.13) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0x9E3779B9u32;
    let mut lp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (t * 10.0).min(1.0) * (1.0 - t).powf(1.6);
        let freq = 280.0 + 520.0 * t;
        let bubble = (std::f32::consts::TAU * freq * (i as f32 / SR)).sin();
        let noise = lcg(&mut s);
        lp += (noise - lp) * 0.28;
        out.push((bubble * 0.45 + lp * 0.55) * env * 0.13);
    }
    out
}

fn synth_earth() -> Vec<f32> {
    let n = (SR * 0.18) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0xCAFEBABEu32;
    let mut lp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (1.0 - t).powf(1.8);
        let freq = 115.0 * (1.0 - t * 0.55);
        let thud = (std::f32::consts::TAU * freq * (i as f32 / SR)).sin();
        let noise = lcg(&mut s);
        lp += (noise - lp) * 0.12;
        out.push((thud * 0.72 + lp * 0.55) * env * 0.22);
    }
    out
}

fn synth_air() -> Vec<f32> {
    let n = (SR * 0.15) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0x55AA55AAu32;
    let mut prev = 0.0f32;
    let mut bp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (t * 5.0).min(1.0) * (1.0 - t).powf(1.2);
        let noise = lcg(&mut s);
        let hp = noise - prev * 0.82;
        prev = noise;
        bp += (hp - bp) * 0.24;
        out.push(bp * env * 0.15);
    }
    out
}

fn synth_lightning() -> Vec<f32> {
    let n = (SR * 0.22) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0xDEADBEEFu32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (1.0 - t).powf(1.3);
        let saw = ((i as f32 * 0.075).fract() * 2.0 - 1.0) * 0.55;
        let zap = lcg(&mut s) * 0.65;
        out.push((saw + zap) * env * 0.18);
    }
    out
}

fn synth_explosion() -> Vec<f32> {
    let n = (SR * 0.28) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = 0x77771234u32;
    let mut lp = 0.0f32;
    for i in 0..n {
        let t = i as f32 / n as f32;
        let env = (1.0 - t).powf(1.7);
        let boom = (std::f32::consts::TAU * (92.0 * (1.0 - t * 0.65)) * (i as f32 / SR)).sin();
        let noise = lcg(&mut s);
        lp += (noise - lp) * 0.16;
        out.push((boom * 0.75 + lp * 0.85) * env * 0.24);
    }
    out
}
