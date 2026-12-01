use crate::rl::BrainPool;
use crate::sim::{Arena, Element};
use rayon::prelude::*;

#[derive(Debug, Clone, Default)]
pub struct SeriesResult {
    pub a: Option<Element>,
    pub b: Option<Element>,
    pub wins_a: u32,
    pub wins_b: u32,
    pub draws: u32,
}

impl SeriesResult {
    pub fn winner(&self) -> Option<Element> {
        if self.wins_a >= self.wins_b {
            self.a
        } else {
            self.b
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoTournamentSummary {
    /// 4-element round-robin Best-of-3 results (Winter, Everest, Fenix, Avian)
    pub group_matches: Vec<SeriesResult>,
    /// Group stage standings `(Element, series_wins, series_losses)`
    pub group_standings: Vec<(Element, u32, u32)>,
    /// Best-of-5 Grand Final between top 2 of the 4 base elements
    pub grand_final: SeriesResult,
    /// Best-of-7 Grand Grand Final: Champion vs Aaizen the Avatar!
    pub grand_grand_final: SeriesResult,
    /// Final Podium `[1st, 2nd, 3rd]` (matching video's podium at 09:08!)
    pub podium: [Element; 3],
}

fn play_series(pool: &BrainPool, ea: Element, eb: Element, first_to: u32) -> SeriesResult {
    let mut rng = rand::thread_rng();
    let mut wins_a = 0u32;
    let mut wins_b = 0u32;
    let mut draws = 0u32;
    let mut game = 0u32;

    while wins_a < first_to && wins_b < first_to && game < first_to * 3 {
        let swapped = game % 2 == 1;
        let (e0, e1) = if swapped { (eb, ea) } else { (ea, eb) };
        let mut arena = Arena::new(e0, e1, false);
        loop {
            let obs0 = arena.observe_with_memory(0);
            let obs1 = arena.observe_with_memory(1);
            let (ca0, _, _, nm0) = pool.net(e0).sample_action_mem(&obs0, &arena.benders[0].mem, &mut rng);
            arena.benders[0].mem = nm0;
            let (ca1, _, _, nm1) = pool.net(e1).sample_action_mem(&obs1, &arena.benders[1].mem, &mut rng);
            arena.benders[1].mem = nm1;
            let act0 = arena.unmirror_action(0, ca0);
            let act1 = arena.unmirror_action(1, ca1);
            let out = arena.step_repeated([act0, act1]);
            if out.done {
                match out.winner {
                    Some(0) => {
                        if swapped { wins_b += 1; } else { wins_a += 1; }
                    }
                    Some(1) => {
                        if swapped { wins_a += 1; } else { wins_b += 1; }
                    }
                    _ => draws += 1,
                }
                break;
            }
        }
        game += 1;
    }

    SeriesResult {
        a: Some(ea),
        b: Some(eb),
        wins_a,
        wins_b,
        draws,
    }
}

/// Runs the exact tournament structure from the video:
/// 1. 4-Element Round-Robin (Best of 3: Winter, Everest, Fenix, Avian)
/// 2. Top 2 advance to Best-of-5 Grand Final
/// 3. Grand Final winner faces **Aaizen the Avatar** in a Best-of-7 **Grand Grand Final**!
pub fn run_video_tournament(pool: &BrainPool) -> VideoTournamentSummary {
    let pairs = [
        (Element::Fire, Element::Air),
        (Element::Water, Element::Earth),
        (Element::Water, Element::Fire),
        (Element::Earth, Element::Air),
        (Element::Water, Element::Air),
        (Element::Earth, Element::Fire),
    ];

    let group_matches: Vec<SeriesResult> = pairs
        .par_iter()
        .map(|&(ea, eb)| play_series(pool, ea, eb, 2))
        .collect();

    let mut sw = [0u32; 4];
    let mut sl = [0u32; 4];
    for m in &group_matches {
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

    let mut group_standings: Vec<(Element, u32, u32)> = Element::BASE_FOUR
        .iter()
        .map(|&e| (e, sw[e.index()], sl[e.index()]))
        .collect();
    group_standings.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));

    let finalist_1 = group_standings[0].0;
    let finalist_2 = group_standings[1].0;
    let grand_final = play_series(pool, finalist_1, finalist_2, 3);
    let elem_champ = grand_final.winner().unwrap_or(finalist_1);
    let elem_runner_up = if elem_champ == finalist_1 { finalist_2 } else { finalist_1 };

    let grand_grand_final = play_series(pool, elem_champ, Element::Avatar, 4);
    let overall_champ = grand_grand_final.winner().unwrap_or(Element::Avatar);
    let overall_second = if overall_champ == Element::Avatar {
        elem_champ
    } else {
        Element::Avatar
    };

    VideoTournamentSummary {
        group_matches,
        group_standings,
        grand_final,
        grand_grand_final,
        podium: [overall_champ, overall_second, elem_runner_up],
    }
}
