use crate::rl::BrainPool;
use crate::sim::{Arena, Element};
use rayon::prelude::*;

#[derive(Debug, Clone, Default)]
pub struct MatchupResult {
    pub wins_a: u32,
    pub wins_b: u32,
    pub draws: u32,
}

#[derive(Debug, Clone)]
pub struct TournamentSummary {
    /// `matrix[a][b]` = results of Element `a` vs Element `b`
    pub matrix: [[MatchupResult; Element::COUNT]; Element::COUNT],
    /// Ranked list of `(Element, total_wins, total_games, win_rate)`
    pub leaderboard: Vec<(Element, u32, u32, f32)>,
}

/// Run a full round-robin tournament across all 5 elements (Fire, Water, Earth, Air, Avatar)
/// in parallel using Rayon.
pub fn run_round_robin(pool: &BrainPool, rounds_per_pair: u32) -> TournamentSummary {
    let mut pairs = Vec::new();
    for a in 0..Element::COUNT {
        for b in (a + 1)..Element::COUNT {
            pairs.push((a, b));
        }
    }

    let results: Vec<(usize, usize, MatchupResult)> = pairs
        .into_par_iter()
        .map(|(a, b)| {
            let ea = Element::from_index(a);
            let eb = Element::from_index(b);
            let mut res = MatchupResult::default();
            let mut rng = rand::thread_rng();

            for r in 0..rounds_per_pair {
                // Alternate spawn sides for fairness
                let swapped = r % 2 == 1;
                let (e0, e1) = if swapped { (eb, ea) } else { (ea, eb) };
                let mut arena = Arena::new(e0, e1, false);

                loop {
                    let obs0 = arena.observe(0);
                    let obs1 = arena.observe(1);
                    // Sample stochastically so matches are varied and realistic
                    let (act0, _, _) = pool.net(e0).sample_action(&obs0, &mut rng);
                    let (act1, _, _) = pool.net(e1).sample_action(&obs1, &mut rng);
                    let out = arena.step([act0, act1]);
                    if out.done {
                        match out.winner {
                            Some(0) => {
                                if swapped {
                                    res.wins_b += 1;
                                } else {
                                    res.wins_a += 1;
                                }
                            }
                            Some(1) => {
                                if swapped {
                                    res.wins_a += 1;
                                } else {
                                    res.wins_b += 1;
                                }
                            }
                            _ => res.draws += 1,
                        }
                        break;
                    }
                }
            }
            (a, b, res)
        })
        .collect();

    let mut matrix: [[MatchupResult; Element::COUNT]; Element::COUNT] =
        std::array::from_fn(|_| std::array::from_fn(|_| MatchupResult::default()));
    let mut total_wins = [0u32; Element::COUNT];
    let mut total_games = [0u32; Element::COUNT];

    for (a, b, res) in results {
        total_wins[a] += res.wins_a;
        total_wins[b] += res.wins_b;
        let games = res.wins_a + res.wins_b + res.draws;
        total_games[a] += games;
        total_games[b] += games;

        matrix[a][b] = res.clone();
        matrix[b][a] = MatchupResult {
            wins_a: res.wins_b,
            wins_b: res.wins_a,
            draws: res.draws,
        };
    }

    let mut leaderboard: Vec<(Element, u32, u32, f32)> = Element::ALL
        .iter()
        .map(|&e| {
            let i = e.index();
            let wr = if total_games[i] > 0 {
                total_wins[i] as f32 / total_games[i] as f32
            } else {
                0.0
            };
            (e, total_wins[i], total_games[i], wr)
        })
        .collect();
    leaderboard.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));

    TournamentSummary {
        matrix,
        leaderboard,
    }
}
