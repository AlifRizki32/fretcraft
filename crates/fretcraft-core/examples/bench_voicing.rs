//! Release benchmark for `Smart Auto-Capo` (`capo 0..=7`) on a 100-segment chord progression.

use std::time::Instant;

use fretcraft_core::viterbi::{encode_chord_state, ChordLabel, ChordQuality};
use fretcraft_core::voicing::{OptimizationProfile, Tuning, VoicingEngine};

fn build_100_segment_progression() -> Vec<ChordLabel> {
    use ChordQuality::{Dom7, Hdim7, Maj, Maj7, Min, Min7, Sus4};
    let cycle = [
        (6, Min),    // F#m
        (2, Maj),    // D
        (9, Maj),    // A
        (4, Maj),    // E
        (11, Min),   // Bm
        (1, Min),    // C#m
        (7, Maj),    // G
        (4, Min),    // Em
        (0, Maj),    // C
        (9, Min),    // Am
        (2, Min),    // Dm
        (7, Dom7),   // G7
        (9, Dom7),   // A7
        (2, Sus4),   // Dsus4
        (11, Hdim7), // Bm7b5
        (5, Maj7),   // Fmaj7
        (4, Min7),   // Em7
        (9, Min7),   // Am7
        (2, Dom7),   // D7
        (4, Dom7),   // E7
    ];
    (0..100)
        .map(|i| {
            let (root, q) = cycle[i % cycle.len()];
            ChordLabel::from_state(encode_chord_state(root, q), None)
        })
        .collect()
}

fn main() {
    let prog = build_100_segment_progression();
    let engine = VoicingEngine::default();

    for profile in [
        OptimizationProfile::IntermediateAdvanced,
        OptimizationProfile::Beginner,
    ] {
        let t0 = Instant::now();
        let res_cold = engine
            .optimize_auto_capo(&prog, Tuning::Eadgbe, profile)
            .expect("cold auto-capo");
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let res_warm = engine
            .optimize_auto_capo(&prog, Tuning::Eadgbe, profile)
            .expect("warm auto-capo");
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(res_cold.best_capo, res_warm.best_capo);
        println!(
            "profile={profile:?} | cold={cold_ms:.3} ms | warm={warm_ms:.3} ms | best_capo={} | best_obj={:.3}",
            res_warm.best_capo, res_warm.best_objective
        );
    }
}
