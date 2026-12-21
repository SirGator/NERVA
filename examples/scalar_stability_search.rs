use nerva::experiment::architecture_search::scalar_stable_inhibition;
use std::num::NonZeroU32;

fn main() {
    let scale = NonZeroU32::new(8).unwrap();
    let domain = 0..=32;
    let mut admitted = 0;
    let mut largest_ratio = 0.0_f64;
    for excitation in domain.clone() {
        for inhibition in scalar_stable_inhibition(excitation, scale, domain.clone())
            .into_iter()
            .flatten()
        {
            admitted += 1;
            let multiplier =
                (i64::from(scale.get()) + excitation - inhibition) as f64 / f64::from(scale.get());
            for initial in [-3.0_f64, 0.5, 2.0] {
                let final_state = (0..32).fold(initial, |state, _| multiplier * state);
                let ratio = (final_state / initial).abs();
                largest_ratio = largest_ratio.max(ratio);
                assert!(ratio < 1.0);
            }
        }
    }
    let grid = domain.count().pow(2);
    println!(
        "grid={grid} admitted={admitted} excluded={} max_ratio={largest_ratio:.9}",
        grid - admitted
    );
}
