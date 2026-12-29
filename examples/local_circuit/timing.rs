//! Separate lag of the local estimate from the later weight update rate.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Timing {
    pub(super) current: bool,
    divisor: u8,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            current: false,
            divisor: 1,
        }
    }
}

impl Timing {
    pub(super) fn rate(self, completed: usize) -> f32 {
        if completed < CAPACITY {
            0.1
        } else {
            0.1 / f32::from(self.divisor)
        }
    }
    pub(super) fn name(self) -> String {
        format!(
            "{}-{}",
            if self.current { "current" } else { "last" },
            self.divisor
        )
    }

    fn schedule(self) -> Schedule {
        Schedule {
            timing: Some(self),
            plan: Some(eligibility::Plan {
                horizon: 4,
                reuse: eligibility::Reuse::All,
            }),
            ..Schedule::frequency(true, 16)
        }
    }
}

pub(super) fn record(
    evidence: &mut [PairingEvidence; N],
    window: &LocalResponse<2>,
    x: &Sample,
) -> Result<()> {
    let estimate = window.estimate(&x.input, 8., 0.01)?;
    for (e, v) in evidence.iter_mut().zip(x.event.source) {
        e.observe(v, estimate, 0.5)?;
    }
    Ok(())
}

pub(crate) fn study(args: &[String]) -> Result<()> {
    let grid = [false, true]
        .into_iter()
        .flat_map(|current| [1, 2, 4, 8].map(move |divisor| Timing { current, divisor }))
        .collect::<Vec<_>>();
    let (seeds, plans, report) = match args {
        [] => (15941..=15950, grid, Report::Search),
        [name] => {
            let best = *grid
                .iter()
                .find(|t| t.name() == *name)
                .ok_or("unknown response timing")?;
            let factor = if best.divisor == 1 { 4 } else { best.divisor };
            let mut plans = vec![best];
            plans.extend(
                grid.into_iter()
                    .filter(|t| *t != best && [1, factor].contains(&t.divisor)),
            );
            (15951..=15990, plans, Report::Confirmation)
        }
        _ => return Err("expected timing [SELECTED]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &plans.into_iter().map(Timing::schedule).collect::<Vec<_>>(),
        Environment { warm: 128, bits: 4 },
        report,
    )
}

#[test]
fn weight_schedule_only_changes_after_sixteen_completed_updates() {
    for divisor in [1, 2, 4, 8] {
        let t = Timing {
            current: true,
            divisor,
        };
        assert_eq!(t.rate(0), 0.1);
        assert_eq!(t.rate(15), 0.1);
        assert_eq!(t.rate(16), 0.1 / f32::from(divisor));
        assert_eq!(t.rate(1000), t.rate(16));
    }
}
