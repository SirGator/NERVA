//! Separate lag of the local estimate from the later weight update rate.
use super::*;

#[path = "window.rs"]
mod window;
pub(super) use window::Window;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Last,
    Current,
    Streaming,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Timing {
    pub(super) mode: Mode,
    divisor: u8,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            mode: Mode::Last,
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
            match self.mode {
                Mode::Last => "last",
                Mode::Current => "current",
                Mode::Streaming => "online",
            },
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
    let grid = [Mode::Last, Mode::Current]
        .into_iter()
        .flat_map(|mode| [1, 2, 4, 8].map(move |divisor| Timing { mode, divisor }))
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
            mode: Mode::Current,
            divisor,
        };
        assert_eq!(t.rate(0), 0.1);
        assert_eq!(t.rate(15), 0.1);
        assert_eq!(t.rate(16), 0.1 / f32::from(divisor));
        assert_eq!(t.rate(1000), t.rate(16));
    }
}

/// A planned control sees only the chosen edges and dates of birth.
/// Matched choices are identical across the two uses of each sign.
pub(super) fn alternatives(
    seed: u64,
    s: &[Source; N],
    local: &[Contact],
) -> [(&'static str, Vec<Contact>); 4] {
    let random = matched(seed, s, local);
    let mix = |keep: Polarity| {
        local
            .iter()
            .zip(&random)
            .map(|(&l, &r)| if s[l.index].p == keep { l } else { r })
            .collect()
    };
    [
        ("replay", local.to_vec()),
        ("only-e", mix(Polarity::Excitatory)),
        ("only-i", mix(Polarity::Inhibitory)),
        ("neither", random),
    ]
}

pub(crate) fn recruitment() -> Result<()> {
    let make = |mode, divisor| Timing { mode, divisor }.schedule();
    execute(
        15991..=16070,
        &FREQ,
        &[
            make(Mode::Current, 2),
            make(Mode::Last, 2),
            make(Mode::Current, 1),
        ],
        Environment { warm: 128, bits: 4 },
        Report::Recruitment,
    )
}

#[test]
fn replacements_keep_sign_timing_and_identity_in_the_other_arm() {
    let seed = 15991;
    let s = sources(seed);
    let contacts: Vec<_> = (0..16)
        .map(|index| Contact {
            index,
            born: index + 1,
        })
        .collect();
    let [(_, replay), (_, e), (_, i), (_, random)] = alternatives(seed, &s, &contacts);
    assert_eq!(contacts, replay);
    assert_ne!(random, replay);
    for arm in [&random, &e, &i] {
        let ids = arm
            .iter()
            .map(|c| c.index)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids.len(), contacts.len());
    }
    for k in 0..16 {
        let sign = s[contacts[k].index].p;
        assert_eq!(sign, s[random[k].index].p);
        assert_eq!(contacts[k].born, random[k].born);
        let pair = if sign == Polarity::Excitatory {
            (contacts[k], random[k])
        } else {
            (random[k], contacts[k])
        };
        assert_eq!(pair, (e[k], i[k]));
    }
}

pub(super) fn online() -> Schedule {
    Timing {
        mode: Mode::Streaming,
        divisor: 2,
    }
    .schedule()
}

fn grouped(arm: &str) -> Result<Schedule> {
    let (horizon, width, divisor) = match arm {
        "short" => (4, 16, 2),
        "long" => (16, 16, 2),
        "small" => (16, 16, 8),
        "wide" => (16, 64, 2),
        "middle" => (16, 32, 4),
        _ => return Err("expected grouping short|long|small|wide|middle".into()),
    };
    Ok(Schedule {
        after_growth: Some((
            eligibility::Plan {
                horizon,
                reuse: eligibility::Reuse::All,
            },
            width,
        )),
        ..Timing {
            mode: Mode::Streaming,
            divisor,
        }
        .schedule()
    })
}

pub(crate) fn grouping(arm: &str) -> Result<()> {
    execute(
        16331..=16430,
        &FREQ,
        &[grouped(arm)?],
        Environment { warm: 128, bits: 4 },
        Report::Practice {
            lesions: arm == "wide",
        },
    )
}

#[test]
fn post_growth_grouping_keeps_partial_pairs_and_controls_the_rate_per_pair() -> Result<()> {
    let start = 16 * CAPACITY;
    for name in ["small", "wide", "middle"] {
        let schedule = grouped(name)?;
        let (_, width) = schedule.after_growth.unwrap();
        let timing = schedule.timing.unwrap();
        assert_eq!(timing.rate(CAPACITY - 1), 0.1);
        assert_eq!(timing.rate(CAPACITY) / width as f32, 0.05 / 64.);
        assert_eq!(schedule.completed(start - 1), 15);
        assert_eq!(schedule.completed(start + 3), 16);
        assert_eq!(schedule.completed(start + width - 1), 16);
        assert_eq!(schedule.completed(start + width), 17);
    }
    assert!(grouped("unknown").is_err());
    Ok(())
}

pub(crate) fn statistics(args: &[String]) -> Result<()> {
    let make = |mode| Timing { mode, divisor: 2 }.schedule();
    let (seeds, plans, report) = match args {
        [] => (
            16071..=16110,
            vec![make(Mode::Streaming), make(Mode::Current)],
            Report::Confirmation,
        ),
        [a] if a == "replay" => (15991..=16070, vec![make(Mode::Streaming)], Report::Search),
        [a] if a == "storage" => {
            window::storage();
            return Ok(());
        }
        _ => return Err("expected statistics [replay|storage]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &plans,
        Environment { warm: 128, bits: 4 },
        report,
    )
}
