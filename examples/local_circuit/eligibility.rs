//! Bound the lifetime of the local pre/post observations available
//! while learning. The frozen graph contains none of this bookkeeping.
use super::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Reuse {
    #[default]
    Allow,
    Once,
    Clear,
    All,
    Repeat,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Plan {
    pub(super) horizon: usize,
    pub(super) reuse: Reuse,
}

impl Plan {
    pub(super) fn label(self, window: usize) -> String {
        match self.reuse {
            Reuse::Allow => format!("h{}-{window}", self.horizon),
            Reuse::Once => "once".into(),
            Reuse::Clear => "clear".into(),
            Reuse::All => format!("all{}-{window}", self.horizon),
            Reuse::Repeat => "repeat".into(),
        }
    }
}

struct Observation<T> {
    index: usize,
    side: [f32; 2],
    value: T,
}

pub(super) struct Eligibility<T> {
    plan: Plan,
    past: VecDeque<Observation<T>>,
}

impl<T: Copy> Eligibility<T> {
    pub(super) fn new(plan: Option<Plan>) -> Self {
        let plan = plan.unwrap_or(Plan {
            horizon: 1,
            reuse: Reuse::Allow,
        });
        assert!((1..=16).contains(&plan.horizon));
        Self {
            plan,
            past: VecDeque::with_capacity(plan.horizon),
        }
    }

    /// Old measurements that have already expired stay unavailable.
    pub(super) fn lengthen(&mut self, next: Plan) {
        assert!((self.plan.horizon..=16).contains(&next.horizon));
        self.past.reserve_exact(next.horizon - self.past.len());
        self.plan = next;
    }

    /// The caller sets force only for fixed-schedule and random controls.
    /// The latest sample is inserted after every requested lag is inspected.
    pub(super) fn collect(
        &mut self,
        index: usize,
        side: [f32; 2],
        value: T,
        force: Option<bool>,
        out: &mut Vec<(usize, T)>,
    ) {
        out.clear();
        let valid = |other: &Observation<T>| {
            index - other.index <= self.plan.horizon
                && force.unwrap_or_else(|| Selection::Both.accept(other.side, side, index))
        };
        let mut selection = None;
        for (i, prior) in self
            .past
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, past)| valid(past))
        {
            selection = Some(i);
            let hit = (index - prior.index, prior.value);
            match self.plan.reuse {
                Reuse::All => out.push(hit),
                Reuse::Repeat => out.push(out.first().copied().unwrap_or(hit)),
                _ => {
                    out.push(hit);
                    break;
                }
            }
        }
        if self.plan.reuse == Reuse::Once
            && let Some(i) = selection
        {
            self.past.remove(i);
        } else {
            while self
                .past
                .front()
                .is_some_and(|x| index - x.index >= self.plan.horizon)
            {
                self.past.pop_front();
            }
            self.past.push_back(Observation { index, side, value });
        }
    }

    #[cfg(test)]
    fn offer(
        &mut self,
        index: usize,
        side: [f32; 2],
        value: T,
        force: Option<bool>,
    ) -> Option<(usize, T)> {
        let mut out = vec![];
        self.collect(index, side, value, force, &mut out);
        assert!(out.len() <= 1);
        out.pop()
    }

    pub(super) fn update(&mut self) {
        if self.plan.reuse == Reuse::Clear {
            self.past.clear();
        }
    }
}

pub(crate) fn practice_after_growth(arm: &str) -> Result<()> {
    let (horizon, reuse) = match arm {
        "4" => (4, Reuse::All),
        "8" => (8, Reuse::All),
        "16" => (16, Reuse::All),
        "repeat" => (16, Reuse::Repeat),
        _ => return Err("expected practice 4|8|16|repeat".into()),
    };
    let schedule = Schedule {
        after_growth: Some((Plan { horizon, reuse }, 16)),
        ..timing::online()
    };
    execute(
        16231..=16330,
        &FREQ,
        &[schedule],
        Environment { warm: 128, bits: 4 },
        Report::Practice {
            lesions: arm == "16",
        },
    )
}

pub(crate) fn study(args: &[String]) -> Result<()> {
    let grid: Vec<_> = [1, 2, 3, 4, 6, 8, 12, 16]
        .into_iter()
        .flat_map(|horizon| {
            [8, 16].map(move |window| Schedule {
                plan: Some(Plan {
                    horizon,
                    reuse: Reuse::Allow,
                }),
                ..Schedule::frequency(true, window)
            })
        })
        .collect();
    let (seeds, plans, report) = match args {
        [] => (15841..=15850, grid, Report::Search),
        [name] => {
            let selected = grid
                .iter()
                .find(|p| p.name() == *name)
                .copied()
                .ok_or("unknown eligibility schedule")?;
            let plan = selected.plan.unwrap();
            if plan.horizon == 1 {
                return Err("choose a longer eligibility period".into());
            }
            let mut plans = vec![selected];
            for item in grid {
                if item != selected && [1, plan.horizon].contains(&item.plan.unwrap().horizon) {
                    plans.push(item);
                }
            }
            for reuse in [Reuse::Once, Reuse::Clear] {
                plans.push(Schedule {
                    plan: Some(Plan { reuse, ..plan }),
                    ..selected
                });
            }
            (15851..=15890, plans, Report::Confirmation)
        }
        _ => return Err("expected eligibility [SELECTED]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &plans,
        Environment { warm: 128, bits: 4 },
        report,
    )
}

pub(crate) fn lags(args: &[String]) -> Result<()> {
    let make = |horizon, window, reuse| Schedule {
        plan: Some(Plan { horizon, reuse }),
        ..Schedule::frequency(true, window)
    };
    let grid: Vec<_> = [2, 4, 8]
        .into_iter()
        .flat_map(|h| [8, 16, 32].map(move |w| make(h, w, Reuse::All)))
        .collect();
    let (seeds, plans, report) = match args {
        [] => (15891..=15900, grid, Report::Search),
        [name] => {
            let selected = grid
                .iter()
                .find(|p| p.name() == *name)
                .copied()
                .ok_or("unknown multi-lag schedule")?;
            let h = selected.plan.unwrap().horizon;
            let w = selected.window;
            let mut plans = vec![
                selected,
                make(h, w, Reuse::Allow),
                make(h, w, Reuse::Repeat),
                make(1, 8, Reuse::Allow),
            ];
            if (h, w) != (4, 16) {
                plans.push(make(4, 16, Reuse::Allow));
            }
            (15901..=15940, plans, Report::Confirmation)
        }
        _ => return Err("expected lags [SELECTED]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &plans,
        Environment { warm: 128, bits: 4 },
        report,
    )
}

#[test]
fn all_and_repeated_lags_match_number_but_only_repetition_duplicates_sources() {
    for reuse in [Reuse::All, Reuse::Repeat] {
        let mut h = Eligibility::new(Some(Plan { horizon: 4, reuse }));
        let mut out = vec![];
        for i in 0..5 {
            h.collect(i, [0., 1.], i, None, &mut out);
        }
        h.collect(5, [1., 0.], 5, None, &mut out);
        if reuse == Reuse::All {
            assert_eq!(out, [(1, 4), (2, 3), (3, 2), (4, 1)]);
        } else {
            assert_eq!(out, [(1, 4); 4]);
        }
        h.collect(6, [1., 1.], 6, None, &mut out);
        assert!(out.is_empty());
    }
}

#[test]
fn most_recent_opposite_and_time_expiration_are_local() {
    let mut trace = Eligibility::new(Some(Plan {
        horizon: 3,
        reuse: Reuse::Allow,
    }));
    assert_eq!(trace.offer(0, [0., 1.], 3, None), None);
    assert_eq!(trace.offer(1, [0., 1.], 4, None), None);
    assert_eq!(trace.offer(2, [1., 1.], 5, None), None);
    for i in [3, 4] {
        assert_eq!(trace.offer(i, [1., 0.], 6, None), Some((i - 1, 4)));
        trace.update();
    }
    assert_eq!(trace.offer(5, [1., 0.], 7, None), None);
    assert_eq!(trace.past.len(), 3);
}

#[test]
fn using_both_endpoints_once_and_clearing_on_update_are_distinct() {
    for reuse in [Reuse::Once, Reuse::Clear, Reuse::Allow] {
        let mut h = Eligibility::new(Some(Plan { horizon: 4, reuse }));
        h.offer(0, [0., 0.], 3, None);
        h.offer(1, [0., 0.], 4, None);
        assert_eq!(h.offer(2, [1., 1.], 5, None), Some((1, 4)));
        h.update();
        let expected = match reuse {
            Reuse::Once => Some((3, 3)),
            Reuse::Clear => None,
            Reuse::Allow => Some((2, 4)),
            _ => unreachable!(),
        };
        assert_eq!(h.offer(3, [1., 1.], 6, None), expected);
        if reuse == Reuse::Once {
            assert!(h.past.is_empty());
        }
    }
}

#[test]
fn lengthening_after_growth_never_recovers_expired_observations() {
    for reuse in [Reuse::All, Reuse::Repeat] {
        let mut h = Eligibility::new(Some(Plan {
            horizon: 4,
            reuse: Reuse::All,
        }));
        let mut out = vec![];
        for i in 0..10 {
            h.collect(i, [0., 1.], i, None, &mut out);
        }
        h.lengthen(Plan { horizon: 16, reuse });
        h.collect(10, [1., 0.], 10, None, &mut out);
        assert_eq!(out.len(), 4);
        assert_eq!(out[3], if reuse == Reuse::All { (4, 6) } else { (1, 9) });
        for i in 11..27 {
            h.collect(i, [0., 1.], i, None, &mut out);
        }
        h.collect(27, [1., 0.], 27, None, &mut out);
        assert_eq!(out.len(), 16);
        assert_eq!(
            out[15],
            if reuse == Reuse::All {
                (16, 11)
            } else {
                (1, 26)
            }
        );
    }
}
