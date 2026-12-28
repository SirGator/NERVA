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

    /// The caller sets force only for fixed-schedule and random controls.
    /// No time can contribute two different pairs as the later observation.
    pub(super) fn offer(
        &mut self,
        index: usize,
        side: [f32; 2],
        value: T,
        force: Option<bool>,
    ) -> Option<(usize, T)> {
        let valid = |other: &Observation<T>| {
            index - other.index <= self.plan.horizon
                && force.unwrap_or_else(|| Selection::Both.accept(other.side, side, index))
        };
        let selection = self.past.iter().rposition(valid);
        let hit = selection.map(|i| (index - self.past[i].index, self.past[i].value));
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
        hit
    }

    pub(super) fn update(&mut self) {
        if self.plan.reuse == Reuse::Clear {
            self.past.clear();
        }
    }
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
        };
        assert_eq!(h.offer(3, [1., 1.], 6, None), expected);
        if reuse == Reuse::Once {
            assert!(h.past.is_empty());
        }
    }
}
