use nerva::learning::{SensoryTrace, SensoryTransition};

const OWN: SensoryTransition = SensoryTransition {
    motor_copy: true,
    predicted_quiet: false,
    sensory_change: true,
};
const QUIET: SensoryTransition = SensoryTransition {
    motor_copy: false,
    predicted_quiet: true,
    sensory_change: false,
};
const SURPRISE: SensoryTransition = SensoryTransition {
    sensory_change: true,
    ..QUIET
};

#[test]
fn own_changes_keep_first_origin_until_return_or_external_change() {
    let mut trace = SensoryTrace::default();
    for (a, b) in [(0, 1), (1, 2), (2, 3)] {
        assert_eq!(trace.advance(a, b, OWN), b);
        assert_eq!(trace.parts(), Some((0, 0, false)));
        trace.advance(b, b, QUIET);
    }
    let mut other = trace;
    assert_eq!(trace.advance(3, 0, OWN), 0);
    assert_eq!(trace.parts(), None);
    assert_eq!(other.advance(3, 4, QUIET), 4);
    assert_eq!(other.parts(), None);
}

#[test]
fn two_adjacent_confirmations_are_required_and_a_changed_site_is_never_recalled() {
    let mut a = SensoryTrace::Marked(3);
    a.advance(4, 4, QUIET);
    assert_eq!(a.advance(4, 4, SURPRISE), 4);
    assert_eq!(a.parts(), Some((3, 0, false)));
    for _ in 0..1000 {
        assert_eq!(a.advance(4, 4, QUIET), 4);
    }
    assert_eq!(a.parts(), Some((3, 2, false)));
    let mut b = a;
    assert_eq!(a.advance(4, 4, SURPRISE), 3);
    assert_eq!(b.advance(4, 5, SURPRISE), 5);
    assert_eq!(b.parts(), None);
    assert_eq!(a.advance(4, 4, OWN), 3);
    assert_eq!(a.advance(4, 7, OWN), 7);
    assert_eq!(a.parts(), Some((3, 0, false)));
}

#[test]
fn sparse_checkpoint_round_trip_accepts_only_valid_states() {
    for count in 0..=u8::MAX {
        for active in [false, true] {
            let state = SensoryTrace::from_parts(u64::MAX, count, active);
            assert_eq!(state.is_some(), count == 2 || count < 2 && !active);
            if let Some(trace) = state {
                assert_eq!(trace.parts(), Some((u64::MAX, count, active)));
            }
        }
    }
}

#[test]
fn all_signal_combinations_and_local_changes_match_the_counter_rule() {
    use SensoryTrace::*;
    for initial in [Empty, Marked(0), Once(0), Confirmed(0), Active(0)] {
        for raw in [0, 1, 2] {
            for bits in 0..8 {
                let signal = SensoryTransition {
                    motor_copy: bits & 1 != 0,
                    predicted_quiet: bits & 2 != 0,
                    sensory_change: bits & 4 != 0,
                };
                let expected = if raw != 1 {
                    let origin = if initial == Empty { 1 } else { 0 };
                    (bits & 1 != 0 && raw != origin).then_some((origin, 0, false))
                } else {
                    initial.parts().map(|(origin, n, active)| {
                        let count = if n == 2 {
                            2
                        } else if bits == 2 {
                            n + 1
                        } else {
                            0
                        };
                        (origin, count, active || n == 2 && bits == 6)
                    })
                };
                let mut trace = initial;
                let output = trace.advance(1, raw, signal);
                assert_eq!(trace.parts(), expected);
                assert_eq!(
                    output,
                    match expected {
                        Some((v, _, true)) => v,
                        _ => raw,
                    }
                );
            }
        }
    }
}
