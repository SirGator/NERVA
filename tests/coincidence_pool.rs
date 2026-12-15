#![cfg(feature = "development")]

use nerva::development::{Burst, CoincidencePool};

#[test]
fn two_adjacent_views_can_recruit_one_cell_without_any_common_axon() {
    let a = Burst::from([(1, 2), (3, 1)]);
    let b = Burst::from([(8, 2), (9, 1)]);
    let mut field = CoincidencePool::new(2);
    assert_eq!(field.onset(&a, 0.8, true), Some(0));
    let mut frozen = field.clone();
    assert!(field.follow(&b, true));
    assert!(!frozen.follow(&b, false));
    assert!(!frozen.follow(&b, true));
    assert_eq!(frozen.winner(&b, 0.5), None);
    assert_eq!(field.winner(&b, 0.5), Some(0));
    assert_eq!(field.winner(&a, 0.5), Some(0));
    assert_eq!(field.support(0), Some(2));
    assert!(!field.follow(&a, true));
    assert_eq!(field.onset(&Burst::from([(4, 1)]), 0.8, true), Some(1));
    assert_eq!(field.onset(&Burst::from([(5, 1)]), 0.8, true), None);
    assert_eq!(field.occupied(), 2);
}

#[test]
fn silent_tied_and_invalid_evidence_cannot_allocate_or_select() {
    let mut field = CoincidencePool::new(3);
    let a = Burst::from([(2, 1)]);
    assert!(!field.coincide(3, &a));
    assert_eq!(field.onset(&Burst::from([(2, 0)]), 0., true), None);
    assert_eq!(field.onset(&a, f64::NAN, true), None);
    assert_eq!(field.onset(&a, 0., false), None);
    assert_eq!(field.occupied(), 0);
    for i in [0, 1] {
        assert!(field.coincide(i, &a));
    }
    assert_eq!(field.onset(&a, 0.8, true), None);
    assert_eq!(field.occupied(), 2);
    assert_eq!(field.response(&Burst::new()), [0.; 3]);
    assert!(!field.follow(&a, true));
}

#[test]
fn stronger_new_evidence_can_displace_a_previous_winner() {
    let mut field = CoincidencePool::new(2);
    let a = Burst::from([(0, 1)]);
    field.coincide(0, &a);
    field.coincide(1, &Burst::from([(0, 1), (1, 1)]));
    assert_eq!(field.winner(&a, 0.), Some(0));
    field.coincide(0, &Burst::from([(1, 2)]));
    assert_eq!(field.winner(&a, 0.), Some(1));
}
