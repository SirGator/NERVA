use nerva::{
    RegionConfig, RegionId, SystemConfig,
    core::{NeuronId, SimTime},
    framework::{
        Observe, RegionalRelations, Registry, Step, TissuePlan,
        relations::{
            Constraint::*,
            Formula::*,
            Metric::{self, *},
            Mode, Relation,
        },
    },
    system::SystemError,
};

const A: RegionId = RegionId(0);
const B: RegionId = RegionId(1);

fn plan() -> TissuePlan {
    let mut left = RegionConfig::new(4);
    let mut right = RegionConfig::new(8);
    left.geometry.center.x = -0.5;
    right.geometry.center.x = 0.5;
    TissuePlan::new(SystemConfig {
        seed: 351,
        fan_in: 3,
        ..Default::default()
    })
    .with(Step::Spawn(vec![left, right]))
}

fn observed(id: &str, target: Metric) -> Relation {
    Relation {
        name: id.into(),
        target,
        mode: Mode::Reference,
        constraint: AtLeast(Constant(0.)),
    }
}

#[test]
fn normalized_masses_sum_over_live_processing_cells_and_enabled_contacts() {
    let registry = Registry::default();
    let mut system = plan().build(&registry).unwrap();
    let mut control = plan().build(&registry).unwrap();
    let rules = RegionalRelations(vec![
        observed("a", Mass(A)),
        observed("b", Mass(B)),
        observed("aa", Contacts(A, A)),
        observed("ab", Contacts(A, B)),
        observed("ba", Contacts(B, A)),
        observed("bb", Contacts(B, B)),
    ]);
    for sys in [&mut system, &mut control] {
        sys.schedule_external_input(SimTime(50), NeuronId(1), 35.)
            .unwrap();
    }
    for t in [10, 100, 2_000] {
        let v = rules.observe(&system, &registry).unwrap();
        assert!((v[0].measured + v[1].measured - 12.).abs() < 1e-10);
        assert!((v[0].measured - 4.).abs() > 0.01);
        assert!((v[2..].iter().map(|x| x.measured).sum::<f64>() - 36.).abs() < 1e-10);
        assert_eq!(
            rules
                .experimental_plan(&plan(), &system, &registry, 12)
                .unwrap(),
            plan()
        );
        assert_eq!(
            system.advance(SimTime(t)).unwrap().report,
            control.advance(SimTime(t)).unwrap().report
        );
        assert_eq!(system.network(), control.network());
        assert_eq!(system.event_log(), control.event_log());
    }
    let cut = system.network().synapses().next().unwrap().id();
    system.disable_synapses_and_cancel_arrivals(&[cut]).unwrap();
    let rows = rules.observe(&system, &registry).unwrap();
    assert!((rows[2..].iter().map(|x| x.measured).sum::<f64>() - 35.).abs() < 1e-10);
}

#[test]
fn simultaneous_intersection_uses_one_snapshot_even_for_cycles() {
    let registry = Registry::default();
    let base = plan();
    let source = base.build(&registry).unwrap();
    let mut rules = RegionalRelations(vec![
        Relation {
            name: "floor".into(),
            target: Births(A),
            mode: Mode::Experiment,
            constraint: AtLeast(Sum(vec![Births(B)])),
        },
        Relation {
            name: "range".into(),
            target: Births(A),
            mode: Mode::Experiment,
            constraint: Between {
                lower: Constant(7.5),
                upper: Constant(8.1),
            },
        },
        Relation {
            name: "power".into(),
            target: Births(B),
            mode: Mode::Experiment,
            constraint: Equal {
                expected: Power {
                    source: Births(A),
                    factor: 2.,
                    exponent: 0.8,
                },
                tolerance: 0.5,
            },
        },
        // Deliberately violated reference. A reference never participates in sizing.
        Relation {
            constraint: AtMost(Constant(1.)),
            ..observed("passive", Births(A))
        },
    ]);
    assert!(!rules.observe(&source, &registry).unwrap()[3].satisfied());
    let modified = rules
        .experimental_plan(&base, &source, &registry, 14)
        .unwrap();
    rules.0.reverse();
    assert_eq!(
        modified,
        rules
            .experimental_plan(&base, &source, &registry, 14)
            .unwrap()
    );
    assert!(
        rules
            .experimental_plan(&base, &source, &registry, 13)
            .is_err()
    );
    let other = modified.build(&registry).unwrap();
    assert_eq!(source.network().neuron_count(), 12);
    assert_eq!(other.region(A).unwrap().neurons.len(), 8);
    assert_eq!(other.region(B).unwrap().neurons.len(), 6);
    assert!(!rules.observe(&other, &registry).unwrap()[1].satisfied());
    assert!(
        rules
            .experimental_plan(&base, &other, &registry, 15)
            .is_err()
    );
}

#[test]
fn time_and_multiple_measurements_are_passed_to_a_named_function() {
    let mut registry = Registry::default();
    let mut system = plan().build(&registry).unwrap();
    let rule = Relation {
        constraint: AtMost(Custom {
            key: "ceiling-v1".into(),
            inputs: vec![Births(A), Births(B)],
        }),
        ..observed("ceiling", Births(B))
    };
    let rules = RegionalRelations(vec![rule]);
    assert!(rules.observe(&system, &registry).is_err());
    registry
        .function("ceiling-v1", |t, xs| match xs {
            [a, b] => Ok(a + b / 4. + t.0 as f64 / 1000.),
            _ => Err(SystemError::Invalid("expected two arguments")),
        })
        .unwrap();
    assert!(registry.function("ceiling-v1", |_, _| Ok(0.)).is_err());
    assert!(!rules.observe(&system, &registry).unwrap()[0].satisfied());
    system.advance(SimTime(2000)).unwrap();
    let readings = rules.observe(&system, &registry).unwrap();
    assert_eq!(readings[0].upper, Some(8.));
    assert!(readings[0].satisfied());
}

#[test]
fn refuse_invalid_arithmetic_unsatisfiable_integers_and_implicit_resizing() {
    let base = plan();
    let registry = Registry::default();
    let system = base.build(&registry).unwrap();
    let try_rule = |target, constraint| {
        let rule = Relation {
            name: "trial".into(),
            target,
            constraint,
            mode: Mode::Experiment,
        };
        RegionalRelations(vec![rule]).experimental_plan(&base, &system, &registry, 100)
    };
    for bad in [
        AtMost(Constant(f64::NAN)),
        AtLeast(Constant(f64::INFINITY)),
        Equal {
            expected: Constant(2.5),
            tolerance: 0.,
        },
        Equal {
            expected: Constant(2.),
            tolerance: -1.,
        },
        AtMost(Constant(0.)),
        Between {
            lower: Constant(4.),
            upper: Constant(3.),
        },
        AtLeast(Power {
            source: Births(A),
            factor: 2.,
            exponent: 1e6,
        }),
    ] {
        assert!(try_rule(Births(A), bad).is_err());
    }
    assert!(try_rule(Mass(B), AtMost(Constant(5.))).is_err());
    assert!(try_rule(Births(RegionId(2)), AtLeast(Constant(1.))).is_err());
    let no_rules = RegionalRelations::default();
    let single =
        TissuePlan::new(SystemConfig::default()).with(Step::Spawn(vec![RegionConfig::new(10)]));
    let live = single.build(&registry).unwrap();
    assert!(
        no_rules
            .experimental_plan(&single, &live, &registry, 9)
            .is_err()
    );
    let mut other_profile = base;
    other_profile.development = !other_profile.development;
    assert!(other_profile.build(&registry).is_err());
}
