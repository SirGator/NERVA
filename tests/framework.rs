use nerva::{
    LinkConfig, NervousSystem, RegionConfig, RegionId, SystemConfig,
    core::{NeuronId, SimTime},
    framework::{Observe, Registry, Step, TissuePlan},
    io::{ChannelId, Effector, EffectorSignal, Receptor, ReceptorSignal},
    system::{ChannelBinding, EffectorConfig, SensorConfig, SynapseProfile},
};
use std::{cell::Cell, rc::Rc};

fn site(x: f32, threshold: f32) -> RegionConfig {
    let mut site = RegionConfig::new(1);
    site.geometry.center.x = x;
    site.population.inhibitory_probability = 0.;
    site.neurons.base.reset_potential = 0.;
    site.neurons.base.resting_potential = 0.;
    site.neurons.base.threshold = threshold;
    site
}

#[test]
fn batched_birth_links_and_delayed_delivery_match_native_runtime() {
    let config = SystemConfig {
        seed: 230,
        fan_in: 0,
        ..Default::default()
    };
    let sites = [site(-1., 1.), site(1., 1.5)];
    let link = LinkConfig {
        synapses: SynapseProfile {
            delay_us: 100,
            weight: 0.8,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut native = NervousSystem::new(config).unwrap();
    let ids = native.spawn_regions(sites).unwrap();
    native.connect_bidirectional(ids[0], ids[1], link).unwrap();
    let plan = TissuePlan::new(config)
        .with(Step::Spawn(sites.to_vec()))
        .with(Step::Link {
            from: ids[0],
            to: ids[1],
            config: link,
            bidirectional: true,
        });
    let mut built = plan.build(&Registry::default()).unwrap();
    assert_eq!(native.regions(), built.regions());
    assert_eq!(native.network(), built.network());
    for sys in [&mut native, &mut built] {
        sys.schedule_external_input(SimTime(10), NeuronId(0), 2.)
            .unwrap();
        sys.schedule_external_input(SimTime(110), NeuronId(1), 1.)
            .unwrap();
    }
    for t in [10, 70, 110, 500] {
        let expected = native.run_until(SimTime(t)).unwrap();
        let observed = built.advance(SimTime(t)).unwrap();
        assert_eq!(observed.horizon, SimTime(t));
        assert_eq!(observed.report, expected);
        assert_eq!(observed.events, native.event_log());
        assert_eq!(observed.network, native.network());
        assert_eq!(built.completed_until(), Some(SimTime(t)));
        if t == 70 {
            assert_eq!(built.simulation().current_time(), SimTime(10));
            native.spawn_region(site(2., 1.)).unwrap();
            built.spawn_region(site(2., 1.)).unwrap();
        }
    }
    assert_eq!(
        built.network().neuron(NeuronId(1)).unwrap().last_spike(),
        Some(SimTime(110))
    );
    assert!(built.advance(SimTime(499)).is_err());
}

#[test]
fn preflight_precedes_factories_and_installation_follows_declaration_order() {
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let mut registry = Registry::default();
    registry
        .register("z", move |system| {
            assert_eq!(system.network().neuron_count(), 1);
            assert!(!system.simulation().learning_enabled());
            count.set(count.get() + 1);
            Ok(system)
        })
        .unwrap();
    assert!(registry.register("z", Ok).is_err());
    assert!(registry.register(" ", Ok).is_err());
    let base = TissuePlan::new(SystemConfig::default())
        .with(Step::Spawn(vec![site(0., 1.)]))
        .with(Step::Learning(false))
        .with(Step::Registered("z".into()));
    let mut future = base.clone();
    future.version += 1;
    assert!(future.build(&registry).is_err());
    for key in ["unknown", "z"] {
        assert!(
            base.clone()
                .with(Step::Registered(key.into()))
                .build(&registry)
                .is_err()
        );
    }
    assert_eq!(calls.get(), 0);
    assert!(
        base.with(Step::Learning(true))
            .build(&registry)
            .unwrap()
            .simulation()
            .learning_enabled()
    );
    assert_eq!(calls.get(), 1);
}

struct Pulse(Option<ReceptorSignal>);
impl Receptor for Pulse {
    fn observations_until(&mut self, until: SimTime) -> Vec<ReceptorSignal> {
        self.0
            .take_if(|event| event.at <= until)
            .into_iter()
            .collect()
    }
}
struct Counter(Rc<Cell<usize>>);
impl Effector for Counter {
    fn apply(&mut self, _: EffectorSignal) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn registry_reopens_devices_and_preserves_output_delay() {
    let binding = ChannelBinding {
        channel: ChannelId(1),
        cell: 0,
        delay_us: 10,
        gain: 1.,
    };
    let synapses = SynapseProfile {
        weight: 1.1,
        delay_us: 100,
        plastic: false,
        short_term: None,
    };
    let mut registry = Registry::default();
    registry
        .sensor(
            "pulse",
            RegionId(0),
            SensorConfig {
                name: "input".into(),
                channels: vec![binding],
                fan_in: 1,
                adaptation: 0.,
                synapses,
            },
            || {
                Pulse(Some(ReceptorSignal {
                    at: SimTime(20),
                    channel: ChannelId(1),
                    value: 1.,
                }))
            },
        )
        .unwrap();
    let count = Rc::new(Cell::new(0));
    let output = count.clone();
    registry
        .effector(
            "counter",
            RegionId(0),
            EffectorConfig {
                name: "output".into(),
                channels: vec![binding],
                synapses,
            },
            move || Counter(output.clone()),
        )
        .unwrap();
    let plan = TissuePlan::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .with(Step::Spawn(vec![site(0., 1.)]))
    .with(Step::Registered("pulse".into()))
    .with(Step::Registered("counter".into()));
    for i in 0..2 {
        let mut built = plan.build(&registry).unwrap();
        assert_eq!(
            built.advance(SimTime(230)).unwrap().network.neuron_count(),
            3
        );
        assert_eq!(count.get(), i);
        built.advance(SimTime(240)).unwrap();
        assert_eq!(count.get(), i + 1);
    }
}
