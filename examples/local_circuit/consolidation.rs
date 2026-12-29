//! Compare final weights to local running averages from a single training run.
//! The shadow weights never supply a stimulus or alter the source ranking.
use super::*;

const FACTORS: [u8; 7] = [1, 2, 4, 8, 16, 32, 64];

pub(super) struct Averages {
    divisors: Vec<u8>,
    values: Vec<[f64; N]>,
    completed: usize,
}

impl Averages {
    pub(super) fn new(selected: Option<u8>) -> Self {
        let divisors = match selected {
            Some(d) => vec![1, d],
            None => FACTORS.to_vec(),
        };
        Self {
            values: vec![[0.; N]; divisors.len()],
            divisors,
            completed: 0,
        }
    }

    pub(super) fn observe(&mut self, completed: usize, net: &Network) -> Result<()> {
        if completed < CAPACITY {
            return Ok(());
        }
        assert!(completed == CAPACITY || completed == self.completed + 1);
        self.completed = completed;
        for edge in net.incoming_synapses(OUT)? {
            let k = (edge.pre().get() - cell(0).get()) as usize;
            assert_eq!(edge.pre(), cell(k));
            let w = f64::from(edge.weight().get());
            for (&d, values) in self.divisors.iter().zip(&mut self.values) {
                let x = &mut values[k];
                if completed == CAPACITY || d == 1 {
                    *x = w;
                } else {
                    *x += (w - *x) / f64::from(d);
                }
            }
        }
        Ok(())
    }

    pub(super) fn measure(
        &self,
        graph: &mut Learned,
        windows: usize,
        separate: bool,
        log: impl Fn(&mut Learned, &str) -> Result<()>,
    ) -> Result<()> {
        assert!(windows >= CAPACITY && windows == self.completed);
        let last = graph.lane.network().clone();
        for c in &graph.contacts {
            let edge = last.synapse(c.id()).unwrap();
            assert_eq!(self.values[0][c.index], f64::from(edge.weight().get()));
        }
        let mut apply = |values: &[f64; N], sign: Option<Polarity>, label: &str| -> Result<()> {
            let mut net = last.clone();
            for c in &graph.contacts {
                if sign.is_none_or(|p| p == last.neuron(cell(c.index)).unwrap().polarity()) {
                    let edge = net.synapse_mut(c.id()).unwrap();
                    edge.set_weight(Weight::new(values[c.index] as f32)?)?;
                }
            }
            graph.lane.replace_network(net)?;
            log(graph, label)
        };
        if separate {
            assert_eq!(self.divisors.len(), 2);
            let v = &self.values[1];
            apply(v, Some(Polarity::Excitatory), "average-e")?;
            apply(v, Some(Polarity::Inhibitory), "average-i")?;
        }
        // The last measured graph is the jointly consolidated condition.
        for (d, v) in self.divisors.iter().zip(&self.values).skip(1) {
            apply(v, None, &format!("average-{d}"))?;
        }
        Ok(())
    }
}

pub(crate) fn study(args: &[String]) -> Result<()> {
    let (seeds, selected) = match args {
        [] => (16111..=16130, None),
        [arg] => {
            let d = arg.parse()?;
            if !FACTORS[1..].contains(&d) {
                return Err("unavailable consolidation divisor".into());
            }
            (16131..=16230, Some(d))
        }
        _ => return Err("expected consolidation [DIVISOR]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &[timing::online()],
        Environment { warm: 128, bits: 4 },
        Report::Consolidation(selected),
    )
}

#[test]
fn the_active_graph_never_sees_shadow_weights() -> Result<()> {
    let s = sources(16111);
    let mut lane = build_trial(&s, [1.; 2])?;
    let first = Contact { index: 5, born: 1 };
    let late = Contact {
        index: 11,
        born: CAPACITY + 1,
    };
    first.install(lane.network_mut())?;
    lane.network_mut()
        .synapse_mut(first.id())
        .unwrap()
        .set_weight(Weight::new(1.)?)?;
    let mut avg = Averages::new(Some(4));
    avg.observe(CAPACITY - 1, lane.network())?;
    avg.observe(CAPACITY, lane.network())?;
    late.install(lane.network_mut())?;
    for c in [first, late] {
        lane.network_mut()
            .synapse_mut(c.id())
            .unwrap()
            .set_weight(Weight::new(0.5)?)?;
    }
    avg.observe(CAPACITY + 1, lane.network())?;
    assert_eq!((avg.values[1][5], avg.values[1][11]), (0.875, 0.125));
    for c in [first, late] {
        assert_eq!(avg.values[0][c.index], 0.5);
        assert_eq!(lane.network().synapse(c.id()).unwrap().weight().get(), 0.5);
    }
    Ok(())
}
