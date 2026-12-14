use super::{
    TissueParameters, TransferPlasticity,
    transfer::{
        EPISODE_US, QUIET_FROM_US, Route, Stimulus, apply_route, cue_exposures, evaluate,
        test_exposures,
    },
    trial,
};
use nerva::{
    SystemConfig,
    core::{Polarity, SimTime},
    primitives::Weight,
    runtime::ObservationEvent,
    system::DirectedGrowthConfig,
};
use std::{collections::BTreeMap, error::Error};

#[derive(Clone, Copy, Debug)]
enum Training {
    Autonomous,
    Paired,
    Delayed,
}

impl Training {
    fn pulse_us(self) -> Option<u64> {
        match self {
            Self::Autonomous => None,
            Self::Paired => Some(2_450),
            Self::Delayed => Some(26_000),
        }
    }
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let seed = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(42);
    let training = match args.next().as_deref() {
        None | Some("autonomous") => Training::Autonomous,
        Some("paired") => Training::Paired,
        Some("delayed") => Training::Delayed,
        _ => return Err("Expected autonomous, paired or delayed".into()),
    };
    let pairs: u64 = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(24);
    let rate_scale: f32 = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(8.);
    let mut pulse = 0.85;
    let mut growth = false;
    let mut min_dx: Option<f32> = None;
    let mut volleys = 1;
    let mut restore_visual = false;
    let mut max_weight = 1.2;
    let mut threshold_adaptation = 0.;
    let mut probe_route = Route::Intact;
    let mut directed_budget: Option<usize> = None;
    let mut growth_dx = 3.5;
    let mut new_plastic_only = false;
    let mut cut_new_visual = false;
    let mut reset_new_visual = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--growth" => growth = true,
            "--directed-growth" => {
                growth = true;
                directed_budget = Some(args.next().ok_or("Missing replacement budget")?.parse()?);
            }
            "--growth-dx" => {
                growth_dx = args.next().ok_or("Missing growth displacement")?.parse()?
            }
            "--new-plastic-only" => new_plastic_only = true,
            "--cut-new-visual" => cut_new_visual = true,
            "--reset-new-visual" => reset_new_visual = true,
            "--restore-visual" => restore_visual = true,
            "--probe-forward" if probe_route == Route::Intact => probe_route = Route::ForwardSites,
            "--probe-direct" if probe_route == Route::Intact => probe_route = Route::Direct,
            "--pulse" => pulse = args.next().ok_or("Missing pulse amplitude")?.parse()?,
            "--cap" => max_weight = args.next().ok_or("Missing weight cap")?.parse()?,
            "--adapt" => {
                threshold_adaptation = args.next().ok_or("Missing adaptation gain")?.parse()?;
            }
            "--volleys" => volleys = args.next().ok_or("Missing volley count")?.parse()?,
            "--min-dx" => {
                let value: f32 = args
                    .next()
                    .ok_or("Missing minimum x displacement")?
                    .parse()?;
                if !value.is_finite() {
                    return Err("Minimum x displacement must be finite".into());
                }
                min_dx = Some(value);
            }
            _ => return Err(format!("Unknown training option {flag}").into()),
        }
    }
    if !(1..=3).contains(&volleys) {
        return Err("Training supports one to three volleys per episode".into());
    }
    let episodes = pairs
        .checked_mul(2)
        .filter(|&n| n <= u64::MAX / EPISODE_US - 11)
        .ok_or("Training horizon overflows simulation time")?;
    let test_start = (episodes + 2) * EPISODE_US;
    let training_exposures = (0..episodes).flat_map(|i| {
        cue_exposures(
            i * EPISODE_US,
            Stimulus {
                pattern: ((i + seed % 2) % 2) as usize,
                variation: 3 + (i / 2) % 5,
            },
            volleys,
        )
    });
    let mut config = SystemConfig {
        seed,
        ..Default::default()
    };
    if !growth {
        config.growth_sample_us = None;
    }
    let mut trial = trial(
        config,
        TissueParameters {
            threshold_adaptation,
            directed_growth: directed_budget.map(|replacements_per_cell| DirectedGrowthConfig {
                min_dx: growth_dx,
                max_distance: 6.5,
                replacements_per_cell,
                max_active_bins: 16,
            }),
            transfer_plasticity: Some(TransferPlasticity {
                rate_scale,
                max_weight,
                window_us: 2_000,
            }),
            ..Default::default()
        },
        training_exposures
            .chain(test_exposures(seed, test_start))
            .collect(),
    )?;
    let association = trial.system.regions()[1].neurons.clone();
    if min_dx.is_some() || new_plastic_only {
        let network = trial.system.network();
        let fixed: Vec<_> = network
            .synapses()
            .filter(|edge| {
                let pre = network.neuron(edge.pre()).unwrap().position();
                let post = network.neuron(edge.post()).unwrap().position();
                edge.is_plastic()
                    && (new_plastic_only || min_dx.is_some_and(|dx| post.x - pre.x < dx))
            })
            .map(|edge| edge.id())
            .collect();
        trial.system.set_synapses_plastic(&fixed, false)?;
    }
    let initial: BTreeMap<_, _> = trial
        .system
        .network()
        .synapses()
        .map(|edge| (edge.id(), edge.weight().get()))
        .collect();
    let mut training_association_spikes = 0;
    let mut training_quiet_tails = 0;
    let mut first_active_tail = None;
    for i in 0..episodes {
        let start = i * EPISODE_US;
        if let Some(offset) = training.pulse_us() {
            for volley in 0..volleys {
                for &id in &association {
                    trial.system.schedule_external_input(
                        SimTime(start + offset + 3_000 * volley),
                        id,
                        pulse,
                    )?;
                }
            }
        }
        trial.system.run_until(SimTime(start + EPISODE_US - 1))?;
        let quiet_from = start + QUIET_FROM_US;
        let mut tail_active = false;
        for event in trial.system.drain_event_log().into_events() {
            if let ObservationEvent::SpikeEmitted(spike) = event
                && let Some(&site) = trial.site_of.get(&spike.neuron_id)
            {
                training_association_spikes += usize::from(site == 1);
                tail_active |= spike.time.0 >= quiet_from;
            }
        }
        tail_active |= trial
            .output
            .borrow_mut()
            .drain(..)
            .any(|pulse| pulse.at.0 >= quiet_from);
        training_quiet_tails += usize::from(!tail_active);
        if tail_active {
            first_active_tail.get_or_insert(i);
        }
    }
    trial.system.set_learning_enabled(false);
    apply_route(&mut trial, probe_route)?;
    let settling = trial.system.run_until(SimTime(test_start - 1))?;
    let mut settling_sites = [0; 3];
    for event in trial.system.drain_event_log().into_events() {
        if let ObservationEvent::SpikeEmitted(spike) = event
            && let Some(&site) = trial.site_of.get(&spike.neuron_id)
        {
            settling_sites[site] += 1;
        }
    }
    trial.output.borrow_mut().clear();

    let network = trial.system.network();
    assert_eq!(initial.len(), network.synapse_count());
    let mut replaced = 0;
    let mut new_visual_to_association = 0;
    let mut strengthened = 0;
    let mut strong = 0;
    let mut new_strong = 0;
    let mut peak: f32 = 0.;
    let mut original_weights = Vec::new();
    let mut new_visual = Vec::new();
    let mut new_birth_weights = Vec::new();
    for edge in network.synapses() {
        let before = initial.get(&edge.id());
        replaced += usize::from(before.is_none());
        if trial.site_of.get(&edge.pre()) == Some(&0)
            && trial.site_of.get(&edge.post()) == Some(&1)
            && network.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
        {
            let weight = edge.weight().get();
            new_visual_to_association += usize::from(before.is_none());
            strengthened += usize::from(before.is_some_and(|&old| weight > old));
            strong += usize::from(weight >= 1.);
            new_strong += usize::from(before.is_none() && weight >= 1.);
            peak = peak.max(weight);
            if cut_new_visual && before.is_none() {
                new_visual.push(edge.id());
            }
            if reset_new_visual && before.is_none() {
                let profile = trial.system.cell_profile(edge.post()).unwrap();
                let mut birth = profile.synapses.weight;
                if edge.is_plastic() && rate_scale > 0. {
                    birth = birth.min(max_weight);
                }
                if weight != birth {
                    new_birth_weights.push((edge.id(), Weight::new(birth)?));
                }
            }
            if let Some(&old) = before
                && restore_visual
                && weight != old
            {
                original_weights.push((edge.id(), Weight::new(old)?));
            }
        }
    }
    if restore_visual {
        trial.system.set_synapse_weights(&original_weights)?;
    }
    if cut_new_visual {
        trial
            .system
            .disable_synapses_and_cancel_arrivals(&new_visual)?;
    }
    if reset_new_visual {
        trial.system.set_synapse_weights(&new_birth_weights)?;
    }
    let score = evaluate(&mut trial, seed, test_start, probe_route)?;
    println!(
        "seed={seed} training={training:?} pairs={pairs} rate={rate_scale} pulse={pulse} volleys={volleys} \
         growth={growth} min_dx={min_dx:?} cap={max_weight} adapt={threshold_adaptation} probe_route={probe_route:?} \
         directed_budget={directed_budget:?} growth_dx={growth_dx} new_plastic_only={new_plastic_only} \
         train_quiet={training_quiet_tails}/{episodes} first_active_tail={first_active_tail:?} \
         association_train={training_association_spikes} settling={} settling_sites={settling_sites:?} replaced={replaced} \
         new_visual_to_association={new_visual_to_association} strengthened={strengthened} \
         strong={strong} new_strong={new_strong} peak={peak} restore_visual={restore_visual} restored={} \
         cut_new_visual={cut_new_visual} cut_new={} reset_new_visual={reset_new_visual} reset_new={} {score}",
        settling.spikes_emitted,
        original_weights.len(),
        new_visual.len(),
        new_birth_weights.len(),
    );
    Ok(())
}
