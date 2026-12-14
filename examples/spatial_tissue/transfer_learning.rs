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
    config::HomeostasisConfig,
    core::{Polarity, SimTime},
    primitives::Weight,
    runtime::ObservationEvent,
    system::{DirectedGrowthConfig, GrowthCompetitionConfig},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    num::{NonZeroU8, NonZeroU16},
};

#[derive(Clone, Copy, Debug)]
enum Training {
    Autonomous,
    Paired,
    Delayed,
}

#[derive(Clone, Copy, Debug)]
enum ProjectionAge {
    Initial,
    New,
}

#[derive(Clone, Copy, Debug)]
struct ProjectionFade {
    start_pair: u64,
    end_pair: u64,
    retained: f32,
}

impl ProjectionFade {
    fn scale_at(self, pair: u64) -> Option<f32> {
        if self.retained == 1. || !(self.start_pair..self.end_pair).contains(&pair) {
            return None;
        }
        let remaining = (self.end_pair - pair - 1) as f64;
        let duration = (self.end_pair - self.start_pair) as f64;
        let retained = f64::from(self.retained);
        Some((retained + (1. - retained) * remaining / duration) as f32)
    }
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
    let mut intrinsic_drive = 0.;
    let mut homeostasis_target: Option<f32> = None;
    let mut homeostasis_gain = 40.;
    let mut silent_training = false;
    let mut isolated_projection = None;
    let mut probe_route = Route::Intact;
    let mut directed_budget: Option<usize> = None;
    let mut growth_dx = 3.5;
    let mut protection: Option<(NonZeroU16, Option<NonZeroU8>)> = None;
    let mut evidence_weight_gain = 0.;
    let mut growth_competition = None;
    let mut new_plastic_only = false;
    let mut cut_new_visual = false;
    let mut cut_initial_visual = false;
    let mut reset_new_visual = false;
    let mut fade_initial_visual = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--growth" => growth = true,
            "--silent-training" => silent_training = true,
            "--isolate-initial-visual" => isolated_projection = Some(ProjectionAge::Initial),
            "--isolate-new-visual" => isolated_projection = Some(ProjectionAge::New),
            "--directed-growth" => {
                growth = true;
                directed_budget = Some(args.next().ok_or("Missing replacement budget")?.parse()?);
            }
            "--growth-dx" => {
                growth_dx = args.next().ok_or("Missing growth displacement")?.parse()?
            }
            "--protect-transmitted" => {
                protection = Some((
                    args.next().ok_or("Missing observation windows")?.parse()?,
                    None,
                ));
            }
            "--protect-coactive" => {
                let windows = args.next().ok_or("Missing observation windows")?.parse()?;
                let confirmations = args.next().ok_or("Missing confirmation count")?.parse()?;
                protection = Some((windows, Some(confirmations)));
            }
            "--growth-weight-evidence" => {
                evidence_weight_gain = args.next().ok_or("Missing growth weight gain")?.parse()?;
            }
            "--growth-competition" => {
                growth_competition = Some(GrowthCompetitionConfig {
                    fraction: args.next().ok_or("Missing competition fraction")?.parse()?,
                    confirmations: args
                        .next()
                        .ok_or("Missing competition confirmations")?
                        .parse()?,
                });
            }
            "--new-plastic-only" => new_plastic_only = true,
            "--cut-new-visual" => cut_new_visual = true,
            "--cut-initial-visual" => cut_initial_visual = true,
            "--reset-new-visual" => reset_new_visual = true,
            "--fade-initial-visual" => {
                fade_initial_visual = Some(ProjectionFade {
                    start_pair: args.next().ok_or("Missing fade start pair")?.parse()?,
                    end_pair: args.next().ok_or("Missing fade end pair")?.parse()?,
                    retained: args.next().ok_or("Missing retained fraction")?.parse()?,
                });
            }
            "--restore-visual" => restore_visual = true,
            "--probe-forward" if probe_route == Route::Intact => probe_route = Route::ForwardSites,
            "--probe-direct" if probe_route == Route::Intact => probe_route = Route::Direct,
            "--pulse" => pulse = args.next().ok_or("Missing pulse amplitude")?.parse()?,
            "--cap" => max_weight = args.next().ok_or("Missing weight cap")?.parse()?,
            "--adapt" => {
                threshold_adaptation = args.next().ok_or("Missing adaptation gain")?.parse()?;
            }
            "--intrinsic-drive" => {
                intrinsic_drive = args.next().ok_or("Missing intrinsic drive")?.parse()?;
            }
            "--homeostasis" => {
                homeostasis_target = Some(args.next().ok_or("Missing target rate")?.parse()?);
            }
            "--homeostasis-gain" => {
                homeostasis_gain = args.next().ok_or("Missing homeostasis gain")?.parse()?;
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
    if growth_competition.is_some() && (directed_budget.is_none() || !new_plastic_only) {
        return Err(
            "--growth-competition requires --directed-growth and --new-plastic-only".into(),
        );
    }
    if let Some(fade) = fade_initial_visual {
        if !new_plastic_only {
            return Err("--fade-initial-visual requires --new-plastic-only".into());
        }
        if fade.start_pair >= fade.end_pair
            || fade.end_pair > pairs
            || !(0. ..=1.).contains(&fade.retained)
        {
            return Err("Fade requires 0 <= start pair < end pair <= pairs and a retained fraction in [0, 1]".into());
        }
    }
    let episodes = pairs
        .checked_mul(2)
        .filter(|&n| n <= u64::MAX / EPISODE_US - 11)
        .ok_or("Training horizon overflows simulation time")?;
    let test_start = (episodes + 2) * EPISODE_US;
    let training_exposures = (0..episodes).filter(|_| !silent_training).flat_map(|i| {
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
            association_intrinsic_drive: intrinsic_drive,
            growth_protection: protection,
            growth_evidence_gain: evidence_weight_gain,
            growth_competition,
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
    if let Some(target_rate_hz) = homeostasis_target {
        trial.system = trial.system.with_homeostasis(
            HomeostasisConfig {
                enabled: true,
                update_interval_us: 20_000,
                target_rate_hz,
                target_input_rate: 4.,
                intrinsic_adjustment_rate: homeostasis_gain,
                structural_adjustment_rate: 0.,
                min_intrinsic_current: -120.,
                max_intrinsic_current: (125. - intrinsic_drive).max(0.),
                ..Default::default()
            },
            Some(association.iter().copied().collect()),
        )?;
    }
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
    let fade_contacts: Vec<_> = if fade_initial_visual.is_some() {
        let network = trial.system.network();
        network
            .synapses()
            .filter(|edge| {
                trial.site_of.get(&edge.pre()) == Some(&0)
                    && trial.site_of.get(&edge.post()) == Some(&1)
                    && network.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
            })
            .map(|edge| (edge.id(), edge.weight().get()))
            .collect()
    } else {
        Vec::new()
    };
    let mut training_association_spikes = 0;
    let mut training_association_cells = BTreeSet::new();
    let mut training_visual_arrivals = 0;
    let mut training_quiet_tails = 0;
    let mut first_active_tail = None;
    for i in 0..episodes {
        let start = i * EPISODE_US;
        if i % 2 == 0
            && let Some(scale) = fade_initial_visual.and_then(|fade| fade.scale_at(i / 2))
        {
            let network = trial.system.network();
            let updates = fade_contacts
                .iter()
                .filter(|(id, _)| network.synapse(*id).is_some())
                .map(|&(id, weight)| Ok((id, Weight::new(weight * scale)?)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            if !updates.is_empty() {
                trial.system.set_synapse_weights(&updates)?;
            }
        }
        if !silent_training && let Some(offset) = training.pulse_us() {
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
            match event {
                ObservationEvent::SpikeEmitted(spike) => {
                    if let Some(&site) = trial.site_of.get(&spike.neuron_id) {
                        if site == 1 {
                            training_association_spikes += 1;
                            training_association_cells.insert(spike.neuron_id);
                        }
                        tail_active |= spike.time.0 >= quiet_from;
                    }
                }
                ObservationEvent::SynapticArrival {
                    source,
                    target,
                    amplitude,
                    ..
                } if amplitude > 0.
                    && trial.site_of.get(&source) == Some(&0)
                    && trial.site_of.get(&target) == Some(&1) =>
                {
                    training_visual_arrivals += 1;
                }
                _ => {}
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
    let mut weakened = 0;
    let mut weakened_weight = 0.;
    let mut strong = 0;
    let mut new_strong = 0;
    let mut peak: f32 = 0.;
    let mut original_weights = Vec::new();
    let mut new_visual = Vec::new();
    let mut initial_visual = Vec::new();
    let mut new_birth_weights = Vec::new();
    let mut excluded_projection = Vec::new();
    for edge in network.synapses() {
        let before = initial.get(&edge.id());
        replaced += usize::from(before.is_none());
        let source = trial.site_of.get(&edge.pre());
        let target = trial.site_of.get(&edge.post());
        let visual_projection = source == Some(&0) && target == Some(&1);
        if let Some(age) = isolated_projection
            && source.is_some()
            && target.is_some()
            && !(visual_projection && before.is_some() == matches!(age, ProjectionAge::Initial))
        {
            excluded_projection.push(edge.id());
        }
        if visual_projection
            && network.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
        {
            let weight = edge.weight().get();
            new_visual_to_association += usize::from(before.is_none());
            strengthened += usize::from(before.is_some_and(|&old| weight > old));
            if let Some(&old) = before
                && weight < old
            {
                weakened += 1;
                weakened_weight += f64::from(old) - f64::from(weight);
            }
            strong += usize::from(weight >= 1.);
            new_strong += usize::from(before.is_none() && weight >= 1.);
            peak = peak.max(weight);
            if cut_new_visual && before.is_none() {
                new_visual.push(edge.id());
            }
            if cut_initial_visual && before.is_some() {
                initial_visual.push(edge.id());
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
    if cut_initial_visual {
        trial
            .system
            .disable_synapses_and_cancel_arrivals(&initial_visual)?;
    }
    if reset_new_visual {
        trial.system.set_synapse_weights(&new_birth_weights)?;
    }
    if isolated_projection.is_some() {
        trial
            .system
            .disable_synapses_and_cancel_arrivals(&excluded_projection)?;
    }
    if let Some(fade) = fade_initial_visual {
        println!(
            "fade_start_pair={} fade_end_pair={} fade_retained={} fade_contacts={}",
            fade.start_pair,
            fade.end_pair,
            fade.retained,
            fade_contacts.len(),
        );
    }
    if let Some(config) = growth_competition {
        println!(
            "competition_fraction={} competition_confirmations={} weakened_visual={weakened} visual_weight_reduction={weakened_weight}",
            config.fraction, config.confirmations,
        );
    }
    let score = evaluate(&mut trial, seed, test_start, probe_route)?;
    println!(
        "seed={seed} training={training:?} pairs={pairs} rate={rate_scale} pulse={pulse} volleys={volleys} \
         growth={growth} min_dx={min_dx:?} cap={max_weight} adapt={threshold_adaptation} probe_route={probe_route:?} \
         intrinsic_drive={intrinsic_drive} homeostasis_target={homeostasis_target:?} homeostasis_gain={homeostasis_gain} \
         silent_training={silent_training} isolated_projection={isolated_projection:?} \
         directed_budget={directed_budget:?} growth_dx={growth_dx} new_plastic_only={new_plastic_only} \
         protection_windows={:?} coactive_confirmations={:?} evidence_weight_gain={evidence_weight_gain} \
         train_quiet={training_quiet_tails}/{episodes} first_active_tail={first_active_tail:?} \
         association_train={training_association_spikes} association_cells={} visual_arrivals={training_visual_arrivals} \
         settling={} settling_sites={settling_sites:?} replaced={replaced} \
         new_visual_to_association={new_visual_to_association} strengthened={strengthened} \
         strong={strong} new_strong={new_strong} peak={peak} restore_visual={restore_visual} restored={} \
         cut_new_visual={cut_new_visual} cut_new={} cut_initial={} \
         reset_new_visual={reset_new_visual} reset_new={} {score}",
        protection.map(|(windows, _)| windows),
        protection.and_then(|(_, confirmations)| confirmations),
        training_association_cells.len(),
        settling.spikes_emitted,
        original_weights.len(),
        new_visual.len(),
        initial_visual.len(),
        new_birth_weights.len(),
    );
    Ok(())
}
