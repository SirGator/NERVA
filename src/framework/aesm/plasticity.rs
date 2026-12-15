use super::*;

fn count(previous: u16, present: bool) -> u16 {
    if present {
        previous.saturating_add(1)
    } else {
        0
    }
}

fn following(times: &[u64], start: u64, width: u64) -> bool {
    times.iter().any(|&t| t >= start && t - start <= width)
}

/// The first positive arrival is paired with the closest postsynaptic spike.
/// Only a consistent nonzero sign accumulates. A bound can stop either step.
fn suggest_delay(
    trace: &mut Trace,
    delay: u64,
    arrival: Option<u64>,
    posts: &[u64],
    c: Conduction,
) -> Option<u64> {
    let pair = arrival
        .and_then(|a| {
            posts
                .iter()
                .copied()
                .min_by_key(|t| t.abs_diff(a))
                .map(|p| (a, p))
        })
        .filter(|&(a, p)| a != p && a.abs_diff(p) <= c.window_us);
    let Some((a, p)) = pair else {
        trace.sign = 0;
        trace.streak = 0;
        return None;
    };
    let sign = if a < p { 1 } else { -1 };
    trace.streak = if sign == trace.sign {
        trace.streak.saturating_add(1)
    } else {
        1
    };
    trace.sign = sign;
    if trace.streak < c.confirmations || !(c.min_us..=c.max_us).contains(&delay) {
        return None;
    }
    let step = c.step_us.min(a.abs_diff(p));
    let next = if sign > 0 {
        delay.saturating_add(step).min(c.max_us)
    } else {
        delay.saturating_sub(step).max(c.min_us)
    };
    (next != delay).then_some(next)
}

fn toward(from: Position3D, to: Position3D, step: f32) -> Option<Position3D> {
    let d = from.distance_to(to);
    if !d.is_finite() || d == 0. {
        return None;
    }
    let k = (step / d).min(1.);
    let p = Position3D::new(
        from.x + (to.x - from.x) * k,
        from.y + (to.y - from.y) * k,
        from.z + (to.z - from.z) * k,
    );
    (p != from).then_some(p)
}

pub(super) fn develop(
    sim: &Simulation<PairStdp>,
    cfg: &AesmConfig,
    state: &mut State,
    activity: &Activity,
    policy: WindowPolicy,
    at: SimTime,
    stats: &mut WindowStats,
) -> Result<GeometryUpdate> {
    let net = sim.network();
    let mut update = GeometryUpdate::default();
    let mut moved = BTreeSet::new();
    let mut pruned = BTreeSet::new();
    let mut donors = BTreeMap::new();
    for e in net.synapses().filter(|e| e.is_enabled()) {
        let source = net.neuron(e.pre()).unwrap();
        if source.polarity() != Polarity::Excitatory {
            continue;
        }
        let post = e.post();
        let trace = state.edges.get_mut(&e.id()).unwrap();
        let posts = activity
            .spikes
            .get(&post)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let arrival = activity.first.get(&e.id()).copied();
        let held = trace.hold > 0;
        if let Some(p) = cfg.protection {
            trace.pairs = count(
                trace.pairs,
                arrival.is_some_and(|a| following(posts, a, p.window_us)),
            );
        }
        let cell = state.cells.get_mut(&post).unwrap();
        if let Some(c) = cfg.conduction
            && let Some(delay) = suggest_delay(trace, e.delay_us(), arrival, posts, c)
            && !(held && cfg.protection.is_some_and(|p| p.lock))
            && cell.pay(cfg.prices.delay, true, stats)?
        {
            update.delays.push((e.id(), delay));
            credit(&mut stats.delay_changes, 1)?;
        }
        if let Some(m) = cfg.mobility {
            trace.coactive = count(
                trace.coactive,
                arrival.is_some_and(|a| following(posts, a, m.window_us)),
            );
            if trace.coactive >= m.confirmations
                && !moved.contains(&post)
                && let Some(p) = toward(
                    net.neuron(post).unwrap().position(),
                    source.position(),
                    m.max_step,
                )
                && cell.pay(cfg.prices.movement, true, stats)?
            {
                moved.insert(post);
                update.positions.push((post, p));
                credit(&mut stats.moved, 1)?;
            }
        }
        if let Some(w) = cfg.wiring
            && w.prune_after > 0
        {
            trace.idle = if activity.arrivals.contains(&e.id()) {
                0
            } else {
                trace.idle.saturating_add(1)
            };
            if policy.gate.pruning
                && !held
                && trace.idle >= w.prune_after
                && !pruned.contains(&post)
                && !sim.has_pending_arrival(e.id())
            {
                if policy.plan.competition.is_some() {
                    let donor = donors.entry(post).or_insert((trace.idle, e.id()));
                    if trace.idle > donor.0 {
                        *donor = (trace.idle, e.id());
                    }
                } else {
                    pruned.insert(post);
                    update.remove_synapses.push(e.id());
                    credit(&mut stats.pruned, 1)?;
                }
            }
        }
    }
    if let Some(w) = cfg.wiring
        && w.max_in > 0
    {
        let context = Proposals {
            sim,
            w,
            prices: cfg.prices,
            policy,
            activity,
            donors,
        };
        context.apply(state, &mut update, stats)?;
    }
    if cfg.growth.is_some() {
        growth::grow(
            sim,
            cfg,
            policy.plan.birth_contacts,
            state,
            activity,
            at,
            &mut update,
            stats,
        )?;
    }
    // Every mechanism observes the same pre-window lock, including retirement.
    if let Some(p) = cfg.protection {
        for trace in state.edges.values_mut() {
            trace.hold = if trace.pairs >= p.confirmations {
                p.hold_windows
            } else {
                trace.hold.saturating_sub(1)
            };
        }
    }
    Ok(update)
}

struct Proposals<'a> {
    sim: &'a Simulation<PairStdp>,
    w: Wiring,
    prices: Prices,
    policy: WindowPolicy,
    activity: &'a Activity,
    donors: BTreeMap<NeuronId, (u32, SynapseId)>,
}

struct Candidate {
    pre: NeuronId,
    observations: u16,
    timing_error: u64,
    shell: u8,
}

impl Proposals<'_> {
    /// Stable source order also resolves equal repetition counts in the
    /// original, unrestricted rule. Randomness is local to a target/window.
    fn choose(&self, offers: &[Candidate], post: NeuronId, epoch: u64) -> Option<NeuronId> {
        use std::cmp::Reverse;
        let Some(mode) = self.policy.plan.competition else {
            return offers
                .iter()
                .min_by_key(|c| Reverse(c.observations))
                .map(|c| c.pre);
        };
        let best = offers
            .iter()
            .min_by_key(|c| (c.timing_error, Reverse(c.observations)))?;
        match mode {
            ContactCompetition::ClosestArrival => Some(best.pre),
            ContactCompetition::MatchedRandom { seed } => {
                let mut pool: Vec<_> = offers
                    .iter()
                    .filter(|c| c.shell == best.shell)
                    .map(|c| c.pre)
                    .collect();
                let stream = crate::rng::DeterministicRng::new(post.0).next_u64();
                crate::rng::DeterministicRng::new(seed ^ stream ^ epoch).shuffle(&mut pool);
                pool.first().copied()
            }
        }
    }

    /// The candidate and donor populations are read from the same
    /// pre-edit graph. A closed gate pauses commits but leaves evidence live.
    fn apply(
        &self,
        state: &mut State,
        update: &mut GeometryUpdate,
        stats: &mut WindowStats,
    ) -> Result<()> {
        let w = self.w;
        let net = self.sim.network();
        let exchange = self.policy.plan.competition.is_some();
        let mut next = BTreeMap::new();
        for (&post, posts) in &self.activity.spikes {
            let target = net.neuron(post).unwrap().position();
            let mut active = 0;
            let mut existing = BTreeSet::new();
            for &id in net.incoming_synapse_ids(post) {
                let e = net.synapse(id).unwrap();
                active += usize::from(e.is_enabled());
                existing.insert(e.pre());
            }
            if active > w.max_in || (active == w.max_in && !exchange) {
                continue;
            }
            let mut offers = vec![];
            for (&pre, times) in &self.activity.spikes {
                if pre == post
                    || existing.contains(&pre)
                    || !following(posts, times[0], w.window_us)
                {
                    continue;
                }
                let n = net.neuron(pre).unwrap();
                let distance = target.distance_to(n.position());
                if n.polarity() != Polarity::Excitatory || distance > w.radius {
                    continue;
                }
                let key = (pre, post);
                let observations = state
                    .candidates
                    .get(&key)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1);
                next.insert(key, observations);
                if observations >= w.confirmations && self.policy.gate.formation {
                    let timing_error = if exchange {
                        posts
                            .iter()
                            .filter_map(|&t| t.checked_sub(times[0]))
                            .filter(|&gap| gap <= w.window_us)
                            .map(|gap| gap.abs_diff(w.delay_us))
                            .min()
                            .unwrap()
                    } else {
                        0
                    };
                    offers.push(Candidate {
                        pre,
                        observations,
                        timing_error,
                        shell: ((distance / w.radius * 3.) as u8).min(2),
                    });
                }
            }
            if offers.is_empty() {
                continue;
            }
            let mut weight = w.weight;
            let mut replace = None;
            if exchange {
                let Some(&(_, id)) = self.donors.get(&post) else {
                    continue;
                };
                // Bound the nominal new impulse even at unit attenuation.
                let old = net.synapse(id).unwrap();
                weight = weight.min(old.weight().get() * self.sim.contact_attenuation(id)?);
                if weight <= 0. {
                    continue;
                }
                replace = Some(id);
            }
            let divisor = match self.policy.plan.entry_weight {
                EntryWeight::Full => 1.,
                EntryWeight::FixedDivisor(k) => f32::from(k.get()),
                EntryWeight::InputShare => {
                    1. + net
                        .incoming_synapse_ids(post)
                        .iter()
                        .filter(|id| self.activity.first.contains_key(id))
                        .count() as f32
                }
            };
            weight /= divisor;
            if weight <= 0. {
                continue;
            }
            let Some(pre) = self.choose(&offers, post, state.epoch) else {
                continue;
            };
            let mut cost = self.prices.formation;
            credit(
                &mut cost,
                length_cost(
                    net.neuron(pre).unwrap().position(),
                    target,
                    self.prices.per_length,
                )?,
            )?;
            if !state.cells.get_mut(&post).unwrap().pay(cost, true, stats)? {
                continue;
            }
            credit(&mut state.last_edge, 1)?;
            update.synapses.push(contact(
                SynapseId(state.last_edge),
                pre,
                post,
                weight,
                w.delay_us,
            )?);
            if let Some(id) = replace {
                update.remove_synapses.push(id);
                credit(&mut stats.pruned, 1)?;
            }
            next.remove(&(pre, post));
            credit(&mut stats.formed, 1)?;
        }
        state.candidates = next;
        Ok(())
    }
}
