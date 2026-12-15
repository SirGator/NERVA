use super::{
    AesmConfig, AesmError, Budget, Cell, Network, NeuronId, Position3D, Result, WindowStats,
};
use std::collections::BTreeMap;

pub(super) fn credit(x: &mut u64, amount: u64) -> Result<()> {
    *x = x.checked_add(amount).ok_or(AesmError::Overflow)?;
    Ok(())
}

pub(super) fn product(x: u64, y: u64) -> Result<u64> {
    x.checked_mul(y).ok_or(AesmError::Overflow)
}

pub(super) fn length_cost(p: Position3D, q: Position3D, price: u64) -> Result<u64> {
    if price == 0 {
        return Ok(0);
    }
    let distance = f64::from(p.distance_to(q)).ceil();
    if !distance.is_finite() || distance >= u64::MAX as f64 {
        return Err(AesmError::Overflow);
    }
    product(distance as u64, price)
}

fn renew(balance: &mut u64, budget: Budget, stats: &mut WindowStats) -> Result<()> {
    credit(&mut stats.before, *balance)?;
    let space = budget
        .capacity
        .checked_sub(*balance)
        .ok_or(AesmError::Invalid("balance exceeds capacity"))?;
    let accepted = budget.refill.min(space);
    *balance += accepted;
    credit(&mut stats.supplied, accepted)?;
    credit(&mut stats.overflow, budget.refill - accepted)
}

impl Cell {
    /// Service is accounted after delivery. A failed development request
    /// spends nothing. No virtual credit is carried across windows.
    pub(super) fn pay(
        &mut self,
        cost: u64,
        optional: bool,
        stats: &mut WindowStats,
    ) -> Result<bool> {
        credit(&mut stats.demand, cost)?;
        let mut paid = cost;
        if let Some(balance) = &mut self.energy {
            if *balance < cost {
                paid = if optional { 0 } else { *balance };
                if optional {
                    credit(&mut stats.rejected, 1)?;
                } else {
                    self.deficit = true;
                    credit(&mut stats.uncovered_operation, cost - paid)?;
                }
                credit(&mut stats.shortage, cost - paid)?;
            }
            *balance -= paid;
        }
        credit(&mut stats.spent, paid)?;
        Ok(paid == cost)
    }
}

/// The local store refills first. Shared sources distribute finite tokens
/// inside their own radius only. Rotate the first claimant at each window.
pub(super) fn supply(
    net: &Network,
    cfg: &AesmConfig,
    cells: &mut BTreeMap<NeuronId, Cell>,
    stores: &mut [u64],
    epoch: u64,
    stats: &mut WindowStats,
) -> Result<()> {
    let Some(budget) = cfg.budget else {
        return Ok(());
    };
    for cell in cells.values_mut() {
        renew(
            cell.energy
                .as_mut()
                .ok_or(AesmError::Invalid("missing balance"))?,
            budget,
            stats,
        )?;
    }
    for (store, field) in stores.iter_mut().zip(&cfg.reservoirs) {
        renew(store, field.budget, stats)?;
        let mut local = vec![];
        for n in net.neurons() {
            let ratio = f64::from(field.center.distance_to(n.position())) / f64::from(field.radius);
            if ratio < 1. {
                let cap = ((1. - ratio * ratio) * field.transfer as f64).floor() as u64;
                if cap != 0 {
                    local.push((n.id(), cap.min(field.transfer)));
                }
            }
        }
        if local.is_empty() {
            continue;
        }
        let offset = (epoch % local.len() as u64) as usize;
        local.rotate_left(offset);
        for (id, cap) in local {
            let balance = cells
                .get_mut(&id)
                .and_then(|c| c.energy.as_mut())
                .ok_or(AesmError::Invalid("missing reservoir recipient"))?;
            let transfer = (*store).min(cap).min(budget.capacity - *balance);
            *store -= transfer;
            *balance += transfer;
            credit(&mut stats.transferred, transfer)?;
            if *store == 0 {
                break;
            }
        }
    }
    Ok(())
}
