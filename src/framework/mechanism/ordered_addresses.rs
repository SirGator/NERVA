use super::{Effects, Mechanism};
use std::{convert::Infallible, num::NonZeroUsize};

/// A control sequence for bounded write and read addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedAddressEvent {
    Store,
    Hold,
    BeginRecall,
    Recall,
}

/// Choose the next occupied slot, or repeat the first slot as a fixed-query control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedReadOrder {
    InOrder,
    First,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderedAddressState {
    written: usize,
    recalled: Option<usize>,
}

impl OrderedAddressState {
    pub fn is_recalling(self) -> bool {
        self.recalled.is_some()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderedAddress {
    pub write: Option<usize>,
    pub query: Option<usize>,
}

/// Assign consecutive bounded addresses. BeginRecall closes writes for the
/// session and issues the first query. Both policies consume at most one
/// recall step per occupied slot. Holding and exhausting the cursor emit no address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderedAddresses {
    pub capacity: NonZeroUsize,
    pub read_order: OrderedReadOrder,
}

impl Mechanism for OrderedAddresses {
    type Input = OrderedAddressEvent;
    type Output = OrderedAddress;
    type State = OrderedAddressState;
    type Error = Infallible;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(OrderedAddressState::default())
    }

    fn transition(
        &self,
        event: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        let mut next = *state;
        let mut address = OrderedAddress::default();
        match event {
            OrderedAddressEvent::Store
                if !state.is_recalling() && state.written < self.capacity.get() =>
            {
                address.write = Some(state.written);
                next.written += 1;
            }
            OrderedAddressEvent::BeginRecall if !state.is_recalling() => {
                next.recalled = Some(0);
                self.recall(&mut next, &mut address);
            }
            OrderedAddressEvent::Recall => self.recall(&mut next, &mut address),
            _ => {}
        }
        Ok((address, next))
    }
}

impl OrderedAddresses {
    fn recall(&self, state: &mut OrderedAddressState, address: &mut OrderedAddress) {
        if let Some(position) = state.recalled
            && position < state.written.min(self.capacity.get())
        {
            address.query = Some(match self.read_order {
                OrderedReadOrder::InOrder => position,
                OrderedReadOrder::First => 0,
            });
            state.recalled = Some(position + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addressing_stops_at_capacity_and_only_queries_occupied_slots() {
        use OrderedAddressEvent::*;
        for (read_order, second_query) in
            [(OrderedReadOrder::First, 0), (OrderedReadOrder::InOrder, 1)]
        {
            let addresses = OrderedAddresses {
                capacity: NonZeroUsize::new(2).unwrap(),
                read_order,
            };
            let mut state = addresses.initial_state().unwrap();
            let mut step = |event| {
                let (address, next) = addresses.transition(&event, &state).unwrap();
                state = next;
                (address.write, address.query)
            };
            assert_eq!(step(Recall), (None, None));
            assert_eq!(step(Store), (Some(0), None));
            assert_eq!(step(Hold), (None, None));
            assert_eq!(step(Store), (Some(1), None));
            assert_eq!(step(Store), (None, None));
            assert_eq!(step(BeginRecall), (None, Some(0)));
            assert_eq!(step(BeginRecall), (None, None));
            assert_eq!(step(Store), (None, None));
            assert_eq!(step(Recall), (None, Some(second_query)));
            assert_eq!(step(Recall), (None, None));
            assert_eq!(step(Recall), (None, None));
        }
    }
}
