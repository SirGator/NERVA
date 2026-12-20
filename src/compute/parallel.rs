//! Bounded CPU scheduling for independent batch items.

use std::{io, num::NonZeroUsize, panic, thread};

/// Computes independent items concurrently and consumes results in input order.
///
/// At most one wave of results is held at once. The caller chooses how to
/// combine the results, for example summing gradients in a fixed order.
pub fn for_each_ordered<T, R, E>(
    items: &[T],
    workers: NonZeroUsize,
    compute: impl Fn(&T) -> R + Sync,
    mut consume: impl FnMut(R) -> Result<(), E>,
) -> Result<(), E>
where
    T: Sync,
    R: Send,
    E: From<io::Error>,
{
    if workers == NonZeroUsize::MIN {
        for item in items {
            consume(compute(item))?;
        }
        return Ok(());
    }

    for wave in items.chunks(workers.get()) {
        thread::scope(|scope| -> Result<(), E> {
            let compute = &compute;
            let handles = wave
                .iter()
                .map(|item| thread::Builder::new().spawn_scoped(scope, move || compute(item)))
                .collect::<io::Result<Vec<_>>>()?;
            for handle in handles {
                let item = handle
                    .join()
                    .unwrap_or_else(|panic| panic::resume_unwind(panic));
                consume(item)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_are_distinct_and_results_keep_input_order() {
        let mut results = Vec::new();
        for_each_ordered(
            &[3, 5, 6],
            NonZeroUsize::new(2).unwrap(),
            |&value| (value, thread::current().id()),
            |result| -> io::Result<()> {
                results.push(result);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            results.iter().map(|&(value, _)| value).collect::<Vec<_>>(),
            [3, 5, 6]
        );
        assert_ne!(results[0].1, results[1].1);
    }
}
