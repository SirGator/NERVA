//! Same receiver, timing and rule with two ways of computing the evidence.
use super::super::*;
use super::{Mode, record};
use nerva::development::PredictionWindow;

pub(in super::super) enum Window {
    Last {
        last: LocalResponse<2>,
        next: LocalResponse<2>,
    },
    Current {
        next: LocalResponse<2>,
        pending: Vec<Sample>,
    },
    Streaming(PredictionWindow<2>),
}

impl Window {
    pub(in super::super) fn new(mode: Mode) -> Self {
        match mode {
            Mode::Last => Self::Last {
                last: LocalResponse::default(),
                next: LocalResponse::default(),
            },
            Mode::Current => Self::Current {
                next: LocalResponse::default(),
                pending: vec![],
            },
            Mode::Streaming => Self::Streaming(PredictionWindow::new(N)),
        }
    }

    pub(in super::super) fn observe(
        &mut self,
        x: &Sample,
        evidence: &mut [PairingEvidence; N],
    ) -> Result<()> {
        match self {
            Self::Last { last, next } => {
                record(evidence, last, x)?;
                next.observe(&x.input, x.event.response)?;
            }
            Self::Current { next, pending } => {
                pending.push(*x);
                next.observe(&x.input, x.event.response)?;
            }
            Self::Streaming(window) => {
                window.observe(&x.event.source, &x.input, x.event.response)?;
            }
        }
        Ok(())
    }

    pub(in super::super) fn samples(&self) -> usize {
        match self {
            Self::Last { next, .. } | Self::Current { next, .. } => next.samples(),
            Self::Streaming(window) => window.samples(),
        }
    }

    pub(in super::super) fn finish(&mut self, evidence: &mut [PairingEvidence; N]) -> Result<()> {
        match self {
            Self::Last { last, next } => *last = std::mem::take(next),
            Self::Current { next, pending } => {
                for observed in pending.drain(..) {
                    record(evidence, next, &observed)?;
                }
                *next = LocalResponse::default();
            }
            Self::Streaming(window) => {
                window.evidence(0.5, 8., 0.01, evidence)?;
                window.clear();
            }
        }
        Ok(())
    }
}

pub(super) fn storage() {
    // Compare the actual enum plus its backing allocations. The evidence
    // slice is shared by all variants, so report its separate cost too.
    let window = PredictionWindow::<2>::new(N);
    let common = size_of::<Window>();
    let online = common + window.storage_bytes() - size_of_val(&window);
    let evidence = size_of::<[PairingEvidence; N]>();
    println!("samples\tsample_bytes\tcommon_bytes\tevidence_bytes\tcurrent_bytes\tonline_bytes");
    for n in [32, 128, 512] {
        let bytes = size_of::<Sample>();
        let current = common + n * bytes;
        println!("{n}\t{bytes}\t{common}\t{evidence}\t{current}\t{online}");
    }
}
