use super::PlanParameters;
use crate::framework::mechanism::{
    ExecutionMode, Mechanism, PlanBudget, PlanDocument, PlanError, PortRegistry, RegisteredBackwardError,
    RegisteredCall, RegisteredCallGradients, RegistrationError, TypedPlan,
};
use std::{borrow::Borrow, collections::BTreeMap, error::Error, fmt, rc::Rc};

/// Read-only parameter values for the mechanism being constructed.
pub struct SlotParameters<'p> {
    slot: &'p str,
    parameters: &'p PlanParameters,
}

impl SlotParameters<'_> {
    pub fn require<E>(&self, name: &str) -> Result<f32, PlanBuildError<E>> {
        self.parameters
            .value(self.slot, name)
            .ok_or_else(|| PlanBuildError::MissingParameter {
                slot: self.slot.to_owned(),
                name: name.to_owned(),
            })
    }
}

#[derive(Debug)]
pub enum PlanBuildError<E> {
    MissingParameter { slot: String, name: String },
    Mechanism(E),
    Registration(RegistrationError),
    Plan(PlanError),
}

impl<E: fmt::Display> fmt::Display for PlanBuildError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingParameter { slot, name } => {
                write!(formatter, "missing parameter {slot}.{name}")
            }
            Self::Mechanism(error) => error.fmt(formatter),
            Self::Registration(error) => error.fmt(formatter),
            Self::Plan(error) => error.fmt(formatter),
        }
    }
}

impl<E: Error + 'static> Error for PlanBuildError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MissingParameter { .. } => None,
            Self::Mechanism(error) => Some(error),
            Self::Registration(error) => Some(error),
            Self::Plan(error) => Some(error),
        }
    }
}

type Factory<'a, E> =
    dyn Fn(&mut PortRegistry<'a, E>, SlotParameters<'_>) -> Result<(), PlanBuildError<E>> + 'a;
type Setup<'a, E> = dyn Fn(&mut PortRegistry<'a, E>) -> Result<(), RegistrationError> + 'a;

/// Reusable factories for producing independent generations of a plan.
pub struct PlanFactories<'a, E> {
    mechanisms: BTreeMap<String, Box<Factory<'a, E>>>,
    setup: Vec<Box<Setup<'a, E>>>,
}

impl<E> Default for PlanFactories<'_, E> {
    fn default() -> Self {
        Self {
            mechanisms: BTreeMap::new(),
            setup: Vec::new(),
        }
    }
}

impl<'a, E: 'a> PlanFactories<'a, E> {
    pub fn register<I, M>(
        &mut self,
        slot: impl Into<String>,
        build: impl Fn(SlotParameters<'_>) -> Result<M, PlanBuildError<E>> + 'a,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        self.insert(
            slot.into(),
            Box::new(move |registry, values| {
                let slot = values.slot.to_owned();
                let mechanism = build(values)?;
                registry
                    .register_borrowed::<I, M>(slot, mechanism)
                    .map_err(PlanBuildError::Registration)
            }),
        )
    }

    pub fn register_with_pullback<I, M>(
        &mut self,
        slot: impl Into<String>,
        build: impl Fn(SlotParameters<'_>) -> Result<M, PlanBuildError<E>> + 'a,
        backward: impl Fn(
            &M,
            RegisteredCall<'_, M::Input, M::State, M::Output>,
        ) -> Result<RegisteredCallGradients, RegisteredBackwardError<E>>
        + 'a,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        let backward = Rc::new(backward);
        self.insert(
            slot.into(),
            Box::new(move |registry, values| {
                let slot = values.slot.to_owned();
                let mechanism = build(values)?;
                let backward = Rc::clone(&backward);
                registry
                    .register_with_pullback::<I, M>(slot, mechanism, move |mechanism, call| {
                        backward(mechanism, call)
                    })
                    .map_err(PlanBuildError::Registration)
            }),
        )
    }

    /// Register an RMS gate with local parameters `center` and `width`.
    /// Define parameter bounds within the non-negative center and positive width domain.
    pub fn register_rms_gate(&mut self, slot: impl Into<String>) -> Result<(), RegistrationError>
    where
        E: From<crate::framework::mechanism::FusionError>,
    {
        use super::{NamedGradient, NamedGradients};
        use crate::framework::mechanism::{
            CallCotangents, GateBranches, MapMechanismError, PortCotangent, PortRunError, RmsGate,
            RmsGateInput,
        };

        self.register_with_pullback::<RmsGateInput, _>(
            slot,
            |values| {
                RmsGate::new(values.require("center")?, values.require("width")?)
                    .map(|gate| MapMechanismError::new(gate, E::from))
                    .map_err(|error| PlanBuildError::Mechanism(E::from(error)))
            },
            |mapped, call| {
                let Some(seed) = call.output_cotangent else {
                    return Ok(CallCotangents {
                        input: None,
                        previous_state: None,
                        parameters: None,
                    });
                };
                let gate = mapped.inner();
                let gradients = gate
                    .backward(
                        &call.input.signal,
                        &call.input.branches.0[0],
                        &call.input.branches.0[1],
                        seed.get::<Vec<f32>>()?,
                    )
                    .map_err(|error| {
                        RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(
                            error,
                        )))
                    })?;
                let parameters = NamedGradients::from([
                    (
                        "center".into(),
                        NamedGradient {
                            value: gate.center(),
                            derivative: gradients.center,
                        },
                    ),
                    (
                        "width".into(),
                        NamedGradient {
                            value: gate.width(),
                            derivative: gradients.width,
                        },
                    ),
                ]);
                Ok(CallCotangents {
                    input: Some(PortCotangent::new(RmsGateInput {
                        signal: gradients.signal,
                        branches: GateBranches([gradients.low, gradients.high]),
                    })),
                    previous_state: None,
                    parameters: Some(Box::new(parameters)),
                })
            },
        )
    }

    /// Register trainable multi-scale memory. Each scale reads the local
    /// parameter name `retention.<index>`, in scale order.
    pub fn register_multiscale_memory(
        &mut self,
        slot: impl Into<String>,
        width: std::num::NonZeroUsize,
        scales: std::num::NonZeroUsize,
    ) -> Result<(), RegistrationError>
    where
        E: From<crate::framework::mechanism::MemoryError>,
    {
        use super::{NamedGradient, NamedGradients};
        use crate::framework::mechanism::{
            CallCotangents, MapMechanismError, MultiScaleMemory, PortCotangent,
        };

        self.register_with_pullback::<Vec<f32>, _>(
            slot,
            move |values| {
                let retentions = (0..scales.get())
                    .map(|index| values.require(&format!("retention.{index}")))
                    .collect::<Result<Vec<_>, _>>()?;
                MultiScaleMemory::new(width, retentions)
                    .map(|memory| MapMechanismError::new(memory, E::from))
                    .map_err(|error| PlanBuildError::Mechanism(E::from(error)))
            },
            |mapped, call| {
                let memory = mapped.inner();
                let gradients = memory.backward_recorded(call)?;
                let parameters: NamedGradients = memory
                    .retentions()
                    .iter()
                    .zip(gradients.retentions)
                    .enumerate()
                    .map(|(index, (&value, derivative))| {
                        (format!("retention.{index}"), NamedGradient { value, derivative })
                    })
                    .collect();
                Ok(CallCotangents {
                    input: Some(PortCotangent::new(gradients.input)),
                    previous_state: Some(PortCotangent::new(gradients.previous_state)),
                    parameters: Some(Box::new(parameters)),
                })
            },
        )
    }

    /// Materialize a continuous graph with trainable per-neuron bias offsets.
    /// Each selected neuron reads `bias_offset.<neuron id>` from the slot.
    pub fn register_continuous_graph_biases(
        &mut self,
        slot: impl Into<String>,
        graph: crate::framework::mechanism::ContinuousGraph,
        neurons: std::collections::BTreeSet<crate::core::NeuronId>,
    ) -> Result<(), RegistrationError>
    where
        E: From<crate::runtime::iterative::IterativeError>,
    {
        self.register_continuous_graph_parameters(slot, graph, neurons, Default::default())
    }

    /// Materialize a graph with selected neuron bias offsets and synapse magnitudes.
    /// Weights use `synapse_weight.<synapse id>` and the non-negative weight domain.
    /// Supplying any weight parameter rebuilds the generation's FP32 edge table.
    pub fn register_continuous_graph_parameters(
        &mut self,
        slot: impl Into<String>,
        graph: crate::framework::mechanism::ContinuousGraph,
        biases: std::collections::BTreeSet<crate::core::NeuronId>,
        weights: std::collections::BTreeSet<crate::core::SynapseId>,
    ) -> Result<(), RegistrationError>
    where
        E: From<crate::runtime::iterative::IterativeError>,
    {
        use crate::framework::mechanism::{
            ContinuousGraphParameters, MapMechanismError, bias_parameter_name, weight_parameter_name,
        };
        let selection = Rc::new(ContinuousGraphParameters { biases, weights });
        let pullback_selection = Rc::clone(&selection);
        self.register_with_pullback::<Vec<(crate::core::NeuronId, f32)>, _>(
            slot,
            move |values| {
                let offsets = selection
                    .biases
                    .iter()
                    .map(|&id| values.require(&bias_parameter_name(id)).map(|value| (id, value)))
                    .collect::<Result<_, _>>()?;
                let weights = selection
                    .weights
                    .iter()
                    .map(|&id| values.require(&weight_parameter_name(id)).map(|value| (id, value)))
                    .collect::<Result<_, _>>()?;
                graph
                    .with_parameter_overrides(offsets, weights)
                    .map(|graph| MapMechanismError::new(graph, E::from))
                    .map_err(|error| PlanBuildError::Mechanism(E::from(error)))
            },
            move |mapped, call| mapped.inner().pullback(call, Some(&pullback_selection)),
        )
    }

    /// Materialize an association projection from row-major `key.<index>`
    /// and `value.<index>` coefficients. Queries share the key coefficients.
    pub fn register_association_projection(
        &mut self,
        slot: impl Into<String>,
        key: crate::framework::mechanism::AssociationProjectionShape,
        value: crate::framework::mechanism::AssociationProjectionShape,
    ) -> Result<(), RegistrationError>
    where
        E: From<crate::framework::mechanism::MemoryError>,
    {
        use crate::framework::mechanism::{
            AssociationEvent, AssociationProjection, AssociationProjectionShape, MapMechanismError,
        };
        self.register_with_pullback::<AssociationEvent, _>(
            slot,
            move |values| {
                let read = |prefix: &str, shape: AssociationProjectionShape|
                    -> Result<Vec<f32>, PlanBuildError<E>> {
                    let count = shape.coefficient_count()
                        .map_err(|error| PlanBuildError::Mechanism(E::from(error)))?;
                    (0..count)
                        .map(|index| values.require(&format!("{prefix}.{index}")))
                        .collect()
                };
                AssociationProjection::new(key, read("key", key)?, value, read("value", value)?)
                    .map(|projection| MapMechanismError::new(projection, E::from))
                    .map_err(|error| PlanBuildError::Mechanism(E::from(error)))
            },
            |mapped, call| mapped.inner().pullback(call),
        )
    }

    /// Materialize an associative memory with a named `retention` in [0, 1].
    /// Reads leave retention unused and only writes contribute its gradient.
    pub fn register_associative_memory(
        &mut self,
        slot: impl Into<String>,
        key_width: std::num::NonZeroUsize,
        value_width: std::num::NonZeroUsize,
        rule: crate::framework::mechanism::AssociativeWriteRule,
    ) -> Result<(), RegistrationError>
    where
        E: From<crate::framework::mechanism::MemoryError>,
    {
        use super::{NamedGradient, NamedGradients};
        use crate::framework::mechanism::LinearAssociativeMemory;

        self.insert(slot.into(), Box::new(move |registry, values| {
            let memory = LinearAssociativeMemory::new(
                key_width, value_width, values.require("retention")?,
            )
            .map_err(|error| PlanBuildError::Mechanism(E::from(error)))?
            .with_write_rule(rule);
            memory.register_with_retention(registry, values.slot.to_owned(), |value, derivative| {
                Box::new(NamedGradients::from([("retention".into(), NamedGradient { value, derivative })]))
            }).map_err(PlanBuildError::Registration)
        }))
    }

    /// Register immutable predicates, joins or fixed mechanisms on each build.
    pub fn add_setup(
        &mut self,
        setup: impl Fn(&mut PortRegistry<'a, E>) -> Result<(), RegistrationError> + 'a,
    ) {
        self.setup.push(Box::new(setup));
    }

    fn insert(
        &mut self,
        slot: String,
        factory: Box<Factory<'a, E>>,
    ) -> Result<(), RegistrationError> {
        if slot.trim().is_empty() {
            return Err(RegistrationError::EmptyName);
        }
        match self.mechanisms.entry(slot) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(factory);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(RegistrationError::DuplicateName)
            }
        }
    }

    /// Construct referenced mechanisms once per slot, including potential
    /// branches. The resulting registry owns its configuration snapshots.
    pub fn materialize(
        &self,
        plan: &PlanDocument,
        parameters: &PlanParameters,
    ) -> Result<MaterializedPlan<'a, E>, PlanBuildError<E>> {
        let slots = plan
            .specification()
            .referenced_calls()
            .map_err(PlanBuildError::Plan)?;
        let mut registry = PortRegistry::default();
        for setup in &self.setup {
            setup(&mut registry).map_err(PlanBuildError::Registration)?;
        }
        for slot in slots {
            if let Some(factory) = self.mechanisms.get(slot) {
                factory(&mut registry, SlotParameters { slot, parameters })?;
            }
        }
        Ok(MaterializedPlan {
            plan: plan.clone(),
            registry,
        })
    }
}

/// One constructed registry and architecture document. Compilation still
/// validates connection types, effects and work limits for its execution mode.
pub struct MaterializedPlan<'a, E> {
    plan: PlanDocument,
    registry: PortRegistry<'a, E>,
}

impl<'a, E: 'a> MaterializedPlan<'a, E> {
    pub fn compile<I: 'static, O: 'static>(
        &self,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<TypedPlan<'_, 'a, I, O, E>, PlanError> {
        self.registry
            .compile(self.plan.specification(), mode, call_budget)
    }

    /// Compile this generation with independent callback and node visit limits.
    pub fn compile_bounded<I: 'static, O: 'static>(
        &self,
        mode: ExecutionMode,
        budget: PlanBudget,
    ) -> Result<TypedPlan<'_, 'a, I, O, E>, PlanError> {
        self.registry
            .compile_bounded(self.plan.specification(), mode, budget)
    }
}

#[cfg(feature = "tensor")]
impl<'a> PlanFactories<'a, crate::compute::tensor::attention::AttentionError> {
    /// Registers a CPU window-attention slot with trainable relative bias.
    /// Each distance bin uses the local name `relative_bias.<distance>`.
    /// Bins may be aliases in the parameter table.
    pub fn register_window_attention(
        &mut self,
        slot: impl Into<String>,
        selection: crate::framework::mechanism::WindowAttentionSelection,
        bins: std::num::NonZeroUsize,
    ) -> Result<(), RegistrationError> {
        use super::{NamedGradient, NamedGradients};
        use crate::framework::mechanism::{
            CallCotangents, PortCotangent, PortRunError, WindowAttention, WindowAttentionInput,
        };

        self.register_with_pullback::<WindowAttentionInput, _>(
            slot,
            move |values| {
                let bias = (0..bins.get())
                    .map(|distance| values.require(&format!("relative_bias.{distance}")))
                    .collect::<Result<Vec<_>, _>>()?;
                WindowAttention::new(selection, bias).map_err(PlanBuildError::Mechanism)
            },
            |mechanism, call| {
                let Some(seed) = call.output_cotangent else {
                    return Ok(CallCotangents {
                        input: None,
                        previous_state: None,
                        parameters: None,
                    });
                };
                let (input, derivatives) = mechanism
                    .backward(call.input, seed.get::<Vec<f32>>()?, true)
                    .map_err(|error| {
                        RegisteredBackwardError::ForwardValue(PortRunError::Operation(error))
                    })?;
                let named: NamedGradients = mechanism
                    .relative_bias()
                    .iter()
                    .zip(derivatives)
                    .enumerate()
                    .map(|(distance, (&value, derivative))| {
                        (
                            format!("relative_bias.{distance}"),
                            NamedGradient { value, derivative },
                        )
                    })
                    .collect();
                Ok(CallCotangents {
                    input: Some(PortCotangent::new(input)),
                    previous_state: None,
                    parameters: Some(Box::new(named)),
                })
            },
        )
    }
}
