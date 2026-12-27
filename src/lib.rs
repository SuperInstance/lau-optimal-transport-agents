pub mod agent;
pub mod barycenter;
pub mod dense_matrix;
pub mod discrete_measure;
pub mod jko;
pub mod monge;
pub mod sinkhorn;
pub mod transport_plan;
pub mod wasserstein;

pub use agent::{AgentDistribution, AgentPoint};
pub use barycenter::WassersteinBarycenter;
pub use dense_matrix::DenseMatrix;
pub use discrete_measure::DiscreteMeasure;
pub use jko::JKOFlow;
pub use monge::{BrenierMap, MongeMap};
pub use sinkhorn::SinkhornAlgorithm;
pub use transport_plan::{CostMatrix, TransportPlan};
pub use wasserstein::WassersteinDistance;
