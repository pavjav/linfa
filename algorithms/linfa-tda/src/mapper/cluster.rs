use linfa::traits::Transformer;
use linfa::Float;
use linfa::ParamGuard;
use linfa_clustering::DbscanParams;
use linfa_nn::{distance::Distance, NearestNeighbour};
use ndarray::{Array1, ArrayView2};

/// A clustering algorithm suitable for use inside the Mapper pipeline.
///
/// Given a 2-D patch of data, implementations return per-point cluster labels
/// where `None` indicates noise or an unclustered point.
pub trait ClusterAlgo<F: Float>: Clone + Send + Sync {
    fn cluster(&self, x: ArrayView2<F>) -> Array1<Option<usize>>;

    fn with_tolerance(self, tolerance: F) -> Self;
}

/// Blanket implementation for DBSCAN.
impl<F, DF, N> ClusterAlgo<F> for DbscanParams<F, DF, N>
where
    F: Float + num_traits::float::TotalOrder,
    DF: Distance<F> + Clone + Send + Sync,
    N: NearestNeighbour + Clone + Send + Sync,
{
    fn cluster(&self, x: ArrayView2<F>) -> Array1<Option<usize>> {
        let valid_params = self.clone().check().unwrap();
        valid_params.transform(&x)
    }

    fn with_tolerance(self, tolerance: F) -> Self {
        self.tolerance(tolerance)
    }
}
