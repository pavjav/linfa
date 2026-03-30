use linfa::{param_guard::TransformGuard, prelude::ParamGuard, Float};
use num_traits::float::TotalOrder;
use thiserror::Error;

use ndarray::{Array2, Axis};

use linfa_nn::{distance::L2Dist, CommonNearestNeighbour, NearestNeighbour};

use super::cluster::ClusterAlgo;

#[derive(Debug, Clone, PartialEq)]
/// Validated hyperparameters for the [Mapper algorithm](crate::mapper::Mapper).
pub struct MapperValidParams<F: Float, C> {
    /// Number of intervals used to cover each feature dimension.
    pub(crate) num_intervals: usize,
    /// Fractional overlap between adjacent intervals (0 = no overlap, must be >=0, default: 0.3).
    pub(crate) gain: F,
    /// The clustering algorithm applied to each patch of the cover.
    pub(crate) cluster_algo: C,
    /// Epsilon Buffer to avoid division by zeroes
    pub(crate) eps: F,
}

#[derive(Debug, Clone, PartialEq)]
/// Builder for [MapperValidParams].
pub struct MapperParams<F: Float, C>(MapperValidParams<F, C>);

#[derive(Error, Debug)]
pub enum MapperParamsError {
    #[error("gain must be non-negative")]
    Gain,
    #[error("num_intervals must be at least 1")]
    NumIntervals,
    #[error("eps buffer must be non-negative")]
    EpsilonBuffer,
    #[error("dataset must have at least 2 unique rows to compute optimal parameters")]
    InsufficientUniqueRows,
    #[error("optimal param calculation must have positive gain")]
    ZeroGainOptimization,
    #[error("pairwise distances are degenerate (minimum pairwise distance is too small, adjust epsilon)")]
    DegeneratePairwiseDistance,
}

impl<F: Float, C: ClusterAlgo<F>> MapperParams<F, C> {
    pub(crate) fn new(num_intervals: usize, cluster_algo: C) -> Self {
        Self(MapperValidParams {
            num_intervals,
            gain: F::cast(0.3_f64),
            cluster_algo,
            eps: F::cast(1e-7_f64),
        })
    }

    /// Set the fractional overlap between adjacent intervals (default: 0.3).
    pub fn gain(mut self, gain: F) -> Self {
        self.0.gain = gain;
        self
    }

    /// Set the number of intervals per feature dimension.
    pub fn num_intervals(mut self, num_intervals: usize) -> Self {
        self.0.num_intervals = num_intervals;
        self
    }
    /// Compute the set of optimal parameters for the MAPPER class for
    /// MapperParams
    ///
    /// This will compute and reassign num_intervals and modify the cluster algorithm's Params object, by assigning it the best distance
    /// tolerance.
    pub fn optimal_params(self, x: &Array2<F>, lens: &Array2<F>) -> Result<Self, MapperParamsError>
    where
        F: TotalOrder,
    {
        self.optimal_params_frozen(x, lens, false)
    }

    pub fn optimal_params_frozen(
        mut self,
        x: &Array2<F>,
        lens: &Array2<F>,
        freeze_resolution: bool,
    ) -> Result<Self, MapperParamsError>
    where
        F: TotalOrder,
    {
        if self.0.gain == F::cast(0.0_f64) {
            return Err(MapperParamsError::ZeroGainOptimization);
        }
        let x_unique_rows = Self::unique_rows(x);
        if x.len() < 2 {
            return Err(MapperParamsError::InsufficientUniqueRows);
        }
        let x_unique = x.select(Axis(0), &x_unique_rows);
        let lens_unique = lens.select(Axis(0), &x_unique_rows);
        //let dist_matrix = Self::pairwise_distance(&x_unique);
        //let min_dist = (0..x_unique.nrows())
        //   .flat_map(|i| (i + 1..x_unique.nrows()).map(move |j| (i, j)))
        //   .map(|(i, j)| dist_matrix[[i, j]])
        //   .filter(|&dist| dist > self.0.eps)
        //  .fold(F::infinity(), |acc, dist| if dist < acc { dist } else { acc });
        let nearest_neighbors = CommonNearestNeighbour::KdTree
            .from_batch(&x_unique, L2Dist)
            .unwrap();
        let min_dist = x_unique
            .rows()
            .into_iter()
            .filter_map(|row| {
                nearest_neighbors
                    .k_nearest(row, 2)
                    .ok()
                    .and_then(|mut neighbors| neighbors.pop())
                    .map(|(neighbor, _idx)| {
                        let diff = &row - &neighbor;
                        diff.dot(&diff).sqrt()
                    })
            })
            .filter(|&dist| dist > self.0.eps)
            .fold(
                F::infinity(),
                |acc, dist| if dist < acc { dist } else { acc },
            );
        let min_dist = if min_dist.is_infinite() {
            return Err(MapperParamsError::DegeneratePairwiseDistance);
        } else {
            min_dist
        };
        let sweep_reference = x_unique
            .rows()
            .into_iter()
            .max_by(|r_1, r_2| {
                let d_1 = (&x_unique.row(0) - r_1).dot(&(&x_unique.row(0) - r_1));
                let d_2 = (&x_unique.row(0) - r_2).dot(&(&x_unique.row(0) - r_2));
                d_1.total_cmp(&d_2)
            })
            .unwrap();
        let max_dist = x_unique
            .rows()
            .into_iter()
            .map(|r| {
                let diff = &sweep_reference - &r;
                diff.dot(&diff).sqrt()
            })
            .max_by(|d_1, d_2| d_1.total_cmp(&d_2))
            .unwrap_or(F::zero());
        //let max_dist = (0..x_unique.nrows())
        //    .flat_map(|i| (i + 1..x_unique.nrows()).map(move |j| (i, j)))
        //    .map(|(i, j)| dist_matrix[[i, j]])
        //    .fold(F::zero(), |acc, dist| if dist > acc { dist } else { acc });
        let n = F::from(x.nrows()).unwrap();
        let b_n = n.ln() / (max_dist / min_dist).ln();
        let a_n = (F::one() / n) * (min_dist.powf(-b_n));
        let eight = F::from(8.0).unwrap();
        let two = F::from(2.0).unwrap();
        let delta_n = eight * ((two * n.ln()) / (a_n * n)).powf(F::one() / b_n);
        //let dist_matrix_lens = Self::pairwise_distance(&lens_unique);
        //let v = (0..x_unique.nrows())
        //   .flat_map(|i| (0..x_unique.nrows()).map(move |j| (i, j)))
        //    .filter(|&(i, j)| dist_matrix[[i, j]] <= delta_n)
        //    .map(|(i, j)| dist_matrix_lens[[i, j]])
        //    .max_by(|left, right| left.total_cmp(right))
        //    .unwrap_or(
        //        dist_matrix_lens
        //            .iter()
        //            .cloned()
        //            .max_by(|left_else, right_else| left_else.total_cmp(right_else))
        //            .unwrap_or(F::zero()),
        //    );
        let v = x_unique
            .rows()
            .into_iter()
            .enumerate()
            .flat_map(|(i, row)| {
                nearest_neighbors
                    .within_range(row, delta_n)
                    .unwrap()
                    .into_iter()
                    .map(move |(_, j)| (i, j))
            })
            .map(|(i, j)| {
                let li = lens_unique.row(i);
                let lj = lens_unique.row(j);
                (&li - &lj).mapv(|elem: F| elem * elem).sum().sqrt()
            })
            .fold(F::zero(), |acc, dist| if dist > acc { dist } else { acc });

        let v_plus = v + self.0.eps;

        if !freeze_resolution {
            self.0.num_intervals = (v_plus / self.0.gain).ceil().as_();
        }
        self.0.cluster_algo = self.0.cluster_algo.with_tolerance(delta_n);
        Ok(self)
    }

    /*fn pairwise_distance(x: &Array2<F>) -> Array2<F> {
        let n = x.nrows();
        let sq_norms: Vec<F> = x.rows().into_iter().map(|row| row.dot(&row)).collect();
        let gram = x.dot(&x.t());
        let two = F::from(2.0).unwrap();

        Array2::from_shape_fn((n, n), |(i, j)| {
            (sq_norms[i] + sq_norms[j] - two * gram[[i, j]])
                .max(F::zero())
                .sqrt()
        })
    }*/

    fn unique_rows(x: &Array2<F>) -> Vec<usize> {
        let mut seen = std::collections::HashSet::new();
        let mut indices = Vec::new();
        for (i, row) in x.rows().into_iter().enumerate() {
            let key: Vec<u64> = row
                .iter()
                .map(|v| {
                    num_traits::cast::NumCast::from(*v)
                        .map(f64::to_bits)
                        .unwrap_or(u64::MAX)
                })
                .collect();
            if seen.insert(key) {
                indices.push(i);
            }
        }

        indices
    }
}

impl<F: Float, C: ClusterAlgo<F>> ParamGuard for MapperParams<F, C> {
    type Checked = MapperValidParams<F, C>;
    type Error = MapperParamsError;

    fn check_ref(&self) -> Result<&Self::Checked, Self::Error> {
        if self.0.gain < F::cast(0.0_f64) {
            Err(MapperParamsError::Gain)
        } else if self.0.num_intervals < 1 {
            Err(MapperParamsError::NumIntervals)
        } else if self.0.eps < F::cast(0.0_f64) {
            Err(MapperParamsError::EpsilonBuffer)
        } else {
            Ok(&self.0)
        }
    }

    fn check(self) -> Result<Self::Checked, Self::Error> {
        self.check_ref()?;
        Ok(self.0)
    }
}

impl<F: Float, C: ClusterAlgo<F>> TransformGuard for MapperParams<F, C> {}

#[cfg(test)]
mod tests {
    use super::*;
    use linfa_clustering::Dbscan;

    #[test]
    fn autotraits() {
        use linfa_clustering::DbscanValidParams;
        use linfa_nn::{distance::L2Dist, CommonNearestNeighbour};
        type C = DbscanValidParams<f64, L2Dist, CommonNearestNeighbour>;

        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<MapperParamsError>();
        has_autotraits::<MapperParams<f64, C>>();
        has_autotraits::<MapperValidParams<f64, C>>();
    }

    #[test]
    fn negative_gain_rejected() {
        let cluster = Dbscan::params(2).tolerance(0.5_f64);
        let res = MapperParams::new(3, cluster).gain(-0.1).check();
        assert!(matches!(res, Err(MapperParamsError::Gain)));
    }

    #[test]
    fn zero_num_intervals_rejected() {
        let cluster = Dbscan::params(2).tolerance(0.5_f64);
        let res = MapperParams::new(0, cluster).check();
        assert!(matches!(res, Err(MapperParamsError::NumIntervals)));
    }
}
