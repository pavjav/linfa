use crate::interval::{IntervalParams, IntervalValidParams};
use ndarray::{Array3, ArrayBase, Axis, Data, Ix2, Zip};

use num_traits::float::TotalOrder;

use linfa::traits::Transformer;
use linfa::Float;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

#[derive(Clone, Debug, PartialEq, Eq)]
/// Interval
/// covers a dataset with overlapping intervals per feature dimension.
/// It is primarily used in the MAPPER Algorithm to bucket
///
/// Returns a 3-D boolean array of shape `[n_samples, n_features, num_intervals]` where
/// `result[[i, j, k]]` is `true` if row `i`'s value in feature `j` falls within interval `k`.
///
/// ## The algorithm
///
/// - Iterate over each feature column (multithread along feature axis) and return:
/// - - min of each feature along samples
/// - - overlap threshold of each feature ( (max - min) / num_sub_intervals ) * gain
/// - - breakpoints (vector of length: num_sub_intervals - 1) of interval subdivision larger than the min
///
/// - Iterate over each sample (multithread along sample axis:
/// - - Modify 3-D boolean array with `result[[i, j, k]]` is `true` if row `i`'s value in feature `j` falls within interval `k`.
///
/// Return 3-D boolean array
///
/// ## Tutorial
///
/// ### Basic usage
///
/// ```rust
/// use linfa::prelude::*;
/// use linfa_tda::interval::Interval;
/// use ndarray::array;
///
/// // 5 samples, 1 feature spanning [1, 5]
/// let data = array![[1.0_f64], [2.0], [3.0], [4.0], [5.0]];
///
/// // Divide into 3 intervals with no overlap
/// let mask = Interval::params(3)
///     .gain(0.0)
///     .check_unwrap()
///     .transform(&data);
///
/// // mask has shape [5, 1, 3]: mask[[i, j, k]] == true means
/// // sample i's value in feature j falls within interval k.
/// assert_eq!(mask.shape(), &[5, 1, 3]);
/// assert!(mask[[0, 0, 0]]); // 1.0 → interval 0  (≤ 2.333)
/// assert!(mask[[1, 0, 0]]); // 2.0 → interval 0  (≤ 2.333)
/// assert!(mask[[2, 0, 1]]); // 3.0 → interval 1  (2.333 < 3.0 ≤ 3.666)
/// assert!(mask[[3, 0, 2]]); // 4.0 → interval 2  (≥ 3.666)
/// ```
///
/// ### Overlapping intervals
///
/// Setting `gain > 0` causes adjacent intervals to overlap. Points near a
/// boundary will appear in both neighbouring intervals, which is what allows
/// the Mapper algorithm to connect adjacent clusters.
///
/// ```rust
/// use linfa::prelude::*;
/// use linfa_tda::interval::Interval;
/// use ndarray::array;
///
/// // 3 samples, 2 features, range [0, 10] in both dimensions
/// let data = array![
///     [0.0_f64, 0.0],
///     [2.5, 2.5],   // sits in the overlap region of the first two intervals
///     [10.0, 10.0],
/// ];
///
/// let mask = Interval::params(2)
///     .gain(0.5)          // 50 % overlap
///     .num_parallel_threads(2)
///     .check_unwrap()
///     .transform(&data);
///
/// // The boundary point at 2.5 falls in both interval 0 and interval 1
/// assert!(mask[[1, 0, 0]]);
/// assert!(mask[[1, 0, 1]]);
/// ```
pub struct Interval;

impl Interval {
    pub fn params<F: Float>(num_sub_intervals: usize) -> IntervalParams<F> {
        IntervalParams::new(num_sub_intervals)
    }
}

impl<F, D> Transformer<&ArrayBase<D, Ix2>, Array3<bool>> for IntervalValidParams<F>
where
    F: Float + TotalOrder,
    D: Data<Elem = F> + Sync,
{
    fn transform(&self, x: &ArrayBase<D, Ix2>) -> Array3<bool> {
        let n_samples = x.nrows();
        let n_features = x.ncols();
        let n = self.num_sub_intervals;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.num_parallel_threads)
            .build()
            .unwrap();
        let n_cast = F::cast(n);
        let per_feature: Vec<(F, F, Vec<F>)> = pool.install(|| {
            (0..n_features)
                .into_par_iter()
                .map(|j| {
                    let col = x.column(j);
                    let min_j = *col.iter().min_by(|a, b| a.total_cmp(b)).unwrap();
                    let max_j = *col.iter().max_by(|a, b| a.total_cmp(b)).unwrap();
                    let length_j = max_j - min_j;
                    let threshold_j = self.gain * (length_j / n_cast);
                    let breakpoints: Vec<F> = (1..n)
                        .map(|k| min_j + ((F::cast(k) / n_cast) * length_j))
                        .collect();
                    (min_j, threshold_j, breakpoints)
                })
                .collect()
        });

        let mut z = Array3::<bool>::from_elem((n_samples, n_features, n), false);

        pool.install(|| {
            Zip::from(z.axis_iter_mut(Axis(0)))
                .and(x.axis_iter(Axis(0)))
                .par_for_each(|mut z_row, x_row| {
                    for (j, &elem) in x_row.iter().enumerate() {
                        let (_, threshold_j, breakpoints) = &per_feature[j];

                        // Interval 0: no lower bound (extends to −∞)
                        if breakpoints.is_empty() || elem <= breakpoints[0] + *threshold_j {
                            z_row[[j, 0]] = true;
                        }

                        // Middle intervals (only present when n >= 3)
                        for k in 1..breakpoints.len() {
                            let lo = breakpoints[k - 1];
                            let hi = breakpoints[k];
                            if lo - *threshold_j < elem && elem <= hi + *threshold_j {
                                z_row[[j, k]] = true;
                            }
                        }

                        // Interval n-1: no upper bound (extends to +∞)
                        if breakpoints.is_empty()
                            || elem >= *breakpoints.last().unwrap() - *threshold_j
                        {
                            z_row[[j, n - 1]] = true;
                        }
                    }
                })
        });
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use linfa::ParamGuard;
    use ndarray::arr2;

    #[test]
    fn one_dim() {
        let sample = arr2(&[[1.0f64], [2.0], [3.0], [4.0], [5.0]]);
        let res = Interval::params(3)
            .gain(0.0)
            .check_unwrap()
            .transform(&sample);
        // range [1,5], breakpoints at 2.333 and 3.666, no overlap:
        // interval 0: (−∞, 2.333] → 1.0, 2.0
        // interval 1: (2.333, 3.666] → 3.0
        // interval 2: [3.666, +∞)  → 4.0, 5.0
        assert!(res[[0, 0, 0]]); // 1.0 → interval 0
        assert!(!res[[0, 0, 1]]); // 1.0 → NOT interval 1
        assert!(res[[1, 0, 0]]); // 2.0 → interval 0
        assert!(!res[[1, 0, 1]]); // 2.0 → NOT interval 1
        assert!(!res[[2, 0, 0]]); // 3.0 → NOT interval 0
        assert!(res[[2, 0, 1]]); // 3.0 → interval 1
        assert!(res[[3, 0, 2]]); // 4.0 → interval 2
        assert!(res[[4, 0, 2]]); // 5.0 → interval 2
    }

    // n=2, gain=0, range [0,10]: threshold=0, breakpoints=[5]
    //   elem=0  → bin 0 only (0 <= 0+0)
    //   elem=10 → bin 1 only (10 > 5-0 via last-catch)
    // The four corner points each land in exactly one bin per feature.
    #[test]
    fn two_dim_no_overlap() {
        let sample = arr2(&[[0.0_f64, 0.0], [0.0, 10.0], [10.0, 0.0], [10.0, 10.0]]);
        let res = Interval::params(2)
            .gain(0.0)
            .check_unwrap()
            .transform(&sample);

        assert_eq!(res.shape(), &[4, 2, 2]);

        // row 0: feat0=0→bin0, feat1=0→bin0
        assert!(res[[0, 0, 0]]);
        assert!(!res[[0, 0, 1]]);
        assert!(res[[0, 1, 0]]);
        assert!(!res[[0, 1, 1]]);

        // row 1: feat0=0→bin0, feat1=10→bin1
        assert!(res[[1, 0, 0]]);
        assert!(!res[[1, 0, 1]]);
        assert!(!res[[1, 1, 0]]);
        assert!(res[[1, 1, 1]]);

        // row 2: feat0=10→bin1, feat1=0→bin0
        assert!(!res[[2, 0, 0]]);
        assert!(res[[2, 0, 1]]);
        assert!(res[[2, 1, 0]]);
        assert!(!res[[2, 1, 1]]);

        // row 3: feat0=10→bin1, feat1=10→bin1
        assert!(!res[[3, 0, 0]]);
        assert!(res[[3, 0, 1]]);
        assert!(!res[[3, 1, 0]]);
        assert!(res[[3, 1, 1]]);
    }

    // n=2, gain=0.5, range [0,10]: threshold=2.5, breakpoints=[5]
    //   interval 0: (−∞, 7.5]   interval 1: [2.5, +∞)
    //   overlap region: [2.5, 7.5] → both intervals
    //   elem=0   → interval 0 only  (0 < 2.5)
    //   elem=5   → both intervals   (2.5 ≤ 5 ≤ 7.5)
    //   elem=10  → interval 1 only  (10 > 7.5)
    #[test]
    fn two_dim_with_overlap() {
        let sample = arr2(&[
            [0.0_f64, 10.0], // feat0=0 → interval 0 only;  feat1=10 → interval 1 only
            [5.0, 5.0],      // both features in overlap region → both intervals
            [10.0, 0.0],     // feat0=10 → interval 1 only; feat1=0 → interval 0 only
        ]);
        let res = Interval::params(2)
            .gain(0.5)
            .check_unwrap()
            .transform(&sample);

        assert_eq!(res.shape(), &[3, 2, 2]);

        // row 0
        assert!(res[[0, 0, 0]]); // feat0=0  → interval 0
        assert!(!res[[0, 0, 1]]); // feat0=0  → NOT interval 1
        assert!(!res[[0, 1, 0]]); // feat1=10 → NOT interval 0
        assert!(res[[0, 1, 1]]); // feat1=10 → interval 1

        // row 1: both features in overlap
        assert!(res[[1, 0, 0]]);
        assert!(res[[1, 0, 1]]);
        assert!(res[[1, 1, 0]]);
        assert!(res[[1, 1, 1]]);

        // row 2
        assert!(!res[[2, 0, 0]]); // feat0=10 → NOT interval 0
        assert!(res[[2, 0, 1]]); // feat0=10 → interval 1
        assert!(res[[2, 1, 0]]); // feat1=0  → interval 0
        assert!(!res[[2, 1, 1]]); // feat1=0  → NOT interval 1
    }

    // Three features, n=2, gain=0: verify output shape and that each feature is
    // binned independently of the others.
    #[test]
    fn three_dim() {
        let sample = arr2(&[[0.0_f64, 0.0, 0.0], [10.0, 10.0, 10.0]]);
        let res = Interval::params(2)
            .gain(0.0)
            .check_unwrap()
            .transform(&sample);

        assert_eq!(res.shape(), &[2, 3, 2]);

        // row 0: every feature = min → bin 0
        for feat in 0..3 {
            assert!(res[[0, feat, 0]], "row 0, feat {} should be in bin 0", feat);
            assert!(
                !res[[0, feat, 1]],
                "row 0, feat {} should not be in bin 1",
                feat
            );
        }

        // row 1: every feature = max → bin 1
        for feat in 0..3 {
            assert!(
                !res[[1, feat, 0]],
                "row 1, feat {} should not be in bin 0",
                feat
            );
            assert!(res[[1, feat, 1]], "row 1, feat {} should be in bin 1", feat);
        }
    }

    // Each feature's min/max are computed independently.
    // Feature 0 spans [0, 10], feature 1 spans [100, 200]: same relative positions
    // (min and max of each column) should map to the same bins.
    #[test]
    fn independent_per_feature_ranges() {
        let sample = arr2(&[[0.0_f64, 100.0], [10.0, 200.0]]);
        let res = Interval::params(2)
            .gain(0.0)
            .check_unwrap()
            .transform(&sample);

        assert_eq!(res.shape(), &[2, 2, 2]);

        // row 0: both features at their column minimum → bin 0
        assert!(res[[0, 0, 0]]);
        assert!(!res[[0, 0, 1]]);
        assert!(res[[0, 1, 0]]);
        assert!(!res[[0, 1, 1]]);

        // row 1: both features at their column maximum → bin 1
        assert!(!res[[1, 0, 0]]);
        assert!(res[[1, 0, 1]]);
        assert!(!res[[1, 1, 0]]);
        assert!(res[[1, 1, 1]]);
    }
}
