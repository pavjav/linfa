use linfa::{param_guard::TransformGuard, prelude::*, Float};
#[cfg(feature = "serde")]
use serde_crate::{Deserialize, Serialize};
use thiserror::Error;

#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(crate = "serde_crate")
)]
#[derive(Debug, Clone, PartialEq)]
/// The set of hyperparameters that can be specified for the execution of
/// the [Interval algorithm](crate::interval).
pub struct IntervalValidParams<F: Float> {
    /// Number of sub intervals to use (must be 1 or greater)
    pub(crate) num_sub_intervals: usize,

    /// Number of parallel threads in algorithm (must be 1 or greater)
    pub(crate) num_parallel_threads: usize,

    /// Overlap fraction / gain (must be >=0, recommended less than 1, default: 0.3)
    pub(crate) gain: F,
}

#[derive(Debug, Clone, PartialEq)]
/// Helper struct for building a set of [Interval hyperparameters](IntervalParams)
///
pub struct IntervalParams<F: Float>(IntervalValidParams<F>);

#[derive(Error, Debug)]
pub enum IntervalParamsError {
    /// Error for negative gain
    #[error("gain must be greater than or equal to 0")]
    Gain,

    /// Error for non-positive sub interval count
    #[error("number of sub intervals must be 1 or greater")]
    SubIntervals,

    /// Error for non-positive thread count
    #[error("number of parallel threads must be 1 or greater")]
    ParallelThreads,
}

impl<F: Float> IntervalParams<F> {
    /// Initialize new IntervalValidParams object
    pub(crate) fn new(num_sub_intervals: usize) -> Self {
        Self(IntervalValidParams {
            num_sub_intervals,
            num_parallel_threads: 4,
            gain: F::cast(0.3),
        })
    }

    /// Set the gain (default: 0.3)
    pub fn gain(mut self, gain: F) -> Self {
        self.0.gain = gain;
        self
    }

    /// Set the number of sub intervals
    pub fn num_sub_intervals(mut self, num_sub_intervals: usize) -> Self {
        self.0.num_sub_intervals = num_sub_intervals;
        self
    }

    /// Set the number of parallel threads (default: 4)
    pub fn num_parallel_threads(mut self, num_parallel_threads: usize) -> Self {
        self.0.num_parallel_threads = num_parallel_threads;
        self
    }
}

impl<F: Float> IntervalValidParams<F> {
    /// Set the gain (default: 0.3)
    pub fn gain(mut self, gain: F) -> Self {
        self.gain = gain;
        self
    }

    /// Set the number of sub intervals
    pub fn num_sub_intervals(mut self, num_sub_intervals: usize) -> Self {
        self.num_sub_intervals = num_sub_intervals;
        self
    }

    /// Set the number of parallel threads (default: 4)
    pub fn num_parallel_threads(mut self, num_parallel_threads: usize) -> Self {
        self.num_parallel_threads = num_parallel_threads;
        self
    }
}

impl<F: Float> ParamGuard for IntervalParams<F> {
    type Checked = IntervalValidParams<F>;
    type Error = IntervalParamsError;

    fn check_ref(&self) -> Result<&Self::Checked, Self::Error> {
        if self.0.gain < Float::cast(0.0) {
            Err(IntervalParamsError::Gain)
        } else if self.0.num_parallel_threads < 1usize {
            Err(IntervalParamsError::ParallelThreads)
        } else if self.0.num_sub_intervals < 1usize {
            Err(IntervalParamsError::SubIntervals)
        } else {
            Ok(&self.0)
        }
    }

    fn check(self) -> Result<Self::Checked, Self::Error> {
        self.check_ref()?;
        Ok(self.0)
    }
}
impl<F: Float> TransformGuard for IntervalParams<F> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotraits() {
        fn has_autotraits<T: Send + Sync + Sized + Unpin>() {}
        has_autotraits::<IntervalParamsError>();
        has_autotraits::<IntervalParams<f64>>();
        has_autotraits::<IntervalValidParams<f64>>();
    }

    #[test]
    fn gain_must_be_non_negative() {
        let res = IntervalParams::new(2).gain(-0.3).check();
        assert!(matches!(res, Err(IntervalParamsError::Gain)));
    }
    #[test]
    fn subintervals_must_be_nonzero() {
        let res = IntervalParams::new(0)
            .gain(0.3)
            .num_parallel_threads(4)
            .check();
        assert!(matches!(res, Err(IntervalParamsError::SubIntervals)));
    }
    #[test]
    fn parallel_threads_must_be_nonzero() {
        let res = IntervalParams::new(2)
            .gain(0.3)
            .num_parallel_threads(0)
            .check();
        assert!(matches!(res, Err(IntervalParamsError::ParallelThreads)));
    }
}
