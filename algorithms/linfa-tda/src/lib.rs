//! `linfa-tda` provides pure Rust implementations of Topological Data Analysis (TDA) algorithms
//!
//!
//! _Documentation_: [latest](https://docs.rs/linfa-tda).
//!
//! ## The big picture
//!
//! `linfa-tda` is a crate in the [`linfa`](https://crates.io/crates/linfa) ecosystem,
//! a wider effort to bootstrap a toolkit for classical Machine Learning implemented in pure Rust,
//! akin in spirit to Python's `scikit-learn`.
//!
//! ## Current state
//!
//! `linfa-tda` implements the following:
//! * [Interval](Interval) - Partitions a data range into overlapping bins to create a cubical cover
//! * [Mapper](Mapper) - Implements the MAPPER Algorithm, uses the cover and a clustering to create a graph representation of the data
//!

pub mod interval;
pub mod mapper;

pub use interval::*;
pub use mapper::*;
