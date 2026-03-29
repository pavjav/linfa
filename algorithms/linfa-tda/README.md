# Topological Data Analysis

`linfa-tda` provides pure Rust implementations of Topological Data Analysis algorithms.

## The big picture

`linfa-tda` is a crate in the [`linfa`](https://crates.io/crates/linfa) ecosystem, an effort to create a toolkit for classical Machine Learning implemented in pure Rust, akin to Python's `scikit-learn`.

You can find a roadmap (and a selection of good first issues)
[here](https://github.com/rust-ml/linfa/issues) - contributors are more than welcome!

## Current state

`linfa-tda` currently provides implementation of the following algorithms:

- Interval - A cubical covering algorithm with adjustable overlap fraction/gain. Used predominantly in MAPPER.
- MAPPER - The MAPPER Algorithm uses a clustering algorithm within [`linfa-clustering`](https://docs.rs/linfa-clustering) implementing the `ClusterAlgo` trait.

Implementation choices, algorithmic details and a tutorial can be found at
[`linfa-tda`](https://docs.rs/linfa-tda).

## MAPPER Algorithm

The MAPPER Algorithm works on a dataset $(X,y)$, where $X$ is a set of points and $y$ is a "lens" function of that set, and some clustering algorithm. This lens set is typically one-dimensional and assumed to be some function of $X$. We first construct a cubical cover of $y$, with some overlap fraction / gain specified, $g$. This is the degree to which the intervals overlap. We can take this gain to be $0.0$ to instead make this a disjointed cover. We also specify the number of intervals to be used in the cover, $n_I$. If y is higher-dimensional, this produces a cover of ${n_I}^{dim(y)}$ cubes. There is nothing stopping us to take $y=X$, as well.

The MAPPER outputs a graph, whose nodes are clusters of points in $X$, restricted to an element of the cover. Two nodes are connected when the clusters are considered "adjacent", i.e. there is a common point between them. The following dataset $X=(x_1,x_2)$ shows sets of points that are close together:

![Lens Input Dataset](doc/images/z_lens_input_xy.svg)

However, the $y$ lens values are far apart as seen in this $(x_1,y)$ graph:

![Lens Input Dataset y values](doc/images/z_lens_input_xz.svg)

By applying the MAPPER Algorithm, with a 2 interval cover and using DBSCAN (min_points=2, tolerance=0.5), we obtain a graph with two nodes with no edge between them. Below the circles represent centroids of the clusters.

![Lens Output Dataset](doc/images/z_lens_mapper_xy.svg)

In the above case, the $y$ values are far enough apart that there is no edge created between the two nodes.

Below, we take $X=(x_1,x_2)$:

![Overlap Cluster Input](doc/images/overlapping_clusters_connected_input.svg)

And then with $y=X$ and two intervals, a gain of $0.3$, and DBSCAN (min_points=2, tolerance=0.5), we obtain a graph with two nodes and one edge connecting the two:

![Overlap Cluster Output](doc/images/overlapping_clusters_connected.svg)

Basically, MAPPER is a means of teasing out topological relationships of a dataset via some observations about the dataset. We tune the hyperparameters to refine the image and selectively ignore the notion of closeness via these observations.

Below is a dataset of concentric circles, where the observations are distances from the origins (radius). Despite setting DBSCAN's tolerance to $1.2$, the MAPPER will still put them in their own disjoint clusters:

![Concentric Circle Output](doc/images/concentric_circles_mapper.svg)

Here the centroids are overlapping as these are concentric circles, the important observation is the labeling of the data points. The MAPPER Graph produced consists of two nodes with no edge between them.

### Optimization of regular datasets

#### Theory

Let's assume that the dataset $X\subset \mathbb{R}^D$ consisting of points $X_1,\dots,X_n$ are sampled from a distribution $\mathbb{P}$, whose support is a smooth, compact submanifold (of finite diameter) of $\mathbb{R}^D$. We say that $\mathbb{P}$ is $(a,b)$ standard if there are constants $a>0$ and $b\geq D$ such that:

$$\mathbb{P}(B(x,t))\geq \min(1, at^b)$$

for any Euclidean ball $B(x,t)$ centered on $x$ with radius $t$. A lens function $f:\mathbf{supp(\mathbb{P})}\to\mathbb{R}$ is said to be *Morse* if all of its critical points are non-degenerate. That is, the Hessian of $f$ at any point where its derivative vanishes is non-singular. If our observations $Y\subset \mathbb{R}$, consisting of points $y_1,\dots,y_n$ are obtained from $f$, i.e. $Y=f(X)$, then we can compute optimal tolerance and subinterval hyperparameters $\delta_n,r_n$ for a MAPPER $M(\delta_n,r_n,g)$, with gain $g\in(\frac{1}{3},\frac{1}{2})$ as:

$$\delta_n = 8\bigg(\frac{2\log(n)}{an}\bigg)^{1/b}, r_n = \frac{V_n(\delta_n)^+}{g},$$

$$V_n(\delta_n)^+ = V_n(\delta_n) + \epsilon$$

with $V_n(\delta_n) = \sup\{ |f(x)-f(x')|~:~||x-x'||\leq \delta_n, ~ x,x' \in X \}$. Here $\epsilon > 0$ acts as a buffer, a clip value for when the maximum lens space distance is too small.

The *Reeb Graph* $R_f(\mathcal{X})$ of a continuous function $f:\mathcal{X}\to\mathbb{R}$ is the quotient space $\mathcal{X}/\sim_f$, where the relation $\sim_f$ is defined on any two points that belong in the same connected component of a pre-image of a point in $f$'s range. The MAPPER Graph can be thought of as an approximation of $R_f(\mathcal{X}).$ As $n\to\infty$, we obtain a limiting upper bound for the bottleneck distance between the MAPPER Graph and the Reeb Graph, as detailed in this paper \[1\].

Here is a lemniscate whose MAPPER Graph was produced with optimal parameters, and whose lens function is its $x$-axis coordinate:

![Lemniscate MAPPER](doc/images/lemniscate_mapper.svg)

#### The Optimization Algorithm

To estimate the $a,b$ values, we set

$$b_n = \frac{\log(n)}{\log(D_n(X)/d_n(X))}$$

where $D_n(X)=\sup\{||x-x'||~:~x\neq x'\}$ and $d_n(X)=\inf\{||x-x'||~:~x\neq x'\}$ are the largest and smallest pairwise distances between samples. We then obtain $a_n$ as

$$a_n = \frac{1}{n}d_n(X)^{-b_n}.$$

In the algorithm, we only consider minimum distances larger than the $\epsilon$ threshold. We then compute $\delta_n$ and $r_n$ as detailed above. The clustering algorithm's parameters are updated with $\delta_n$ as its tolerance, and the interval class's number of sub intervals will be updated with $\hat{r}_n = \left\lceil r_n \right\rceil$. If no pairs satisfy $||x-x'||\leq \delta_n$, we fall back to

$$V_n(\delta_n) = \sup\{|f(x)-f(x')|~:~x,x' \in X\}.$$

Other stability measures include ignoring pairwise distances for $d_n(X)$ that are below the $\epsilon$ threshold. The default value for $\epsilon$ is $10^{-7}$.

### Usage

Principal Component Analysis is a common choice of lens when trying to understand a dataset. This produces a powerful unsupervised learning method that is topologically informed. Below is a code snippet that uses PCA-1 as a lens on the iris dataset, and uses the optimal MAPPER params:

```rust
use linfa::prelude::*;
use linfa_tda::mapper::Mapper;
use linfa_clustering::Dbscan;
use linfa_reduction::Pca;
use ndarray::Array2;
let dataset = linfa_datasets::iris();
let records = dataset.records().to_owned();
let pca = Pca::params(1).fit(&dataset).unwrap();
//set any tolerance, .optimal_params() will update it
let dbscan = Dbscan::params(2).tolerance(0.5);
let lens: Array2<f64> = pca.predict(records.view()).records().to_owned();
// use default gain of 0.3 for Mapper object
let params = Mapper::params(1, dbscan)
    .optimal_params(&records, &lens)
    .unwrap()
    .check_unwrap();
let graph = params.transform_with_lens(&records, &lens);

```

Projecting on the first principal component, we obtain a clustering that separates setosa from the other two samples. The axes in the below plot are the first two feature axes of the iris dataset:

![Iris](doc/images/iris_pca_mapper.svg)

### Supported Cluster Algorithms

Currently, this package only supports DBSCAN within `linfa-clustering`, but any clustering algorithm (Params, not ValidParams) that implements the following trait can be passed:

```rust
pub trait ClusterAlgo<F: Float>: Clone + Send + Sync {
    fn cluster(&self, x: ArrayView2<F>) -> Array1<Option<usize>>;
    fn with_tolerance(self, tolerance: F) -> Self;
}
```

This is implemented for `DbscanParams` and not `DbscanValidParams` because we need to adjust the tolerance/distance in order to use the `.optimal_params()` method.

## References

[1] Mathieu Carrière, Bertrand Michel, Steve Oudot; 19(12):1−39, 2018. [Statistical Analysis and Parameter Selection for Mapper](https://jmlr.org/papers/v19/17-291.html)

## License

Dual-licensed to be compatible with the Rust project.

Licensed under the Apache License, Version 2.0 ([Apache-2.0](http://www.apache.org/licenses/LICENSE-2.0)) or the MIT license ([MIT](http://opensource.org/licenses/MIT)), at your option. This file may not be copied, modified, or distributed except according to those terms.
