use std::collections::HashSet;

use linfa::{traits::Transformer, Float, ParamGuard};
use ndarray::{ArrayBase, Axis, Data, Ix2};
use num_traits::float::TotalOrder;
use rayon::prelude::*;

use crate::interval::Interval;

use super::cluster::ClusterAlgo;
use super::hyperparams::{MapperParams, MapperValidParams};

/// The topological graph produced by the [Mapper algorithm](Mapper).
///
/// Each node corresponds to a cluster found within one patch of the cover.
/// An edge connects two nodes when they share at least one data point, indicating
/// that the two clusters are topologically adjacent.
/// 
/// Attributes:
/// * nodes: `Vec<Vec<usize>>` - `nodes[i]` is the list of original row indices (into the input array) belonging to node `i`.
/// * edges: `Vec<(usize,usize)>` - Undirected edges stored as `(node_i, node_j)` pairs with `node_i < node_j`.
#[derive(Debug, Clone)]
pub struct MapperGraph {
    /// `nodes[i]` is the list of original row indices (into the input array) belonging to node `i`.
    pub nodes: Vec<Vec<usize>>,
    /// Undirected edges stored as `(node_i, node_j)` pairs with `node_i < node_j`.
    pub edges: Vec<(usize, usize)>,
}

impl MapperGraph {
    /// Number of nodes in the graph.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of edges in the graph.
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }
}

/// # Mapper algorithm for Topological Data Analysis.
///
/// Mapper produces a graph that summarises the topology of a dataset:
///
/// 1. **Cover** — the feature space is divided into overlapping interval bins
///    (one set of `num_intervals` bins per feature dimension, with fractional
///    overlap controlled by `gain` (default `0.3`)).
/// 2. **Cluster** — for each combination of bins, the subset of data points that
///    fall in all those bins simultaneously is clustered with the provided algorithm. Passed
///    as `cluster_algo` to the MAPPER struct.
/// 3. **Graph** — each (bin-combo, cluster) pair becomes a node; two nodes are
///    connected by an edge when they share at least one data point.
///
/// ## Example (Basic)
/// 
/// Initialize the [`MapperParams`] object with Mapper::params(num_intervals, cluster_algo).
/// 
/// `num_sub_intervals` is the number of subdivisions to use in the Interval class.
/// `cluster_algo` must implement the [`ClusterAlgo`] trait.
/// 
/// Afterwards, the gain can be updated with `mapper_params.gain(0.2)`. To validate the parameters and return a [`MapperValidParams`], use the `.check_unwrap()` method.
/// 
/// This object implements [`Transformer`] and allows us to use the `.transform()` and `.transform_with_lens()` methods.
/// 
/// Altogether:
/// * `mapper_params.check_unwrap().transform(&x)` - for an Array2 x, or
/// * `mapper_params.check_unwrap().transform_with_lens(&x,&y)`for Array2 x and y
/// 
/// to return a [`MapperGraph`] object.
///
/// ```rust
/// use linfa::prelude::*;
/// use linfa_tda::mapper::Mapper;
/// use linfa_clustering::Dbscan;
/// use ndarray::array;
///
/// let data = array![
///     [1.0_f64, 0.0], [1.1, 0.0], [1.2, 0.0],
///     [5.0, 0.0], [5.1, 0.0], [5.2, 0.0],
/// ];
/// 
/// let graph = Mapper::params(3, Dbscan::params(2).tolerance(0.5))
///     .gain(0.2)
///     .check_unwrap()
///     .transform(&data);
///
/// assert!(graph.n_nodes() >= 2);
/// ```
///
/// ## Example (With Lens / Optimization)
/// Lenses are feature axes that we can use in MAPPER to extract topological data
/// relative to some observation of the data. Below we use a lens obtain from a PCA-1 projection,
/// and use an optimization algorithm to tune DBSCAN's tolerance and Interval's
/// 
/// After `params = Mapper::params(num_intervals,cluster_algo)` is initialized,
/// `params.optimal_params(&x,&y)` returns a Result. This ensures nothing went wrong in the optimization method.
/// To obtain the [`MapperGraph`],
/// we write:
/// ```rust ignore
/// let graph = Mapper::params(1,dbscan)
///     .optimal_params(&x,&y)
///     .unwrap()
///     .check_unwrap()
///     .transform_with_lens(&x,&y)
/// ```
/// 
/// A complete example using the iris dataset below:
/// 
/// ```rust
/// use linfa::prelude::*;
/// use linfa_tda::mapper::Mapper;
/// use linfa_clustering::Dbscan;
/// use linfa_reduction::Pca;
/// use ndarray::Array2;
///
/// let dataset = linfa_datasets::iris();
/// let records = dataset.records().to_owned();
///
/// let pca = Pca::params(1).fit(&dataset).unwrap();
/// //set any tolerance or resolution, .optimal_params() will update it
/// let dbscan = Dbscan::params(2).tolerance(0.5);
/// let lens: Array2<f64> = pca.predict(records.view()).records().to_owned();
///
/// // use default gain of 0.3 for Mapper object
/// let params = Mapper::params(1, dbscan)
///     .optimal_params(&records, &lens)
///     .unwrap()
///     .check_unwrap();
/// let graph = params.transform_with_lens(&records, &lens);
///```
/// 
pub struct Mapper;

impl Mapper {
    /// Configure a Mapper run.
    ///
    /// # Arguments
    /// - `num_intervals` — number of cover intervals per feature dimension
    /// - `cluster_algo` — a validated clustering algorithm (e.g. `Dbscan::params(2).tolerance(0.5).check_unwrap()`)
    pub fn params<F: Float, C: ClusterAlgo<F>>(
        num_intervals: usize,
        cluster_algo: C,
    ) -> MapperParams<F, C> {
        MapperParams::new(num_intervals, cluster_algo)
    }
}

impl<F, C> MapperValidParams<F, C>
where
    F: Float + TotalOrder + Sync,
    C: ClusterAlgo<F>,
{
    /// Run the Mapper pipeline using separate arrays for the cover and for clustering.
    ///
    /// * `x` — the array used for clustering within each cover patch.  Both arrays must
    ///   have the same number of rows.
    ///
    /// * `lens` — the array whose feature axes define the cover (e.g. a single column
    ///   extracted with `data.column(2).insert_axis(Axis(1))`).
    ///
    ///
    /// When both arrays are the same this is identical to [`Transformer::transform`].
    pub fn transform_with_lens<D1, D2>(
        &self,
        x: &ArrayBase<D1, Ix2>,
        lens: &ArrayBase<D2, Ix2>,
    ) -> MapperGraph
    where
        D1: Data<Elem = F> + Sync,
        D2: Data<Elem = F> + Sync,
    {
        assert_eq!(
            lens.nrows(),
            x.nrows(),
            "lens and data must have the same number of rows"
        );

        let n_samples = x.nrows();
        let n_lens_features = lens.ncols();
        let n_intervals = self.num_intervals;

        // Step 1: build the interval cover mask over the lens — shape [n_samples, n_lens_features, n_intervals]
        let mask = Interval::params(n_intervals)
            .gain(self.gain)
            .check_unwrap()
            .transform(lens);

        // Step 2: cluster each bin-combination patch in parallel
        let n_combos = n_intervals.pow(n_lens_features as u32);

        let nodes: Vec<Vec<usize>> = (0..n_combos)
            .into_par_iter()
            .flat_map(|combo_idx| {
                // Decode which bin each lens feature maps to for this combo
                let mut bins = vec![0usize; n_lens_features];
                let mut tmp = combo_idx;
                for j in 0..n_lens_features {
                    bins[j] = tmp % n_intervals;
                    tmp /= n_intervals;
                }

                // Collect row indices of every point that falls in all lens bins simultaneously
                let patch: Vec<usize> = (0..n_samples)
                    .filter(|&i| bins.iter().enumerate().all(|(j, &k)| mask[[i, j, k]]))
                    .collect();

                if patch.is_empty() {
                    return vec![];
                }

                // Cluster the patch using the original (full) data
                let submatrix = x.select(Axis(0), &patch);
                let labels = self.cluster_algo.cluster(submatrix.view());

                let n_clusters = labels
                    .iter()
                    .filter_map(|l| *l)
                    .max()
                    .map(|m| m + 1)
                    .unwrap_or(0);

                (0..n_clusters)
                    .filter_map(|cluster_id| {
                        let node_points: Vec<usize> = patch
                            .iter()
                            .enumerate()
                            .filter(|(local_i, _)| labels[*local_i] == Some(cluster_id))
                            .map(|(_, &orig_i)| orig_i)
                            .collect();
                        if node_points.is_empty() {
                            None
                        } else {
                            Some(node_points)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        // Step 3: add an edge between every pair of nodes that share a data point (parallel)
        let edges: Vec<(usize, usize)> = (0..nodes.len())
            .into_par_iter()
            .flat_map(|i| {
                let set_i: HashSet<usize> = nodes[i].iter().copied().collect();
                ((i + 1)..nodes.len())
                    .filter(|&j| nodes[j].iter().any(|p| set_i.contains(p)))
                    .map(|j| (i, j))
                    .collect::<Vec<_>>()
            })
            .collect();

        MapperGraph { nodes, edges }
    }
}

impl<F, D, C> Transformer<&ArrayBase<D, Ix2>, MapperGraph> for MapperValidParams<F, C>
where
    F: Float + TotalOrder + Sync,
    D: Data<Elem = F> + Sync,
    C: ClusterAlgo<F>,
{
    fn transform(&self, x: &ArrayBase<D, Ix2>) -> MapperGraph {
        self.transform_with_lens(x, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use linfa_clustering::Dbscan;
    use ndarray::{array, Array2};
    use std::collections::HashSet;

    fn dbscan(min_points: usize, tolerance: f64) -> impl ClusterAlgo<f64> {
        Dbscan::params(min_points).tolerance(tolerance)
    }

    /// Saves a PNG visualisation of a `MapperGraph` to `path`.
    ///
    /// * Data points are plotted as dots, each coloured by the first node they belong to.
    ///   Noise points (belonging to no node) are drawn in grey.
    /// * Edges are drawn as lines between the centroids of the connected nodes.
    ///
    /// For 1-D datasets the single feature is used as the x-axis and the point index
    /// (normalised to [0, 1]) is used as the y-axis so the plot is still readable.
    /// Saves a plain scatter-plot of `data` to `path` (SVG).
    ///
    /// All points are drawn in the same colour so the raw input can be compared
    /// with the Mapper graph output.  1-D datasets are handled the same way as
    /// in `save_mapper_image`.
    fn save_dataset_image(data: &Array2<f64>, path: &str) {
        use plotters::prelude::*;

        if let Some(parent) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(parent).unwrap();
        }

        let n_samples = data.nrows();
        let is_1d = data.ncols() < 2;

        let xs: Vec<f64> = (0..n_samples).map(|i| data[[i, 0]]).collect();
        let ys: Vec<f64> = if is_1d {
            (0..n_samples)
                .map(|i| i as f64 / n_samples.max(1) as f64)
                .collect()
        } else {
            (0..n_samples).map(|i| data[[i, 1]]).collect()
        };
        let x_min = xs.iter().cloned().fold(f64::INFINITY, f64::min);
        let x_max = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let y_min = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        let y_max = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let margin = (x_max - x_min).max(y_max - y_min) * 0.15 + 1e-6;

        let root = SVGBackend::new(path, (800, 600)).into_drawing_area();
        root.fill(&WHITE).unwrap();

        let mut chart = ChartBuilder::on(&root)
            .margin(20)
            .x_label_area_size(30)
            .y_label_area_size(40)
            .build_cartesian_2d(
                (x_min - margin)..(x_max + margin),
                (y_min - margin)..(y_max + margin),
            )
            .unwrap();

        chart.configure_mesh().draw().unwrap();

        chart
            .draw_series(
                (0..n_samples)
                    .map(|i| Circle::new((xs[i], ys[i]), 5, RGBColor(38, 139, 210).filled())),
            )
            .unwrap();

        root.present().unwrap();
    }

    fn save_mapper_image(graph: &MapperGraph, data: &Array2<f64>, path: &str) {
        use plotters::prelude::*;

        // Create output directory if needed
        if let Some(parent) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(parent).unwrap();
        }

        let n_samples = data.nrows();
        let is_1d = data.ncols() < 2;

        // Axis ranges with a small margin
        let xs: Vec<f64> = (0..n_samples).map(|i| data[[i, 0]]).collect();
        let ys: Vec<f64> = if is_1d {
            (0..n_samples)
                .map(|i| i as f64 / n_samples.max(1) as f64)
                .collect()
        } else {
            (0..n_samples).map(|i| data[[i, 1]]).collect()
        };
        let x_min = xs.iter().cloned().fold(f64::INFINITY, f64::min);
        let x_max = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let y_min = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        let y_max = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let margin = (x_max - x_min).max(y_max - y_min) * 0.15 + 1e-6;

        // Assign each data point its first node colour index (usize::MAX = noise)
        let n_nodes = graph.n_nodes();
        let mut point_node = vec![usize::MAX; n_samples];
        for (node_id, node_pts) in graph.nodes.iter().enumerate() {
            for &pt in node_pts {
                if point_node[pt] == usize::MAX {
                    point_node[pt] = node_id;
                }
            }
        }

        // Node centroids (needed for drawing edges)
        let centroids: Vec<(f64, f64)> = graph
            .nodes
            .iter()
            .map(|pts| {
                let cx = pts.iter().map(|&i| xs[i]).sum::<f64>() / pts.len() as f64;
                let cy = pts.iter().map(|&i| ys[i]).sum::<f64>() / pts.len() as f64;
                (cx, cy)
            })
            .collect();

        // A small palette of distinct colours (cycles if there are more nodes)
        const PALETTE: &[(u8, u8, u8)] = &[
            (220, 50, 47),
            (38, 139, 210),
            (133, 153, 0),
            (211, 54, 130),
            (42, 161, 152),
            (181, 137, 0),
            (108, 113, 196),
            (203, 75, 22),
        ];

        let root = SVGBackend::new(path, (800, 600)).into_drawing_area();
        root.fill(&WHITE).unwrap();

        let mut chart = ChartBuilder::on(&root)
            .margin(20)
            .x_label_area_size(30)
            .y_label_area_size(40)
            .build_cartesian_2d(
                (x_min - margin)..(x_max + margin),
                (y_min - margin)..(y_max + margin),
            )
            .unwrap();

        chart.configure_mesh().draw().unwrap();

        // Draw edges between node centroids
        for &(i, j) in &graph.edges {
            let (x0, y0) = centroids[i];
            let (x1, y1) = centroids[j];
            chart
                .draw_series(LineSeries::new(vec![(x0, y0), (x1, y1)], &BLACK.mix(0.4)))
                .unwrap();
        }

        // Draw each node's points as a labelled series so they appear in the legend
        for node_id in 0..n_nodes {
            let (r, g, b) = PALETTE[node_id % PALETTE.len()];
            let color = RGBColor(r, g, b);
            let pts: Vec<(f64, f64)> = graph.nodes[node_id]
                .iter()
                .map(|&i| (xs[i], ys[i]))
                .collect();
            chart
                .draw_series(
                    pts.iter()
                        .map(|&(x, y)| Circle::new((x, y), 5, color.filled())),
                )
                .unwrap()
                .label(format!("Node {node_id}"))
                .legend(move |(x, y)| Circle::new((x, y), 5, color.filled()));
        }

        // Noise points (no legend entry)
        let noise_pts: Vec<(f64, f64)> = (0..n_samples)
            .filter(|&i| point_node[i] == usize::MAX)
            .map(|i| (xs[i], ys[i]))
            .collect();
        if !noise_pts.is_empty() {
            chart
                .draw_series(
                    noise_pts
                        .iter()
                        .map(|&(x, y)| Circle::new((x, y), 5, RGBColor(150, 150, 150).filled())),
                )
                .unwrap()
                .label("Noise")
                .legend(|(x, y)| Circle::new((x, y), 5, RGBColor(150, 150, 150).filled()));
        }

        // Draw node centroids as larger outlined circles
        for (node_id, &(cx, cy)) in centroids.iter().enumerate() {
            let (r, g, b) = PALETTE[node_id % PALETTE.len()];
            chart
                .draw_series(std::iter::once(Circle::new(
                    (cx, cy),
                    10,
                    RGBColor(r, g, b).stroke_width(2),
                )))
                .unwrap();
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .border_style(BLACK)
            .draw()
            .unwrap();

        root.present().unwrap();
    }

    /// Two well-separated clusters should produce two disconnected components in the graph.
    #[test]
    fn two_separated_clusters() {
        let data = array![
            [0.0_f64, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [10.0, 10.0],
            [10.1, 10.0],
            [10.0, 10.1],
            [10.1, 10.1],
        ];

        let graph = Mapper::params(3, dbscan(2, 0.5))
            .gain(0.1)
            .check_unwrap()
            .transform(&data);

        assert!(graph.n_nodes() >= 2);

        let left: HashSet<usize> = (0..4).collect();
        let right: HashSet<usize> = (4..8).collect();

        for (i, j) in &graph.edges {
            let i_left = graph.nodes[*i].iter().any(|p| left.contains(p));
            let j_left = graph.nodes[*j].iter().any(|p| left.contains(p));
            assert_eq!(i_left, j_left, "edge ({i},{j}) crosses cluster boundary");
        }

        let has_left = graph
            .nodes
            .iter()
            .any(|n| n.iter().any(|p| left.contains(p)));
        let has_right = graph
            .nodes
            .iter()
            .any(|n| n.iter().any(|p| right.contains(p)));
        assert!(has_left && has_right);

        let data = data.into_owned();
        save_dataset_image(&data, "target/test_images/two_separated_clusters_input.svg");
        save_mapper_image(
            &graph,
            &data,
            "target/test_images/two_separated_clusters.svg",
        );
    }

    /// Adjacent cover intervals that overlap should produce connected nodes.
    ///
    /// With 2 intervals on [0, 1] and gain=0.3 the overlap region is [0.35, 0.65].
    /// Points 0.4–0.6 fall in both patches; DBSCAN clusters each patch into one
    /// cluster, and those clusters share the overlap points, producing an edge.
    #[test]
    fn overlapping_clusters_connected() {
        let data = array![
            [0.0_f64],
            [0.1],
            [0.2],
            [0.3], // interval 0 only
            [0.4],
            [0.5],
            [0.6], // both intervals (overlap region)
            [0.7],
            [0.8],
            [0.9],
            [1.0], // interval 1 only
        ];

        let graph = Mapper::params(2, dbscan(2, 0.5))
            .gain(0.3)
            .check_unwrap()
            .transform(&data);

        assert!(graph.n_nodes() >= 2);
        assert!(
            graph.n_edges() >= 1,
            "expected at least one edge connecting overlapping clusters, got none"
        );

        let data = data.into_owned();
        save_dataset_image(
            &data,
            "target/test_images/overlapping_clusters_connected_input.svg",
        );
        save_mapper_image(
            &graph,
            &data,
            "target/test_images/overlapping_clusters_connected.svg",
        );
    }

    /// A single tight cluster should yield at least one node.
    #[test]
    fn single_cluster() {
        let data = array![[0.0_f64], [0.1], [0.2], [0.3], [0.4]];

        let graph = Mapper::params(2, dbscan(2, 0.5))
            .gain(0.3)
            .check_unwrap()
            .transform(&data);

        assert!(graph.n_nodes() >= 1);

        // All nodes must be reachable from node 0 (the graph is one connected component).
        let n = graph.n_nodes();
        let mut visited = vec![false; n];
        let mut stack = vec![0usize];
        visited[0] = true;
        while let Some(node) = stack.pop() {
            for &(i, j) in &graph.edges {
                let neighbour = if i == node {
                    Some(j)
                } else if j == node {
                    Some(i)
                } else {
                    None
                };
                if let Some(nb) = neighbour {
                    if !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        assert!(
            visited.iter().all(|&v| v),
            "graph is not fully connected — found {} isolated node(s)",
            visited.iter().filter(|&&v| !v).count()
        );

        let data = data.into_owned();
        save_dataset_image(&data, "target/test_images/single_cluster_input.svg");
        save_mapper_image(&graph, &data, "target/test_images/single_cluster.svg");
    }

    /// Points that are close in (x,y) but sit on two separate z-planes should end up
    /// in distinct Mapper nodes when z is used as the lens.
    ///
    /// Dataset: two groups close in (x,y) but on separate z-planes (z=0 and z=1).
    /// The z-gap (1.0) is comparable to the xy spread (~0.35) yet still large enough
    /// for DBSCAN (tolerance=0.5) to keep the groups apart.  The lens (z only) puts
    /// each group in its own cover patch, producing two disconnected nodes.
    #[test]
    fn z_lens_separates_xy_neighbours() {
        // Group A is a row along y=0.0; group B is a parallel row along y=0.1,
        // shifted slightly in x.  All 8 points have a unique x value so the xz
        // projection shows all 8 dots.
        let data = array![
            // Group A — z = 0.0
            [0.0_f64, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            // Group B — z = 1.0, close in xy but separated in z
            [0.05_f64, 0.1, 1.0],
            [0.15, 0.1, 1.0],
            [0.25, 0.1, 1.0],
            [0.35, 0.1, 1.0],
        ];

        // Lens: only the z column (column 2)
        let lens = data.column(2).insert_axis(Axis(1)).to_owned();

        let params = Mapper::params(2, dbscan(2, 0.5)).gain(0.1).check_unwrap();
        let graph = params.transform_with_lens(&data, &lens);

        // The two z-planes must produce at least two nodes.
        assert!(
            graph.n_nodes() >= 2,
            "expected at least 2 nodes, got {}",
            graph.n_nodes()
        );

        let group_a: HashSet<usize> = (0..4).collect();
        let group_b: HashSet<usize> = (4..8).collect();

        // No edge should cross the z boundary.
        for &(i, j) in &graph.edges {
            let i_in_a = graph.nodes[i].iter().any(|p| group_a.contains(p));
            let j_in_a = graph.nodes[j].iter().any(|p| group_a.contains(p));
            assert_eq!(
                i_in_a, j_in_a,
                "edge ({i},{j}) crosses z-plane boundary — lens failed to separate groups"
            );
        }

        // Both groups must be represented.
        let has_a = graph
            .nodes
            .iter()
            .any(|n| n.iter().any(|p| group_a.contains(p)));
        let has_b = graph
            .nodes
            .iter()
            .any(|n| n.iter().any(|p| group_b.contains(p)));
        assert!(has_a && has_b);

        // Visualise: (x,y) view shows that the two groups are spatially identical;
        // (x,z) view reveals the z-separation the lens exploits.
        let xy = data.slice(ndarray::s![.., 0..2]).to_owned();
        let xz = ndarray::stack(Axis(1), &[data.column(0), data.column(2)]).unwrap();

        save_dataset_image(&xy, "target/test_images/z_lens_input_xy.svg");
        save_dataset_image(&xz, "target/test_images/z_lens_input_xz.svg");
        save_mapper_image(&graph, &xy, "target/test_images/z_lens_mapper_xy.svg");
        save_mapper_image(&graph, &xz, "target/test_images/z_lens_mapper_xz.svg");
    }

    /// Checking calculation of (a, b) - optimal parameters using self.optimal_params()
    ///
    /// Dataset: 10 closely-packed points near 0 and one far outlier at 1.0 (1-D).
    ///
    /// n=11, min_dist=0.001, max_dist=1.0
    /// b = ln(11)/ln(1000) ≈ 0.347
    /// a = 1.0  (exact: min_dist^(-b) = 1000^(ln(11)/ln(1000)) = 11)
    /// d = 8*(2*ln(11)/11)^(1/b) ≈ 0.732
    ///
    /// within_d = pairs with data distance ≤ d = pairs among the 10 close points only.
    /// Their max lens distance = 0.009 (points 0.0 and 0.009).
    /// v = 0.009 + eps, num_intervals = ceil(0.009 / 0.3) = 1
    #[test]
    fn optimal_params() {
        let mut vals: Vec<f64> = (0..10).map(|i| i as f64 * 0.001).collect();
        vals.push(1.0);
        let data = Array2::from_shape_vec((11, 1), vals).unwrap();

        let params = Mapper::params(1, dbscan(2, 0.5)).optimal_params(&data, &data);

        let valid = params.unwrap().check_unwrap();
        assert_eq!(valid.num_intervals, 1);
    }

    /// Iris dataset with PCA lens.
    ///
    /// The iris dataset has 4 features and 3 classes. PC1 is known to cleanly
    /// separate setosa (samples 0-49) from versicolor and virginica (50-149).
    /// Using PC1 as the lens, Mapper should produce nodes covering setosa that
    /// are disconnected from nodes covering the other two species.
    #[test]
    fn iris_pca_lens() {
        use linfa::traits::{Fit, Predict};
        use linfa_reduction::Pca;

        let dataset = linfa_datasets::iris();
        let records = dataset.records().to_owned();

        let pca = Pca::params(1).fit(&dataset).unwrap();
        let lens: Array2<f64> = pca.predict(records.view()).records().to_owned();

        let params = Mapper::params(1, dbscan(2, 0.5))
            .optimal_params(&records, &lens)
            .unwrap()
            .check_unwrap();
        let graph = params.transform_with_lens(&records, &lens);

        let setosa: HashSet<usize> = (0..50).collect();
        let others: HashSet<usize> = (50..150).collect();

        let has_setosa = graph.nodes.iter().any(|n| n.iter().any(|p| setosa.contains(p)));
        let has_others = graph.nodes.iter().any(|n| n.iter().any(|p| others.contains(p)));
        assert!(has_setosa, "no node covers setosa samples");
        assert!(has_others, "no node covers versicolor/virginica samples");

        // Setosa is cleanly separated in PC1 — no edge should cross the boundary
        for &(i, j) in &graph.edges {
            let i_setosa = graph.nodes[i].iter().any(|p| setosa.contains(p));
            let j_setosa = graph.nodes[j].iter().any(|p| setosa.contains(p));
            assert_eq!(
                i_setosa, j_setosa,
                "edge ({i},{j}) crosses setosa/non-setosa boundary"
            );
        }

        let xy = records.slice(ndarray::s![.., 0..2]).to_owned();
        save_dataset_image(&xy, "target/test_images/iris_pca_input.svg");
        save_mapper_image(&graph, &xy, "target/test_images/iris_pca_mapper.svg");
    }

    /// Lemniscate (figure-8): two loops joined at the origin.
    ///
    /// Parametric form: x = sin(t), y = sin(t)cos(t).
    /// The right loop (x > 0) and left loop (x < 0) meet at the origin (t = 0, π).
    ///
    /// Using x as the lens, points near the crossing land in the overlap region of
    /// adjacent intervals, connecting the two loops through a shared central node.
    /// The graph should be connected with nodes covering both the left and right loops.
    #[test]
    fn lemniscate_two_loops() {
        use std::f64::consts::PI;

        let n = 40_usize;
        let mut data = Array2::<f64>::zeros((n, 2));
        for k in 0..n {
            let t = 2.0 * PI * k as f64 / n as f64;
            data[[k, 0]] = t.sin();
            data[[k, 1]] = t.sin() * t.cos();
        }

        // Lens: x-coordinate separates left loop (x<0) from right loop (x>0)
        let lens = data.column(0).insert_axis(Axis(1)).to_owned();

        let params = Mapper::params(1, dbscan(2, 0.1))
            .optimal_params(&data, &lens)
            .unwrap()
            .check_unwrap();
        let graph = params.transform_with_lens(&data, &lens);

        // Both loops must be represented
        let left: HashSet<usize> = (0..n).filter(|&i| data[[i, 0]] < -0.2).collect();
        let right: HashSet<usize> = (0..n).filter(|&i| data[[i, 0]] > 0.2).collect();
        let has_left = graph.nodes.iter().any(|node| node.iter().any(|p| left.contains(p)));
        let has_right = graph.nodes.iter().any(|node| node.iter().any(|p| right.contains(p)));
        assert!(has_left, "no node covers the left loop");
        assert!(has_right, "no node covers the right loop");

        // The two loops share the crossing at the origin, so the graph must be connected
        let n_nodes = graph.n_nodes();
        assert!(n_nodes >= 3, "expected at least 3 nodes, got {}", n_nodes);
        let mut visited = vec![false; n_nodes];
        let mut stack = vec![0usize];
        visited[0] = true;
        while let Some(node) = stack.pop() {
            for &(i, j) in &graph.edges {
                let nb = if i == node { Some(j) } else if j == node { Some(i) } else { None };
                if let Some(nb) = nb {
                    if !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        assert!(
            visited.iter().all(|&v| v),
            "graph is not connected — the two loops are not joined at the crossing"
        );

        let data = data.into_owned();
        save_dataset_image(&data, "target/test_images/lemniscate_input.svg");
        save_mapper_image(&graph, &data, "target/test_images/lemniscate_mapper.svg");
    }

    /// Two concentric circles, lens = distance from origin → two nodes, no edge.
    ///
    /// Inner ring (r=1) and outer ring (r=2) are well separated in the radial
    /// direction, so with 2 cover intervals the two rings land in different patches
    /// and DBSCAN clusters each into one node.  Because no point is in the radial
    /// overlap region, the two nodes share no members and therefore no edge exists.
    #[test]
    fn concentric_circles_two_components() {
        use std::f64::consts::PI;

        let n_per_ring = 16_usize;
        let n_total = 2 * n_per_ring;

        let mut data = ndarray::Array2::<f64>::zeros((n_total, 2));
        for k in 0..n_per_ring {
            let angle = 2.0 * PI * k as f64 / n_per_ring as f64;
            data[[k, 0]] = angle.cos(); // inner ring, r = 1
            data[[k, 1]] = angle.sin();
            data[[k + n_per_ring, 0]] = 2.0 * angle.cos(); // outer ring, r = 2
            data[[k + n_per_ring, 1]] = 2.0 * angle.sin();
        }

        // Lens: distance from origin for each point
        let lens_vals: Vec<f64> = (0..n_total)
            .map(|i| (data[[i, 0]].powi(2) + data[[i, 1]].powi(2)).sqrt())
            .collect();
        let lens = ndarray::Array2::from_shape_vec((n_total, 1), lens_vals).unwrap();

        // 2 intervals, small gain (0.1): inner ring → interval 0, outer → interval 1.
        // chord between adjacent points on outer ring ≈ 0.78, so tolerance=0.9 connects them.
        let params = Mapper::params(2, dbscan(2, 1.2)).gain(0.1).check_unwrap();
        let graph = params.transform_with_lens(&data, &lens);

        assert_eq!(
            graph.n_nodes(),
            2,
            "expected exactly 2 nodes (one per ring), got {}",
            graph.n_nodes()
        );
        assert_eq!(
            graph.n_edges(),
            0,
            "expected no edge between the two rings, got {} edge(s)",
            graph.n_edges()
        );

        let data = data.into_owned();
        save_dataset_image(&data, "target/test_images/concentric_circles_input.svg");
        save_mapper_image(
            &graph,
            &data,
            "target/test_images/concentric_circles_mapper.svg",
        );
    }
}
