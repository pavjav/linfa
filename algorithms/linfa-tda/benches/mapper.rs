use criterion::{
    black_box, criterion_group, criterion_main, AxisScale, BenchmarkId, Criterion,
    PlotConfiguration,
};
use linfa::benchmarks::config;
use linfa::prelude::ParamGuard;
use linfa_clustering::Dbscan;
use linfa_datasets::generate;
use linfa_tda::mapper::Mapper;
use ndarray::{Array2, Axis};
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;
use rand_xoshiro::Xoshiro256Plus;

fn make_blobs(n_points: usize, rng: &mut Xoshiro256Plus) -> Array2<f64> {
    let n_features = 2;
    let n_centroids = 4;
    let centroids = Array2::random_using((n_centroids, n_features), Uniform::new(-10., 10.), rng);
    generate::blobs(n_points, &centroids, rng)
}

fn mapper_transform_bench(c: &mut Criterion) {
    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    let dataset_sizes = vec![100, 500, 1000, 5000];

    let mut benchmark = c.benchmark_group("mapper_transform");
    config::set_default_benchmark_configs(&mut benchmark);
    benchmark.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));

    for &n in &dataset_sizes {
        let data = make_blobs(n, &mut rng);
        let lens = data.column(0).insert_axis(Axis(1)).to_owned();
        let params = Mapper::params(3, Dbscan::params(2).tolerance(0.5)).check_unwrap();

        benchmark.bench_with_input(BenchmarkId::new("n_points", n), &n, |bencher, _| {
            bencher.iter(|| black_box(params.transform_with_lens(&data, &lens)))
        });
    }
    benchmark.finish();
}

fn mapper_num_intervals_bench(c: &mut Criterion) {
    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    let data = make_blobs(1000, &mut rng);
    let lens = data.column(0).insert_axis(Axis(1)).to_owned();
    let interval_counts = vec![2, 5, 10, 20];

    let mut benchmark = c.benchmark_group("mapper_num_intervals");
    config::set_default_benchmark_configs(&mut benchmark);

    for &n_intervals in &interval_counts {
        let params = Mapper::params(n_intervals, Dbscan::params(2).tolerance(0.5)).check_unwrap();

        benchmark.bench_with_input(
            BenchmarkId::new("n_intervals", n_intervals),
            &n_intervals,
            |bencher, _| bencher.iter(|| black_box(params.transform_with_lens(&data, &lens))),
        );
    }
    benchmark.finish();
}

fn mapper_optimal_params_bench(c: &mut Criterion) {
    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    let dataset_sizes = vec![100, 500, 1000];

    let mut benchmark = c.benchmark_group("mapper_optimal_params");
    config::set_default_benchmark_configs(&mut benchmark);
    benchmark.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));

    for &n in &dataset_sizes {
        let data = make_blobs(n, &mut rng);
        let lens = data.column(0).insert_axis(Axis(1)).to_owned();

        benchmark.bench_with_input(BenchmarkId::new("n_points", n), &n, |bencher, _| {
            bencher.iter(|| {
                black_box(
                    Mapper::params(1, Dbscan::params(2).tolerance(0.5))
                        .optimal_params(&data, &lens)
                        .unwrap()
                        .check_unwrap()
                        .transform_with_lens(&data, &lens),
                )
            })
        });
    }
    benchmark.finish();
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = config::get_default_profiling_configs();
    targets = mapper_transform_bench, mapper_num_intervals_bench, mapper_optimal_params_bench
}
#[cfg(target_os = "windows")]
criterion_group!(
    benches,
    mapper_transform_bench,
    mapper_num_intervals_bench,
    mapper_optimal_params_bench
);

criterion_main!(benches);
