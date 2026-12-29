///|
pub fn library_version() -> String {
  "0.1.0"
}

///|
pub fn supported_metrics() -> Array[String] {
  [
    "euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine", "correlation",
    "minkowski", "canberra", "braycurtis", "hamming", "jaccard",
  ]
}

///|
pub fn format_error(err : ManifoldError) -> String {
  match err {
    InvalidShape(msg) => "InvalidShape: \{msg}"
    InvalidParameter(msg) => "InvalidParameter: \{msg}"
    ConvergenceError(msg) => "ConvergenceError: \{msg}"
    IoError(msg) => "IoError: \{msg}"
    UnsupportedFormat(msg) => "UnsupportedFormat: \{msg}"
  }
}

///|
/// Ergonomic builder for `UmapConfig`.
pub fn make_umap_config(
  n_components~ : Int32 = 2,
  n_neighbors~ : Int32 = 15,
  min_dist~ : Double = 0.1,
  spread~ : Double = 1.0,
  metric~ : DistanceMetric = Euclidean,
  n_epochs~ : Int32 = 0,
  learning_rate~ : Double = 1.0,
  negative_sample_rate~ : Int32 = 5,
  repulsion_strength~ : Double = 1.0,
  local_connectivity~ : Double = 1.0,
  set_op_mix_ratio~ : Double = 1.0,
  init~ : InitMethod = Spectral,
  seed~ : UInt64 = 42UL,
) -> UmapConfig {
  {
    n_components,
    n_neighbors,
    min_dist,
    spread,
    metric,
    n_epochs,
    learning_rate,
    negative_sample_rate,
    repulsion_strength,
    local_connectivity,
    set_op_mix_ratio,
    init,
    a: None,
    b: None,
    seed,
    exact_knn_threshold: 256,
  }
}

///|
/// Ergonomic builder for `TsneConfig`.
pub fn make_tsne_config(
  n_components~ : Int32 = 2,
  perplexity~ : Double = 30.0,
  learning_rate~ : Double = 0.0,
  n_iter~ : Int32 = 1000,
  early_exaggeration~ : Double = 12.0,
  early_exaggeration_iter~ : Int32 = -1,
  theta~ : Double = 0.5,
  use_barnes_hut~ : Bool = true,
  metric~ : DistanceMetric = Euclidean,
  init~ : InitMethod = Pca,
  seed~ : UInt64 = 42UL,
) -> TsneConfig {
  let exag_iter = if early_exaggeration_iter >= 0 {
    early_exaggeration_iter
  } else if n_iter >= 750 {
    250
  } else {
    n_iter / 4
  }
  {
    n_components,
    perplexity,
    learning_rate,
    n_iter,
    early_exaggeration,
    early_exaggeration_iter: exag_iter,
    theta,
    use_barnes_hut,
    metric,
    init,
    seed,
    min_grad_norm: 1.0e-7,
  }
}

///|
/// One-call convenience wrapper for UMAP dimensionality reduction.
pub fn umap_reduce(
  x : Matrix,
  n_components~ : Int32 = 2,
  n_neighbors~ : Int32 = 15,
  min_dist~ : Double = 0.1,
  spread~ : Double = 1.0,
  metric~ : DistanceMetric = Euclidean,
  n_epochs~ : Int32 = 0,
  seed~ : UInt64 = 42UL,
) -> (Matrix, UmapModel) raise ManifoldError {
  let cfg = make_umap_config(
    n_components~,
    n_neighbors~,
    min_dist~,
    spread~,
    metric~,
    n_epochs~,
    seed~,
  )
  umap_fit_transform(x, config=cfg)
}

///|
/// One-call convenience wrapper for t-SNE dimensionality reduction.
pub fn tsne_reduce(
  x : Matrix,
  n_components~ : Int32 = 2,
  perplexity~ : Double = 30.0,
  n_iter~ : Int32 = 1000,
  use_barnes_hut~ : Bool = true,
  theta~ : Double = 0.5,
  metric~ : DistanceMetric = Euclidean,
  seed~ : UInt64 = 42UL,
) -> (Matrix, TsneModel) raise ManifoldError {
  let cfg = make_tsne_config(
    n_components~,
    perplexity~,
    n_iter~,
    use_barnes_hut~,
    theta~,
    metric~,
    seed~,
  )
  tsne_fit_transform(x, config=cfg)
}
