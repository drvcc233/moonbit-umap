///|
/// Configuration for UMAP dimensionality reduction.
#derive(Eq, @debug.Debug)
pub(all) struct UmapConfig {
  n_components : Int32
  n_neighbors : Int32
  min_dist : Double
  spread : Double
  metric : DistanceMetric
  n_epochs : Int32
  learning_rate : Double
  negative_sample_rate : Int32
  repulsion_strength : Double
  local_connectivity : Double
  set_op_mix_ratio : Double
  init : InitMethod
  a : Double?
  b : Double?
  seed : UInt64
  exact_knn_threshold : Int32
}

///|
pub fn UmapConfig::default() -> UmapConfig {
  {
    n_components: 2,
    n_neighbors: 15,
    min_dist: 0.1,
    spread: 1.0,
    metric: Euclidean,
    n_epochs: 0,
    learning_rate: 1.0,
    negative_sample_rate: 5,
    repulsion_strength: 1.0,
    local_connectivity: 1.0,
    set_op_mix_ratio: 1.0,
    init: Spectral,
    a: None,
    b: None,
    seed: 42UL,
    exact_knn_threshold: 256,
  }
}

///|
/// Fitted UMAP model storing the training manifold, fuzzy graph, and embedding.
#derive(Eq, @debug.Debug)
pub(all) struct UmapModel {
  config : UmapConfig
  a : Double
  b : Double
  train_data : Matrix
  embedding : Matrix
  graph : SparseGraph
  sigmas : Array[Double]
  rhos : Array[Double]
}

///|
fn clip_grad(v : Double, limit : Double) -> Double {
  if v > limit {
    limit
  } else if v < -limit {
    -limit
  } else {
    v
  }
}

///|
fn optimize_layout_euclidean(
  head_emb : Matrix,
  tail_emb : Matrix,
  heads : Array[Int32],
  tails : Array[Int32],
  weights : Array[Double],
  n_epochs : Int32,
  n_vertices_tail : Int32,
  a : Double,
  b : Double,
  gamma : Double,
  initial_alpha : Double,
  negative_sample_rate : Int32,
  move_other : Bool,
  seed : UInt64,
) -> Unit {
  let dim = head_emb.cols
  let n_edges = heads.length()
  if n_edges == 0 || n_epochs <= 0 {
    return
  }
  let epochs_per_sample = make_epochs_per_sample(weights, n_epochs)
  let epochs_per_neg = Array::makei(n_edges, fn(i) {
    if epochs_per_sample[i] > 0.0 {
      epochs_per_sample[i] / negative_sample_rate.to_double()
    } else {
      -1.0
    }
  })
  let epoch_next_sample = epochs_per_sample.copy()
  let epoch_next_neg = epochs_per_neg.copy()
  let rng = Xoshiro256ss::from_seed(seed)
  let hdata = head_emb.data
  let tdata = tail_emb.data
  let mut alpha = initial_alpha
  for epoch = 0; epoch < n_epochs; epoch = epoch + 1 {
    let ep_f = epoch.to_double()
    for e = 0; e < n_edges; e = e + 1 {
      let eps = epochs_per_sample[e]
      if eps <= 0.0 || epoch_next_sample[e] > ep_f {
        continue
      }
      let j = heads[e]
      let k = tails[e]
      let off_j = j * dim
      let off_k = k * dim
      let mut dist_sq = 0.0
      for d = 0; d < dim; d = d + 1 {
        let diff = hdata[off_j + d] - tdata[off_k + d]
        dist_sq = dist_sq + diff * diff
      }
      let grad_coeff = if dist_sq > 0.0 {
        let pow_b = @math.pow(dist_sq, b)
        let pow_bm1 = @math.pow(dist_sq, b - 1.0)
        -2.0 * a * b * pow_bm1 / (1.0 + a * pow_b)
      } else {
        0.0
      }
      for d = 0; d < dim; d = d + 1 {
        let gd = clip_grad(
          grad_coeff * (hdata[off_j + d] - tdata[off_k + d]),
          4.0,
        )
        hdata[off_j + d] = hdata[off_j + d] + gd * alpha
        if move_other {
          tdata[off_k + d] = tdata[off_k + d] - gd * alpha
        }
      }
      epoch_next_sample[e] = epoch_next_sample[e] + eps
      let epn = epochs_per_neg[e]
      if epn > 0.0 && n_vertices_tail > 1 {
        let n_neg = ((ep_f - epoch_next_neg[e]) / epn).to_int()
        for _neg = 0; _neg < n_neg; _neg = _neg + 1 {
          let neg_k = rng.next_int(n_vertices_tail)
          if move_other && neg_k == j {
            continue
          }
          let off_neg = neg_k * dim
          let mut ndist_sq = 0.0
          for d = 0; d < dim; d = d + 1 {
            let diff = hdata[off_j + d] - tdata[off_neg + d]
            ndist_sq = ndist_sq + diff * diff
          }
          let rep_coeff = if ndist_sq > 0.0 {
            let pow_b = @math.pow(ndist_sq, b)
            2.0 * gamma * b / ((0.001 + ndist_sq) * (1.0 + a * pow_b))
          } else {
            0.0
          }
          if rep_coeff > 0.0 {
            for d = 0; d < dim; d = d + 1 {
              let gd = clip_grad(
                rep_coeff * (hdata[off_j + d] - tdata[off_neg + d]),
                4.0,
              )
              hdata[off_j + d] = hdata[off_j + d] + gd * alpha
            }
          }
        }
        epoch_next_neg[e] = epoch_next_neg[e] + n_neg.to_double() * epn
      }
    }
    alpha = initial_alpha *
      (1.0 - (epoch + 1).to_double() / n_epochs.to_double())
  }
}

///|
fn extract_graph_edges(
  graph : SparseGraph,
  n_epochs : Int32,
) -> (Array[Int32], Array[Int32], Array[Double]) {
  let mut max_w = 0.0
  for w in graph.data {
    if w > max_w {
      max_w = w
    }
  }
  let cutoff = if n_epochs > 0 { max_w / n_epochs.to_double() } else { 0.0 }
  let heads : Array[Int32] = []
  let tails : Array[Int32] = []
  let weights : Array[Double] = []
  for r = 0; r < graph.n_rows; r = r + 1 {
    for p = graph.indptr[r]; p < graph.indptr[r + 1]; p = p + 1 {
      let w = graph.data[p]
      if w >= cutoff && w > 0.0 {
        heads.push(r)
        tails.push(graph.indices[p])
        weights.push(w)
      }
    }
  }
  (heads, tails, weights)
}

///|
fn validate_umap_config(
  x : Matrix,
  config : UmapConfig,
) -> Unit raise ManifoldError {
  x.validate_finite()
  validate_metric(config.metric)
  if x.rows < 2 || x.cols < 1 {
    raise ManifoldError::InvalidShape(
      "UMAP requires at least 2 samples and 1 feature, got (\{x.rows}, \{x.cols})",
    )
  }
  if config.n_components < 1 {
    raise ManifoldError::InvalidParameter(
      "n_components must be >= 1, got \{config.n_components}",
    )
  }
  if config.n_neighbors < 2 || config.n_neighbors > x.rows {
    raise ManifoldError::InvalidParameter(
      "n_neighbors=\{config.n_neighbors} must be in [2, \{x.rows}]",
    )
  }
  if !is_finite_f64(config.spread) || config.spread <= 0.0 {
    raise ManifoldError::InvalidParameter("spread must be > 0.0")
  }
  if !is_finite_f64(config.min_dist) || config.min_dist < 0.0 {
    raise ManifoldError::InvalidParameter("min_dist must be >= 0.0")
  }
  if config.learning_rate <= 0.0 {
    raise ManifoldError::InvalidParameter("learning_rate must be > 0.0")
  }
  if config.negative_sample_rate < 1 {
    raise ManifoldError::InvalidParameter("negative_sample_rate must be >= 1")
  }
}

///|
fn normalize_for_init(x : Matrix, metric : DistanceMetric) -> Matrix {
  match metric {
    Cosine => {
      let out = x.data.copy()
      for r = 0; r < x.rows; r = r + 1 {
        let off = r * x.cols
        let mut n2 = 0.0
        for c = 0; c < x.cols; c = c + 1 {
          n2 = n2 + out[off + c] * out[off + c]
        }
        if n2 > 1.0e-30 {
          let inv = 1.0 / n2.sqrt()
          for c = 0; c < x.cols; c = c + 1 {
            out[off + c] = out[off + c] * inv
          }
        }
      }
      { rows: x.rows, cols: x.cols, data: out, }
    }
    _ => x
  }
}

///|
fn initialize_umap_embedding(
  x : Matrix,
  graph : SparseGraph,
  config : UmapConfig,
) -> Matrix raise ManifoldError {
  let n = x.rows
  let dim = config.n_components
  let x_init = normalize_for_init(x, config.metric)
  match config.init {
    Spectral =>
      spectral_layout(graph, dim, fallback_data=Some(x_init), seed=config.seed)
    Pca => {
      let k = if dim <= x_init.cols { dim } else { x_init.cols }
      let (proj, _) = pca_fit_transform(x_init, k)
      let mut max_abs = 0.0
      for v in proj.data {
        if v.abs() > max_abs {
          max_abs = v.abs()
        }
      }
      let scale = if max_abs > 1.0e-12 { 10.0 / max_abs } else { 1.0 }
      let rng = Xoshiro256ss::from_seed(config.seed)
      let data = Array::make(n * dim, 0.0)
      for r = 0; r < n; r = r + 1 {
        for c = 0; c < dim; c = c + 1 {
          if c < k {
            data[r * dim + c] = proj.get(r, c) * scale +
              rng.next_normal() * 1.0e-4
          } else {
            data[r * dim + c] = rng.next_normal() * 1.0e-2
          }
        }
      }
      { rows: n, cols: dim, data, }
    }
    Random => random_init(n, dim, scale=10.0, seed=config.seed)
  }
}

///|
fn fit_umap_from_graph(
  x : Matrix,
  graph : SparseGraph,
  sigmas : Array[Double],
  rhos : Array[Double],
  config : UmapConfig,
) -> (Matrix, UmapModel) raise ManifoldError {
  let (fit_a, fit_b) = match (config.a, config.b) {
    (Some(av), Some(bv)) => (av, bv)
    _ => find_ab_params(config.spread, config.min_dist)
  }
  let n_epochs = if config.n_epochs > 0 {
    config.n_epochs
  } else if x.rows <= 10000 {
    500
  } else {
    200
  }
  let embedding = initialize_umap_embedding(x, graph, config)
  let (heads, tails, weights) = extract_graph_edges(graph, n_epochs)
  optimize_layout_euclidean(
    embedding,
    embedding,
    heads,
    tails,
    weights,
    n_epochs,
    x.rows,
    fit_a,
    fit_b,
    config.repulsion_strength,
    config.learning_rate,
    config.negative_sample_rate,
    true,
    config.seed + 17UL,
  )
  let model : UmapModel = {
    config,
    a: fit_a,
    b: fit_b,
    train_data: x.clone(),
    embedding: embedding.clone(),
    graph,
    sigmas,
    rhos,
  }
  (embedding, model)
}

///|
/// Fits UMAP on `x` and returns `(embedding, fitted_model)`.
pub fn umap_fit_transform(
  x : Matrix,
  config~ : UmapConfig = UmapConfig::default(),
) -> (Matrix, UmapModel) raise ManifoldError {
  validate_umap_config(x, config)
  let knn = compute_knn(
    x,
    config.n_neighbors,
    config.metric,
    include_self=true,
    seed=config.seed,
    exact_threshold=config.exact_knn_threshold,
  )
  let (graph, sigmas, rhos) = fuzzy_simplicial_set(
    knn,
    local_connectivity=config.local_connectivity,
    set_op_mix_ratio=config.set_op_mix_ratio,
  )
  fit_umap_from_graph(x, graph, sigmas, rhos, config)
}

///|
/// Fits supervised (or semi-supervised when `labels[i] == unknown_label`) UMAP
/// by intersecting the feature fuzzy simplicial set with categorical label structure.
pub fn umap_fit_supervised(
  x : Matrix,
  labels : Array[Int32],
  config~ : UmapConfig = UmapConfig::default(),
  target_weight~ : Double = 0.5,
  unknown_label~ : Int32 = -1,
) -> (Matrix, UmapModel) raise ManifoldError {
  validate_umap_config(x, config)
  if labels.length() != x.rows {
    raise ManifoldError::InvalidShape(
      "labels length \{labels.length()} != x.rows \{x.rows}",
    )
  }
  let knn = compute_knn(
    x,
    config.n_neighbors,
    config.metric,
    include_self=true,
    seed=config.seed,
    exact_threshold=config.exact_knn_threshold,
  )
  let (base_graph, sigmas, rhos) = fuzzy_simplicial_set(
    knn,
    local_connectivity=config.local_connectivity,
    set_op_mix_ratio=config.set_op_mix_ratio,
  )
  let sup_graph = categorical_simplicial_set_intersection(
    base_graph,
    labels,
    target_weight~,
    unknown_label~,
  )
  fit_umap_from_graph(x, sup_graph, sigmas, rhos, config)
}

///|
/// Projects unseen query points `queries` into the trained low-dimensional space
/// of `model` without modifying the training embedding.
pub fn umap_transform(
  model : UmapModel,
  queries : Matrix,
) -> Matrix raise ManifoldError {
  queries.validate_finite()
  if queries.cols != model.train_data.cols {
    raise ManifoldError::InvalidShape(
      "Expected \{model.train_data.cols} features for umap_transform, got \{queries.cols}",
    )
  }
  let dim = model.config.n_components
  if queries.rows == 0 {
    return { rows: 0, cols: dim, data: [], }
  }
  let k_q = if model.config.n_neighbors <= model.train_data.rows {
    model.config.n_neighbors
  } else {
    model.train_data.rows
  }
  if k_q < 2 {
    raise ManifoldError::InvalidShape(
      "umap_transform requires at least 2 training samples",
    )
  }
  let q_knn = knn_exact_query(
    model.train_data,
    queries,
    k_q,
    model.config.metric,
  )
  let (q_sigmas, q_rhos) = smooth_knn_dist(
    q_knn,
    local_connectivity=model.config.local_connectivity,
    skip_self=false,
  )
  let n_q = queries.rows
  let n_t = model.train_data.rows
  let heads : Array[Int32] = []
  let tails : Array[Int32] = []
  let weights : Array[Double] = []
  let init_data = Array::make(n_q * dim, 0.0)
  for q = 0; q < n_q; q = q + 1 {
    let base = q * k_q
    let sigma = q_sigmas[q]
    let rho = q_rhos[q]
    let mut w_sum = 0.0
    for j = 0; j < k_q; j = j + 1 {
      let t_idx = q_knn.indices[base + j]
      let d = q_knn.distances[base + j]
      let w = if d - rho <= 0.0 || sigma <= 0.0 {
        1.0
      } else {
        @math.exp(-(d - rho) / sigma)
      }
      if w > 0.0 {
        heads.push(q)
        tails.push(t_idx)
        weights.push(w)
        w_sum = w_sum + w
        let emb_off = t_idx * dim
        let q_off = q * dim
        for c = 0; c < dim; c = c + 1 {
          init_data[q_off + c] = init_data[q_off + c] +
            w * model.embedding.data[emb_off + c]
        }
      }
    }
    let q_off = q * dim
    if w_sum > 1.0e-12 {
      for c = 0; c < dim; c = c + 1 {
        init_data[q_off + c] = init_data[q_off + c] / w_sum
      }
    } else {
      let nearest = q_knn.indices[base]
      for c = 0; c < dim; c = c + 1 {
        init_data[q_off + c] = model.embedding.data[nearest * dim + c]
      }
    }
  }
  let q_emb : Matrix = { rows: n_q, cols: dim, data: init_data, }
  let fit_epochs = if model.config.n_epochs > 0 {
    model.config.n_epochs
  } else if n_t <= 10000 {
    500
  } else {
    200
  }
  let tr_epochs = if fit_epochs / 3 > 30 { fit_epochs / 3 } else { 30 }
  optimize_layout_euclidean(
    q_emb,
    model.embedding,
    heads,
    tails,
    weights,
    tr_epochs,
    n_t,
    model.a,
    model.b,
    model.config.repulsion_strength,
    model.config.learning_rate * 0.5,
    model.config.negative_sample_rate,
    false,
    model.config.seed + 99UL,
  )
  q_emb
}
