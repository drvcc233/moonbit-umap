///|
/// Configuration for t-SNE dimensionality reduction (exact and 2D Barnes-Hut).
#derive(Eq, @debug.Debug)
pub(all) struct TsneConfig {
  n_components : Int32
  perplexity : Double
  learning_rate : Double
  n_iter : Int32
  early_exaggeration : Double
  early_exaggeration_iter : Int32
  theta : Double
  use_barnes_hut : Bool
  metric : DistanceMetric
  init : InitMethod
  seed : UInt64
  min_grad_norm : Double
}

///|
pub fn TsneConfig::default() -> TsneConfig {
  {
    n_components: 2,
    perplexity: 30.0,
    learning_rate: 0.0,
    n_iter: 1000,
    early_exaggeration: 12.0,
    early_exaggeration_iter: 250,
    theta: 0.5,
    use_barnes_hut: true,
    metric: Euclidean,
    init: Pca,
    seed: 42UL,
    min_grad_norm: 1.0e-7,
  }
}

///|
/// Fitted t-SNE result containing the embedding, final KL divergence, and `P` graph.
#derive(Eq, @debug.Debug)
pub(all) struct TsneModel {
  config : TsneConfig
  embedding : Matrix
  kl_divergence : Double
  n_iter_run : Int32
  p_graph : SparseGraph
}

///|
fn binary_search_perplexity_row(
  dists_sq : Array[Double],
  perplexity : Double,
) -> Array[Double] {
  let m = dists_sq.length()
  let probs = Array::make(m, 0.0)
  if m == 0 {
    return probs
  }
  let target_entropy = @math.ln(perplexity)
  let mut beta = 1.0
  let mut beta_min = -1.0e30
  let mut beta_max = 1.0e30
  for _it = 0; _it < 50; _it = _it + 1 {
    let mut sum_p = 0.0
    let mut sum_dp = 0.0
    for j = 0; j < m; j = j + 1 {
      let d2 = dists_sq[j]
      let p = @math.exp(-d2 * beta)
      probs[j] = p
      sum_p = sum_p + p
      sum_dp = sum_dp + d2 * p
    }
    let entropy = if sum_p > 1.0e-30 {
      @math.ln(sum_p) + beta * sum_dp / sum_p
    } else {
      0.0
    }
    let diff = entropy - target_entropy
    if diff.abs() < 1.0e-5 {
      break
    }
    if diff > 0.0 {
      beta_min = beta
      if beta_max > 1.0e20 {
        beta = beta * 2.0
      } else {
        beta = 0.5 * (beta + beta_max)
      }
    } else {
      beta_max = beta
      if beta_min < -1.0e20 {
        beta = beta * 0.5
      } else {
        beta = 0.5 * (beta + beta_min)
      }
    }
  }
  let mut final_sum = 0.0
  for j = 0; j < m; j = j + 1 {
    final_sum = final_sum + probs[j]
  }
  if final_sum > 1.0e-30 {
    for j = 0; j < m; j = j + 1 {
      probs[j] = probs[j] / final_sum
    }
  } else {
    let uni = 1.0 / m.to_double()
    for j = 0; j < m; j = j + 1 {
      probs[j] = uni
    }
  }
  probs
}

///|
/// Computes symmetrized t-SNE joint probability matrix `P` via perplexity binary search.
pub fn tsne_joint_probabilities(
  x : Matrix,
  perplexity : Double,
  metric : DistanceMetric,
  use_sparse_knn~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> SparseGraph raise ManifoldError {
  x.validate_finite()
  validate_metric(metric)
  let n = x.rows
  if n < 2 {
    raise ManifoldError::InvalidShape("t-SNE requires at least 2 samples")
  }
  if !is_finite_f64(perplexity) ||
    perplexity < 1.0 ||
    perplexity >= n.to_double() {
    raise ManifoldError::InvalidParameter(
      "perplexity=\{perplexity} must be in [1.0, n_samples) for n=\{n}",
    )
  }
  let rows : Array[Int32] = []
  let cols : Array[Int32] = []
  let vals : Array[Double] = []
  let k_approx = (3.0 * perplexity).floor().to_int() + 1
  if use_sparse_knn && k_approx < n - 1 {
    let knn = compute_knn(
      x,
      k_approx + 1,
      metric,
      include_self=true,
      seed~,
      exact_threshold=256,
    )
    for i = 0; i < n; i = i + 1 {
      let base = i * knn.k
      let nb_idx : Array[Int32] = []
      let nb_d2 : Array[Double] = []
      for j = 1; j < knn.k; j = j + 1 {
        let col = knn.indices[base + j]
        if col != i {
          let d = knn.distances[base + j]
          let d2 = match metric {
            SqEuclidean => d
            _ => d * d
          }
          nb_idx.push(col)
          nb_d2.push(d2)
        }
      }
      let p_row = binary_search_perplexity_row(nb_d2, perplexity)
      for j = 0; j < nb_idx.length(); j = j + 1 {
        if p_row[j] > 0.0 {
          rows.push(i)
          cols.push(nb_idx[j])
          vals.push(p_row[j])
        }
      }
    }
  } else {
    let d = x.cols
    for i = 0; i < n; i = i + 1 {
      let off_i = i * d
      let nb_idx : Array[Int32] = []
      let nb_d2 : Array[Double] = []
      for j = 0; j < n; j = j + 1 {
        if i == j {
          continue
        }
        let dist = dist_raw(x.data, off_i, x.data, j * d, d, metric)
        let d2 = match metric {
          SqEuclidean => dist
          _ => dist * dist
        }
        nb_idx.push(j)
        nb_d2.push(d2)
      }
      let p_row = binary_search_perplexity_row(nb_d2, perplexity)
      for j = 0; j < nb_idx.length(); j = j + 1 {
        if p_row[j] > 0.0 {
          rows.push(i)
          cols.push(nb_idx[j])
          vals.push(p_row[j])
        }
      }
    }
  }
  let directed = SparseGraph::from_coo(n, n, rows, cols, vals)
  let sym = directed.symmetrize_average()
  sym.normalize_total()
}

///|
fn initialize_tsne_embedding(
  x : Matrix,
  config : TsneConfig,
) -> Matrix raise ManifoldError {
  let n = x.rows
  let dim = config.n_components
  let rng = Xoshiro256ss::from_seed(config.seed)
  match config.init {
    Pca => {
      let k = if dim <= x.cols { dim } else { x.cols }
      let (proj, _) = pca_fit_transform(x, k)
      // Scale first component std to 1e-4 matching sklearn.manifold.TSNE
      let mut var0 = 0.0
      for r = 0; r < n; r = r + 1 {
        let v = proj.get(r, 0)
        var0 = var0 + v * v
      }
      let std0 = (var0 / n.to_double()).sqrt()
      let scale = if std0 > 1.0e-12 { 1.0e-4 / std0 } else { 1.0 }
      let out = Array::make(n * dim, 0.0)
      for r = 0; r < n; r = r + 1 {
        for c = 0; c < dim; c = c + 1 {
          if c < k {
            out[r * dim + c] = proj.get(r, c) * scale
          } else {
            out[r * dim + c] = rng.next_normal() * 1.0e-4
          }
        }
      }
      { rows: n, cols: dim, data: out, }
    }
    _ => {
      let out = Array::make(n * dim, 0.0)
      for i = 0; i < out.length(); i = i + 1 {
        out[i] = rng.next_normal() * 1.0e-4
      }
      { rows: n, cols: dim, data: out, }
    }
  }
}

///|
fn recenter_embedding(y : Array[Double], n : Int32, dim : Int32) -> Unit {
  if n <= 0 {
    return
  }
  let inv = 1.0 / n.to_double()
  for c = 0; c < dim; c = c + 1 {
    let mut sum = 0.0
    for i = 0; i < n; i = i + 1 {
      sum = sum + y[i * dim + c]
    }
    let mean = sum * inv
    for i = 0; i < n; i = i + 1 {
      y[i * dim + c] = y[i * dim + c] - mean
    }
  }
}

///|
fn tsne_exact_repulsion_and_kl(
  p_graph : SparseGraph,
  y : Array[Double],
  n : Int32,
  dim : Int32,
  exaggeration : Double,
  grad : Array[Double],
) -> Double {
  let rep = Array::make(n * dim, 0.0)
  let mut z_sum = 0.0
  for i = 0; i < n; i = i + 1 {
    let off_i = i * dim
    for j = i + 1; j < n; j = j + 1 {
      let off_j = j * dim
      let mut dist_sq = 0.0
      for c = 0; c < dim; c = c + 1 {
        let diff = y[off_i + c] - y[off_j + c]
        dist_sq = dist_sq + diff * diff
      }
      let q = 1.0 / (1.0 + dist_sq)
      z_sum = z_sum + 2.0 * q
      let q2 = q * q
      for c = 0; c < dim; c = c + 1 {
        let f = q2 * (y[off_i + c] - y[off_j + c])
        rep[off_i + c] = rep[off_i + c] + f
        rep[off_j + c] = rep[off_j + c] - f
      }
    }
  }
  let z_safe = if z_sum > 1.0e-30 { z_sum } else { 1.0e-30 }
  let attr = Array::make(n * dim, 0.0)
  let mut kl = 0.0
  for i = 0; i < n; i = i + 1 {
    let off_i = i * dim
    for p = p_graph.indptr[i]; p < p_graph.indptr[i + 1]; p = p + 1 {
      let j = p_graph.indices[p]
      if i == j {
        continue
      }
      let pij = p_graph.data[p] * exaggeration
      if pij <= 0.0 {
        continue
      }
      let off_j = j * dim
      let mut dist_sq = 0.0
      for c = 0; c < dim; c = c + 1 {
        let diff = y[off_i + c] - y[off_j + c]
        dist_sq = dist_sq + diff * diff
      }
      let q = 1.0 / (1.0 + dist_sq)
      let qij = q / z_safe
      if qij > 1.0e-30 {
        kl = kl + pij * @math.ln(pij / qij)
      }
      let pq = pij * q
      for c = 0; c < dim; c = c + 1 {
        attr[off_i + c] = attr[off_i + c] + pq * (y[off_i + c] - y[off_j + c])
      }
    }
  }
  for idx = 0; idx < n * dim; idx = idx + 1 {
    grad[idx] = 4.0 * (attr[idx] - rep[idx] / z_safe)
  }
  kl
}

///|
fn tsne_barnes_hut_grad_and_kl(
  p_graph : SparseGraph,
  emb : Matrix,
  theta : Double,
  exaggeration : Double,
  grad : Array[Double],
) -> Double raise ManifoldError {
  let n = emb.rows
  let y = emb.data
  let tree = QuadTree::build(emb)
  let (rep, z_sum) = tree.compute_repulsive_forces(emb, theta)
  let z_safe = if z_sum > 1.0e-30 { z_sum } else { 1.0e-30 }
  let attr = Array::make(n * 2, 0.0)
  let mut kl = 0.0
  for i = 0; i < n; i = i + 1 {
    let px = y[i * 2]
    let py = y[i * 2 + 1]
    for p = p_graph.indptr[i]; p < p_graph.indptr[i + 1]; p = p + 1 {
      let j = p_graph.indices[p]
      if i == j {
        continue
      }
      let pij = p_graph.data[p] * exaggeration
      if pij <= 0.0 {
        continue
      }
      let dx = px - y[j * 2]
      let dy = py - y[j * 2 + 1]
      let q = 1.0 / (1.0 + dx * dx + dy * dy)
      let qij = q / z_safe
      if qij > 1.0e-30 {
        kl = kl + pij * @math.ln(pij / qij)
      }
      let pq = pij * q
      attr[i * 2] = attr[i * 2] + pq * dx
      attr[i * 2 + 1] = attr[i * 2 + 1] + pq * dy
    }
  }
  for idx = 0; idx < n * 2; idx = idx + 1 {
    grad[idx] = 4.0 * (attr[idx] - rep[idx] / z_safe)
  }
  kl
}

///|
fn tsne_barnes_hut_3d_grad_and_kl(
  p_graph : SparseGraph,
  emb : Matrix,
  theta : Double,
  exaggeration : Double,
  grad : Array[Double],
) -> Double raise ManifoldError {
  let n = emb.rows
  let y = emb.data
  let tree = OctTree::build(emb)
  let (rep, z_sum) = tree.compute_repulsive_forces(emb, theta)
  let z_safe = if z_sum > 1.0e-30 { z_sum } else { 1.0e-30 }
  let attr = Array::make(n * 3, 0.0)
  let mut kl = 0.0
  for i = 0; i < n; i = i + 1 {
    let px = y[i * 3]
    let py = y[i * 3 + 1]
    let pz = y[i * 3 + 2]
    for p = p_graph.indptr[i]; p < p_graph.indptr[i + 1]; p = p + 1 {
      let j = p_graph.indices[p]
      if i == j {
        continue
      }
      let pij = p_graph.data[p] * exaggeration
      if pij <= 0.0 {
        continue
      }
      let dx = px - y[j * 3]
      let dy = py - y[j * 3 + 1]
      let dz = pz - y[j * 3 + 2]
      let q = 1.0 / (1.0 + dx * dx + dy * dy + dz * dz)
      let qij = q / z_safe
      if qij > 1.0e-30 {
        kl = kl + pij * @math.ln(pij / qij)
      }
      let pq = pij * q
      attr[i * 3] = attr[i * 3] + pq * dx
      attr[i * 3 + 1] = attr[i * 3 + 1] + pq * dy
      attr[i * 3 + 2] = attr[i * 3 + 2] + pq * dz
    }
  }
  for idx = 0; idx < n * 3; idx = idx + 1 {
    grad[idx] = 4.0 * (attr[idx] - rep[idx] / z_safe)
  }
  kl
}

///|
/// Fits t-SNE (using 2D Quadtree / 3D Octree Barnes-Hut `O(N log N)` when
/// `use_barnes_hut` is true and `n_components` is 2 or 3, or exact Student-t gradient otherwise).
pub fn tsne_fit_transform(
  x : Matrix,
  config~ : TsneConfig = TsneConfig::default(),
) -> (Matrix, TsneModel) raise ManifoldError {
  x.validate_finite()
  validate_metric(config.metric)
  let n = x.rows
  if n < 3 || x.cols < 1 {
    raise ManifoldError::InvalidShape(
      "t-SNE requires at least 3 samples and 1 feature, got (\{n}, \{x.cols})",
    )
  }
  if config.n_components < 1 {
    raise ManifoldError::InvalidParameter("n_components must be >= 1")
  }
  if config.n_iter < 1 {
    raise ManifoldError::InvalidParameter("n_iter must be >= 1")
  }
  if config.learning_rate < 0.0 {
    raise ManifoldError::InvalidParameter(
      "learning_rate must be >= 0.0 (0.0 = auto)",
    )
  }
  if config.theta < 0.0 {
    raise ManifoldError::InvalidParameter("theta must be >= 0.0")
  }
  let eff_lr = if config.learning_rate > 0.0 {
    config.learning_rate
  } else {
    let auto_lr = n.to_double() / config.early_exaggeration / 4.0
    if auto_lr < 50.0 {
      50.0
    } else {
      auto_lr
    }
  }
  let dim = config.n_components
  let use_bh = config.use_barnes_hut && (dim == 2 || dim == 3) && n > 12
  let p_graph = tsne_joint_probabilities(
    x,
    config.perplexity,
    config.metric,
    use_sparse_knn=use_bh && n > 400,
    seed=config.seed,
  )
  let emb = initialize_tsne_embedding(x, config)
  let y = emb.data
  let m = n * dim
  let grad = Array::make(m, 0.0)
  let inc = Array::make(m, 0.0)
  let gains = Array::make(m, 1.0)
  let mut kl = 0.0
  let mut n_run = 0
  for iter = 0; iter < config.n_iter; iter = iter + 1 {
    n_run = iter + 1
    let in_exag = iter < config.early_exaggeration_iter
    let exag = if in_exag { config.early_exaggeration } else { 1.0 }
    let momentum = if in_exag { 0.5 } else { 0.8 }
    kl = if use_bh {
      if dim == 2 {
        tsne_barnes_hut_grad_and_kl(p_graph, emb, config.theta, exag, grad)
      } else {
        tsne_barnes_hut_3d_grad_and_kl(p_graph, emb, config.theta, exag, grad)
      }
    } else {
      tsne_exact_repulsion_and_kl(p_graph, y, n, dim, exag, grad)
    }
    let mut grad_norm_sq = 0.0
    for idx = 0; idx < m; idx = idx + 1 {
      let g = grad[idx]
      grad_norm_sq = grad_norm_sq + g * g
      let same_sign = (g > 0.0 && inc[idx] > 0.0) || (g < 0.0 && inc[idx] < 0.0)
      let ng = if same_sign { gains[idx] * 0.8 } else { gains[idx] + 0.2 }
      gains[idx] = if ng < 0.01 { 0.01 } else { ng }
      inc[idx] = momentum * inc[idx] - eff_lr * gains[idx] * g
      y[idx] = y[idx] + inc[idx]
    }
    recenter_embedding(y, n, dim)
    if !in_exag && grad_norm_sq.sqrt() < config.min_grad_norm {
      break
    }
  }
  // Compute final unexaggerated KL divergence
  let final_kl = if use_bh {
    if dim == 2 {
      tsne_barnes_hut_grad_and_kl(p_graph, emb, config.theta, 1.0, grad)
    } else {
      tsne_barnes_hut_3d_grad_and_kl(p_graph, emb, config.theta, 1.0, grad)
    }
  } else {
    tsne_exact_repulsion_and_kl(p_graph, y, n, dim, 1.0, grad)
  }
  let _ = kl
  let model : TsneModel = {
    config,
    embedding: emb.clone(),
    kl_divergence: final_kl,
    n_iter_run: n_run,
    p_graph,
  }
  (emb, model)
}
