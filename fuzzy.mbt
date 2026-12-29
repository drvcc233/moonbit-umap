///|
const SMOOTH_K_TOLERANCE : Double = 1.0e-5

///|
const MIN_K_DIST_SCALE : Double = 1.0e-3

///|
/// Computes per-point UMAP kernel bandwidths `sigmas` and local distance offsets `rhos`
/// via binary search so that `sum_{j=1}^{k-1} exp(-max(0, d_j - rho_i) / sigma_i) = log2(k) * bandwidth`.
pub fn smooth_knn_dist(
  knn : KnnResult,
  local_connectivity~ : Double = 1.0,
  bandwidth~ : Double = 1.0,
  n_iter~ : Int32 = 64,
  skip_self~ : Bool = true,
) -> (Array[Double], Array[Double]) raise ManifoldError {
  if knn.n_samples <= 0 || knn.k < 2 {
    raise ManifoldError::InvalidParameter(
      "smooth_knn_dist requires n_samples >= 1 and k >= 2, got n=\{knn.n_samples}, k=\{knn.k}",
    )
  }
  if local_connectivity < 0.0 {
    raise ManifoldError::InvalidParameter(
      "local_connectivity must be >= 0.0, got \{local_connectivity}",
    )
  }
  if bandwidth <= 0.0 {
    raise ManifoldError::InvalidParameter(
      "bandwidth must be > 0.0, got \{bandwidth}",
    )
  }
  let n = knn.n_samples
  let k = knn.k
  let target = @math.log2(k.to_double()) * bandwidth
  let sigmas = Array::make(n, 0.0)
  let rhos = Array::make(n, 0.0)
  let mut total_dist_sum = 0.0
  for i = 0; i < knn.distances.length(); i = i + 1 {
    total_dist_sum = total_dist_sum + knn.distances[i]
  }
  let mean_all_dist = total_dist_sum / (n * k).to_double()
  for i = 0; i < n; i = i + 1 {
    let base = i * k
    let non_zero : Array[Double] = []
    let mut row_sum = 0.0
    for j = 0; j < k; j = j + 1 {
      let d = knn.distances[base + j]
      row_sum = row_sum + d
      if d > 0.0 {
        non_zero.push(d)
      }
    }
    let mean_row = row_sum / k.to_double()
    let mut rho = 0.0
    if non_zero.length().to_double() >= local_connectivity {
      let idx = local_connectivity.floor().to_int()
      let interp = local_connectivity - idx.to_double()
      if idx > 0 {
        rho = non_zero[idx - 1]
        if interp > SMOOTH_K_TOLERANCE && idx < non_zero.length() {
          rho = rho + interp * (non_zero[idx] - non_zero[idx - 1])
        }
      } else if non_zero.length() > 0 {
        rho = interp * non_zero[0]
      }
    } else if non_zero.length() > 0 {
      rho = non_zero[non_zero.length() - 1]
    }
    rhos[i] = rho
    let mut lo = 0.0
    let mut hi = 0.0
    let mut has_hi = false
    let mut mid = 1.0
    let start_j = if skip_self { 1 } else { 0 }
    for _it = 0; _it < n_iter; _it = _it + 1 {
      let mut psum = 0.0
      for j = start_j; j < k; j = j + 1 {
        let diff = knn.distances[base + j] - rho
        if diff > 0.0 {
          psum = psum + @math.exp(-diff / mid)
        } else {
          psum = psum + 1.0
        }
      }
      if (psum - target).abs() < SMOOTH_K_TOLERANCE {
        break
      }
      if psum > target {
        hi = mid
        has_hi = true
        mid = 0.5 * (lo + hi)
      } else {
        lo = mid
        if !has_hi {
          mid = mid * 2.0
        } else {
          mid = 0.5 * (lo + hi)
        }
      }
    }
    if rho > 0.0 {
      let floor_val = MIN_K_DIST_SCALE * mean_row
      if mid < floor_val {
        mid = floor_val
      }
    } else {
      let floor_val = MIN_K_DIST_SCALE * mean_all_dist
      if mid < floor_val {
        mid = floor_val
      }
    }
    sigmas[i] = mid
  }
  (sigmas, rhos)
}

///|
/// Converts KNN distances and `(sigmas, rhos)` into directed fuzzy membership weights
/// `exp(-max(0, d - rho_i) / sigma_i)` stored in a CSR `SparseGraph`.
pub fn compute_membership_strengths(
  knn : KnnResult,
  sigmas : Array[Double],
  rhos : Array[Double],
) -> SparseGraph raise ManifoldError {
  let n = knn.n_samples
  let k = knn.k
  if sigmas.length() != n || rhos.length() != n {
    raise ManifoldError::InvalidShape(
      "sigmas/rhos length must match knn.n_samples (\{n})",
    )
  }
  let rows : Array[Int32] = []
  let cols : Array[Int32] = []
  let vals : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let base = i * k
    let sigma = sigmas[i]
    let rho = rhos[i]
    for j = 0; j < k; j = j + 1 {
      let nb = knn.indices[base + j]
      if nb < 0 || nb == i {
        continue
      }
      let d = knn.distances[base + j]
      let val = if d - rho <= 0.0 || sigma <= 0.0 {
        1.0
      } else {
        @math.exp(-(d - rho) / sigma)
      }
      if val > 0.0 {
        rows.push(i)
        cols.push(nb)
        vals.push(val)
      }
    }
  }
  SparseGraph::from_coo(n, n, rows, cols, vals, sum_duplicates=false)
}

///|
/// Builds UMAP's symmetric fuzzy simplicial set `A + A^T - A*A^T` (blended by `set_op_mix_ratio`).
/// Returns `(graph, sigmas, rhos)`.
pub fn fuzzy_simplicial_set(
  knn : KnnResult,
  local_connectivity~ : Double = 1.0,
  set_op_mix_ratio~ : Double = 1.0,
  bandwidth~ : Double = 1.0,
) -> (SparseGraph, Array[Double], Array[Double]) raise ManifoldError {
  let (sigmas, rhos) = smooth_knn_dist(knn, local_connectivity~, bandwidth~)
  let directed = compute_membership_strengths(knn, sigmas, rhos)
  let sym = directed.symmetrize_fuzzy_union(set_op_mix_ratio~)
  (sym, sigmas, rhos)
}

///|
/// Resets each row's maximum weight to 1.0 to restore local connectivity after graph intersection.
pub fn reset_local_connectivity(graph : SparseGraph) -> SparseGraph {
  let n = graph.n_rows
  let new_data = graph.data.copy()
  for r = 0; r < n; r = r + 1 {
    let start = graph.indptr[r]
    let end = graph.indptr[r + 1]
    let mut row_max = 0.0
    for p = start; p < end; p = p + 1 {
      if new_data[p] > row_max {
        row_max = new_data[p]
      }
    }
    if row_max > 0.0 {
      for p = start; p < end; p = p + 1 {
        new_data[p] = new_data[p] / row_max
      }
    }
  }
  {
    n_rows: graph.n_rows,
    n_cols: graph.n_cols,
    indptr: graph.indptr.copy(),
    indices: graph.indices.copy(),
    data: new_data,
  }
}

///|
/// Supervised fuzzy set intersection with class labels (`target_weight` in `[0, 1]`).
/// Edges connecting different labels are attenuated by `(1 - target_weight)`;
/// same-label edges are kept or boosted, followed by `reset_local_connectivity`.
pub fn categorical_simplicial_set_intersection(
  graph : SparseGraph,
  labels : Array[Int32],
  target_weight~ : Double = 0.5,
  unknown_label~ : Int32 = -1,
) -> SparseGraph raise ManifoldError {
  if graph.n_rows != graph.n_cols || labels.length() != graph.n_rows {
    raise ManifoldError::InvalidShape(
      "Graph size (\{graph.n_rows}, \{graph.n_cols}) does not match labels length \{labels.length()}",
    )
  }
  if target_weight < 0.0 || target_weight > 1.0 {
    raise ManifoldError::InvalidParameter(
      "target_weight must be in [0.0, 1.0], got \{target_weight}",
    )
  }
  let far_dist = 1.0 - target_weight
  let indptr = graph.indptr.copy()
  let indices : Array[Int32] = []
  let data : Array[Double] = []
  let new_indptr = Array::make(graph.n_rows + 1, 0)
  for r = 0; r < graph.n_rows; r = r + 1 {
    let lr = labels[r]
    for p = indptr[r]; p < indptr[r + 1]; p = p + 1 {
      let c = graph.indices[p]
      let lc = labels[c]
      let mut w = graph.data[p]
      if lr != unknown_label && lc != unknown_label {
        if lr != lc {
          w = w * far_dist
        }
      }
      if w > 0.0 {
        indices.push(c)
        data.push(w)
      }
    }
    new_indptr[r + 1] = indices.length()
  }
  let intersected : SparseGraph = {
    n_rows: graph.n_rows,
    n_cols: graph.n_cols,
    indptr: new_indptr,
    indices,
    data,
  }
  reset_local_connectivity(intersected)
}
