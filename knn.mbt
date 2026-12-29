///|
fn knn_heap_push(
  dists : Array[Double],
  idxs : Array[Int32],
  flags : Array[Bool],
  base : Int32,
  len_ref : Array[Int32],
  node : Int32,
  cap : Int32,
  cand_dist : Double,
  cand_idx : Int32,
) -> Bool {
  let len = len_ref[node]
  // Reject duplicates
  for i = 0; i < len; i = i + 1 {
    if idxs[base + i] == cand_idx {
      return false
    }
  }
  if len < cap {
    let mut pos = len
    dists[base + pos] = cand_dist
    idxs[base + pos] = cand_idx
    flags[base + pos] = true
    len_ref[node] = len + 1
    // Sift up (max-heap by distance)
    while pos > 0 {
      let parent = (pos - 1) / 2
      if dists[base + parent] < dists[base + pos] {
        let td = dists[base + parent]
        let ti = idxs[base + parent]
        let tf = flags[base + parent]
        dists[base + parent] = dists[base + pos]
        idxs[base + parent] = idxs[base + pos]
        flags[base + parent] = flags[base + pos]
        dists[base + pos] = td
        idxs[base + pos] = ti
        flags[base + pos] = tf
        pos = parent
      } else {
        break
      }
    }
    return true
  }
  if cand_dist >= dists[base] {
    return false
  }
  // Replace root and sift down
  dists[base] = cand_dist
  idxs[base] = cand_idx
  flags[base] = true
  let mut pos = 0
  while true {
    let left = 2 * pos + 1
    if left >= cap {
      break
    }
    let right = left + 1
    let mut largest = left
    if right < cap && dists[base + right] > dists[base + left] {
      largest = right
    }
    if dists[base + largest] > dists[base + pos] {
      let td = dists[base + pos]
      let ti = idxs[base + pos]
      let tf = flags[base + pos]
      dists[base + pos] = dists[base + largest]
      idxs[base + pos] = idxs[base + largest]
      flags[base + pos] = flags[base + largest]
      dists[base + largest] = td
      idxs[base + largest] = ti
      flags[base + largest] = tf
      pos = largest
    } else {
      break
    }
  }
  true
}

///|
fn sort_neighbor_slice(
  dists : Array[Double],
  idxs : Array[Int32],
  base : Int32,
  len : Int32,
) -> Unit {
  for i = 1; i < len; i = i + 1 {
    let kd = dists[base + i]
    let ki = idxs[base + i]
    let mut j = i - 1
    while j >= 0 &&
          (
            dists[base + j] > kd ||
            (dists[base + j] == kd && idxs[base + j] > ki)
          ) {
      dists[base + j + 1] = dists[base + j]
      idxs[base + j + 1] = idxs[base + j]
      j -= 1
    }
    dists[base + j + 1] = kd
    idxs[base + j + 1] = ki
  }
}

///|
/// Computes exact `k`-nearest neighbors for every row of `x`.
/// When `include_self` is true (UMAP convention), column 0 is `(i, 0.0)` and
/// columns `1..k-1` are the `k-1` closest distinct neighbors.
pub fn knn_exact(
  x : Matrix,
  k : Int32,
  metric : DistanceMetric,
  include_self~ : Bool = true,
) -> KnnResult raise ManifoldError {
  validate_metric(metric)
  x.validate_finite()
  let n = x.rows
  let d = x.cols
  if n == 0 {
    raise ManifoldError::InvalidShape("Cannot compute KNN on empty matrix")
  }
  let max_k = if include_self { n } else { n - 1 }
  if k < 1 || k > max_k {
    raise ManifoldError::InvalidParameter(
      "k=\{k} out of valid range [1, \{max_k}] for n=\{n} (include_self=\{include_self})",
    )
  }
  let k_eff = if include_self { k - 1 } else { k }
  let out_idxs = Array::make(n * k, 0)
  let out_dists = Array::make(n * k, 0.0)
  if k_eff == 0 {
    for i = 0; i < n; i = i + 1 {
      out_idxs[i] = i
      out_dists[i] = 0.0
    }
    return { n_samples: n, k, indices: out_idxs, distances: out_dists, }
  }
  let heap_dists = Array::make(n * k_eff, 0.0)
  let heap_idxs = Array::make(n * k_eff, -1)
  let heap_flags = Array::make(n * k_eff, false)
  let lens = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let off_i = i * d
    let base_i = i * k_eff
    for j = i + 1; j < n; j = j + 1 {
      let dist = dist_raw(x.data, off_i, x.data, j * d, d, metric)
      let _ = knn_heap_push(
        heap_dists, heap_idxs, heap_flags, base_i, lens, i, k_eff, dist, j,
      )
      let _ = knn_heap_push(
        heap_dists,
        heap_idxs,
        heap_flags,
        j * k_eff,
        lens,
        j,
        k_eff,
        dist,
        i,
      )
    }
    sort_neighbor_slice(heap_dists, heap_idxs, base_i, k_eff)
    let out_base = i * k
    if include_self {
      out_idxs[out_base] = i
      out_dists[out_base] = 0.0
      for m = 0; m < k_eff; m = m + 1 {
        out_idxs[out_base + 1 + m] = heap_idxs[base_i + m]
        out_dists[out_base + 1 + m] = heap_dists[base_i + m]
      }
    } else {
      for m = 0; m < k_eff; m = m + 1 {
        out_idxs[out_base + m] = heap_idxs[base_i + m]
        out_dists[out_base + m] = heap_dists[base_i + m]
      }
    }
  }
  { n_samples: n, k, indices: out_idxs, distances: out_dists, }
}

///|
/// Computes exact `k`-nearest neighbors in `train` for each row of `queries`.
pub fn knn_exact_query(
  train : Matrix,
  queries : Matrix,
  k : Int32,
  metric : DistanceMetric,
) -> KnnResult raise ManifoldError {
  validate_metric(metric)
  train.validate_finite()
  queries.validate_finite()
  if train.cols != queries.cols {
    raise ManifoldError::InvalidShape(
      "Query dimension \{queries.cols} != train dimension \{train.cols}",
    )
  }
  if k < 1 || k > train.rows {
    raise ManifoldError::InvalidParameter(
      "k=\{k} out of valid range [1, \{train.rows}]",
    )
  }
  let n_q = queries.rows
  let n_t = train.rows
  let d = train.cols
  let heap_dists = Array::make(n_q * k, 0.0)
  let heap_idxs = Array::make(n_q * k, -1)
  let heap_flags = Array::make(n_q * k, false)
  let lens = Array::make(n_q, 0)
  for q = 0; q < n_q; q = q + 1 {
    let off_q = q * d
    let base_q = q * k
    for t = 0; t < n_t; t = t + 1 {
      let dist = dist_raw(queries.data, off_q, train.data, t * d, d, metric)
      let _ = knn_heap_push(
        heap_dists, heap_idxs, heap_flags, base_q, lens, q, k, dist, t,
      )
    }
    sort_neighbor_slice(heap_dists, heap_idxs, base_q, k)
  }
  { n_samples: n_q, k, indices: heap_idxs, distances: heap_dists, }
}

///|
fn rp_tree_split(
  x : Matrix,
  indices : Array[Int32],
  leaf_size : Int32,
  angular : Bool,
  depth : Int32,
  rng : Xoshiro256ss,
  leaves : Array[Array[Int32]],
) -> Unit {
  let m = indices.length()
  if m <= leaf_size || depth >= 48 {
    if m > 0 {
      leaves.push(indices)
    }
    return
  }
  let i1 = rng.next_int(m)
  let mut i2 = rng.next_int(m - 1)
  if i2 >= i1 {
    i2 += 1
  }
  let p1 = indices[i1]
  let p2 = indices[i2]
  let d = x.cols
  let off1 = p1 * d
  let off2 = p2 * d
  let hyperplane = Array::make(d, 0.0)
  let mut offset = 0.0
  if angular {
    let mut n1 = 0.0
    let mut n2 = 0.0
    for c = 0; c < d; c = c + 1 {
      let v1 = x.data[off1 + c]
      let v2 = x.data[off2 + c]
      n1 = n1 + v1 * v1
      n2 = n2 + v2 * v2
    }
    let inv1 = if n1 > 1.0e-15 { 1.0 / n1.sqrt() } else { 1.0 }
    let inv2 = if n2 > 1.0e-15 { 1.0 / n2.sqrt() } else { 1.0 }
    for c = 0; c < d; c = c + 1 {
      hyperplane[c] = x.data[off1 + c] * inv1 - x.data[off2 + c] * inv2
    }
  } else {
    for c = 0; c < d; c = c + 1 {
      let v1 = x.data[off1 + c]
      let v2 = x.data[off2 + c]
      let h = v1 - v2
      hyperplane[c] = h
      offset = offset - h * 0.5 * (v1 + v2)
    }
  }
  let left : Array[Int32] = []
  let right : Array[Int32] = []
  for idx in indices {
    let off = idx * d
    let mut margin = offset
    for c = 0; c < d; c = c + 1 {
      margin = margin + hyperplane[c] * x.data[off + c]
    }
    if margin.abs() <= 1.0e-12 {
      if rng.next_int(2) == 0 {
        left.push(idx)
      } else {
        right.push(idx)
      }
    } else if margin < 0.0 {
      left.push(idx)
    } else {
      right.push(idx)
    }
  }
  if left.length() == 0 || right.length() == 0 {
    // Fallback balanced random split when points coincide on the hyperplane
    let mid = m / 2
    let l2 = Array::makei(mid, fn(i) { indices[i] })
    let r2 = Array::makei(m - mid, fn(i) { indices[mid + i] })
    rp_tree_split(x, l2, leaf_size, angular, depth + 1, rng, leaves)
    rp_tree_split(x, r2, leaf_size, angular, depth + 1, rng, leaves)
    return
  }
  rp_tree_split(x, left, leaf_size, angular, depth + 1, rng, leaves)
  rp_tree_split(x, right, leaf_size, angular, depth + 1, rng, leaves)
}

///|
/// Builds a forest of Random Projection trees, returning each tree's leaf point-index clusters.
pub fn build_rp_forest(
  x : Matrix,
  n_trees : Int32,
  leaf_size : Int32,
  metric : DistanceMetric,
  seed~ : UInt64 = 42UL,
) -> Array[Array[Array[Int32]]] raise ManifoldError {
  x.validate_finite()
  if n_trees < 1 || leaf_size < 2 {
    raise ManifoldError::InvalidParameter(
      "n_trees >= 1 and leaf_size >= 2 required",
    )
  }
  let angular = match metric {
    Cosine | Correlation => true
    _ => false
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let forest : Array[Array[Array[Int32]]] = []
  for _t = 0; _t < n_trees; _t = _t + 1 {
    let all_idx = Array::makei(x.rows, fn(i) { i })
    let leaves : Array[Array[Int32]] = []
    rp_tree_split(x, all_idx, leaf_size, angular, 0, rng, leaves)
    forest.push(leaves)
  }
  forest
}

///|
/// Approximate k-nearest neighbors via Random Projection Forest initialization + NN-Descent.
pub fn knn_nndescent(
  x : Matrix,
  k : Int32,
  metric : DistanceMetric,
  include_self~ : Bool = true,
  n_trees~ : Int32 = 8,
  max_iters~ : Int32 = 12,
  delta~ : Double = 0.001,
  max_candidates~ : Int32 = 60,
  seed~ : UInt64 = 42UL,
) -> KnnResult raise ManifoldError {
  validate_metric(metric)
  x.validate_finite()
  let n = x.rows
  let d = x.cols
  if n == 0 {
    raise ManifoldError::InvalidShape("Cannot run NN-Descent on empty matrix")
  }
  let max_k = if include_self { n } else { n - 1 }
  if k < 1 || k > max_k {
    raise ManifoldError::InvalidParameter(
      "k=\{k} out of valid range [1, \{max_k}] for n=\{n}",
    )
  }
  let k_eff = if include_self { k - 1 } else { k }
  if k_eff == 0 {
    let out_idxs = Array::makei(n, fn(i) { i })
    let out_dists = Array::make(n, 0.0)
    return { n_samples: n, k, indices: out_idxs, distances: out_dists, }
  }
  if n <= k_eff + 1 || n <= 32 {
    return knn_exact(x, k, metric, include_self~)
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let heap_dists = Array::make(n * k_eff, 0.0)
  let heap_idxs = Array::make(n * k_eff, -1)
  let heap_flags = Array::make(n * k_eff, false)
  let lens = Array::make(n, 0)
  // Step 1: Random Projection Tree leaf initialization
  let leaf_size = {
    let raw = k_eff * 2
    if raw < 12 {
      12
    } else if raw > 48 {
      48
    } else {
      raw
    }
  }
  let trees = build_rp_forest(x, n_trees, leaf_size, metric, seed~)
  for tree in trees {
    for leaf in tree {
      let m = leaf.length()
      for a = 0; a < m; a = a + 1 {
        let u = leaf[a]
        let off_u = u * d
        let base_u = u * k_eff
        for b = a + 1; b < m; b = b + 1 {
          let v = leaf[b]
          let dist = dist_raw(x.data, off_u, x.data, v * d, d, metric)
          let _ = knn_heap_push(
            heap_dists, heap_idxs, heap_flags, base_u, lens, u, k_eff, dist, v,
          )
          let _ = knn_heap_push(
            heap_dists,
            heap_idxs,
            heap_flags,
            v * k_eff,
            lens,
            v,
            k_eff,
            dist,
            u,
          )
        }
      }
    }
  }
  // Step 2: Fill any under-populated heaps with random distinct samples
  for u = 0; u < n; u = u + 1 {
    let off_u = u * d
    let base_u = u * k_eff
    let mut tries = 0
    while lens[u] < k_eff && tries < k_eff * 6 {
      tries += 1
      let v = rng.next_int(n)
      if v != u {
        let dist = dist_raw(x.data, off_u, x.data, v * d, d, metric)
        let _ = knn_heap_push(
          heap_dists, heap_idxs, heap_flags, base_u, lens, u, k_eff, dist, v,
        )
      }
    }
  }
  // Step 3: NN-Descent local join iterations
  let cand_cap = if max_candidates < k_eff { k_eff } else { max_candidates }
  let threshold = (delta * n.to_double() * k_eff.to_double()).to_int()
  for _iter = 0; _iter < max_iters; _iter = _iter + 1 {
    let new_cands : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
    let old_cands : Array[Array[Int32]] = Array::makei(n, fn(_) { [] })
    for u = 0; u < n; u = u + 1 {
      let base_u = u * k_eff
      let len_u = lens[u]
      for m = 0; m < len_u; m = m + 1 {
        let v = heap_idxs[base_u + m]
        if v < 0 {
          continue
        }
        if heap_flags[base_u + m] {
          heap_flags[base_u + m] = false
          if new_cands[u].length() < cand_cap {
            new_cands[u].push(v)
          }
          if new_cands[v].length() < cand_cap {
            new_cands[v].push(u)
          }
        } else {
          if old_cands[u].length() < cand_cap {
            old_cands[u].push(v)
          }
          if old_cands[v].length() < cand_cap {
            old_cands[v].push(u)
          }
        }
      }
    }
    let mut updates = 0
    for u = 0; u < n; u = u + 1 {
      let news = new_cands[u]
      let olds = old_cands[u]
      let n_new = news.length()
      let n_old = olds.length()
      for i = 0; i < n_new; i = i + 1 {
        let p = news[i]
        let off_p = p * d
        let base_p = p * k_eff
        for j = i + 1; j < n_new; j = j + 1 {
          let q = news[j]
          if p == q {
            continue
          }
          let dist = dist_raw(x.data, off_p, x.data, q * d, d, metric)
          if knn_heap_push(
              heap_dists, heap_idxs, heap_flags, base_p, lens, p, k_eff, dist, q,
            ) {
            updates += 1
          }
          if knn_heap_push(
              heap_dists,
              heap_idxs,
              heap_flags,
              q * k_eff,
              lens,
              q,
              k_eff,
              dist,
              p,
            ) {
            updates += 1
          }
        }
        for j = 0; j < n_old; j = j + 1 {
          let q = olds[j]
          if p == q {
            continue
          }
          let dist = dist_raw(x.data, off_p, x.data, q * d, d, metric)
          if knn_heap_push(
              heap_dists, heap_idxs, heap_flags, base_p, lens, p, k_eff, dist, q,
            ) {
            updates += 1
          }
          if knn_heap_push(
              heap_dists,
              heap_idxs,
              heap_flags,
              q * k_eff,
              lens,
              q,
              k_eff,
              dist,
              p,
            ) {
            updates += 1
          }
        }
      }
    }
    if updates <= threshold {
      break
    }
  }
  // Step 4: Sort rows ascending and prepend self if requested
  let out_idxs = Array::make(n * k, 0)
  let out_dists = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    let base_i = i * k_eff
    sort_neighbor_slice(heap_dists, heap_idxs, base_i, k_eff)
    let out_base = i * k
    if include_self {
      out_idxs[out_base] = i
      out_dists[out_base] = 0.0
      for m = 0; m < k_eff; m = m + 1 {
        out_idxs[out_base + 1 + m] = heap_idxs[base_i + m]
        out_dists[out_base + 1 + m] = heap_dists[base_i + m]
      }
    } else {
      for m = 0; m < k_eff; m = m + 1 {
        out_idxs[out_base + m] = heap_idxs[base_i + m]
        out_dists[out_base + m] = heap_dists[base_i + m]
      }
    }
  }
  { n_samples: n, k, indices: out_idxs, distances: out_dists, }
}

///|
/// Computes `k`-nearest neighbors using exact search for small datasets (`n <= exact_threshold`)
/// and NN-Descent for larger datasets.
pub fn compute_knn(
  x : Matrix,
  k : Int32,
  metric : DistanceMetric,
  include_self~ : Bool = true,
  seed~ : UInt64 = 42UL,
  exact_threshold~ : Int32 = 256,
) -> KnnResult raise ManifoldError {
  if x.rows <= exact_threshold {
    knn_exact(x, k, metric, include_self~)
  } else {
    knn_nndescent(x, k, metric, include_self~, seed~)
  }
}

///|
/// Measures fraction of exact neighbors recovered by an approximate KNN result.
pub fn knn_agreement(
  approx : KnnResult,
  exact : KnnResult,
) -> Double raise ManifoldError {
  if approx.n_samples != exact.n_samples || approx.k != exact.k {
    raise ManifoldError::InvalidShape("KNN result shapes do not match")
  }
  if approx.n_samples == 0 || approx.k == 0 {
    return 1.0
  }
  let mut hits = 0
  let total = approx.n_samples * approx.k
  for i = 0; i < approx.n_samples; i = i + 1 {
    let base = i * approx.k
    for a = 0; a < approx.k; a = a + 1 {
      let cand = approx.indices[base + a]
      for b = 0; b < exact.k; b = b + 1 {
        if exact.indices[base + b] == cand {
          hits += 1
          break
        }
      }
    }
  }
  hits.to_double() / total.to_double()
}
