///|
/// Quality summary for a low-dimensional embedding compared against its high-dimensional input.
#derive(Eq, @debug.Debug)
pub(all) struct EmbeddingReport {
  algorithm : String
  n_samples : Int32
  input_dim : Int32
  embed_dim : Int32
  n_neighbors : Int32
  trustworthiness : Double
  continuity : Double
  knn_recall : Double
  silhouette : Double?
  kl_divergence : Double?
}

///|
fn sort_dist_indices(
  dists : Array[Double],
  idxs : Array[Int32],
  lo : Int32,
  hi : Int32,
) -> Unit {
  if hi - lo <= 1 {
    return
  }
  let mut i = lo
  let mut j = hi - 1
  let pivot = dists[(lo + hi) / 2]
  while i <= j {
    while dists[i] < pivot {
      i += 1
    }
    while dists[j] > pivot {
      j -= 1
    }
    if i <= j {
      let td = dists[i]
      dists[i] = dists[j]
      dists[j] = td
      let ti = idxs[i]
      idxs[i] = idxs[j]
      idxs[j] = ti
      i += 1
      j -= 1
    }
  }
  if lo < j + 1 {
    sort_dist_indices(dists, idxs, lo, j + 1)
  }
  if i < hi {
    sort_dist_indices(dists, idxs, i, hi)
  }
}

///|
fn compute_nonself_rank_row(
  x : Matrix,
  row_i : Int32,
  metric : DistanceMetric,
) -> (Array[Int32], Array[Int32]) {
  // Returns (sorted_neighbor_indices[0..n-2], rank_of_node[0..n-1] where self = -1)
  let n = x.rows
  let d = x.cols
  let m = n - 1
  let dists = Array::make(m, 0.0)
  let idxs = Array::make(m, 0)
  let off_i = row_i * d
  let mut pos = 0
  for j = 0; j < n; j = j + 1 {
    if j == row_i {
      continue
    }
    dists[pos] = dist_raw(x.data, off_i, x.data, j * d, d, metric)
    idxs[pos] = j
    pos += 1
  }
  sort_dist_indices(dists, idxs, 0, m)
  let rank = Array::make(n, -1)
  for r = 0; r < m; r = r + 1 {
    rank[idxs[r]] = r
  }
  (idxs, rank)
}

///|
/// Computes Venna & Kaski Trustworthiness in `[0.0, 1.0]` (matching `sklearn.manifold.trustworthiness`).
pub fn trustworthiness(
  x : Matrix,
  emb : Matrix,
  n_neighbors~ : Int32 = 5,
  metric~ : DistanceMetric = Euclidean,
) -> Double raise ManifoldError {
  x.validate_finite()
  emb.validate_finite()
  validate_metric(metric)
  if x.rows != emb.rows {
    raise ManifoldError::InvalidShape(
      "Sample count mismatch: x.rows=\{x.rows} vs emb.rows=\{emb.rows}",
    )
  }
  let n = x.rows
  if n < 4 {
    raise ManifoldError::InvalidShape(
      "trustworthiness requires at least 4 samples, got \{n}",
    )
  }
  if n_neighbors < 1 || 2 * n_neighbors >= n {
    raise ManifoldError::InvalidParameter(
      "n_neighbors=\{n_neighbors} must satisfy 1 <= n_neighbors < n / 2 for n=\{n}",
    )
  }
  let denom = n.to_double() *
    n_neighbors.to_double() *
    (2 * n - 3 * n_neighbors - 1).to_double()
  if denom <= 0.0 {
    return 1.0
  }
  let mut penalty = 0.0
  for i = 0; i < n; i = i + 1 {
    let (_, orig_rank) = compute_nonself_rank_row(x, i, metric)
    let (emb_sorted, _) = compute_nonself_rank_row(emb, i, Euclidean)
    for m = 0; m < n_neighbors; m = m + 1 {
      let nb = emb_sorted[m]
      let r = orig_rank[nb]
      if r >= n_neighbors {
        penalty = penalty + (r - n_neighbors + 1).to_double()
      }
    }
  }
  let score = 1.0 - 2.0 * penalty / denom
  if score < 0.0 {
    0.0
  } else if score > 1.0 {
    1.0
  } else {
    score
  }
}

///|
/// Computes Venna & Kaski Continuity in `[0.0, 1.0]` (penalizes true high-D neighbors lost in low-D).
pub fn continuity(
  x : Matrix,
  emb : Matrix,
  n_neighbors~ : Int32 = 5,
  metric~ : DistanceMetric = Euclidean,
) -> Double raise ManifoldError {
  x.validate_finite()
  emb.validate_finite()
  validate_metric(metric)
  if x.rows != emb.rows {
    raise ManifoldError::InvalidShape(
      "Sample count mismatch: x.rows=\{x.rows} vs emb.rows=\{emb.rows}",
    )
  }
  let n = x.rows
  if n < 4 {
    raise ManifoldError::InvalidShape(
      "continuity requires at least 4 samples, got \{n}",
    )
  }
  if n_neighbors < 1 || 2 * n_neighbors >= n {
    raise ManifoldError::InvalidParameter(
      "n_neighbors=\{n_neighbors} must satisfy 1 <= n_neighbors < n / 2 for n=\{n}",
    )
  }
  let denom = n.to_double() *
    n_neighbors.to_double() *
    (2 * n - 3 * n_neighbors - 1).to_double()
  if denom <= 0.0 {
    return 1.0
  }
  let mut penalty = 0.0
  for i = 0; i < n; i = i + 1 {
    let (orig_sorted, _) = compute_nonself_rank_row(x, i, metric)
    let (_, emb_rank) = compute_nonself_rank_row(emb, i, Euclidean)
    for m = 0; m < n_neighbors; m = m + 1 {
      let nb = orig_sorted[m]
      let r = emb_rank[nb]
      if r >= n_neighbors {
        penalty = penalty + (r - n_neighbors + 1).to_double()
      }
    }
  }
  let score = 1.0 - 2.0 * penalty / denom
  if score < 0.0 {
    0.0
  } else if score > 1.0 {
    1.0
  } else {
    score
  }
}

///|
/// Computes average `k`-nearest-neighbor recall between high-D input `x` and low-D embedding `emb`.
pub fn knn_recall(
  x : Matrix,
  emb : Matrix,
  k~ : Int32 = 10,
  metric~ : DistanceMetric = Euclidean,
) -> Double raise ManifoldError {
  if x.rows != emb.rows {
    raise ManifoldError::InvalidShape(
      "Sample count mismatch: x.rows=\{x.rows} vs emb.rows=\{emb.rows}",
    )
  }
  let n = x.rows
  if n < 2 || k < 1 || k >= n {
    raise ManifoldError::InvalidParameter(
      "k=\{k} must be in [1, \{n - 1}] for knn_recall",
    )
  }
  let orig_knn = knn_exact(x, k, metric, include_self=false)
  let emb_knn = knn_exact(emb, k, Euclidean, include_self=false)
  knn_agreement(emb_knn, orig_knn)
}

///|
/// Computes mean Silhouette coefficient in `[-1.0, 1.0]` given cluster `labels`.
pub fn silhouette_score(
  emb : Matrix,
  labels : Array[Int32],
  metric~ : DistanceMetric = Euclidean,
) -> Double raise ManifoldError {
  emb.validate_finite()
  validate_metric(metric)
  let n = emb.rows
  if labels.length() != n {
    raise ManifoldError::InvalidShape(
      "labels length \{labels.length()} != emb.rows \{n}",
    )
  }
  if n < 2 {
    raise ManifoldError::InvalidShape(
      "silhouette_score requires at least 2 samples",
    )
  }
  // Collect unique labels
  let uniq : Array[Int32] = []
  let label_pos = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let lbl = labels[i]
    let mut found = -1
    for c = 0; c < uniq.length(); c = c + 1 {
      if uniq[c] == lbl {
        found = c
        break
      }
    }
    if found == -1 {
      found = uniq.length()
      uniq.push(lbl)
    }
    label_pos[i] = found
  }
  let n_clusters = uniq.length()
  if n_clusters < 2 || n_clusters >= n {
    raise ManifoldError::InvalidParameter(
      "Number of distinct labels must be in [2, n_samples - 1], got \{n_clusters}",
    )
  }
  let cluster_counts = Array::make(n_clusters, 0)
  for i = 0; i < n; i = i + 1 {
    cluster_counts[label_pos[i]] = cluster_counts[label_pos[i]] + 1
  }
  let d = emb.cols
  let mut total_s = 0.0
  for i = 0; i < n; i = i + 1 {
    let ci = label_pos[i]
    if cluster_counts[ci] <= 1 {
      continue
    }
    let sum_to = Array::make(n_clusters, 0.0)
    let off_i = i * d
    for j = 0; j < n; j = j + 1 {
      if i == j {
        continue
      }
      let dist = dist_raw(emb.data, off_i, emb.data, j * d, d, metric)
      let cj = label_pos[j]
      sum_to[cj] = sum_to[cj] + dist
    }
    let a_i = sum_to[ci] / (cluster_counts[ci] - 1).to_double()
    let mut b_i = 1.0e30
    for c = 0; c < n_clusters; c = c + 1 {
      if c == ci || cluster_counts[c] == 0 {
        continue
      }
      let mean_c = sum_to[c] / cluster_counts[c].to_double()
      if mean_c < b_i {
        b_i = mean_c
      }
    }
    let denom = if a_i > b_i { a_i } else { b_i }
    if denom > 0.0 {
      total_s = total_s + (b_i - a_i) / denom
    }
  }
  total_s / n.to_double()
}

///|
/// Evaluates an embedding against `x` and optional cluster `labels`, returning an `EmbeddingReport`.
pub fn evaluate_embedding(
  x : Matrix,
  emb : Matrix,
  algorithm~ : String = "umap",
  n_neighbors~ : Int32 = 10,
  metric~ : DistanceMetric = Euclidean,
  labels~ : Array[Int32]? = None,
  kl_divergence~ : Double? = None,
) -> EmbeddingReport raise ManifoldError {
  let max_trust_k = (x.rows - 1) / 2
  let k_eval = if n_neighbors <= max_trust_k {
    n_neighbors
  } else if max_trust_k >= 1 {
    max_trust_k
  } else {
    1
  }
  let trust = trustworthiness(x, emb, n_neighbors=k_eval, metric~)
  let cont = continuity(x, emb, n_neighbors=k_eval, metric~)
  let k_rec = if n_neighbors < x.rows { n_neighbors } else { x.rows - 1 }
  let recall = knn_recall(x, emb, k=k_rec, metric~)
  let sil = match labels {
    Some(lbls) => Some(silhouette_score(emb, lbls))
    None => None
  }
  {
    algorithm,
    n_samples: x.rows,
    input_dim: x.cols,
    embed_dim: emb.cols,
    n_neighbors: k_eval,
    trustworthiness: trust,
    continuity: cont,
    knn_recall: recall,
    silhouette: sil,
    kl_divergence,
  }
}

///|
fn json_escape(s : String) -> String {
  let sb = StringBuilder()
  for ch in s {
    if ch == '"' {
      sb.write_string("\\\"")
    } else if ch == '\\' {
      sb.write_string("\\\\")
    } else if ch == '\n' {
      sb.write_string("\\n")
    } else if ch == '\r' {
      sb.write_string("\\r")
    } else if ch == '\t' {
      sb.write_string("\\t")
    } else {
      sb.write_char(ch)
    }
  }
  sb.to_string()
}

///|
/// Serializes an `EmbeddingReport` to formatted JSON.
pub fn report_to_json(report : EmbeddingReport) -> String {
  let sb = StringBuilder()
  sb.write_string("{\n")
  sb.write_string("  \"algorithm\": \"\{json_escape(report.algorithm)}\",\n")
  sb.write_string("  \"n_samples\": \{report.n_samples},\n")
  sb.write_string("  \"input_dim\": \{report.input_dim},\n")
  sb.write_string("  \"embed_dim\": \{report.embed_dim},\n")
  sb.write_string("  \"n_neighbors\": \{report.n_neighbors},\n")
  sb.write_string("  \"trustworthiness\": \{report.trustworthiness},\n")
  sb.write_string("  \"continuity\": \{report.continuity},\n")
  sb.write_string("  \"knn_recall\": \{report.knn_recall},\n")
  match report.silhouette {
    Some(s) => sb.write_string("  \"silhouette\": \{s},\n")
    None => sb.write_string("  \"silhouette\": null,\n")
  }
  match report.kl_divergence {
    Some(k) => sb.write_string("  \"kl_divergence\": \{k}\n")
    None => sb.write_string("  \"kl_divergence\": null\n")
  }
  sb.write_string("}")
  sb.to_string()
}
