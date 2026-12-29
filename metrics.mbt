///|
/// Supported pairwise distance / dissimilarity metrics.
#derive(Eq, @debug.Debug)
pub(all) enum DistanceMetric {
  Euclidean
  SqEuclidean
  Manhattan
  Chebyshev
  Cosine
  Correlation
  Minkowski(Double)
  Canberra
  BrayCurtis
  Hamming
  Jaccard
}

///|
pub fn DistanceMetric::name(self : DistanceMetric) -> String {
  match self {
    Euclidean => "euclidean"
    SqEuclidean => "sqeuclidean"
    Manhattan => "manhattan"
    Chebyshev => "chebyshev"
    Cosine => "cosine"
    Correlation => "correlation"
    Minkowski(_) => "minkowski"
    Canberra => "canberra"
    BrayCurtis => "braycurtis"
    Hamming => "hamming"
    Jaccard => "jaccard"
  }
}

///|
pub fn DistanceMetric::parse(
  name : String,
  p~ : Double = 2.0,
) -> DistanceMetric raise ManifoldError {
  let key = name.trim().to_lower()
  match key {
    "euclidean" | "l2" => DistanceMetric::Euclidean
    "sqeuclidean" | "sq_euclidean" => DistanceMetric::SqEuclidean
    "manhattan" | "cityblock" | "l1" => DistanceMetric::Manhattan
    "chebyshev" | "linf" => DistanceMetric::Chebyshev
    "cosine" => DistanceMetric::Cosine
    "correlation" => DistanceMetric::Correlation
    "minkowski" => {
      if !is_finite_f64(p) || p <= 0.0 {
        raise ManifoldError::InvalidParameter(
          "Minkowski exponent p must be finite and > 0, got \{p}",
        )
      }
      DistanceMetric::Minkowski(p)
    }
    "canberra" => DistanceMetric::Canberra
    "braycurtis" | "bray_curtis" => DistanceMetric::BrayCurtis
    "hamming" => DistanceMetric::Hamming
    "jaccard" => DistanceMetric::Jaccard
    _ =>
      raise ManifoldError::InvalidParameter(
        "Unknown distance metric: '\{name}'",
      )
  }
}

///|
pub fn validate_metric(metric : DistanceMetric) -> Unit raise ManifoldError {
  match metric {
    Minkowski(p) =>
      if !is_finite_f64(p) || p <= 0.0 {
        raise ManifoldError::InvalidParameter(
          "Minkowski exponent p must be finite and > 0, got \{p}",
        )
      }
    _ => ()
  }
}

///|
fn dist_raw_euclidean(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut acc = 0.0
  for k = 0; k < d; k = k + 1 {
    let diff = a[off_a + k] - b[off_b + k]
    acc = acc + diff * diff
  }
  acc.sqrt()
}

///|
fn dist_raw_sqeuclidean(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut acc = 0.0
  for k = 0; k < d; k = k + 1 {
    let diff = a[off_a + k] - b[off_b + k]
    acc = acc + diff * diff
  }
  acc
}

///|
fn dist_raw_manhattan(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut acc = 0.0
  for k = 0; k < d; k = k + 1 {
    acc = acc + (a[off_a + k] - b[off_b + k]).abs()
  }
  acc
}

///|
fn dist_raw_chebyshev(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut mx = 0.0
  for k = 0; k < d; k = k + 1 {
    let v = (a[off_a + k] - b[off_b + k]).abs()
    if v > mx {
      mx = v
    }
  }
  mx
}

///|
fn dist_raw_cosine(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut dot = 0.0
  let mut na = 0.0
  let mut nb = 0.0
  for k = 0; k < d; k = k + 1 {
    let x = a[off_a + k]
    let y = b[off_b + k]
    dot = dot + x * y
    na = na + x * x
    nb = nb + y * y
  }
  if na == 0.0 && nb == 0.0 {
    return 0.0
  }
  if na == 0.0 || nb == 0.0 {
    return 1.0
  }
  let mut cos_sim = dot / (na * nb).sqrt()
  if cos_sim > 1.0 {
    cos_sim = 1.0
  } else if cos_sim < -1.0 {
    cos_sim = -1.0
  }
  let dist = 1.0 - cos_sim
  if dist < 0.0 {
    0.0
  } else {
    dist
  }
}

///|
fn dist_raw_correlation(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  if d == 0 {
    return 0.0
  }
  let inv = 1.0 / d.to_double()
  let mut ma = 0.0
  let mut mb = 0.0
  for k = 0; k < d; k = k + 1 {
    ma = ma + a[off_a + k]
    mb = mb + b[off_b + k]
  }
  ma = ma * inv
  mb = mb * inv
  let mut dot = 0.0
  let mut na = 0.0
  let mut nb = 0.0
  for k = 0; k < d; k = k + 1 {
    let x = a[off_a + k] - ma
    let y = b[off_b + k] - mb
    dot = dot + x * y
    na = na + x * x
    nb = nb + y * y
  }
  if na == 0.0 && nb == 0.0 {
    return 0.0
  }
  if na == 0.0 || nb == 0.0 {
    return 1.0
  }
  let mut corr = dot / (na * nb).sqrt()
  if corr > 1.0 {
    corr = 1.0
  } else if corr < -1.0 {
    corr = -1.0
  }
  let dist = 1.0 - corr
  if dist < 0.0 {
    0.0
  } else {
    dist
  }
}

///|
fn dist_raw_minkowski(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
  p : Double,
) -> Double {
  if p == 1.0 {
    return dist_raw_manhattan(a, off_a, b, off_b, d)
  }
  if p == 2.0 {
    return dist_raw_euclidean(a, off_a, b, off_b, d)
  }
  let mut acc = 0.0
  for k = 0; k < d; k = k + 1 {
    let diff = (a[off_a + k] - b[off_b + k]).abs()
    if diff > 0.0 {
      acc = acc + @math.pow(diff, p)
    }
  }
  if acc == 0.0 {
    0.0
  } else {
    @math.pow(acc, 1.0 / p)
  }
}

///|
fn dist_raw_canberra(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut acc = 0.0
  for k = 0; k < d; k = k + 1 {
    let x = a[off_a + k]
    let y = b[off_b + k]
    let denom = x.abs() + y.abs()
    if denom > 0.0 {
      acc = acc + (x - y).abs() / denom
    }
  }
  acc
}

///|
fn dist_raw_braycurtis(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut num = 0.0
  let mut denom = 0.0
  for k = 0; k < d; k = k + 1 {
    let x = a[off_a + k]
    let y = b[off_b + k]
    num = num + (x - y).abs()
    denom = denom + (x + y).abs()
  }
  if denom == 0.0 {
    0.0
  } else {
    num / denom
  }
}

///|
fn dist_raw_hamming(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  if d == 0 {
    return 0.0
  }
  let mut mismatches = 0
  for k = 0; k < d; k = k + 1 {
    if a[off_a + k] != b[off_b + k] {
      mismatches += 1
    }
  }
  mismatches.to_double() / d.to_double()
}

///|
fn dist_raw_jaccard(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
) -> Double {
  let mut n_neq = 0
  let mut n_union = 0
  for k = 0; k < d; k = k + 1 {
    let x_nz = a[off_a + k] != 0.0
    let y_nz = b[off_b + k] != 0.0
    if x_nz || y_nz {
      n_union += 1
      if x_nz != y_nz {
        n_neq += 1
      }
    }
  }
  if n_union == 0 {
    0.0
  } else {
    n_neq.to_double() / n_union.to_double()
  }
}

///|
fn dist_raw(
  a : Array[Double],
  off_a : Int32,
  b : Array[Double],
  off_b : Int32,
  d : Int32,
  metric : DistanceMetric,
) -> Double {
  match metric {
    Euclidean => dist_raw_euclidean(a, off_a, b, off_b, d)
    SqEuclidean => dist_raw_sqeuclidean(a, off_a, b, off_b, d)
    Manhattan => dist_raw_manhattan(a, off_a, b, off_b, d)
    Chebyshev => dist_raw_chebyshev(a, off_a, b, off_b, d)
    Cosine => dist_raw_cosine(a, off_a, b, off_b, d)
    Correlation => dist_raw_correlation(a, off_a, b, off_b, d)
    Minkowski(p) => dist_raw_minkowski(a, off_a, b, off_b, d, p)
    Canberra => dist_raw_canberra(a, off_a, b, off_b, d)
    BrayCurtis => dist_raw_braycurtis(a, off_a, b, off_b, d)
    Hamming => dist_raw_hamming(a, off_a, b, off_b, d)
    Jaccard => dist_raw_jaccard(a, off_a, b, off_b, d)
  }
}

///|
pub fn vector_distance(
  x : Array[Double],
  y : Array[Double],
  metric : DistanceMetric,
) -> Double raise ManifoldError {
  if x.length() != y.length() {
    raise ManifoldError::InvalidShape(
      "Vector length mismatch: \{x.length()} vs \{y.length()}",
    )
  }
  validate_metric(metric)
  dist_raw(x, 0, y, 0, x.length(), metric)
}

///|
pub fn row_distance(
  a : Matrix,
  row_a : Int32,
  b : Matrix,
  row_b : Int32,
  metric : DistanceMetric,
) -> Double raise ManifoldError {
  if a.cols != b.cols {
    raise ManifoldError::InvalidShape(
      "Column count mismatch: \{a.cols} vs \{b.cols}",
    )
  }
  if row_a < 0 || row_a >= a.rows || row_b < 0 || row_b >= b.rows {
    raise ManifoldError::InvalidShape("Row index out of bounds")
  }
  validate_metric(metric)
  dist_raw(a.data, row_a * a.cols, b.data, row_b * b.cols, a.cols, metric)
}

///|
/// Computes the symmetric `n x n` pairwise distance matrix for rows of `x`.
pub fn pairwise_distances(
  x : Matrix,
  metric : DistanceMetric,
) -> Matrix raise ManifoldError {
  validate_metric(metric)
  x.validate_finite()
  let n = x.rows
  let d = x.cols
  let out = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let off_i = i * d
    for j = i + 1; j < n; j = j + 1 {
      let dist = dist_raw(x.data, off_i, x.data, j * d, d, metric)
      out[i * n + j] = dist
      out[j * n + i] = dist
    }
  }
  { rows: n, cols: n, data: out, }
}

///|
/// Computes the `a.rows x b.rows` cross-distance matrix (`scipy.spatial.distance.cdist`).
pub fn cdist(
  a : Matrix,
  b : Matrix,
  metric : DistanceMetric,
) -> Matrix raise ManifoldError {
  if a.cols != b.cols {
    raise ManifoldError::InvalidShape(
      "cdist column mismatch: \{a.cols} vs \{b.cols}",
    )
  }
  validate_metric(metric)
  a.validate_finite()
  b.validate_finite()
  let d = a.cols
  let out = Array::make(a.rows * b.rows, 0.0)
  for i = 0; i < a.rows; i = i + 1 {
    let off_a = i * d
    for j = 0; j < b.rows; j = j + 1 {
      out[i * b.rows + j] = dist_raw(a.data, off_a, b.data, j * d, d, metric)
    }
  }
  { rows: a.rows, cols: b.rows, data: out, }
}
