///|
/// Errors raised by manifold learning, distance computation, optimization, and I/O operations.
#derive(Eq, @debug.Debug)
pub(all) suberror ManifoldError {
  InvalidShape(String)
  InvalidParameter(String)
  ConvergenceError(String)
  IoError(String)
  UnsupportedFormat(String)
}

///|
/// Dense row-major 2D matrix of `Double` values (`rows x cols`).
#derive(Eq, @debug.Debug)
pub(all) struct Matrix {
  rows : Int32
  cols : Int32
  data : Array[Double]
}

///|
pub fn Matrix::new(
  rows : Int32,
  cols : Int32,
  data : Array[Double],
) -> Matrix raise ManifoldError {
  if rows < 0 || cols < 0 {
    raise ManifoldError::InvalidShape(
      "Matrix dimensions must be non-negative, got (\{rows}, \{cols})",
    )
  }
  if data.length() != rows * cols {
    raise ManifoldError::InvalidShape(
      "Expected \{rows * cols} elements for (\{rows}, \{cols}) matrix, got \{data.length()}",
    )
  }
  { rows, cols, data, }
}

///|
pub fn Matrix::zeros(rows : Int32, cols : Int32) -> Matrix raise ManifoldError {
  if rows < 0 || cols < 0 {
    raise ManifoldError::InvalidShape(
      "Matrix dimensions must be non-negative, got (\{rows}, \{cols})",
    )
  }
  { rows, cols, data: Array::make(rows * cols, 0.0), }
}

///|
pub fn Matrix::filled(
  rows : Int32,
  cols : Int32,
  value : Double,
) -> Matrix raise ManifoldError {
  if rows < 0 || cols < 0 {
    raise ManifoldError::InvalidShape(
      "Matrix dimensions must be non-negative, got (\{rows}, \{cols})",
    )
  }
  { rows, cols, data: Array::make(rows * cols, value), }
}

///|
pub fn Matrix::from_rows(
  rows_data : Array[Array[Double]],
) -> Matrix raise ManifoldError {
  let rows = rows_data.length()
  if rows == 0 {
    return { rows: 0, cols: 0, data: [], }
  }
  let cols = rows_data[0].length()
  let data : Array[Double] = Array(capacity=rows * cols)
  for r = 0; r < rows; r = r + 1 {
    if rows_data[r].length() != cols {
      raise ManifoldError::InvalidShape(
        "Ragged input at row \{r}: expected \{cols} columns, got \{rows_data[r].length()}",
      )
    }
    for c = 0; c < cols; c = c + 1 {
      data.push(rows_data[r][c])
    }
  }
  { rows, cols, data, }
}

///|
pub fn Matrix::from_flat(
  rows : Int32,
  cols : Int32,
  flat : Array[Double],
) -> Matrix raise ManifoldError {
  Matrix::new(rows, cols, flat.copy())
}

///|
pub fn Matrix::get(self : Matrix, r : Int32, c : Int32) -> Double {
  self.data[r * self.cols + c]
}

///|
pub fn Matrix::set(self : Matrix, r : Int32, c : Int32, value : Double) -> Unit {
  self.data[r * self.cols + c] = value
}

///|
pub fn Matrix::add_at(
  self : Matrix,
  r : Int32,
  c : Int32,
  delta : Double,
) -> Unit {
  let idx = r * self.cols + c
  self.data[idx] = self.data[idx] + delta
}

///|
pub fn Matrix::row(self : Matrix, r : Int32) -> Array[Double] {
  let start = r * self.cols
  Array::makei(self.cols, fn(c) { self.data[start + c] })
}

///|
pub fn Matrix::to_rows(self : Matrix) -> Array[Array[Double]] {
  Array::makei(self.rows, fn(r) { self.row(r) })
}

///|
pub fn Matrix::clone(self : Matrix) -> Matrix {
  { rows: self.rows, cols: self.cols, data: self.data.copy(), }
}

///|
pub fn Matrix::transpose(self : Matrix) -> Matrix {
  let out = Array::make(self.rows * self.cols, 0.0)
  for r = 0; r < self.rows; r = r + 1 {
    let base = r * self.cols
    for c = 0; c < self.cols; c = c + 1 {
      out[c * self.rows + r] = self.data[base + c]
    }
  }
  { rows: self.cols, cols: self.rows, data: out, }
}

///|
fn is_finite_f64(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf()
}

///|
pub fn Matrix::validate_finite(self : Matrix) -> Unit raise ManifoldError {
  for i = 0; i < self.data.length(); i = i + 1 {
    if !is_finite_f64(self.data[i]) {
      let r = if self.cols > 0 { i / self.cols } else { 0 }
      let c = if self.cols > 0 { i % self.cols } else { 0 }
      raise ManifoldError::InvalidParameter(
        "Non-finite value at (\{r}, \{c}): \{self.data[i]}",
      )
    }
  }
}

///|
pub fn Matrix::column_means(self : Matrix) -> Array[Double] {
  if self.rows == 0 || self.cols == 0 {
    return Array::make(self.cols, 0.0)
  }
  let means = Array::make(self.cols, 0.0)
  for r = 0; r < self.rows; r = r + 1 {
    let base = r * self.cols
    for c = 0; c < self.cols; c = c + 1 {
      means[c] = means[c] + self.data[base + c]
    }
  }
  let inv = 1.0 / self.rows.to_double()
  for c = 0; c < self.cols; c = c + 1 {
    means[c] = means[c] * inv
  }
  means
}

///|
pub fn Matrix::centered(self : Matrix) -> (Matrix, Array[Double]) {
  let means = self.column_means()
  let out = Array::make(self.rows * self.cols, 0.0)
  for r = 0; r < self.rows; r = r + 1 {
    let base = r * self.cols
    for c = 0; c < self.cols; c = c + 1 {
      out[base + c] = self.data[base + c] - means[c]
    }
  }
  ({ rows: self.rows, cols: self.cols, data: out, }, means)
}

///|
pub fn Matrix::slice_rows(
  self : Matrix,
  row_indices : Array[Int32],
) -> Matrix raise ManifoldError {
  let k = row_indices.length()
  let out = Array::make(k * self.cols, 0.0)
  for i = 0; i < k; i = i + 1 {
    let r = row_indices[i]
    if r < 0 || r >= self.rows {
      raise ManifoldError::InvalidShape(
        "Row index \{r} out of bounds for matrix with \{self.rows} rows",
      )
    }
    let src = r * self.cols
    let dst = i * self.cols
    for c = 0; c < self.cols; c = c + 1 {
      out[dst + c] = self.data[src + c]
    }
  }
  { rows: k, cols: self.cols, data: out, }
}

///|
pub fn Matrix::approx_equal(
  self : Matrix,
  other : Matrix,
  tol : Double,
) -> Bool {
  if self.rows != other.rows || self.cols != other.cols {
    return false
  }
  for i = 0; i < self.data.length(); i = i + 1 {
    if (self.data[i] - other.data[i]).abs() > tol {
      return false
    }
  }
  true
}

///|
/// Compressed Sparse Row (CSR) weighted graph matrix (`n_rows x n_cols`).
/// Each row's column indices are maintained in strictly ascending order.
#derive(Eq, @debug.Debug)
pub(all) struct SparseGraph {
  n_rows : Int32
  n_cols : Int32
  indptr : Array[Int32]
  indices : Array[Int32]
  data : Array[Double]
}

///|
pub fn SparseGraph::empty(
  n_rows : Int32,
  n_cols : Int32,
) -> SparseGraph raise ManifoldError {
  if n_rows < 0 || n_cols < 0 {
    raise ManifoldError::InvalidShape(
      "SparseGraph dimensions must be non-negative, got (\{n_rows}, \{n_cols})",
    )
  }
  { n_rows, n_cols, indptr: Array::make(n_rows + 1, 0), indices: [], data: [], }
}

///|
pub fn SparseGraph::from_csr(
  n_rows : Int32,
  n_cols : Int32,
  indptr : Array[Int32],
  indices : Array[Int32],
  data : Array[Double],
) -> SparseGraph raise ManifoldError {
  if n_rows < 0 || n_cols < 0 {
    raise ManifoldError::InvalidShape(
      "SparseGraph dimensions must be non-negative",
    )
  }
  if indptr.length() != n_rows + 1 {
    raise ManifoldError::InvalidShape(
      "indptr length \{indptr.length()} != n_rows + 1 (\{n_rows + 1})",
    )
  }
  if indices.length() != data.length() {
    raise ManifoldError::InvalidShape(
      "indices length \{indices.length()} != data length \{data.length()}",
    )
  }
  if indptr[0] != 0 || indptr[n_rows] != indices.length() {
    raise ManifoldError::InvalidShape("Invalid CSR indptr endpoints")
  }
  for r = 0; r < n_rows; r = r + 1 {
    let start = indptr[r]
    let end = indptr[r + 1]
    if start < 0 || end < start || end > indices.length() {
      raise ManifoldError::InvalidShape("Invalid CSR row range at row \{r}")
    }
    let mut prev = -1
    for p = start; p < end; p = p + 1 {
      let col = indices[p]
      if col < 0 || col >= n_cols {
        raise ManifoldError::InvalidShape("CSR column \{col} out of bounds")
      }
      if col <= prev {
        raise ManifoldError::InvalidShape(
          "CSR column indices must be strictly sorted at row \{r}",
        )
      }
      prev = col
    }
  }
  {
    n_rows,
    n_cols,
    indptr: indptr.copy(),
    indices: indices.copy(),
    data: data.copy(),
  }
}

///|
fn sort_pairs_by_first(
  arr : Array[(Int32, Double)],
  lo : Int32,
  hi : Int32,
) -> Unit {
  if hi - lo <= 1 {
    return
  }
  let mut i = lo
  let mut j = hi - 1
  let pivot = arr[(lo + hi) / 2].0
  while i <= j {
    while arr[i].0 < pivot {
      i += 1
    }
    while arr[j].0 > pivot {
      j -= 1
    }
    if i <= j {
      let tmp = arr[i]
      arr[i] = arr[j]
      arr[j] = tmp
      i += 1
      j -= 1
    }
  }
  if lo < j + 1 {
    sort_pairs_by_first(arr, lo, j + 1)
  }
  if i < hi {
    sort_pairs_by_first(arr, i, hi)
  }
}

///|
pub fn SparseGraph::from_coo(
  n_rows : Int32,
  n_cols : Int32,
  rows : Array[Int32],
  cols : Array[Int32],
  vals : Array[Double],
  sum_duplicates~ : Bool = true,
  drop_zeros~ : Bool = false,
) -> SparseGraph raise ManifoldError {
  if n_rows < 0 || n_cols < 0 {
    raise ManifoldError::InvalidShape(
      "SparseGraph dimensions must be non-negative",
    )
  }
  let m = rows.length()
  if cols.length() != m || vals.length() != m {
    raise ManifoldError::InvalidShape(
      "COO arrays must have matching lengths: rows=\{m}, cols=\{cols.length()}, vals=\{vals.length()}",
    )
  }
  let buckets : Array[Array[(Int32, Double)]] = Array::makei(n_rows, fn(_) {
    []
  })
  for i = 0; i < m; i = i + 1 {
    let r = rows[i]
    let c = cols[i]
    if r < 0 || r >= n_rows || c < 0 || c >= n_cols {
      raise ManifoldError::InvalidShape(
        "COO entry (\{r}, \{c}) out of bounds for (\{n_rows}, \{n_cols})",
      )
    }
    buckets[r].push((c, vals[i]))
  }
  let indptr = Array::make(n_rows + 1, 0)
  let indices : Array[Int32] = []
  let data : Array[Double] = []
  for r = 0; r < n_rows; r = r + 1 {
    let b = buckets[r]
    if b.length() > 1 {
      sort_pairs_by_first(b, 0, b.length())
    }
    let mut k = 0
    while k < b.length() {
      let col = b[k].0
      let mut acc = b[k].1
      k += 1
      while k < b.length() && b[k].0 == col {
        if sum_duplicates {
          acc = acc + b[k].1
        } else if b[k].1 > acc {
          acc = b[k].1
        }
        k += 1
      }
      if !drop_zeros || acc != 0.0 {
        indices.push(col)
        data.push(acc)
      }
    }
    indptr[r + 1] = indices.length()
  }
  { n_rows, n_cols, indptr, indices, data, }
}

///|
pub fn SparseGraph::nnz(self : SparseGraph) -> Int32 {
  self.data.length()
}

///|
pub fn SparseGraph::get(self : SparseGraph, r : Int32, c : Int32) -> Double {
  if r < 0 || r >= self.n_rows || c < 0 || c >= self.n_cols {
    return 0.0
  }
  let mut lo = self.indptr[r]
  let mut hi = self.indptr[r + 1] - 1
  while lo <= hi {
    let mid = lo + (hi - lo) / 2
    let col = self.indices[mid]
    if col == c {
      return self.data[mid]
    } else if col < c {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  0.0
}

///|
pub fn SparseGraph::row_neighbors(
  self : SparseGraph,
  r : Int32,
) -> Array[(Int32, Double)] {
  let start = self.indptr[r]
  let end = self.indptr[r + 1]
  Array::makei(end - start, fn(i) {
    (self.indices[start + i], self.data[start + i])
  })
}

///|
pub fn SparseGraph::transpose(self : SparseGraph) -> SparseGraph {
  let counts = Array::make(self.n_cols, 0)
  for p = 0; p < self.indices.length(); p = p + 1 {
    counts[self.indices[p]] = counts[self.indices[p]] + 1
  }
  let indptr = Array::make(self.n_cols + 1, 0)
  for c = 0; c < self.n_cols; c = c + 1 {
    indptr[c + 1] = indptr[c] + counts[c]
  }
  let next_pos = indptr.copy()
  let indices = Array::make(self.indices.length(), 0)
  let data = Array::make(self.data.length(), 0.0)
  for r = 0; r < self.n_rows; r = r + 1 {
    for p = self.indptr[r]; p < self.indptr[r + 1]; p = p + 1 {
      let c = self.indices[p]
      let pos = next_pos[c]
      indices[pos] = r
      data[pos] = self.data[p]
      next_pos[c] = pos + 1
    }
  }
  { n_rows: self.n_cols, n_cols: self.n_rows, indptr, indices, data, }
}

///|
pub fn SparseGraph::row_sums(self : SparseGraph) -> Array[Double] {
  Array::makei(self.n_rows, fn(r) {
    let mut s = 0.0
    for p = self.indptr[r]; p < self.indptr[r + 1]; p = p + 1 {
      s = s + self.data[p]
    }
    s
  })
}

///|
/// Symmetrizes a directed fuzzy graph using UMAP's fuzzy set union / intersection blend:
/// `result = r * (A + A^T - A*A^T) + (1 - r) * (A * A^T)` where `r = set_op_mix_ratio`.
pub fn SparseGraph::symmetrize_fuzzy_union(
  self : SparseGraph,
  set_op_mix_ratio~ : Double = 1.0,
) -> SparseGraph raise ManifoldError {
  if self.n_rows != self.n_cols {
    raise ManifoldError::InvalidShape(
      "symmetrize_fuzzy_union requires a square graph, got (\{self.n_rows}, \{self.n_cols})",
    )
  }
  if set_op_mix_ratio < 0.0 || set_op_mix_ratio > 1.0 {
    raise ManifoldError::InvalidParameter(
      "set_op_mix_ratio must be in [0.0, 1.0], got \{set_op_mix_ratio}",
    )
  }
  let n = self.n_rows
  let t = self.transpose()
  let indptr = Array::make(n + 1, 0)
  let indices : Array[Int32] = []
  let data : Array[Double] = []
  for r = 0; r < n; r = r + 1 {
    let mut p1 = self.indptr[r]
    let e1 = self.indptr[r + 1]
    let mut p2 = t.indptr[r]
    let e2 = t.indptr[r + 1]
    while p1 < e1 || p2 < e2 {
      let mut col = 0
      let mut a = 0.0
      let mut b = 0.0
      if p1 < e1 && (p2 >= e2 || self.indices[p1] < t.indices[p2]) {
        col = self.indices[p1]
        a = self.data[p1]
        p1 += 1
      } else if p2 < e2 && (p1 >= e1 || t.indices[p2] < self.indices[p1]) {
        col = t.indices[p2]
        b = t.data[p2]
        p2 += 1
      } else {
        col = self.indices[p1]
        a = self.data[p1]
        b = t.data[p2]
        p1 += 1
        p2 += 1
      }
      let prod = a * b
      let union_val = a + b - prod
      let val = set_op_mix_ratio * union_val + (1.0 - set_op_mix_ratio) * prod
      if val > 0.0 {
        indices.push(col)
        data.push(val)
      }
    }
    indptr[r + 1] = indices.length()
  }
  { n_rows: n, n_cols: n, indptr, indices, data, }
}

///|
/// Symmetrizes a square sparse graph by `0.5 * (A + A^T)`.
pub fn SparseGraph::symmetrize_average(
  self : SparseGraph,
) -> SparseGraph raise ManifoldError {
  if self.n_rows != self.n_cols {
    raise ManifoldError::InvalidShape(
      "symmetrize_average requires a square graph, got (\{self.n_rows}, \{self.n_cols})",
    )
  }
  let n = self.n_rows
  let t = self.transpose()
  let indptr = Array::make(n + 1, 0)
  let indices : Array[Int32] = []
  let data : Array[Double] = []
  for r = 0; r < n; r = r + 1 {
    let mut p1 = self.indptr[r]
    let e1 = self.indptr[r + 1]
    let mut p2 = t.indptr[r]
    let e2 = t.indptr[r + 1]
    while p1 < e1 || p2 < e2 {
      let mut col = 0
      let mut a = 0.0
      let mut b = 0.0
      if p1 < e1 && (p2 >= e2 || self.indices[p1] < t.indices[p2]) {
        col = self.indices[p1]
        a = self.data[p1]
        p1 += 1
      } else if p2 < e2 && (p1 >= e1 || t.indices[p2] < self.indices[p1]) {
        col = t.indices[p2]
        b = t.data[p2]
        p2 += 1
      } else {
        col = self.indices[p1]
        a = self.data[p1]
        b = t.data[p2]
        p1 += 1
        p2 += 1
      }
      let val = 0.5 * (a + b)
      if val > 0.0 {
        indices.push(col)
        data.push(val)
      }
    }
    indptr[r + 1] = indices.length()
  }
  { n_rows: n, n_cols: n, indptr, indices, data, }
}

///|
pub fn SparseGraph::scale(self : SparseGraph, factor : Double) -> SparseGraph {
  let out = Array::makei(self.data.length(), fn(i) { self.data[i] * factor })
  {
    n_rows: self.n_rows,
    n_cols: self.n_cols,
    indptr: self.indptr.copy(),
    indices: self.indices.copy(),
    data: out,
  }
}

///|
pub fn SparseGraph::normalize_total(self : SparseGraph) -> SparseGraph {
  let mut total = 0.0
  for i = 0; i < self.data.length(); i = i + 1 {
    total = total + self.data[i]
  }
  let denom = if total > 1.0e-12 { total } else { 1.0e-12 }
  self.scale(1.0 / denom)
}

///|
pub fn SparseGraph::to_dense(self : SparseGraph) -> Matrix {
  let out = Array::make(self.n_rows * self.n_cols, 0.0)
  for r = 0; r < self.n_rows; r = r + 1 {
    let base = r * self.n_cols
    for p = self.indptr[r]; p < self.indptr[r + 1]; p = p + 1 {
      out[base + self.indices[p]] = self.data[p]
    }
  }
  { rows: self.n_rows, cols: self.n_cols, data: out, }
}

///|
/// K-nearest neighbor table (`n_samples x k`) stored in flat row-major arrays.
#derive(Eq, @debug.Debug)
pub(all) struct KnnResult {
  n_samples : Int32
  k : Int32
  indices : Array[Int32]
  distances : Array[Double]
}

///|
pub fn KnnResult::new(
  n_samples : Int32,
  k : Int32,
  indices : Array[Int32],
  distances : Array[Double],
) -> KnnResult raise ManifoldError {
  if n_samples < 0 || k < 0 {
    raise ManifoldError::InvalidShape(
      "KnnResult dimensions must be non-negative",
    )
  }
  if indices.length() != n_samples * k || distances.length() != n_samples * k {
    raise ManifoldError::InvalidShape(
      "KnnResult arrays do not match (\{n_samples}, \{k})",
    )
  }
  { n_samples, k, indices, distances, }
}

///|
pub fn KnnResult::neighbor_index(
  self : KnnResult,
  sample : Int32,
  j : Int32,
) -> Int32 {
  self.indices[sample * self.k + j]
}

///|
pub fn KnnResult::neighbor_dist(
  self : KnnResult,
  sample : Int32,
  j : Int32,
) -> Double {
  self.distances[sample * self.k + j]
}

///|
pub fn KnnResult::row_indices(self : KnnResult, sample : Int32) -> Array[Int32] {
  let start = sample * self.k
  Array::makei(self.k, fn(j) { self.indices[start + j] })
}

///|
pub fn KnnResult::row_dists(self : KnnResult, sample : Int32) -> Array[Double] {
  let start = sample * self.k
  Array::makei(self.k, fn(j) { self.distances[start + j] })
}
