///|
/// Initialization strategy for low-dimensional embeddings.
#derive(Eq, @debug.Debug)
pub(all) enum InitMethod {
  Spectral
  Pca
  Random
}

///|
/// Fitted Principal Component Analysis model.
#derive(Eq, @debug.Debug)
pub(all) struct PcaModel {
  n_components : Int32
  n_features : Int32
  mean : Array[Double]
  components : Matrix
  explained_variance : Array[Double]
  explained_variance_ratio : Array[Double]
  total_variance : Double
}

///|
fn sort_eigenpairs_desc(
  vals : Array[Double],
  vecs : Matrix,
) -> (Array[Double], Matrix) {
  let m = vals.length()
  let order = Array::makei(m, fn(i) { i })
  for i = 1; i < m; i = i + 1 {
    let key = order[i]
    let kv = vals[key]
    let mut j = i - 1
    while j >= 0 && vals[order[j]] < kv {
      order[j + 1] = order[j]
      j -= 1
    }
    order[j + 1] = key
  }
  let sorted_vals = Array::make(m, 0.0)
  let sorted_vecs = Array::make(m * m, 0.0)
  for col = 0; col < m; col = col + 1 {
    let src_col = order[col]
    sorted_vals[col] = vals[src_col]
    // Deterministic sign: make largest-magnitude entry non-negative
    let mut max_abs = -1.0
    let mut sign = 1.0
    for r = 0; r < m; r = r + 1 {
      let v = vecs.get(r, src_col)
      if v.abs() > max_abs + 1.0e-15 {
        max_abs = v.abs()
        sign = if v < 0.0 { -1.0 } else { 1.0 }
      }
    }
    for r = 0; r < m; r = r + 1 {
      sorted_vecs[r * m + col] = vecs.get(r, src_col) * sign
    }
  }
  (sorted_vals, { rows: m, cols: m, data: sorted_vecs, })
}

///|
/// Symmetric Jacobi eigensolver returning `(eigenvalues_desc, eigenvectors_cols)`.
pub fn jacobi_eigen_symmetric(
  mat : Matrix,
  max_sweeps~ : Int32 = 60,
  tol~ : Double = 1.0e-12,
) -> (Array[Double], Matrix) raise ManifoldError {
  if mat.rows != mat.cols {
    raise ManifoldError::InvalidShape(
      "Jacobi eigensolver requires a square matrix, got (\{mat.rows}, \{mat.cols})",
    )
  }
  mat.validate_finite()
  let n = mat.rows
  if n == 0 {
    return ([], { rows: 0, cols: 0, data: [], })
  }
  let a = mat.data.copy()
  // Symmetrize defensively and normalize by max magnitude for scale-invariant convergence
  let mut max_entry = 0.0
  for i = 0; i < n; i = i + 1 {
    let di = a[i * n + i].abs()
    if di > max_entry {
      max_entry = di
    }
    for j = i + 1; j < n; j = j + 1 {
      let avg = 0.5 * (a[i * n + j] + a[j * n + i])
      a[i * n + j] = avg
      a[j * n + i] = avg
      if avg.abs() > max_entry {
        max_entry = avg.abs()
      }
    }
  }
  let scale = if max_entry > 1.0e-30 { max_entry } else { 1.0 }
  if max_entry > 1.0e-30 {
    for idx = 0; idx < a.length(); idx = idx + 1 {
      a[idx] = a[idx] / scale
    }
  }
  let v = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    v[i * n + i] = 1.0
  }
  for _sweep = 0; _sweep < max_sweeps; _sweep = _sweep + 1 {
    let mut max_off = 0.0
    for p = 0; p < n; p = p + 1 {
      for q = p + 1; q < n; q = q + 1 {
        let apq = a[p * n + q]
        let abs_apq = apq.abs()
        if abs_apq > max_off {
          max_off = abs_apq
        }
        if abs_apq <= tol {
          continue
        }
        let app = a[p * n + p]
        let aqq = a[q * n + q]
        let tau = (aqq - app) / (2.0 * apq)
        let t = if tau >= 0.0 {
          1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
          -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        }
        let c = 1.0 / (1.0 + t * t).sqrt()
        let s = t * c
        a[p * n + p] = app - t * apq
        a[q * n + q] = aqq + t * apq
        a[p * n + q] = 0.0
        a[q * n + p] = 0.0
        for r = 0; r < n; r = r + 1 {
          if r == p || r == q {
            continue
          }
          let arp = a[r * n + p]
          let arq = a[r * n + q]
          let nrp = c * arp - s * arq
          let nrq = s * arp + c * arq
          a[r * n + p] = nrp
          a[p * n + r] = nrp
          a[r * n + q] = nrq
          a[q * n + r] = nrq
        }
        for r = 0; r < n; r = r + 1 {
          let vrp = v[r * n + p]
          let vrq = v[r * n + q]
          v[r * n + p] = c * vrp - s * vrq
          v[r * n + q] = s * vrp + c * vrq
        }
      }
    }
    if max_off <= tol {
      break
    }
  }
  let evals = Array::makei(n, fn(i) { a[i * n + i] * scale })
  sort_eigenpairs_desc(evals, { rows: n, cols: n, data: v, })
}

///|
/// Fits centered PCA using the Jacobi eigensolver on covariance (`n >= d`) or Gram (`n < d`) matrix.
pub fn pca_fit(
  x : Matrix,
  n_components : Int32,
) -> PcaModel raise ManifoldError {
  x.validate_finite()
  let n = x.rows
  let d = x.cols
  if n < 2 || d < 1 {
    raise ManifoldError::InvalidShape(
      "PCA requires at least 2 samples and 1 feature, got (\{n}, \{d})",
    )
  }
  let max_k = if n < d { n } else { d }
  if n_components < 1 || n_components > max_k {
    raise ManifoldError::InvalidParameter(
      "n_components=\{n_components} out of valid range [1, \{max_k}]",
    )
  }
  let (xc, mean) = x.centered()
  let inv_nm1 = 1.0 / (n - 1).to_double()
  let comps = Array::make(n_components * d, 0.0)
  let exp_var = Array::make(n_components, 0.0)
  let mut total_var = 0.0
  if d <= n {
    // Covariance matrix C = Xc^T * Xc / (n - 1), shape d x d
    let cov = Array::make(d * d, 0.0)
    for r = 0; r < n; r = r + 1 {
      let base = r * d
      for i = 0; i < d; i = i + 1 {
        let xi = xc.data[base + i]
        for j = i; j < d; j = j + 1 {
          cov[i * d + j] = cov[i * d + j] + xi * xc.data[base + j]
        }
      }
    }
    for i = 0; i < d; i = i + 1 {
      for j = i; j < d; j = j + 1 {
        let val = cov[i * d + j] * inv_nm1
        cov[i * d + j] = val
        cov[j * d + i] = val
      }
      total_var = total_var + cov[i * d + i]
    }
    let (evals, evecs) = jacobi_eigen_symmetric({ rows: d, cols: d, data: cov, })
    for k = 0; k < n_components; k = k + 1 {
      exp_var[k] = if evals[k] > 0.0 { evals[k] } else { 0.0 }
      for c = 0; c < d; c = c + 1 {
        comps[k * d + c] = evecs.get(c, k)
      }
    }
  } else {
    // Dual Gram matrix G = Xc * Xc^T / (n - 1), shape n x n
    let gram = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let off_i = i * d
      for j = i; j < n; j = j + 1 {
        let off_j = j * d
        let mut dot = 0.0
        for c = 0; c < d; c = c + 1 {
          dot = dot + xc.data[off_i + c] * xc.data[off_j + c]
        }
        let val = dot * inv_nm1
        gram[i * n + j] = val
        gram[j * n + i] = val
      }
      total_var = total_var + gram[i * n + i]
    }
    let (evals, evecs) = jacobi_eigen_symmetric({
      rows: n,
      cols: n,
      data: gram,
    })
    for k = 0; k < n_components; k = k + 1 {
      let ev = if evals[k] > 0.0 { evals[k] } else { 0.0 }
      exp_var[k] = ev
      // v_k = Xc^T * u_k / ||Xc^T * u_k||
      let vk = Array::make(d, 0.0)
      for r = 0; r < n; r = r + 1 {
        let u_rk = evecs.get(r, k)
        let off_r = r * d
        for c = 0; c < d; c = c + 1 {
          vk[c] = vk[c] + u_rk * xc.data[off_r + c]
        }
      }
      let mut norm2 = 0.0
      let mut max_abs = -1.0
      let mut sign = 1.0
      for c = 0; c < d; c = c + 1 {
        norm2 = norm2 + vk[c] * vk[c]
        if vk[c].abs() > max_abs + 1.0e-15 {
          max_abs = vk[c].abs()
          sign = if vk[c] < 0.0 { -1.0 } else { 1.0 }
        }
      }
      if norm2 > 1.0e-15 {
        let inv_norm = sign / norm2.sqrt()
        for c = 0; c < d; c = c + 1 {
          comps[k * d + c] = vk[c] * inv_norm
        }
      } else {
        comps[k * d + k % d] = 1.0
      }
    }
  }
  let ratio = Array::makei(n_components, fn(k) {
    if total_var > 1.0e-15 {
      exp_var[k] / total_var
    } else {
      0.0
    }
  })
  {
    n_components,
    n_features: d,
    mean,
    components: { rows: n_components, cols: d, data: comps, },
    explained_variance: exp_var,
    explained_variance_ratio: ratio,
    total_variance: if total_var > 0.0 {
      total_var
    } else {
      0.0
    },
  }
}

///|
pub fn pca_transform(
  model : PcaModel,
  x : Matrix,
) -> Matrix raise ManifoldError {
  x.validate_finite()
  if x.cols != model.n_features {
    raise ManifoldError::InvalidShape(
      "Expected \{model.n_features} features for PCA transform, got \{x.cols}",
    )
  }
  let n = x.rows
  let d = x.cols
  let k = model.n_components
  let out = Array::make(n * k, 0.0)
  for r = 0; r < n; r = r + 1 {
    let off_r = r * d
    for comp = 0; comp < k; comp = comp + 1 {
      let off_c = comp * d
      let mut dot = 0.0
      for c = 0; c < d; c = c + 1 {
        dot = dot +
          (x.data[off_r + c] - model.mean[c]) * model.components.data[off_c + c]
      }
      out[r * k + comp] = dot
    }
  }
  { rows: n, cols: k, data: out, }
}

///|
pub fn pca_fit_transform(
  x : Matrix,
  n_components : Int32,
) -> (Matrix, PcaModel) raise ManifoldError {
  let model = pca_fit(x, n_components)
  let proj = pca_transform(model, x)
  (proj, model)
}

///|
/// Generates a deterministic uniform random embedding in `[-scale, scale]`.
pub fn random_init(
  n_samples : Int32,
  n_components : Int32,
  scale~ : Double = 10.0,
  seed~ : UInt64 = 42UL,
) -> Matrix raise ManifoldError {
  if n_samples < 0 || n_components < 1 {
    raise ManifoldError::InvalidShape(
      "Invalid dimensions for random_init: (\{n_samples}, \{n_components})",
    )
  }
  let rng = Xoshiro256ss::from_seed(seed)
  let data = Array::make(n_samples * n_components, 0.0)
  for i = 0; i < data.length(); i = i + 1 {
    data[i] = rng.next_range(-scale, scale)
  }
  { rows: n_samples, cols: n_components, data, }
}

///|
fn count_connected_components(graph : SparseGraph) -> (Int32, Array[Int32]) {
  let n = graph.n_rows
  let comp = Array::make(n, -1)
  let queue : Array[Int32] = []
  let mut n_comp = 0
  for start = 0; start < n; start = start + 1 {
    if comp[start] != -1 {
      continue
    }
    comp[start] = n_comp
    queue.push(start)
    let mut head = 0
    while head < queue.length() {
      let u = queue[head]
      head += 1
      for p = graph.indptr[u]; p < graph.indptr[u + 1]; p = p + 1 {
        let v = graph.indices[p]
        if graph.data[p] > 0.0 && comp[v] == -1 {
          comp[v] = n_comp
          queue.push(v)
        }
      }
    }
    queue.clear()
    n_comp += 1
  }
  (n_comp, comp)
}

///|
fn orthonormalize_columns_against(
  basis : Array[Double],
  n : Int32,
  m : Int32,
  v0 : Array[Double],
) -> Unit {
  // Project out v0 and modified Gram-Schmidt across m columns (stored row-major n x m)
  for col = 0; col < m; col = col + 1 {
    let mut dot0 = 0.0
    for r = 0; r < n; r = r + 1 {
      dot0 = dot0 + basis[r * m + col] * v0[r]
    }
    for r = 0; r < n; r = r + 1 {
      basis[r * m + col] = basis[r * m + col] - dot0 * v0[r]
    }
    for prev = 0; prev < col; prev = prev + 1 {
      let mut dot = 0.0
      for r = 0; r < n; r = r + 1 {
        dot = dot + basis[r * m + col] * basis[r * m + prev]
      }
      for r = 0; r < n; r = r + 1 {
        basis[r * m + col] = basis[r * m + col] - dot * basis[r * m + prev]
      }
    }
    let mut norm2 = 0.0
    for r = 0; r < n; r = r + 1 {
      let val = basis[r * m + col]
      norm2 = norm2 + val * val
    }
    if norm2 > 1.0e-18 {
      let inv = 1.0 / norm2.sqrt()
      for r = 0; r < n; r = r + 1 {
        basis[r * m + col] = basis[r * m + col] * inv
      }
    }
  }
}

///|
fn spectral_single_component(
  graph : SparseGraph,
  n_components : Int32,
  seed : UInt64,
) -> Matrix raise ManifoldError {
  let n = graph.n_rows
  let degrees = graph.row_sums()
  let inv_sqrt_d = Array::make(n, 0.0)
  let v0 = Array::make(n, 0.0)
  let mut v0_norm2 = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = degrees[i]
    if d > 1.0e-15 {
      inv_sqrt_d[i] = 1.0 / d.sqrt()
      v0[i] = d.sqrt()
    } else {
      inv_sqrt_d[i] = 0.0
      v0[i] = 1.0
    }
    v0_norm2 = v0_norm2 + v0[i] * v0[i]
  }
  let inv_v0 = 1.0 / v0_norm2.sqrt()
  for i = 0; i < n; i = i + 1 {
    v0[i] = v0[i] * inv_v0
  }
  let m_raw = n_components + 4
  let m = if m_raw < n - 1 { m_raw } else { n - 1 }
  let rng = Xoshiro256ss::from_seed(seed)
  let q = Array::make(n * m, 0.0)
  for i = 0; i < n * m; i = i + 1 {
    q[i] = rng.next_normal()
  }
  orthonormalize_columns_against(q, n, m, v0)
  let z = Array::make(n * m, 0.0)
  // Block power / subspace iteration on M = I + D^{-1/2} W D^{-1/2}
  // Largest eigenvalues of M orthogonal to v0 correspond to smallest non-zero eigenvalues of L_sym.
  for _iter = 0; _iter < 32; _iter = _iter + 1 {
    for r = 0; r < n; r = r + 1 {
      let dr = inv_sqrt_d[r]
      let base_r = r * m
      for col = 0; col < m; col = col + 1 {
        z[base_r + col] = q[base_r + col]
      }
      for p = graph.indptr[r]; p < graph.indptr[r + 1]; p = p + 1 {
        let c = graph.indices[p]
        let weight = graph.data[p] * dr * inv_sqrt_d[c]
        let base_c = c * m
        for col = 0; col < m; col = col + 1 {
          z[base_r + col] = z[base_r + col] + weight * q[base_c + col]
        }
      }
    }
    orthonormalize_columns_against(z, n, m, v0)
    for i = 0; i < n * m; i = i + 1 {
      q[i] = z[i]
    }
  }
  // Rayleigh-Ritz projection: B = Q^T * M * Q (m x m)
  for r = 0; r < n; r = r + 1 {
    let dr = inv_sqrt_d[r]
    let base_r = r * m
    for col = 0; col < m; col = col + 1 {
      z[base_r + col] = q[base_r + col]
    }
    for p = graph.indptr[r]; p < graph.indptr[r + 1]; p = p + 1 {
      let c = graph.indices[p]
      let weight = graph.data[p] * dr * inv_sqrt_d[c]
      let base_c = c * m
      for col = 0; col < m; col = col + 1 {
        z[base_r + col] = z[base_r + col] + weight * q[base_c + col]
      }
    }
  }
  let b = Array::make(m * m, 0.0)
  for i = 0; i < m; i = i + 1 {
    for j = i; j < m; j = j + 1 {
      let mut dot = 0.0
      for r = 0; r < n; r = r + 1 {
        dot = dot + q[r * m + i] * z[r * m + j]
      }
      b[i * m + j] = dot
      b[j * m + i] = dot
    }
  }
  let (_, ritz_vecs) = jacobi_eigen_symmetric({ rows: m, cols: m, data: b, })
  let emb = Array::make(n * n_components, 0.0)
  let mut max_abs = 0.0
  for r = 0; r < n; r = r + 1 {
    for k = 0; k < n_components; k = k + 1 {
      let mut val = 0.0
      for j = 0; j < m; j = j + 1 {
        val = val + q[r * m + j] * ritz_vecs.get(j, k)
      }
      emb[r * n_components + k] = val
      if val.abs() > max_abs {
        max_abs = val.abs()
      }
    }
  }
  let scale = if max_abs > 1.0e-12 { 10.0 / max_abs } else { 1.0 }
  for i = 0; i < emb.length(); i = i + 1 {
    emb[i] = emb[i] * scale + rng.next_normal() * 1.0e-4
  }
  { rows: n, cols: n_components, data: emb, }
}

///|
/// Computes normalized-Laplacian spectral initialization for UMAP from a symmetric fuzzy graph.
/// Falls back gracefully to component-wise layouts or scaled PCA/random initialization if disconnected.
pub fn spectral_layout(
  graph : SparseGraph,
  n_components : Int32,
  fallback_data~ : Matrix? = None,
  seed~ : UInt64 = 42UL,
) -> Matrix raise ManifoldError {
  if graph.n_rows != graph.n_cols {
    raise ManifoldError::InvalidShape("spectral_layout requires a square graph")
  }
  if n_components < 1 {
    raise ManifoldError::InvalidParameter("n_components must be >= 1")
  }
  let n = graph.n_rows
  if n <= n_components + 1 {
    return random_init(n, n_components, scale=10.0, seed~)
  }
  let (n_comp, _) = count_connected_components(graph)
  if n_comp == 1 {
    return spectral_single_component(graph, n_components, seed)
  }
  match fallback_data {
    Some(x) => {
      let k = if n_components <= x.cols { n_components } else { x.cols }
      let (proj, _) = pca_fit_transform(x, k)
      let mut max_abs = 0.0
      for v in proj.data {
        if v.abs() > max_abs {
          max_abs = v.abs()
        }
      }
      let scale = if max_abs > 1.0e-12 { 10.0 / max_abs } else { 1.0 }
      let out = Array::make(n * n_components, 0.0)
      let rng = Xoshiro256ss::from_seed(seed)
      for r = 0; r < n; r = r + 1 {
        for c = 0; c < n_components; c = c + 1 {
          if c < k {
            out[r * n_components + c] = proj.get(r, c) * scale
          } else {
            out[r * n_components + c] = rng.next_normal() * 1.0e-2
          }
        }
      }
      { rows: n, cols: n_components, data: out, }
    }
    None => random_init(n, n_components, scale=10.0, seed~)
  }
}
