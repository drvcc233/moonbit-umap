///|
test "init: Jacobi eigensolver reconstructs symmetric matrix accurately" {
  let a = @umap.Matrix::from_rows([
    [4.0, 1.0, -2.0],
    [1.0, 3.0, 0.5],
    [-2.0, 0.5, 2.0],
  ])
  let (evals, evecs) = @umap.jacobi_eigen_symmetric(a)
  assert_eq(evals.length(), 3)
  assert_true(evals[0] >= evals[1] && evals[1] >= evals[2])
  // Trace preservation: 4 + 3 + 2 = 9
  assert_true((evals[0] + evals[1] + evals[2] - 9.0).abs() < 1.0e-10)
  // Check V * diag(evals) * V^T == A and V^T * V == I
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      let mut recon = 0.0
      let mut ortho = 0.0
      for k = 0; k < 3; k = k + 1 {
        recon = recon + evecs.get(i, k) * evals[k] * evecs.get(j, k)
        ortho = ortho + evecs.get(k, i) * evecs.get(k, j)
      }
      assert_true((recon - a.get(i, j)).abs() < 1.0e-10)
      let target = if i == j { 1.0 } else { 0.0 }
      assert_true((ortho - target).abs() < 1.0e-10)
    }
  }
}

///|
test "init: centered PCA preserves total variance and handles both n >= d and n < d" {
  let rng = @umap.Xoshiro256ss::from_seed(101UL)
  let rows = Array::makei(40, fn(i) {
    let t = i.to_double() * 0.2
    [t, 2.0 * t + rng.next_normal() * 0.05, rng.next_normal() * 0.05]
  })
  let x = @umap.Matrix::from_rows(rows)
  let (proj, model) = @umap.pca_fit_transform(x, 2)
  assert_eq(proj.rows, 40)
  assert_eq(proj.cols, 2)
  // First PC captures nearly all variance
  assert_true(model.explained_variance_ratio[0] > 0.99)
  assert_true(
    model.explained_variance_ratio[0] + model.explained_variance_ratio[1] <=
    1.0 + 1.0e-9,
  )
  // High-dimensional n < d dual Gram path
  let wide_rows = Array::makei(8, fn(i) {
    Array::makei(20, fn(j) {
      if j < 3 {
        (i - 4).to_double() * (j + 1).to_double()
      } else {
        rng.next_normal() * 0.05
      }
    })
  })
  let wide = @umap.Matrix::from_rows(wide_rows)
  let (w_proj, w_model) = @umap.pca_fit_transform(wide, 2)
  assert_eq(w_proj.rows, 8)
  assert_eq(w_proj.cols, 2)
  assert_true(w_model.explained_variance_ratio[0] > 0.95)
}

///|
test "init: spectral_layout orders a 1D chain smoothly and separates clusters" {
  // 20-node path graph: interior nodes (degree 2) are strictly monotonic along Fiedler vector
  let n = 20
  let rows : Array[Int32] = []
  let cols : Array[Int32] = []
  let vals : Array[Double] = []
  for i = 0; i < n - 1; i = i + 1 {
    rows.push(i)
    cols.push(i + 1)
    vals.push(1.0)
    rows.push(i + 1)
    cols.push(i)
    vals.push(1.0)
  }
  let g = @umap.SparseGraph::from_coo(n, n, rows, cols, vals)
  let emb = @umap.spectral_layout(g, 2, seed=42UL)
  assert_eq(emb.rows, n)
  assert_eq(emb.cols, 2)
  let mut inc = 0
  let mut dec = 0
  for i = 1; i < n - 2; i = i + 1 {
    let diff = emb.get(i + 1, 0) - emb.get(i, 0)
    if diff > 0.0 {
      inc += 1
    } else if diff < 0.0 {
      dec += 1
    }
  }
  assert_true(inc == n - 3 || dec == n - 3)
  // Two dense 6-node cliques joined by one weak bridge edge
  let r2 : Array[Int32] = []
  let c2 : Array[Int32] = []
  let v2 : Array[Double] = []
  for base in [0, 6] {
    for i = 0; i < 6; i = i + 1 {
      for j = i + 1; j < 6; j = j + 1 {
        r2.push(base + i)
        c2.push(base + j)
        v2.push(1.0)
        r2.push(base + j)
        c2.push(base + i)
        v2.push(1.0)
      }
    }
  }
  r2.push(5)
  c2.push(6)
  v2.push(0.05)
  r2.push(6)
  c2.push(5)
  v2.push(0.05)
  let g2 = @umap.SparseGraph::from_coo(12, 12, r2, c2, v2)
  let emb2 = @umap.spectral_layout(g2, 2, seed=42UL)
  let sign0 = emb2.get(0, 0)
  for i = 0; i < 6; i = i + 1 {
    assert_true(emb2.get(i, 0) * sign0 > 0.0)
    assert_true(emb2.get(i + 6, 0) * sign0 < 0.0)
  }
}
