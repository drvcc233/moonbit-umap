///|
test "fuzzy: smooth_knn_dist satisfies log2(k) target sum and rho = nearest positive dist" {
  let x = @umap.Matrix::from_rows([
    [0.0, 0.0],
    [1.0, 0.0],
    [2.5, 0.0],
    [5.0, 0.0],
    [8.0, 0.0],
    [12.0, 0.0],
  ])
  let knn = @umap.knn_exact(x, 4, Euclidean, include_self=true)
  let (sigmas, rhos) = @umap.smooth_knn_dist(knn)
  assert_eq(sigmas.length(), 6)
  assert_eq(rhos.length(), 6)
  // For point 0, nearest non-zero neighbor is point 1 at dist 1.0
  assert_true((rhos[0] - 1.0).abs() < 1.0e-12)
  // Check sum_{j=1}^{3} exp(-max(0, d_j - rho_0)/sigma_0) ~= log2(4) = 2.0
  let mut psum = 0.0
  for j = 1; j < 4; j = j + 1 {
    let diff = knn.neighbor_dist(0, j) - rhos[0]
    if diff > 0.0 {
      psum = psum + @math.exp(-diff / sigmas[0])
    } else {
      psum = psum + 1.0
    }
  }
  assert_true((psum - 2.0).abs() < 1.0e-4)
}

///|
test "fuzzy: fuzzy_simplicial_set produces symmetric graph with weights in (0, 1]" {
  let rng = @umap.Xoshiro256ss::from_seed(314UL)
  let rows = Array::makei(24, fn(i) {
    let offset = if i < 12 { 0.0 } else { 4.0 }
    [
      offset + rng.next_normal() * 0.4,
      rng.next_normal() * 0.4,
      rng.next_normal() * 0.4,
    ]
  })
  let x = @umap.Matrix::from_rows(rows)
  let knn = @umap.knn_exact(x, 6, Euclidean, include_self=true)
  let (graph, _, _) = @umap.fuzzy_simplicial_set(knn)
  assert_eq(graph.n_rows, 24)
  assert_eq(graph.n_cols, 24)
  for r = 0; r < 24; r = r + 1 {
    assert_eq(graph.get(r, r), 0.0)
    for nb in graph.row_neighbors(r) {
      let c = nb.0
      let w = nb.1
      assert_true(w > 0.0 && w <= 1.0 + 1.0e-12)
      assert_true((graph.get(c, r) - w).abs() < 1.0e-12)
    }
  }
  // Supervised intersection separates cross-cluster edges
  let labels = Array::makei(24, fn(i) { if i < 12 { 0 } else { 1 } })
  let sup = @umap.categorical_simplicial_set_intersection(
    graph,
    labels,
    target_weight=0.9,
  )
  let row_sums = sup.row_sums()
  for s in row_sums {
    assert_true(s >= 1.0 - 1.0e-9)
  }
}
