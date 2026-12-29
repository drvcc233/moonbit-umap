///|
test "knn: exact KNN includes self at column 0 and matches brute-force order" {
  let x = @umap.Matrix::from_rows([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 2.0],
    [5.0, 5.0],
  ])
  let knn = @umap.knn_exact(x, 3, Euclidean, include_self=true)
  assert_eq(knn.row_indices(0), [0, 1, 2])
  assert_true((knn.neighbor_dist(0, 0) - 0.0).abs() < 1.0e-12)
  assert_true((knn.neighbor_dist(0, 1) - 1.0).abs() < 1.0e-12)
  assert_true((knn.neighbor_dist(0, 2) - 2.0).abs() < 1.0e-12)
  let q = @umap.Matrix::from_rows([[4.9, 5.1], [0.1, 0.1]])
  let q_knn = @umap.knn_exact_query(x, q, 2, Euclidean)
  assert_eq(q_knn.neighbor_index(0, 0), 3)
  assert_eq(q_knn.neighbor_index(1, 0), 0)
  assert_eq(q_knn.neighbor_index(1, 1), 1)
}

///|
test "knn: NN-Descent achieves >= 0.90 recall against exact KNN on 10D clustered data" {
  let rng = @umap.Xoshiro256ss::from_seed(12345UL)
  let n = 180
  let d = 10
  let rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let cluster = (i % 4).to_double() * 5.0
    let row = Array::makei(d, fn(c) {
      let center = if c == i % 4 { cluster } else { 0.0 }
      center + rng.next_normal() * 0.65
    })
    rows.push(row)
  }
  let x = @umap.Matrix::from_rows(rows)
  let k = 15
  let exact = @umap.knn_exact(x, k, Euclidean, include_self=true)
  let approx = @umap.knn_nndescent(
    x,
    k,
    Euclidean,
    include_self=true,
    n_trees=8,
    max_iters=12,
    seed=99UL,
  )
  let recall = @umap.knn_agreement(approx, exact)
  assert_true(recall >= 0.90)
}

///|
test "knn: RP forest covers every point exactly once per tree" {
  let rng = @umap.Xoshiro256ss::from_seed(77UL)
  let rows = Array::makei(64, fn(_) {
    Array::makei(5, fn(_) { rng.next_normal() })
  })
  let x = @umap.Matrix::from_rows(rows)
  let forest = @umap.build_rp_forest(x, 4, 12, Cosine, seed=77UL)
  assert_eq(forest.length(), 4)
  for tree in forest {
    let seen = Array::make(64, 0)
    for leaf in tree {
      for idx in leaf {
        seen[idx] = seen[idx] + 1
      }
    }
    for i = 0; i < 64; i = i + 1 {
      assert_eq(seen[i], 1)
    }
  }
}
