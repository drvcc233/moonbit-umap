///|
test "metrics: all 11 distance metrics exact reference values" {
  let x = [1.0, 0.0, 3.0, -2.0]
  let y = [2.0, 4.0, 0.0, -2.0]
  // Euclidean: sqrt(1 + 16 + 9 + 0) = sqrt(26)
  assert_true(
    (@umap.vector_distance(x, y, Euclidean) - 26.0.sqrt()).abs() < 1.0e-12,
  )
  // SqEuclidean: 26
  assert_true((@umap.vector_distance(x, y, SqEuclidean) - 26.0).abs() < 1.0e-12)
  // Manhattan: |1-2| + |0-4| + |3-0| + |-2 - (-2)| = 1 + 4 + 3 + 0 = 8
  assert_true((@umap.vector_distance(x, y, Manhattan) - 8.0).abs() < 1.0e-12)
  // Chebyshev: max(1, 4, 3, 0) = 4
  assert_true((@umap.vector_distance(x, y, Chebyshev) - 4.0).abs() < 1.0e-12)
  // Cosine: dot = 2 + 0 + 0 + 4 = 6, ||x||=sqrt(14), ||y||=sqrt(24)
  let expected_cos = 1.0 - 6.0 / (14.0 * 24.0).sqrt()
  assert_true(
    (@umap.vector_distance(x, y, Cosine) - expected_cos).abs() < 1.0e-12,
  )
  // Correlation: mx = 0.5, my = 1.0
  // xc = [0.5, -0.5, 2.5, -2.5], yc = [1.0, 3.0, -1.0, -3.0]
  // dot = 0.5 - 1.5 - 2.5 + 7.5 = 4.0, ||xc||^2 = 13.0, ||yc||^2 = 20.0
  let expected_corr = 1.0 - 4.0 / (13.0 * 20.0).sqrt()
  assert_true(
    (@umap.vector_distance(x, y, Correlation) - expected_corr).abs() < 1.0e-12,
  )
  // Minkowski(p=3): (1 + 64 + 27)^(1/3) = 92^(1/3)
  assert_true(
    (@umap.vector_distance(x, y, Minkowski(3.0)) - @math.pow(92.0, 1.0 / 3.0)).abs() <
    1.0e-12,
  )
  // Canberra: 1/3 + 4/4 + 3/3 + 0/4 = 7/3
  assert_true(
    (@umap.vector_distance(x, y, Canberra) - 7.0 / 3.0).abs() < 1.0e-12,
  )
  // BrayCurtis: (1 + 4 + 3 + 0) / (|3| + |4| + |3| + |-4|) = 8 / 14 = 4/7
  assert_true(
    (@umap.vector_distance(x, y, BrayCurtis) - 4.0 / 7.0).abs() < 1.0e-12,
  )
  // Hamming: 3 out of 4 differ
  assert_true((@umap.vector_distance(x, y, Hamming) - 0.75).abs() < 1.0e-12)
  // Jaccard: x_nz = {0,2,3}, y_nz = {0,1,3} -> union=4, diff={1,2}=2 -> 0.5
  assert_true((@umap.vector_distance(x, y, Jaccard) - 0.5).abs() < 1.0e-12)
}

///|
test "metrics: scale invariance for Cosine and Correlation, and linear scaling for L1/L2/Linf" {
  let a = @umap.Matrix::from_rows([
    [1.5, -2.0, 0.5, 4.0],
    [-0.5, 3.0, 1.5, -1.0],
  ])
  let scale = 100.0
  let a_scaled = @umap.Matrix::from_rows(
    a.to_rows().map(fn(row) { row.map(fn(v) { v * scale }) }),
  )
  // Cosine and Correlation are invariant under positive uniform scaling
  let d_cos_1 = @umap.row_distance(a, 0, a, 1, Cosine)
  let d_cos_2 = @umap.row_distance(a_scaled, 0, a_scaled, 1, Cosine)
  assert_true((d_cos_1 - d_cos_2).abs() < 1.0e-12)
  let d_corr_1 = @umap.row_distance(a, 0, a, 1, Correlation)
  let d_corr_2 = @umap.row_distance(a_scaled, 0, a_scaled, 1, Correlation)
  assert_true((d_corr_1 - d_corr_2).abs() < 1.0e-12)
  // Euclidean, Manhattan, Chebyshev scale linearly with positive factor
  for
    m in [
      @umap.DistanceMetric::Euclidean,
      @umap.DistanceMetric::Manhattan,
      @umap.DistanceMetric::Chebyshev,
    ] {
    let d1 = @umap.row_distance(a, 0, a, 1, m)
    let d2 = @umap.row_distance(a_scaled, 0, a_scaled, 1, m)
    assert_true((d2 - d1 * scale).abs() < 1.0e-9)
  }
  // pairwise_distances symmetry & zero diagonal
  let pd = @umap.pairwise_distances(a, Euclidean)
  assert_eq(pd.rows, 2)
  assert_eq(pd.cols, 2)
  assert_eq(pd.get(0, 0), 0.0)
  assert_eq(pd.get(1, 1), 0.0)
  assert_true((pd.get(0, 1) - pd.get(1, 0)).abs() < 1.0e-12)
}
