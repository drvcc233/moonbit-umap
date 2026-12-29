///|
test "core: Matrix construction, transpose, centering, and validation" {
  let m = @umap.Matrix::from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  assert_eq(m.rows, 2)
  assert_eq(m.cols, 3)
  assert_eq(m.get(1, 2), 6.0)
  let t = m.transpose()
  assert_eq(t.rows, 3)
  assert_eq(t.cols, 2)
  assert_eq(t.get(2, 1), 6.0)
  assert_eq(t.get(0, 1), 4.0)
  let (centered, means) = m.centered()
  assert_eq(means, [2.5, 3.5, 4.5])
  assert_true((centered.get(0, 0) + 1.5).abs() < 1.0e-12)
  assert_true((centered.get(1, 2) - 1.5).abs() < 1.0e-12)
  let sliced = m.slice_rows([1, 0])
  assert_eq(sliced.row(0), [4.0, 5.0, 6.0])
  assert_eq(sliced.row(1), [1.0, 2.0, 3.0])
}

///|
test "core: SparseGraph COO->CSR, transpose, fuzzy union, and average" {
  let g = @umap.SparseGraph::from_coo(3, 3, [0, 0, 1, 2], [1, 2, 0, 1], [
    0.8, 0.4, 0.6, 0.5,
  ])
  assert_eq(g.nnz(), 4)
  assert_true((g.get(0, 1) - 0.8).abs() < 1.0e-12)
  assert_true((g.get(1, 0) - 0.6).abs() < 1.0e-12)
  assert_eq(g.get(2, 2), 0.0)
  let sym = g.symmetrize_fuzzy_union()
  // (0, 1): 0.8 + 0.6 - 0.48 = 0.92
  assert_true((sym.get(0, 1) - 0.92).abs() < 1.0e-12)
  assert_true((sym.get(1, 0) - 0.92).abs() < 1.0e-12)
  // (0, 2): 0.4 + 0.0 - 0.0 = 0.4
  assert_true((sym.get(0, 2) - 0.4).abs() < 1.0e-12)
  assert_true((sym.get(2, 0) - 0.4).abs() < 1.0e-12)
  let inter = g.symmetrize_fuzzy_union(set_op_mix_ratio=0.0)
  // Intersection of (0,1) = 0.8 * 0.6 = 0.48, (0,2) = 0 -> dropped
  assert_true((inter.get(0, 1) - 0.48).abs() < 1.0e-12)
  assert_eq(inter.get(0, 2), 0.0)
  let avg = g.symmetrize_average()
  assert_true((avg.get(0, 1) - 0.7).abs() < 1.0e-12)
}

///|
test "core: Xoshiro256ss determinism, bounds, normal stats, and sampling" {
  let rng1 = @umap.Xoshiro256ss::from_seed(42UL)
  let rng2 = @umap.Xoshiro256ss::from_seed(42UL)
  for i = 0; i < 16; i = i + 1 {
    assert_eq(rng1.next_u64(), rng2.next_u64())
  }
  let mut sum = 0.0
  let n = 2000
  for i = 0; i < n; i = i + 1 {
    let f = rng1.next_f64()
    assert_true(f >= 0.0 && f < 1.0)
    let r = rng1.next_int(7)
    assert_true(r >= 0 && r < 7)
    sum = sum + rng1.next_normal()
  }
  let mean = sum / n.to_double()
  assert_true(mean.abs() < 0.1)
  let picked = rng1.sample_distinct(20, 6)
  assert_eq(picked.length(), 6)
  for i = 0; i < picked.length(); i = i + 1 {
    for j = i + 1; j < picked.length(); j = j + 1 {
      assert_true(picked[i] != picked[j])
    }
  }
}
