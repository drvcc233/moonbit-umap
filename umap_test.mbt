///|
test "umap: find_ab_params matches standard (spread=1.0, min_dist=0.1) curve" {
  let (a, b) = @umap.find_ab_params(1.0, 0.1)
  // Reference from lmcinnes/umap + scipy.optimize.curve_fit: a ~= 1.5769, b ~= 0.8951
  assert_true((a - 1.576943).abs() < 0.02)
  assert_true((b - 0.895061).abs() < 0.01)
  let (a2, b2) = @umap.find_ab_params(1.0, 0.5)
  assert_true(a2 > 0.0 && b2 > 0.0)
  // Check curve at x = 0.5 is close to 1.0 when min_dist = 0.5
  let val_at_md = 1.0 / (1.0 + a2 * @math.pow(0.5, 2.0 * b2))
  assert_true((val_at_md - 1.0).abs() < 0.12)
}

///|
test "umap: umap_fit_transform separates well-spaced 6D clusters deterministically" {
  let rng = @umap.Xoshiro256ss::from_seed(2026UL)
  let n_per = 15
  let rows : Array[Array[Double]] = []
  for c = 0; c < 3; c = c + 1 {
    for _i = 0; _i < n_per; _i = _i + 1 {
      let r = Array::makei(6, fn(d) {
        let base = if d == c * 2 { 8.0 } else { 0.0 }
        base + rng.next_normal() * 0.35
      })
      rows.push(r)
    }
  }
  let x = @umap.Matrix::from_rows(rows)
  let cfg : @umap.UmapConfig = {
    ..@umap.UmapConfig::default(),
    n_neighbors: 10,
    n_epochs: 200,
    seed: 42UL,
  }
  let (emb1, model1) = @umap.umap_fit_transform(x, config=cfg)
  let (emb2, _) = @umap.umap_fit_transform(x, config=cfg)
  assert_eq(emb1.rows, 45)
  assert_eq(emb1.cols, 2)
  assert_true(emb1.approx_equal(emb2, 1.0e-12))
  assert_eq(model1.graph.n_rows, 45)
  // Compute intra-cluster vs inter-cluster centroid distance in embedding
  let cx = Array::make(3, 0.0)
  let cy = Array::make(3, 0.0)
  for c = 0; c < 3; c = c + 1 {
    for i = 0; i < n_per; i = i + 1 {
      let idx = c * n_per + i
      cx[c] = cx[c] + emb1.get(idx, 0) / n_per.to_double()
      cy[c] = cy[c] + emb1.get(idx, 1) / n_per.to_double()
    }
  }
  let mut min_inter = 1.0e9
  for a = 0; a < 3; a = a + 1 {
    for b = a + 1; b < 3; b = b + 1 {
      let dx = cx[a] - cx[b]
      let dy = cy[a] - cy[b]
      let d = (dx * dx + dy * dy).sqrt()
      if d < min_inter {
        min_inter = d
      }
    }
  }
  let mut max_intra = 0.0
  for c = 0; c < 3; c = c + 1 {
    for i = 0; i < n_per; i = i + 1 {
      let idx = c * n_per + i
      let dx = emb1.get(idx, 0) - cx[c]
      let dy = emb1.get(idx, 1) - cy[c]
      let d = (dx * dx + dy * dy).sqrt()
      if d > max_intra {
        max_intra = d
      }
    }
  }
  assert_true(min_inter > max_intra * 2.0)
}
