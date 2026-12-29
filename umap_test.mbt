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

///|
test "umap: umap_transform maps unseen points into matching cluster regions" {
  let rng = @umap.Xoshiro256ss::from_seed(555UL)
  let n_per = 15
  let train_rows : Array[Array[Double]] = []
  for c = 0; c < 3; c = c + 1 {
    for _i = 0; _i < n_per; _i = _i + 1 {
      train_rows.push(
        Array::makei(6, fn(d) {
          let base = if d == c * 2 { 8.0 } else { 0.0 }
          base + rng.next_normal() * 0.3
        }),
      )
    }
  }
  let train = @umap.Matrix::from_rows(train_rows)
  let cfg : @umap.UmapConfig = {
    ..@umap.UmapConfig::default(),
    n_neighbors: 10,
    n_epochs: 200,
    seed: 7UL,
  }
  let (train_emb, model) = @umap.umap_fit_transform(train, config=cfg)
  let test_rows : Array[Array[Double]] = []
  for c = 0; c < 3; c = c + 1 {
    test_rows.push(
      Array::makei(6, fn(d) {
        let base = if d == c * 2 { 8.0 } else { 0.0 }
        base + rng.next_normal() * 0.25
      }),
    )
  }
  let queries = @umap.Matrix::from_rows(test_rows)
  let q_emb = @umap.umap_transform(model, queries)
  assert_eq(q_emb.rows, 3)
  assert_eq(q_emb.cols, 2)
  // Each transformed query must be closest to its own cluster centroid in train_emb
  for c = 0; c < 3; c = c + 1 {
    let qx = q_emb.get(c, 0)
    let qy = q_emb.get(c, 1)
    let mut best_cluster = -1
    let mut best_dist = 1.0e18
    for target = 0; target < 3; target = target + 1 {
      let mut cx = 0.0
      let mut cy = 0.0
      for i = 0; i < n_per; i = i + 1 {
        let idx = target * n_per + i
        cx = cx + train_emb.get(idx, 0) / n_per.to_double()
        cy = cy + train_emb.get(idx, 1) / n_per.to_double()
      }
      let dist = (qx - cx) * (qx - cx) + (qy - cy) * (qy - cy)
      if dist < best_dist {
        best_dist = dist
        best_cluster = target
      }
    }
    assert_eq(best_cluster, c)
  }
}

///|
test "umap: umap_fit_supervised increases class separation over unsupervised UMAP" {
  let rng = @umap.Xoshiro256ss::from_seed(888UL)
  let rows : Array[Array[Double]] = []
  let labels : Array[Int32] = []
  for i = 0; i < 40; i = i + 1 {
    let cls = i % 2
    labels.push(cls)
    // Weakly separated overlapping 4D features
    rows.push([
      rng.next_normal() * 0.9,
      rng.next_normal() * 0.9,
      rng.next_normal() * 0.9,
      cls.to_double() * 0.8 + rng.next_normal() * 0.8,
    ])
  }
  let x = @umap.Matrix::from_rows(rows)
  let cfg : @umap.UmapConfig = {
    ..@umap.UmapConfig::default(),
    n_neighbors: 12,
    n_epochs: 250,
    seed: 19UL,
  }
  let (unsup_emb, _) = @umap.umap_fit_transform(x, config=cfg)
  let (sup_emb, _) = @umap.umap_fit_supervised(
    x,
    labels,
    config=cfg,
    target_weight=0.85,
  )
  let mut u0x = 0.0
  let mut u0y = 0.0
  let mut u1x = 0.0
  let mut u1y = 0.0
  let mut s0x = 0.0
  let mut s0y = 0.0
  let mut s1x = 0.0
  let mut s1y = 0.0
  for i = 0; i < 40; i = i + 1 {
    if labels[i] == 0 {
      u0x = u0x + unsup_emb.get(i, 0) / 20.0
      u0y = u0y + unsup_emb.get(i, 1) / 20.0
      s0x = s0x + sup_emb.get(i, 0) / 20.0
      s0y = s0y + sup_emb.get(i, 1) / 20.0
    } else {
      u1x = u1x + unsup_emb.get(i, 0) / 20.0
      u1y = u1y + unsup_emb.get(i, 1) / 20.0
      s1x = s1x + sup_emb.get(i, 0) / 20.0
      s1y = s1y + sup_emb.get(i, 1) / 20.0
    }
  }
  let unsup_sep = ((u0x - u1x) * (u0x - u1x) + (u0y - u1y) * (u0y - u1y)).sqrt()
  let sup_sep = ((s0x - s1x) * (s0x - s1x) + (s0y - s1y) * (s0y - s1y)).sqrt()
  assert_true(sup_sep > 2.0)
  assert_true(sup_sep > unsup_sep)
}
