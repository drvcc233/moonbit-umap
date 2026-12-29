///|
test "tsne: QuadTree Barnes-Hut theta=0.0 matches exact repulsive forces and Z" {
  let rng = @umap.Xoshiro256ss::from_seed(321UL)
  let n = 40
  let rows = Array::makei(n, fn(_) {
    [rng.next_normal() * 5.0, rng.next_normal() * 5.0]
  })
  let emb = @umap.Matrix::from_rows(rows)
  let tree = @umap.QuadTree::build(emb)
  let (rep_bh0, z_bh0) = tree.compute_repulsive_forces(emb, 0.0)
  // Compute exact N^2 Z and repulsive forces
  let rep_exact = Array::make(n * 2, 0.0)
  let mut z_exact = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if i == j {
        continue
      }
      let dx = emb.get(i, 0) - emb.get(j, 0)
      let dy = emb.get(i, 1) - emb.get(j, 1)
      let q = 1.0 / (1.0 + dx * dx + dy * dy)
      z_exact = z_exact + q
      rep_exact[i * 2] = rep_exact[i * 2] + q * q * dx
      rep_exact[i * 2 + 1] = rep_exact[i * 2 + 1] + q * q * dy
    }
  }
  assert_true((z_bh0 - z_exact).abs() < 1.0e-10)
  for k = 0; k < n * 2; k = k + 1 {
    assert_true((rep_bh0[k] - rep_exact[k]).abs() < 1.0e-10)
  }
  // Check Barnes-Hut theta=0.5 approximates Z closely
  let (_, z_bh5) = tree.compute_repulsive_forces(emb, 0.5)
  assert_true((z_bh5 - z_exact).abs() / z_exact < 0.08)
}

///|
test "tsne: perplexity search achieves target Shannon entropy" {
  let rng = @umap.Xoshiro256ss::from_seed(404UL)
  let rows = Array::makei(35, fn(i) {
    let base = (i % 3).to_double() * 4.0
    [
      base + rng.next_normal() * 0.5,
      rng.next_normal() * 0.5,
      rng.next_normal() * 0.5,
    ]
  })
  let x = @umap.Matrix::from_rows(rows)
  let p = @umap.tsne_joint_probabilities(x, 10.0, Euclidean)
  assert_eq(p.n_rows, 35)
  assert_eq(p.n_cols, 35)
  let mut total = 0.0
  for i = 0; i < 35; i = i + 1 {
    assert_eq(p.get(i, i), 0.0)
    for nb in p.row_neighbors(i) {
      total = total + nb.1
      assert_true((p.get(nb.0, i) - nb.1).abs() < 1.0e-12)
    }
  }
  assert_true((total - 1.0).abs() < 1.0e-10)
}

///|
test "tsne: Barnes-Hut t-SNE separates 5D clusters with low KL divergence" {
  let rng = @umap.Xoshiro256ss::from_seed(777UL)
  let n_per = 15
  let rows : Array[Array[Double]] = []
  for c = 0; c < 3; c = c + 1 {
    for _i = 0; _i < n_per; _i = _i + 1 {
      rows.push(
        Array::makei(5, fn(d) {
          let center = if d == c { 7.0 } else { 0.0 }
          center + rng.next_normal() * 0.35
        }),
      )
    }
  }
  let x = @umap.Matrix::from_rows(rows)
  let cfg : @umap.TsneConfig = {
    ..@umap.TsneConfig::default(),
    perplexity: 10.0,
    n_iter: 350,
    early_exaggeration_iter: 80,
    theta: 0.5,
    use_barnes_hut: true,
    seed: 42UL,
  }
  let (emb, model) = @umap.tsne_fit_transform(x, config=cfg)
  assert_eq(emb.rows, 45)
  assert_eq(emb.cols, 2)
  if !(model.kl_divergence >= 0.0 && model.kl_divergence < 0.6) {
    fail("Expected KL < 0.6, got \{model.kl_divergence}")
  }
  // Cluster centroids should be cleanly separated
  let cx = Array::make(3, 0.0)
  let cy = Array::make(3, 0.0)
  for c = 0; c < 3; c = c + 1 {
    for i = 0; i < n_per; i = i + 1 {
      let idx = c * n_per + i
      cx[c] = cx[c] + emb.get(idx, 0) / n_per.to_double()
      cy[c] = cy[c] + emb.get(idx, 1) / n_per.to_double()
    }
  }
  let mut min_inter = 1.0e9
  for a = 0; a < 3; a = a + 1 {
    for b = a + 1; b < 3; b = b + 1 {
      let d = ((cx[a] - cx[b]) * (cx[a] - cx[b]) +
      (cy[a] - cy[b]) * (cy[a] - cy[b])).sqrt()
      if d < min_inter {
        min_inter = d
      }
    }
  }
  assert_true(min_inter > 5.0)
}

///|
test "tsne: OctTree 3D Barnes-Hut theta=0.0 matches exact repulsive forces and 3D t-SNE" {
  let rng = @umap.Xoshiro256ss::from_seed(654UL)
  let n = 36
  let rows = Array::makei(n, fn(_) {
    [rng.next_normal() * 4.0, rng.next_normal() * 4.0, rng.next_normal() * 4.0]
  })
  let emb = @umap.Matrix::from_rows(rows)
  let tree = @umap.OctTree::build(emb)
  let (rep_bh0, z_bh0) = tree.compute_repulsive_forces(emb, 0.0)
  let rep_exact = Array::make(n * 3, 0.0)
  let mut z_exact = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if i == j {
        continue
      }
      let dx = emb.get(i, 0) - emb.get(j, 0)
      let dy = emb.get(i, 1) - emb.get(j, 1)
      let dz = emb.get(i, 2) - emb.get(j, 2)
      let q = 1.0 / (1.0 + dx * dx + dy * dy + dz * dz)
      z_exact = z_exact + q
      rep_exact[i * 3] = rep_exact[i * 3] + q * q * dx
      rep_exact[i * 3 + 1] = rep_exact[i * 3 + 1] + q * q * dy
      rep_exact[i * 3 + 2] = rep_exact[i * 3 + 2] + q * q * dz
    }
  }
  assert_true((z_bh0 - z_exact).abs() < 1.0e-10)
  for k = 0; k < n * 3; k = k + 1 {
    assert_true((rep_bh0[k] - rep_exact[k]).abs() < 1.0e-10)
  }
  let ds = @umap.make_blobs(
    60,
    n_features=6,
    centers=3,
    cluster_std=0.6,
    seed=42UL,
  )
  let (e3, m3) = @umap.tsne_reduce(
    ds.data,
    n_components=3,
    perplexity=10.0,
    n_iter=350,
    use_barnes_hut=true,
    theta=0.5,
    seed=42UL,
  )
  assert_eq(e3.rows, 60)
  assert_eq(e3.cols, 3)
  assert_true(m3.kl_divergence >= 0.0 && m3.kl_divergence < 0.7)
  let rep = @umap.evaluate_embedding(
    ds.data,
    e3,
    algorithm="tsne-3d",
    n_neighbors=8,
    labels=Some(ds.labels),
  )
  assert_true(rep.trustworthiness > 0.9)
}
