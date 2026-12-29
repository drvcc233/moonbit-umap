///|
test "datasets: Swiss Roll and S-Curve satisfy exact geometric invariants" {
  let sr = @umap.make_swiss_roll(60, noise=0.0, seed=42UL)
  assert_eq(sr.data.rows, 60)
  assert_eq(sr.data.cols, 3)
  assert_eq(sr.labels.length(), 60)
  for i = 0; i < 60; i = i + 1 {
    let x = sr.data.get(i, 0)
    let y = sr.data.get(i, 1)
    let z = sr.data.get(i, 2)
    let t = sr.t_param[i]
    assert_true((x * x + z * z - t * t).abs() < 1.0e-10)
    assert_true(y >= 0.0 && y <= 21.0)
  }
  let sc = @umap.make_s_curve(60, noise=0.0, seed=42UL)
  assert_eq(sc.data.rows, 60)
  assert_eq(sc.data.cols, 3)
  for i = 0; i < 60; i = i + 1 {
    let x = sc.data.get(i, 0)
    let z = sc.data.get(i, 2)
    assert_true(x.abs() <= 1.0 + 1.0e-12)
    assert_true(z.abs() <= 2.0 + 1.0e-12)
  }
}

///|
test "datasets: Blobs, Circles, and Moons determinism and shapes" {
  let b1 = @umap.make_blobs(
    45,
    n_features=8,
    centers=3,
    cluster_std=0.5,
    seed=7UL,
  )
  let b2 = @umap.make_blobs(
    45,
    n_features=8,
    centers=3,
    cluster_std=0.5,
    seed=7UL,
  )
  assert_eq(b1.data.rows, 45)
  assert_eq(b1.data.cols, 8)
  assert_true(b1.data.approx_equal(b2.data, 1.0e-12))
  let cir = @umap.make_circles(50, noise=0.0, factor=0.5, seed=9UL)
  assert_eq(cir.data.rows, 50)
  assert_eq(cir.data.cols, 2)
  for i = 0; i < 50; i = i + 1 {
    let r = (cir.data.get(i, 0) * cir.data.get(i, 0) +
    cir.data.get(i, 1) * cir.data.get(i, 1)).sqrt()
    let expected = if cir.labels[i] == 0 { 1.0 } else { 0.5 }
    assert_true((r - expected).abs() < 1.0e-12)
  }
  let moons = @umap.make_moons(40, noise=0.02, seed=11UL)
  assert_eq(moons.data.rows, 40)
  assert_eq(moons.data.cols, 2)
}
