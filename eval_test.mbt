///|
test "eval: trustworthiness, continuity, and knn_recall are 1.0 on identical embedding" {
  let x = @umap.Matrix::from_rows([
    [0.0, 0.0],
    [1.0, 0.1],
    [2.0, 0.0],
    [10.0, 10.0],
    [11.0, 10.2],
    [12.0, 10.1],
    [20.0, 0.0],
    [21.0, 0.3],
    [22.0, 0.1],
    [30.0, 10.0],
    [31.0, 10.1],
    [32.0, 9.9],
  ])
  assert_true(
    (@umap.trustworthiness(x, x, n_neighbors=3) - 1.0).abs() < 1.0e-12,
  )
  assert_true((@umap.continuity(x, x, n_neighbors=3) - 1.0).abs() < 1.0e-12)
  assert_true((@umap.knn_recall(x, x, k=3) - 1.0).abs() < 1.0e-12)
  // Scrambled row assignment breaks neighborhoods -> lower trustworthiness
  let scrambled = x.slice_rows([5, 11, 1, 9, 3, 7, 0, 8, 2, 10, 4, 6])
  assert_true(@umap.trustworthiness(x, scrambled, n_neighbors=3) < 0.85)
}

///|
test "eval: silhouette_score and evaluate_embedding JSON report on 3-cluster UMAP" {
  let rng = @umap.Xoshiro256ss::from_seed(9001UL)
  let rows : Array[Array[Double]] = []
  let labels : Array[Int32] = []
  for c = 0; c < 3; c = c + 1 {
    for _i = 0; _i < 12; _i = _i + 1 {
      labels.push(c)
      rows.push(
        Array::makei(6, fn(d) {
          let base = if d == c * 2 { 6.0 } else { 0.0 }
          base + rng.next_normal() * 0.35
        }),
      )
    }
  }
  let x = @umap.Matrix::from_rows(rows)
  let cfg : @umap.UmapConfig = {
    ..@umap.UmapConfig::default(),
    n_neighbors: 10,
    n_epochs: 200,
    seed: 42UL,
  }
  let (emb, _) = @umap.umap_fit_transform(x, config=cfg)
  let rep = @umap.evaluate_embedding(
    x,
    emb,
    algorithm="umap",
    n_neighbors=5,
    labels=Some(labels),
  )
  assert_true(rep.trustworthiness > 0.85)
  assert_true(rep.continuity > 0.85)
  match rep.silhouette {
    Some(s) => assert_true(s > 0.6)
    None => fail("Expected silhouette score")
  }
  let json = @umap.report_to_json(rep)
  assert_true(json.contains("\"algorithm\": \"umap\""))
  assert_true(json.contains("\"trustworthiness\":"))
  assert_true(json.contains("\"silhouette\":"))
}
