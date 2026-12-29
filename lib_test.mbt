///|
test "facade: umap_reduce and tsne_reduce end-to-end on synthetic Swiss Roll" {
  let ds = @umap.make_swiss_roll(80, noise=0.05, seed=42UL)
  let (u_emb, _) = @umap.umap_reduce(
    ds.data,
    n_components=2,
    n_neighbors=10,
    n_epochs=250,
    seed=42UL,
  )
  let u_rep = @umap.evaluate_embedding(
    ds.data,
    u_emb,
    algorithm="umap",
    n_neighbors=8,
    labels=Some(ds.labels),
  )
  assert_true(u_rep.trustworthiness > 0.85)
  assert_true(u_rep.continuity > 0.85)
  let (t_emb, t_mod) = @umap.tsne_reduce(
    ds.data,
    n_components=2,
    perplexity=8.0,
    n_iter=500,
    use_barnes_hut=true,
    seed=42UL,
  )
  let t_rep = @umap.evaluate_embedding(
    ds.data,
    t_emb,
    algorithm="tsne",
    n_neighbors=8,
    kl_divergence=Some(t_mod.kl_divergence),
  )
  if t_rep.trustworthiness <= 0.85 {
    fail("Expected t-SNE trustworthiness > 0.85, got \{t_rep.trustworthiness}")
  }
  assert_eq(@umap.supported_metrics().length(), 11)
}
