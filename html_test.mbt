///|
test "html: export_embedding_html generates XSS-safe interactive explorer with telemetry" {
  let ds = @umap.make_blobs(
    30,
    n_features=6,
    centers=3,
    cluster_std=0.6,
    seed=42UL,
  )
  let (emb, _) = @umap.umap_reduce(
    ds.data,
    n_components=3,
    n_neighbors=8,
    n_epochs=100,
    seed=42UL,
  )
  let rep = @umap.evaluate_embedding(
    ds.data,
    emb,
    algorithm="umap-3d",
    n_neighbors=6,
    labels=Some(ds.labels),
  )
  let html = @umap.export_embedding_html(
    emb,
    labels=Some(ds.labels),
    report=Some(rep),
    title="3D <Test> & \"UMAP\"",
  )
  assert_true(html.contains("<!DOCTYPE html>"))
  assert_true(html.contains("3D &lt;Test&gt; &amp; &quot;UMAP&quot;"))
  assert_true(html.contains("const IS3D=true;"))
  assert_true(html.contains("\"algorithm\": \"umap-3d\""))
  assert_true(html.contains("<canvas id=\"cv\"></canvas>"))
}
