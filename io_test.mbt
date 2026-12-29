///|
test "io: CSV parse and format round-trip with headers and labels" {
  let csv = "f1,f2,f3\n1.5,-2.25,3.0\n4.0,0.0,6.5\n"
  let mat = @umap.parse_csv(csv, has_header=true)
  assert_eq(mat.rows, 2)
  assert_eq(mat.cols, 3)
  assert_true((mat.get(0, 1) + 2.25).abs() < 1.0e-12)
  assert_true((mat.get(1, 2) - 6.5).abs() < 1.0e-12)
  let formatted = @umap.format_csv(mat, header=Some(["a", "b", "c"]))
  let reparsed = @umap.parse_csv(formatted, has_header=true)
  assert_true(mat.approx_equal(reparsed, 1.0e-12))
  let labels = @umap.parse_labels_csv("label\n0\n2\n1\n", has_header=true)
  assert_eq(labels, [0, 2, 1])
}

///|
test "io: NumPy .npy 2D C-order and Fortran-order round-trip" {
  let mat = @umap.Matrix::from_rows([
    [1.25, -2.5, 3.75, 4.0],
    [-5.5, 6.25, 0.0, 8.125],
    [9.5, -10.0, 11.25, 12.75],
  ])
  let c_bytes = @umap.serialize_npy_2d(mat, fortran_order=false)
  let c_back = @umap.parse_npy_2d(c_bytes)
  assert_true(mat.approx_equal(c_back, 1.0e-15))
  let f_bytes = @umap.serialize_npy_2d(mat, fortran_order=true)
  let f_back = @umap.parse_npy_2d(f_bytes)
  assert_true(mat.approx_equal(f_back, 1.0e-15))
}

///|
test "io: SVG scatter plot exporter generates valid XML with legend and title" {
  let emb = @umap.Matrix::from_rows([
    [-2.0, 1.0],
    [0.0, -1.5],
    [3.0, 2.5],
    [4.0, 3.0],
  ])
  let svg = @umap.export_embedding_svg(
    emb,
    labels=Some([0, 1, 0, 2]),
    title="UMAP <Test>",
  )
  assert_true(svg.contains("<svg xmlns=\"http://www.w3.org/2000/svg\""))
  assert_true(svg.contains("UMAP &lt;Test&gt;"))
  assert_true(svg.contains("<circle "))
  assert_true(svg.contains("Class 0"))
  assert_true(svg.contains("Class 2"))
  assert_true(svg.contains("</svg>"))
}
