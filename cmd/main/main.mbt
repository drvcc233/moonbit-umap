///|
fn print_usage() -> Unit {
  println("moonbit-umap CLI (pure MoonBit UMAP / Barnes-Hut t-SNE / PCA)")
  println("Usage:")
  println("  umap umap --in <x.npy|csv> --out <emb.npy|csv> [options]")
  println("  umap tsne --in <x.npy|csv> --out <emb.npy|csv> [options]")
  println("  umap pca  --in <x.npy|csv> --out <emb.npy|csv> [options]")
  println(
    "  umap eval --in <x.npy|csv> --emb <emb.npy|csv> [--labels <lbl.csv>] [--report <rep.json>]",
  )
  println(
    "  umap demo [--dataset swiss_roll|s_curve|blobs|circles|moons] [--n-samples N] [--out <emb.csv>] [--svg <plot.svg>] [--html <explorer.html>] [--report <rep.json>]",
  )
  println("  umap benchmark")
  println("  umap ab-params [--spread F] [--min-dist F]")
  println(
    "  umap cdist --in <a.npy|csv> --query <b.npy|csv> --out <d.npy|csv> [--metric NAME] [--minkowski-p P]",
  )
  println(
    "  umap knn --in <x.npy|csv> --out <idx.csv> [--n-neighbors K] [--metric NAME] [--nndescent] [--seed U64]",
  )
  println("Options:")
  println(
    "  --in PATH --out PATH --labels PATH --svg PATH --html PATH --report PATH --query PATH --query-out PATH",
  )
  println(
    "  --n-components K --n-neighbors K --min-dist F --spread F --metric NAME --minkowski-p P",
  )
  println(
    "  --perplexity F --barnes-hut true|false --no-barnes-hut --theta F --epochs N --init spectral|pca|random",
  )
  println(
    "  --target-weight F --seed U64 --has-header --fortran-order --title TEXT",
  )
}

///|
fn ends_with_ci(path : String, suffix : String) -> Bool {
  let lower = path.to_lower()
  lower.has_suffix(suffix)
}

///|
fn load_matrix_auto(path : String, has_header : Bool) -> @umap.Matrix raise {
  if ends_with_ci(path, ".npy") {
    let raw = @fs.read_file_to_bytes(path)
    @umap.parse_npy_2d(raw) catch {
      e => fail(@umap.format_error(e))
    }
  } else {
    let text = @fs.read_file_to_string(path)
    @umap.parse_csv(text, has_header~) catch {
      e => fail(@umap.format_error(e))
    }
  }
}

///|
fn save_matrix_auto(
  path : String,
  mat : @umap.Matrix,
  fortran_order : Bool,
) -> Unit raise {
  if ends_with_ci(path, ".npy") {
    let bytes = @umap.serialize_npy_2d(mat, fortran_order~) catch {
      e => fail(@umap.format_error(e))
    }
    @fs.write_bytes_to_file(path, bytes)
  } else {
    let csv = @umap.format_csv(mat) catch { e => fail(@umap.format_error(e)) }
    @fs.write_string_to_file(path, csv)
  }
}

///|
fn parse_bool_flag(s : String) -> Bool raise {
  let low = s.trim().to_lower()
  if low == "true" || low == "1" || low == "yes" {
    true
  } else if low == "false" || low == "0" || low == "no" {
    false
  } else {
    fail("Invalid boolean value: '\{s}'")
  }
}

///|
fn parse_init_method(s : String) -> @umap.InitMethod raise {
  let low = s.trim().to_lower()
  if low == "spectral" {
    Spectral
  } else if low == "pca" {
    Pca
  } else if low == "random" {
    Random
  } else {
    fail("Unknown init method '\{s}' (expected spectral, pca, or random)")
  }
}

///|
fn parse_u64_decimal(s : String) -> UInt64 raise {
  let t = s.trim()
  if t.is_empty() {
    fail("Empty seed value")
  }
  let mut acc = 0UL
  for i = 0; i < t.length(); i = i + 1 {
    let ch = t[i].to_int()
    if ch < 48 || ch > 57 {
      fail("Invalid unsigned seed '\{s}'")
    }
    acc = acc * 10UL + (ch - 48).to_uint64()
  }
  acc
}

///|
struct CliOpts {
  mut in_path : String
  mut out_path : String
  mut emb_path : String
  mut labels_path : String
  mut svg_path : String
  mut html_path : String
  mut report_path : String
  mut query_path : String
  mut query_out_path : String
  mut n_components : Int32
  mut n_neighbors : Int32
  mut min_dist : Double
  mut spread : Double
  mut metric_name : String
  mut minkowski_p : Double
  mut perplexity : Double
  mut barnes_hut : Bool
  mut theta : Double
  mut epochs : Int32
  mut init_name : String
  mut target_weight : Double
  mut seed : UInt64
  mut has_header : Bool
  mut fortran_order : Bool
  mut nndescent : Bool
  mut dataset : String
  mut n_samples : Int32
  mut title : String
}

///|
fn default_cli_opts() -> CliOpts {
  {
    in_path: "",
    out_path: "",
    emb_path: "",
    labels_path: "",
    svg_path: "",
    html_path: "",
    report_path: "",
    query_path: "",
    query_out_path: "",
    n_components: 2,
    n_neighbors: 15,
    min_dist: 0.1,
    spread: 1.0,
    metric_name: "euclidean",
    minkowski_p: 2.0,
    perplexity: 30.0,
    barnes_hut: true,
    theta: 0.5,
    epochs: 0,
    init_name: "spectral",
    target_weight: 0.5,
    seed: 42UL,
    has_header: false,
    fortran_order: false,
    nndescent: false,
    dataset: "swiss_roll",
    n_samples: 120,
    title: "Manifold Embedding",
  }
}

///|
fn parse_cli_opts(args : Array[String], start : Int32) -> CliOpts raise {
  let opts = default_cli_opts()
  let mut i = start
  while i < args.length() {
    let flag = args[i]
    if flag == "--has-header" {
      opts.has_header = true
      i += 1
    } else if flag == "--fortran-order" {
      opts.fortran_order = true
      i += 1
    } else if flag == "--no-barnes-hut" {
      opts.barnes_hut = false
      i += 1
    } else if flag == "--nndescent" {
      opts.nndescent = true
      i += 1
    } else {
      if i + 1 >= args.length() {
        fail("Missing value after flag \{flag}")
      }
      let val = args[i + 1]
      if flag == "--in" {
        opts.in_path = val
      } else if flag == "--out" {
        opts.out_path = val
      } else if flag == "--emb" {
        opts.emb_path = val
      } else if flag == "--labels" {
        opts.labels_path = val
      } else if flag == "--svg" {
        opts.svg_path = val
      } else if flag == "--html" {
        opts.html_path = val
      } else if flag == "--report" {
        opts.report_path = val
      } else if flag == "--query" {
        opts.query_path = val
      } else if flag == "--query-out" {
        opts.query_out_path = val
      } else if flag == "--n-components" {
        opts.n_components = @string.parse_int(val)
      } else if flag == "--n-neighbors" {
        opts.n_neighbors = @string.parse_int(val)
      } else if flag == "--min-dist" {
        opts.min_dist = @string.parse_double(val)
      } else if flag == "--spread" {
        opts.spread = @string.parse_double(val)
      } else if flag == "--metric" {
        opts.metric_name = val
      } else if flag == "--minkowski-p" {
        opts.minkowski_p = @string.parse_double(val)
      } else if flag == "--perplexity" {
        opts.perplexity = @string.parse_double(val)
      } else if flag == "--barnes-hut" {
        opts.barnes_hut = parse_bool_flag(val)
      } else if flag == "--theta" {
        opts.theta = @string.parse_double(val)
      } else if flag == "--epochs" {
        opts.epochs = @string.parse_int(val)
      } else if flag == "--init" {
        opts.init_name = val
      } else if flag == "--target-weight" {
        opts.target_weight = @string.parse_double(val)
      } else if flag == "--seed" {
        opts.seed = parse_u64_decimal(val)
      } else if flag == "--dataset" {
        opts.dataset = val
      } else if flag == "--n-samples" {
        opts.n_samples = @string.parse_int(val)
      } else if flag == "--title" {
        opts.title = val
      } else {
        fail("Unknown option: \{flag}")
      }
      i += 2
    }
  }
  opts
}

///|
fn write_outputs_and_report(
  x : @umap.Matrix,
  emb : @umap.Matrix,
  algo : String,
  metric : @umap.DistanceMetric,
  labels : Array[Int32]?,
  kl : Double?,
  opts : CliOpts,
) -> Unit raise {
  if !opts.out_path.is_empty() {
    save_matrix_auto(opts.out_path, emb, opts.fortran_order)
  }
  if !opts.svg_path.is_empty() {
    let svg = @umap.export_embedding_svg(emb, labels~, title=opts.title) catch {
      e => fail(@umap.format_error(e))
    }
    @fs.write_string_to_file(opts.svg_path, svg)
  }
  let eval_k = if opts.n_neighbors < x.rows / 2 {
    opts.n_neighbors
  } else {
    let m = (x.rows - 1) / 2
    if m >= 1 {
      m
    } else {
      1
    }
  }
  let rep = @umap.evaluate_embedding(
    x,
    emb,
    algorithm=algo,
    n_neighbors=eval_k,
    metric~,
    labels~,
    kl_divergence=kl,
  ) catch {
    e => fail(@umap.format_error(e))
  }
  let json = @umap.report_to_json(rep)
  if !opts.report_path.is_empty() {
    @fs.write_string_to_file(opts.report_path, json)
  }
  if !opts.html_path.is_empty() {
    let html = @umap.export_embedding_html(
      emb,
      labels~,
      report=Some(rep),
      title=opts.title,
    ) catch {
      e => fail(@umap.format_error(e))
    }
    @fs.write_string_to_file(opts.html_path, html)
  }
  println(
    "[\{algo}] shape=(\{x.rows}, \{x.cols})->(\{emb.rows}, \{emb.cols}) trust=\{rep.trustworthiness} cont=\{rep.continuity} knn_recall=\{rep.knn_recall}",
  )
}

///|
fn format_opt_f64(v : Double?) -> String {
  match v {
    Some(x) => "\{x}"
    None => "null"
  }
}

///|
fn format_f64_array(xs : Array[Double]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i = 0; i < xs.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("\{xs[i]}")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn run_benchmark() -> Unit raise {
  println("moonbit-umap benchmark (pure MoonBit manifold learning):")
  let sr = @umap.make_swiss_roll(100, noise=0.05, seed=42UL) catch {
    e => fail(@umap.format_error(e))
  }
  let blobs = @umap.make_blobs(
    120,
    n_features=10,
    centers=4,
    cluster_std=0.7,
    seed=42UL,
  ) catch {
    e => fail(@umap.format_error(e))
  }
  let circles = @umap.make_circles(100, noise=0.03, factor=0.5, seed=42UL) catch {
    e => fail(@umap.format_error(e))
  }
  let cases : Array[(String, @umap.LabeledDataset)] = [
    ("swiss_roll(100x3)", sr),
    ("blobs_10d(120x10)", blobs),
    ("circles(100x2)", circles),
  ]
  for item in cases {
    let (name, ds) = item
    let (u_emb, _) = @umap.umap_reduce(
      ds.data,
      n_components=2,
      n_neighbors=12,
      n_epochs=250,
      seed=42UL,
    ) catch {
      e => fail(@umap.format_error(e))
    }
    let u_rep = @umap.evaluate_embedding(
      ds.data,
      u_emb,
      algorithm="umap",
      n_neighbors=10,
      labels=Some(ds.labels),
    ) catch {
      e => fail(@umap.format_error(e))
    }
    let (t_emb, t_mod) = @umap.tsne_reduce(
      ds.data,
      n_components=2,
      perplexity=15.0,
      n_iter=500,
      use_barnes_hut=true,
      seed=42UL,
    ) catch {
      e => fail(@umap.format_error(e))
    }
    let t_rep = @umap.evaluate_embedding(
      ds.data,
      t_emb,
      algorithm="tsne-bh",
      n_neighbors=10,
      labels=Some(ds.labels),
      kl_divergence=Some(t_mod.kl_divergence),
    ) catch {
      e => fail(@umap.format_error(e))
    }
    let (p_emb, p_mod) = @umap.pca_fit_transform(
      ds.data,
      if ds.data.cols >= 2 {
        2
      } else {
        1
      },
    ) catch {
      e => fail(@umap.format_error(e))
    }
    let p_rep = @umap.evaluate_embedding(
      ds.data,
      p_emb,
      algorithm="pca",
      n_neighbors=10,
      labels=Some(ds.labels),
    ) catch {
      e => fail(@umap.format_error(e))
    }
    println(
      "  \{name} | UMAP: trust=\{u_rep.trustworthiness} cont=\{u_rep.continuity} sil=\{format_opt_f64(u_rep.silhouette)}",
    )
    println(
      "  \{name} | tSNE-BH: trust=\{t_rep.trustworthiness} cont=\{t_rep.continuity} kl=\{t_mod.kl_divergence}",
    )
    println(
      "  \{name} | PCA: trust=\{p_rep.trustworthiness} exp_var=\{format_f64_array(p_mod.explained_variance_ratio)}",
    )
  }
}

///|
fn generate_demo_dataset(
  name : String,
  n : Int32,
  seed : UInt64,
) -> @umap.LabeledDataset raise {
  let low = name.trim().to_lower()
  if low == "swiss_roll" {
    @umap.make_swiss_roll(n, noise=0.05, seed~) catch {
      e => fail(@umap.format_error(e))
    }
  } else if low == "s_curve" {
    @umap.make_s_curve(n, noise=0.05, seed~) catch {
      e => fail(@umap.format_error(e))
    }
  } else if low == "blobs" {
    @umap.make_blobs(n, n_features=10, centers=4, cluster_std=0.8, seed~) catch {
      e => fail(@umap.format_error(e))
    }
  } else if low == "circles" {
    @umap.make_circles(n, noise=0.04, factor=0.5, seed~) catch {
      e => fail(@umap.format_error(e))
    }
  } else if low == "moons" {
    @umap.make_moons(n, noise=0.06, seed~) catch {
      e => fail(@umap.format_error(e))
    }
  } else {
    fail("Unknown dataset '\{name}'")
  }
}

///|
fn run_cli(args : Array[String]) -> Unit raise {
  if args.length() < 2 {
    print_usage()
    return
  }
  let cmd = args[1]
  if cmd == "--help" || cmd == "-h" || cmd == "help" {
    print_usage()
    return
  }
  if cmd == "benchmark" {
    run_benchmark()
    return
  }
  let opts = parse_cli_opts(args, 2)
  let metric = @umap.DistanceMetric::parse(opts.metric_name, p=opts.minkowski_p) catch {
    e => fail(@umap.format_error(e))
  }
  if cmd == "demo" {
    let ds = generate_demo_dataset(opts.dataset, opts.n_samples, opts.seed)
    let k_eff = if opts.n_neighbors < ds.data.rows {
      opts.n_neighbors
    } else {
      ds.data.rows - 1
    }
    let cfg = @umap.make_umap_config(
      n_components=opts.n_components,
      n_neighbors=k_eff,
      min_dist=opts.min_dist,
      spread=opts.spread,
      metric~,
      n_epochs=opts.epochs,
      seed=opts.seed,
    )
    let (emb, _) = @umap.umap_fit_transform(ds.data, config=cfg) catch {
      e => fail(@umap.format_error(e))
    }
    write_outputs_and_report(
      ds.data,
      emb,
      "umap-demo(\{opts.dataset})",
      metric,
      Some(ds.labels),
      None,
      opts,
    )
    return
  }
  if cmd == "ab-params" {
    let (a, b) = @umap.find_ab_params(opts.spread, opts.min_dist) catch {
      e => fail(@umap.format_error(e))
    }
    println(
      "{\"spread\": \{opts.spread}, \"min_dist\": \{opts.min_dist}, \"a\": \{a}, \"b\": \{b}}",
    )
    return
  }
  if cmd == "cdist" {
    if opts.in_path.is_empty() ||
      opts.query_path.is_empty() ||
      opts.out_path.is_empty() {
      fail("cdist requires --in, --query, and --out")
    }
    let a = load_matrix_auto(opts.in_path, opts.has_header)
    let b = load_matrix_auto(opts.query_path, opts.has_header)
    let dmat = @umap.cdist(a, b, metric) catch {
      e => fail(@umap.format_error(e))
    }
    save_matrix_auto(opts.out_path, dmat, opts.fortran_order)
    println("cdist shape=(\{dmat.rows}, \{dmat.cols}) metric=\{metric.name()}")
    return
  }
  if cmd == "knn" {
    if opts.in_path.is_empty() || opts.out_path.is_empty() {
      fail("knn requires --in and --out")
    }
    let x = load_matrix_auto(opts.in_path, opts.has_header)
    let res = if opts.nndescent {
      @umap.knn_nndescent(
        x,
        opts.n_neighbors,
        metric,
        include_self=false,
        seed=opts.seed,
      ) catch {
        e => fail(@umap.format_error(e))
      }
    } else {
      @umap.knn_exact(x, opts.n_neighbors, metric, include_self=false) catch {
        e => fail(@umap.format_error(e))
      }
    }
    let idx_mat = @umap.Matrix::from_flat(
      res.n_samples,
      res.k,
      res.indices.map(fn(v) { v.to_double() }),
    ) catch {
      e => fail(@umap.format_error(e))
    }
    save_matrix_auto(opts.out_path, idx_mat, opts.fortran_order)
    println(
      "knn shape=(\{res.n_samples}, \{res.k}) nndescent=\{opts.nndescent}",
    )
    return
  }
  if opts.in_path.is_empty() {
    fail("Command '\{cmd}' requires --in <path>")
  }
  let x = load_matrix_auto(opts.in_path, opts.has_header)
  let labels : Array[Int32]? = if opts.labels_path.is_empty() {
    None
  } else {
    let txt = @fs.read_file_to_string(opts.labels_path)
    let parsed = @umap.parse_labels_csv(txt, has_header=opts.has_header) catch {
      e => fail(@umap.format_error(e))
    }
    Some(parsed)
  }
  if cmd == "umap" {
    let init_m = parse_init_method(opts.init_name)
    let cfg = @umap.make_umap_config(
      n_components=opts.n_components,
      n_neighbors=opts.n_neighbors,
      min_dist=opts.min_dist,
      spread=opts.spread,
      metric~,
      n_epochs=opts.epochs,
      init=init_m,
      seed=opts.seed,
    )
    let (emb, model) = match labels {
      Some(lbls) =>
        @umap.umap_fit_supervised(
          x,
          lbls,
          config=cfg,
          target_weight=opts.target_weight,
        ) catch {
          e => fail(@umap.format_error(e))
        }
      None =>
        @umap.umap_fit_transform(x, config=cfg) catch {
          e => fail(@umap.format_error(e))
        }
    }
    if !opts.query_path.is_empty() {
      let q = load_matrix_auto(opts.query_path, opts.has_header)
      let q_emb = @umap.umap_transform(model, q) catch {
        e => fail(@umap.format_error(e))
      }
      if !opts.query_out_path.is_empty() {
        save_matrix_auto(opts.query_out_path, q_emb, opts.fortran_order)
      }
    }
    write_outputs_and_report(x, emb, "umap", metric, labels, None, opts)
    return
  }
  if cmd == "tsne" {
    let init_m = if opts.init_name == "spectral" {
      @umap.InitMethod::Pca
    } else {
      parse_init_method(opts.init_name)
    }
    let n_iter = if opts.epochs > 0 { opts.epochs } else { 1000 }
    let cfg = @umap.make_tsne_config(
      n_components=opts.n_components,
      perplexity=opts.perplexity,
      n_iter~,
      theta=opts.theta,
      use_barnes_hut=opts.barnes_hut,
      metric~,
      init=init_m,
      seed=opts.seed,
    )
    let (emb, model) = @umap.tsne_fit_transform(x, config=cfg) catch {
      e => fail(@umap.format_error(e))
    }
    write_outputs_and_report(
      x,
      emb,
      if opts.barnes_hut {
        "tsne-barnes-hut"
      } else {
        "tsne-exact"
      },
      metric,
      labels,
      Some(model.kl_divergence),
      opts,
    )
    return
  }
  if cmd == "pca" {
    let (emb, p_mod) = @umap.pca_fit_transform(x, opts.n_components) catch {
      e => fail(@umap.format_error(e))
    }
    println(
      "pca explained_variance_ratio=\{format_f64_array(p_mod.explained_variance_ratio)}",
    )
    write_outputs_and_report(x, emb, "pca", metric, labels, None, opts)
    return
  }
  if cmd == "eval" {
    if opts.emb_path.is_empty() {
      fail("eval requires --emb <path>")
    }
    let emb = load_matrix_auto(opts.emb_path, opts.has_header)
    write_outputs_and_report(x, emb, "eval", metric, labels, None, opts)
    return
  }
  fail("Unknown command '\{cmd}'")
}

///|
fn main {
  let args = @env.args()
  run_cli(args) catch {
    e => {
      println("Error: \{e}")
      panic()
    }
  }
}
