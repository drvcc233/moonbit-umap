///|
fn find_substr(s : String, pat : String, start : Int32) -> Int32 {
  let slen = s.length()
  let plen = pat.length()
  if plen == 0 || start < 0 || start + plen > slen {
    return -1
  }
  for i = start; i <= slen - plen; i = i + 1 {
    let mut ok = true
    for j = 0; j < plen; j = j + 1 {
      if s[i + j] != pat[j] {
        ok = false
        break
      }
    }
    if ok {
      return i
    }
  }
  -1
}

///|
fn parse_nonneg_int(tok : String) -> Int32 raise ManifoldError {
  if tok.is_empty() {
    raise ManifoldError::IoError("Empty integer token")
  }
  let mut acc = 0
  for i = 0; i < tok.length(); i = i + 1 {
    let ch = tok[i].to_int()
    if ch < 48 || ch > 57 {
      raise ManifoldError::IoError("Invalid unsigned integer token: '\{tok}'")
    }
    acc = acc * 10 + (ch - 48)
  }
  acc
}

///|
/// Parses a 2D numeric CSV string into a `Matrix`.
pub fn parse_csv(
  text : String,
  has_header~ : Bool = false,
) -> Matrix raise ManifoldError {
  let lines : Array[String] = []
  for raw_line in text.split("\n") {
    let trimmed = raw_line.trim().to_owned()
    if !trimmed.is_empty() {
      lines.push(trimmed)
    }
  }
  let start_row = if has_header { 1 } else { 0 }
  if lines.length() <= start_row {
    return { rows: 0, cols: 0, data: [], }
  }
  let rows : Array[Array[Double]] = []
  for i = start_row; i < lines.length(); i = i + 1 {
    let row : Array[Double] = []
    for tok_view in lines[i].split(",") {
      let tok = tok_view.trim().to_owned()
      if tok.is_empty() {
        raise ManifoldError::IoError("Empty CSV cell at line \{i + 1}")
      }
      let val = @string.parse_double(tok) catch {
        _ =>
          raise ManifoldError::IoError(
            "Invalid floating-point CSV value '\{tok}' at line \{i + 1}",
          )
      }
      if !is_finite_f64(val) {
        raise ManifoldError::IoError(
          "Non-finite CSV value '\{tok}' at line \{i + 1}",
        )
      }
      row.push(val)
    }
    rows.push(row)
  }
  Matrix::from_rows(rows)
}

///|
/// Parses a single-column integer label CSV (or comma-separated flat list).
pub fn parse_labels_csv(
  text : String,
  has_header~ : Bool = false,
) -> Array[Int32] raise ManifoldError {
  let lines : Array[String] = []
  for raw_line in text.split("\n") {
    let trimmed = raw_line.trim().to_owned()
    if !trimmed.is_empty() {
      lines.push(trimmed)
    }
  }
  let start_row = if has_header { 1 } else { 0 }
  let labels : Array[Int32] = []
  for i = start_row; i < lines.length(); i = i + 1 {
    for tok_view in lines[i].split(",") {
      let tok = tok_view.trim().to_owned()
      if tok.is_empty() {
        continue
      }
      let val = @string.parse_int(tok) catch {
        _ =>
          raise ManifoldError::IoError(
            "Invalid integer label '\{tok}' at line \{i + 1}",
          )
      }
      labels.push(val)
    }
  }
  labels
}

///|
/// Formats a `Matrix` as CSV text, optionally prepending a column header row.
pub fn format_csv(
  mat : Matrix,
  header~ : Array[String]? = None,
) -> String raise ManifoldError {
  let sb = StringBuilder()
  match header {
    Some(cols) => {
      if cols.length() != mat.cols {
        raise ManifoldError::InvalidShape(
          "CSV header length \{cols.length()} != matrix cols \{mat.cols}",
        )
      }
      for c = 0; c < cols.length(); c = c + 1 {
        if c > 0 {
          sb.write_string(",")
        }
        sb.write_string(cols[c])
      }
      sb.write_string("\n")
    }
    None => ()
  }
  for r = 0; r < mat.rows; r = r + 1 {
    let base = r * mat.cols
    for c = 0; c < mat.cols; c = c + 1 {
      if c > 0 {
        sb.write_string(",")
      }
      sb.write_string(mat.data[base + c].to_string())
    }
    sb.write_string("\n")
  }
  sb.to_string()
}

///|
fn read_u16_le(bytes : Bytes, off : Int32) -> Int32 {
  bytes[off].to_int() | (bytes[off + 1].to_int() << 8)
}

///|
fn read_u32_endian(bytes : Bytes, off : Int32, big_endian : Bool) -> UInt32 {
  if big_endian {
    (bytes[off].to_int().reinterpret_as_uint() << 24) |
    (bytes[off + 1].to_int().reinterpret_as_uint() << 16) |
    (bytes[off + 2].to_int().reinterpret_as_uint() << 8) |
    bytes[off + 3].to_int().reinterpret_as_uint()
  } else {
    bytes[off].to_int().reinterpret_as_uint() |
    (bytes[off + 1].to_int().reinterpret_as_uint() << 8) |
    (bytes[off + 2].to_int().reinterpret_as_uint() << 16) |
    (bytes[off + 3].to_int().reinterpret_as_uint() << 24)
  }
}

///|
fn read_u64_endian(bytes : Bytes, off : Int32, big_endian : Bool) -> UInt64 {
  if big_endian {
    (bytes[off].to_int().to_uint64() << 56) |
    (bytes[off + 1].to_int().to_uint64() << 48) |
    (bytes[off + 2].to_int().to_uint64() << 40) |
    (bytes[off + 3].to_int().to_uint64() << 32) |
    (bytes[off + 4].to_int().to_uint64() << 24) |
    (bytes[off + 5].to_int().to_uint64() << 16) |
    (bytes[off + 6].to_int().to_uint64() << 8) |
    bytes[off + 7].to_int().to_uint64()
  } else {
    bytes[off].to_int().to_uint64() |
    (bytes[off + 1].to_int().to_uint64() << 8) |
    (bytes[off + 2].to_int().to_uint64() << 16) |
    (bytes[off + 3].to_int().to_uint64() << 24) |
    (bytes[off + 4].to_int().to_uint64() << 32) |
    (bytes[off + 5].to_int().to_uint64() << 40) |
    (bytes[off + 6].to_int().to_uint64() << 48) |
    (bytes[off + 7].to_int().to_uint64() << 56)
  }
}

///|
fn parse_npy_header(
  header_text : String,
) -> (String, Bool, Array[Int32]) raise ManifoldError {
  let d_idx = find_substr(header_text, "'descr'", 0)
  if d_idx < 0 {
    raise ManifoldError::IoError("Missing 'descr' in .npy header")
  }
  let q1 = find_substr(header_text, "'", d_idx + 7)
  if q1 < 0 {
    raise ManifoldError::IoError("Malformed 'descr' quote in .npy header")
  }
  let q2 = find_substr(header_text, "'", q1 + 1)
  if q2 < 0 {
    raise ManifoldError::IoError("Unterminated 'descr' value in .npy header")
  }
  let descr = header_text[q1 + 1:q2].to_owned()
  let f_idx = find_substr(header_text, "'fortran_order'", 0)
  let fortran_order = if f_idx >= 0 {
    let t_idx = find_substr(header_text, "True", f_idx)
    let fl_idx = find_substr(header_text, "False", f_idx)
    t_idx >= 0 && (fl_idx < 0 || t_idx < fl_idx)
  } else {
    false
  }
  let s_idx = find_substr(header_text, "'shape'", 0)
  if s_idx < 0 {
    raise ManifoldError::IoError("Missing 'shape' in .npy header")
  }
  let p1 = find_substr(header_text, "(", s_idx)
  let p2 = find_substr(header_text, ")", p1 + 1)
  if p1 < 0 || p2 < 0 {
    raise ManifoldError::IoError("Malformed 'shape' tuple in .npy header")
  }
  let inner = header_text[p1 + 1:p2].to_owned()
  let dims : Array[Int32] = []
  let cur = StringBuilder()
  for i = 0; i < inner.length(); i = i + 1 {
    let ch = inner[i]
    if ch == ',' {
      let tok = cur.to_string().trim().to_owned()
      if !tok.is_empty() {
        dims.push(parse_nonneg_int(tok))
      }
      cur.reset()
    } else {
      cur.write_char(ch.to_int().unsafe_to_char())
    }
  }
  let tail = cur.to_string().trim().to_owned()
  if !tail.is_empty() {
    dims.push(parse_nonneg_int(tail))
  }
  (descr, fortran_order, dims)
}

///|
/// Parses a 2D NumPy `.npy` (v1.0/v2.0) payload (`<f8`, `>f8`, `<f4`, `>f4`, `<i4`, `>i4`, `<i8`, `>i8`)
/// in either C-order or Fortran-order into a row-major `Matrix`.
pub fn parse_npy_2d(bytes : Bytes) -> Matrix raise ManifoldError {
  if bytes.length() < 10 {
    raise ManifoldError::IoError(".npy buffer too short")
  }
  if bytes[0].to_int() != 0x93 ||
    bytes[1].to_int() != 0x4E ||
    bytes[2].to_int() != 0x55 ||
    bytes[3].to_int() != 0x4D ||
    bytes[4].to_int() != 0x50 ||
    bytes[5].to_int() != 0x59 {
    raise ManifoldError::IoError("Invalid .npy magic header")
  }
  let major = bytes[6].to_int()
  let (hdr_len, hdr_start) = if major == 1 {
    (read_u16_le(bytes, 8), 10)
  } else if major == 2 || major == 3 {
    if bytes.length() < 12 {
      raise ManifoldError::IoError("Truncated .npy v2/v3 header")
    }
    (read_u32_endian(bytes, 8, false).reinterpret_as_int(), 12)
  } else {
    raise ManifoldError::UnsupportedFormat("Unsupported .npy version \{major}")
  }
  let data_off = hdr_start + hdr_len
  if data_off > bytes.length() {
    raise ManifoldError::IoError("Truncated .npy header")
  }
  let hdr_sb = StringBuilder()
  for i = hdr_start; i < data_off; i = i + 1 {
    hdr_sb.write_char(bytes[i].to_int().unsafe_to_char())
  }
  let (descr, fortran_order, dims) = parse_npy_header(hdr_sb.to_string())
  if dims.length() != 2 {
    raise ManifoldError::UnsupportedFormat(
      "parse_npy_2d expects a 2D array, got \{dims.length()}D",
    )
  }
  let rows = dims[0]
  let cols = dims[1]
  let count = rows * cols
  let (elem_size, big_endian, kind) = match descr {
    "<f8" | "=f8" => (8, false, 0)
    ">f8" => (8, true, 0)
    "<f4" | "=f4" => (4, false, 1)
    ">f4" => (4, true, 1)
    "<i4" | "=i4" => (4, false, 2)
    ">i4" => (4, true, 2)
    "<i8" | "=i8" => (8, false, 3)
    ">i8" => (8, true, 3)
    _ =>
      raise ManifoldError::UnsupportedFormat(
        "Unsupported .npy dtype '\{descr}'",
      )
  }
  let expected_bytes = count * elem_size
  if bytes.length() - data_off < expected_bytes {
    raise ManifoldError::IoError(
      "Truncated .npy payload: expected \{expected_bytes} bytes, got \{bytes.length() - data_off}",
    )
  }
  let out = Array::make(count, 0.0)
  for idx = 0; idx < count; idx = idx + 1 {
    let boff = data_off + idx * elem_size
    let val = match kind {
      0 => read_u64_endian(bytes, boff, big_endian).reinterpret_as_double()
      1 =>
        Float::reinterpret_from_uint(read_u32_endian(bytes, boff, big_endian)).to_double()
      2 =>
        read_u32_endian(bytes, boff, big_endian)
        .reinterpret_as_int()
        .to_double()
      _ =>
        read_u64_endian(bytes, boff, big_endian)
        .reinterpret_as_int64()
        .to_double()
    }
    if !is_finite_f64(val) {
      raise ManifoldError::InvalidParameter(
        "Non-finite value in .npy array at index \{idx}",
      )
    }
    if fortran_order {
      let r = idx % rows
      let c = idx / rows
      out[r * cols + c] = val
    } else {
      out[idx] = val
    }
  }
  { rows, cols, data: out, }
}

///|
/// Serializes a 2D `Matrix` as a standard NumPy `.npy` v1.0 `<f8` byte stream
/// in either C-order (`fortran_order=false`) or Fortran-order (`fortran_order=true`).
pub fn serialize_npy_2d(
  mat : Matrix,
  fortran_order~ : Bool = false,
) -> Bytes raise ManifoldError {
  mat.validate_finite()
  let f_str = if fortran_order { "True" } else { "False" }
  let dict = "{'descr': '<f8', 'fortran_order': \{f_str}, 'shape': (\{mat.rows}, \{mat.cols}), }"
  let prefix_len = 10
  let unpadded = prefix_len + dict.length() + 1
  let rem = unpadded % 64
  let pad = if rem == 0 { 0 } else { 64 - rem }
  let hdr_len = dict.length() + pad + 1
  let out : Array[Byte] = Array(
    capacity=prefix_len + hdr_len + mat.rows * mat.cols * 8,
  )
  out.push(b'\x93')
  out.push(b'N')
  out.push(b'U')
  out.push(b'M')
  out.push(b'P')
  out.push(b'Y')
  out.push(b'\x01')
  out.push(b'\x00')
  out.push((hdr_len & 0xFF).to_byte())
  out.push(((hdr_len >> 8) & 0xFF).to_byte())
  for i = 0; i < dict.length(); i = i + 1 {
    out.push(dict[i].to_int().to_byte())
  }
  for _p = 0; _p < pad; _p = _p + 1 {
    out.push(b' ')
  }
  out.push(b'\n')
  if fortran_order {
    for c = 0; c < mat.cols; c = c + 1 {
      for r = 0; r < mat.rows; r = r + 1 {
        let bits = mat.data[r * mat.cols + c].reinterpret_as_uint64()
        for b = 0; b < 8; b = b + 1 {
          out.push(((bits >> (b * 8)) & 0xFFUL).to_int().to_byte())
        }
      }
    }
  } else {
    for v in mat.data {
      let bits = v.reinterpret_as_uint64()
      for b = 0; b < 8; b = b + 1 {
        out.push(((bits >> (b * 8)) & 0xFFUL).to_int().to_byte())
      }
    }
  }
  Bytes::from_array(out)
}

///|
fn xml_escape(s : String) -> String {
  let sb = StringBuilder()
  for ch in s {
    if ch == '&' {
      sb.write_string("&amp;")
    } else if ch == '<' {
      sb.write_string("&lt;")
    } else if ch == '>' {
      sb.write_string("&gt;")
    } else if ch == '"' {
      sb.write_string("&quot;")
    } else {
      sb.write_char(ch)
    }
  }
  sb.to_string()
}

///|
fn palette_color(label : Int32) -> String {
  let colors = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
    "#7f7f7f", "#bcbd22", "#17becf",
  ]
  let idx = if label < 0 { -label } else { label }
  colors[idx % colors.length()]
}

///|
fn round2(x : Double) -> Double {
  (x * 100.0).round() / 100.0
}

///|
/// Exports a 2D (or >=2D using first two columns) embedding as a publication-quality SVG scatter plot.
pub fn export_embedding_svg(
  emb : Matrix,
  labels~ : Array[Int32]? = None,
  title~ : String = "Manifold Embedding",
  width~ : Int32 = 800,
  height~ : Int32 = 600,
  point_radius~ : Double = 4.0,
) -> String raise ManifoldError {
  emb.validate_finite()
  if emb.cols < 2 || emb.rows < 1 {
    raise ManifoldError::InvalidShape(
      "SVG export requires at least 1 sample and 2 embedding columns, got (\{emb.rows}, \{emb.cols})",
    )
  }
  if width < 200 || height < 200 {
    raise ManifoldError::InvalidParameter("SVG width/height must be >= 200")
  }
  match labels {
    Some(lbls) =>
      if lbls.length() != emb.rows {
        raise ManifoldError::InvalidShape(
          "labels length \{lbls.length()} != emb.rows \{emb.rows}",
        )
      }
    None => ()
  }
  let mut min_x = emb.get(0, 0)
  let mut max_x = emb.get(0, 0)
  let mut min_y = emb.get(0, 1)
  let mut max_y = emb.get(0, 1)
  for r = 1; r < emb.rows; r = r + 1 {
    let x = emb.get(r, 0)
    let y = emb.get(r, 1)
    if x < min_x {
      min_x = x
    }
    if x > max_x {
      max_x = x
    }
    if y < min_y {
      min_y = y
    }
    if y > max_y {
      max_y = y
    }
  }
  let span_x = if max_x - min_x > 1.0e-9 { max_x - min_x } else { 1.0 }
  let span_y = if max_y - min_y > 1.0e-9 { max_y - min_y } else { 1.0 }
  let pad_left = 70.0
  let pad_right = match labels {
    Some(_) => 130.0
    None => 40.0
  }
  let pad_top = 56.0
  let pad_bottom = 56.0
  let plot_w = width.to_double() - pad_left - pad_right
  let plot_h = height.to_double() - pad_top - pad_bottom
  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"\{width}\" height=\"\{height}\" viewBox=\"0 0 \{width} \{height}\">\n",
  )
  sb.write_string("  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n")
  sb.write_string(
    "  <rect x=\"\{pad_left}\" y=\"\{pad_top}\" width=\"\{plot_w}\" height=\"\{plot_h}\" fill=\"#fafafa\" stroke=\"#cccccc\" stroke-width=\"1.2\"/>\n",
  )
  // Gridlines
  for step = 1; step <= 3; step = step + 1 {
    let frac = step.to_double() * 0.25
    let gx = round2(pad_left + frac * plot_w)
    let gy = round2(pad_top + frac * plot_h)
    sb.write_string(
      "  <line x1=\"\{gx}\" y1=\"\{pad_top}\" x2=\"\{gx}\" y2=\"\{pad_top + plot_h}\" stroke=\"#eeeeee\" stroke-width=\"1\"/>\n",
    )
    sb.write_string(
      "  <line x1=\"\{pad_left}\" y1=\"\{gy}\" x2=\"\{pad_left + plot_w}\" y2=\"\{gy}\" stroke=\"#eeeeee\" stroke-width=\"1\"/>\n",
    )
  }
  // Title & Axis labels
  let title_x = round2(pad_left + plot_w * 0.5)
  let xlab_y = height.to_double() - 16.0
  let ylab_y = round2(pad_top + plot_h * 0.5)
  sb.write_string(
    "  <text x=\"\{title_x}\" y=\"32\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" fill=\"#222222\">\{xml_escape(title)}</text>\n",
  )
  sb.write_string(
    "  <text x=\"\{title_x}\" y=\"\{xlab_y}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\" fill=\"#444444\">Component 1</text>\n",
  )
  sb.write_string(
    "  <text x=\"22\" y=\"\{ylab_y}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\" fill=\"#444444\" transform=\"rotate(-90 22 \{ylab_y})\">Component 2</text>\n",
  )
  // Data points
  for r = 0; r < emb.rows; r = r + 1 {
    let nx = (emb.get(r, 0) - min_x) / span_x
    let ny = (emb.get(r, 1) - min_y) / span_y
    let sx = round2(pad_left + (0.05 + 0.9 * nx) * plot_w)
    let sy = round2(pad_top + (0.95 - 0.9 * ny) * plot_h)
    let color = match labels {
      Some(lbls) => palette_color(lbls[r])
      None => "#1f77b4"
    }
    sb.write_string(
      "  <circle cx=\"\{sx}\" cy=\"\{sy}\" r=\"\{point_radius}\" fill=\"\{color}\" fill-opacity=\"0.82\" stroke=\"#ffffff\" stroke-width=\"0.6\"/>\n",
    )
  }
  // Optional Legend
  match labels {
    Some(lbls) => {
      let uniq : Array[Int32] = []
      for lbl in lbls {
        let mut seen = false
        for u in uniq {
          if u == lbl {
            seen = true
            break
          }
        }
        if !seen {
          uniq.push(lbl)
        }
      }
      // Sort legend labels ascending
      for i = 1; i < uniq.length(); i = i + 1 {
        let key = uniq[i]
        let mut j = i - 1
        while j >= 0 && uniq[j] > key {
          uniq[j + 1] = uniq[j]
          j -= 1
        }
        uniq[j + 1] = key
      }
      let lx = round2(pad_left + plot_w + 18.0)
      let max_show = if uniq.length() < 12 { uniq.length() } else { 12 }
      for idx = 0; idx < max_show; idx = idx + 1 {
        let lbl = uniq[idx]
        let ly = round2(pad_top + 14.0 + idx.to_double() * 22.0)
        let col = palette_color(lbl)
        sb.write_string(
          "  <circle cx=\"\{lx}\" cy=\"\{ly}\" r=\"5\" fill=\"\{col}\"/>\n",
        )
        sb.write_string(
          "  <text x=\"\{lx + 12.0}\" y=\"\{ly + 4.0}\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#333333\">Class \{lbl}</text>\n",
        )
      }
    }
    None => ()
  }
  sb.write_string("</svg>\n")
  sb.to_string()
}
