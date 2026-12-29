///|
/// A node in the 2D Barnes-Hut quadtree.
#derive(Eq, @debug.Debug)
pub(all) struct QuadNode {
  cx : Double
  cy : Double
  half_width : Double
  mut mass : Double
  mut com_x : Double
  mut com_y : Double
  mut is_leaf : Bool
  mut point_idx : Int32
  mut nw : Int32
  mut ne : Int32
  mut sw : Int32
  mut se : Int32
}

///|
/// 2D Barnes-Hut Quadtree for `O(N log N)` t-SNE repulsive force approximation.
#derive(Eq, @debug.Debug)
pub(all) struct QuadTree {
  nodes : Array[QuadNode]
}

///|
fn make_quad_node(cx : Double, cy : Double, half_width : Double) -> QuadNode {
  {
    cx,
    cy,
    half_width,
    mass: 0.0,
    com_x: 0.0,
    com_y: 0.0,
    is_leaf: true,
    point_idx: -1,
    nw: -1,
    ne: -1,
    sw: -1,
    se: -1,
  }
}

///|
fn quadtree_subdivide(nodes : Array[QuadNode], node_idx : Int32) -> Unit {
  let node = nodes[node_idx]
  let hw = node.half_width * 0.5
  let cx = node.cx
  let cy = node.cy
  let nw = nodes.length()
  nodes.push(make_quad_node(cx - hw, cy + hw, hw))
  let ne = nodes.length()
  nodes.push(make_quad_node(cx + hw, cy + hw, hw))
  let sw = nodes.length()
  nodes.push(make_quad_node(cx - hw, cy - hw, hw))
  let se = nodes.length()
  nodes.push(make_quad_node(cx + hw, cy - hw, hw))
  node.nw = nw
  node.ne = ne
  node.sw = sw
  node.se = se
  node.is_leaf = false
}

///|
fn quadtree_child_for(node : QuadNode, x : Double, y : Double) -> Int32 {
  if y >= node.cy {
    if x < node.cx {
      node.nw
    } else {
      node.ne
    }
  } else if x < node.cx {
    node.sw
  } else {
    node.se
  }
}

///|
fn quadtree_insert(
  nodes : Array[QuadNode],
  root : Int32,
  p_idx : Int32,
  px : Double,
  py : Double,
  coords : Array[Double],
) -> Unit {
  let mut cur = root
  let mut depth = 0
  while true {
    let node = nodes[cur]
    // Update center of mass incrementally
    let new_mass = node.mass + 1.0
    node.com_x = (node.com_x * node.mass + px) / new_mass
    node.com_y = (node.com_y * node.mass + py) / new_mass
    node.mass = new_mass
    if node.is_leaf {
      if node.point_idx == -1 {
        node.point_idx = p_idx
        return
      }
      let old_idx = node.point_idx
      let ox = coords[old_idx * 2]
      let oy = coords[old_idx * 2 + 1]
      let dx = (px - ox).abs()
      let dy = (py - oy).abs()
      if depth >= 36 || (dx <= 1.0e-12 && dy <= 1.0e-12) {
        // Coincident or max-depth points accumulate in this leaf
        return
      }
      node.point_idx = -1
      quadtree_subdivide(nodes, cur)
      let old_child = quadtree_child_for(nodes[cur], ox, oy)
      let old_node = nodes[old_child]
      old_node.mass = 1.0
      old_node.com_x = ox
      old_node.com_y = oy
      old_node.point_idx = old_idx
      cur = quadtree_child_for(nodes[cur], px, py)
      depth += 1
    } else {
      cur = quadtree_child_for(node, px, py)
      depth += 1
    }
  }
}

///|
/// Builds a 2D Barnes-Hut Quadtree from an `(N x 2)` embedding matrix.
pub fn QuadTree::build(embedding : Matrix) -> QuadTree raise ManifoldError {
  if embedding.cols != 2 {
    raise ManifoldError::InvalidShape(
      "QuadTree requires 2D embedding (cols=2), got cols=\{embedding.cols}",
    )
  }
  let n = embedding.rows
  if n == 0 {
    return { nodes: [make_quad_node(0.0, 0.0, 1.0)], }
  }
  let coords = embedding.data
  let mut min_x = coords[0]
  let mut max_x = coords[0]
  let mut min_y = coords[1]
  let mut max_y = coords[1]
  for i = 1; i < n; i = i + 1 {
    let x = coords[i * 2]
    let y = coords[i * 2 + 1]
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
  let cx = 0.5 * (min_x + max_x)
  let cy = 0.5 * (min_y + max_y)
  let span_x = max_x - min_x
  let span_y = max_y - min_y
  let max_span = if span_x > span_y { span_x } else { span_y }
  let hw = 0.5 * max_span + 1.0e-5
  let nodes : Array[QuadNode] = Array(capacity=n * 2 + 8)
  nodes.push(make_quad_node(cx, cy, hw))
  for i = 0; i < n; i = i + 1 {
    quadtree_insert(nodes, 0, i, coords[i * 2], coords[i * 2 + 1], coords)
  }
  { nodes, }
}

///|
/// Computes unnormalized Barnes-Hut repulsive forces `(N * 2)` and normalization `Z`.
/// Set `theta = 0.0` to force exact evaluation over all leaf nodes.
pub fn QuadTree::compute_repulsive_forces(
  self : QuadTree,
  embedding : Matrix,
  theta : Double,
) -> (Array[Double], Double) raise ManifoldError {
  if embedding.cols != 2 {
    raise ManifoldError::InvalidShape("QuadTree requires 2D embedding")
  }
  let n = embedding.rows
  let rep = Array::make(n * 2, 0.0)
  if n <= 1 {
    return (rep, 1.0)
  }
  let coords = embedding.data
  let theta_sq = theta * theta
  let mut z_sum = 0.0
  let stack : Array[Int32] = Array(capacity=128)
  for i = 0; i < n; i = i + 1 {
    let px = coords[i * 2]
    let py = coords[i * 2 + 1]
    let mut rx = 0.0
    let mut ry = 0.0
    stack.clear()
    stack.push(0)
    while stack.length() > 0 {
      let nid = stack.pop().unwrap()
      let node = self.nodes[nid]
      if node.mass <= 0.0 {
        continue
      }
      if node.is_leaf && node.point_idx == i && node.mass <= 1.0 {
        continue
      }
      let dx = px - node.com_x
      let dy = py - node.com_y
      let dist_sq = dx * dx + dy * dy
      let width = node.half_width * 2.0
      // Multipole acceptance: leaf OR width^2 < theta^2 * dist_sq
      if node.is_leaf || width * width < theta_sq * dist_sq {
        let eff_mass = if node.is_leaf && node.point_idx == i {
          node.mass - 1.0
        } else {
          node.mass
        }
        if eff_mass > 0.0 {
          let q = 1.0 / (1.0 + dist_sq)
          let q_mass = eff_mass * q
          z_sum = z_sum + q_mass
          let mult = q_mass * q
          rx = rx + mult * dx
          ry = ry + mult * dy
        }
      } else {
        if node.nw >= 0 {
          stack.push(node.nw)
        }
        if node.ne >= 0 {
          stack.push(node.ne)
        }
        if node.sw >= 0 {
          stack.push(node.sw)
        }
        if node.se >= 0 {
          stack.push(node.se)
        }
      }
    }
    rep[i * 2] = rx
    rep[i * 2 + 1] = ry
  }
  (rep, z_sum)
}
