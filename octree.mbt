///|
/// A node in the 3D Barnes-Hut Octree for `O(N log N)` 3D t-SNE repulsive force approximation.
#derive(Eq, @debug.Debug)
pub(all) struct OctNode {
  cx : Double
  cy : Double
  cz : Double
  half_width : Double
  mut mass : Double
  mut com_x : Double
  mut com_y : Double
  mut com_z : Double
  mut is_leaf : Bool
  mut point_idx : Int32
  mut c000 : Int32
  mut c100 : Int32
  mut c010 : Int32
  mut c110 : Int32
  mut c001 : Int32
  mut c101 : Int32
  mut c011 : Int32
  mut c111 : Int32
}

///|
/// 3D Barnes-Hut Octree for `O(N log N)` 3D t-SNE repulsive force approximation.
#derive(Eq, @debug.Debug)
pub(all) struct OctTree {
  nodes : Array[OctNode]
}

///|
fn make_oct_node(
  cx : Double,
  cy : Double,
  cz : Double,
  half_width : Double,
) -> OctNode {
  {
    cx,
    cy,
    cz,
    half_width,
    mass: 0.0,
    com_x: 0.0,
    com_y: 0.0,
    com_z: 0.0,
    is_leaf: true,
    point_idx: -1,
    c000: -1,
    c100: -1,
    c010: -1,
    c110: -1,
    c001: -1,
    c101: -1,
    c011: -1,
    c111: -1,
  }
}

///|
fn octree_subdivide(nodes : Array[OctNode], node_idx : Int32) -> Unit {
  let node = nodes[node_idx]
  let hw = node.half_width * 0.5
  let cx = node.cx
  let cy = node.cy
  let cz = node.cz
  let c000 = nodes.length()
  nodes.push(make_oct_node(cx - hw, cy - hw, cz - hw, hw))
  let c100 = nodes.length()
  nodes.push(make_oct_node(cx + hw, cy - hw, cz - hw, hw))
  let c010 = nodes.length()
  nodes.push(make_oct_node(cx - hw, cy + hw, cz - hw, hw))
  let c110 = nodes.length()
  nodes.push(make_oct_node(cx + hw, cy + hw, cz - hw, hw))
  let c001 = nodes.length()
  nodes.push(make_oct_node(cx - hw, cy - hw, cz + hw, hw))
  let c101 = nodes.length()
  nodes.push(make_oct_node(cx + hw, cy - hw, cz + hw, hw))
  let c011 = nodes.length()
  nodes.push(make_oct_node(cx - hw, cy + hw, cz + hw, hw))
  let c111 = nodes.length()
  nodes.push(make_oct_node(cx + hw, cy + hw, cz + hw, hw))
  node.c000 = c000
  node.c100 = c100
  node.c010 = c010
  node.c110 = c110
  node.c001 = c001
  node.c101 = c101
  node.c011 = c011
  node.c111 = c111
  node.is_leaf = false
}

///|
fn octree_child_for(
  node : OctNode,
  x : Double,
  y : Double,
  z : Double,
) -> Int32 {
  let gx = x >= node.cx
  let gy = y >= node.cy
  let gz = z >= node.cz
  if !gz {
    if !gy {
      if !gx {
        node.c000
      } else {
        node.c100
      }
    } else if !gx {
      node.c010
    } else {
      node.c110
    }
  } else if !gy {
    if !gx {
      node.c001
    } else {
      node.c101
    }
  } else if !gx {
    node.c011
  } else {
    node.c111
  }
}

///|
fn octree_insert(
  nodes : Array[OctNode],
  root : Int32,
  p_idx : Int32,
  px : Double,
  py : Double,
  pz : Double,
  coords : Array[Double],
) -> Unit {
  let mut cur = root
  let mut depth = 0
  while true {
    let node = nodes[cur]
    let new_mass = node.mass + 1.0
    node.com_x = (node.com_x * node.mass + px) / new_mass
    node.com_y = (node.com_y * node.mass + py) / new_mass
    node.com_z = (node.com_z * node.mass + pz) / new_mass
    node.mass = new_mass
    if node.is_leaf {
      if node.point_idx == -1 {
        node.point_idx = p_idx
        return
      }
      let old_idx = node.point_idx
      let ox = coords[old_idx * 3]
      let oy = coords[old_idx * 3 + 1]
      let oz = coords[old_idx * 3 + 2]
      let dx = (px - ox).abs()
      let dy = (py - oy).abs()
      let dz = (pz - oz).abs()
      if depth >= 36 || (dx <= 1.0e-12 && dy <= 1.0e-12 && dz <= 1.0e-12) {
        return
      }
      node.point_idx = -1
      octree_subdivide(nodes, cur)
      let old_child = octree_child_for(nodes[cur], ox, oy, oz)
      let old_node = nodes[old_child]
      old_node.mass = 1.0
      old_node.com_x = ox
      old_node.com_y = oy
      old_node.com_z = oz
      old_node.point_idx = old_idx
      cur = octree_child_for(nodes[cur], px, py, pz)
      depth += 1
    } else {
      cur = octree_child_for(node, px, py, pz)
      depth += 1
    }
  }
}

///|
/// Builds a 3D Barnes-Hut Octree from an `(N x 3)` embedding matrix.
pub fn OctTree::build(embedding : Matrix) -> OctTree raise ManifoldError {
  if embedding.cols != 3 {
    raise ManifoldError::InvalidShape(
      "OctTree requires 3D embedding (cols=3), got cols=\{embedding.cols}",
    )
  }
  let n = embedding.rows
  if n == 0 {
    return { nodes: [make_oct_node(0.0, 0.0, 0.0, 1.0)], }
  }
  let coords = embedding.data
  let mut min_x = coords[0]
  let mut max_x = coords[0]
  let mut min_y = coords[1]
  let mut max_y = coords[1]
  let mut min_z = coords[2]
  let mut max_z = coords[2]
  for i = 1; i < n; i = i + 1 {
    let x = coords[i * 3]
    let y = coords[i * 3 + 1]
    let z = coords[i * 3 + 2]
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
    if z < min_z {
      min_z = z
    }
    if z > max_z {
      max_z = z
    }
  }
  let cx = 0.5 * (min_x + max_x)
  let cy = 0.5 * (min_y + max_y)
  let cz = 0.5 * (min_z + max_z)
  let span_x = max_x - min_x
  let span_y = max_y - min_y
  let span_z = max_z - min_z
  let max_xy = if span_x > span_y { span_x } else { span_y }
  let max_span = if max_xy > span_z { max_xy } else { span_z }
  let hw = 0.5 * max_span + 1.0e-5
  let nodes : Array[OctNode] = Array(capacity=n * 3 + 16)
  nodes.push(make_oct_node(cx, cy, cz, hw))
  for i = 0; i < n; i = i + 1 {
    octree_insert(
      nodes,
      0,
      i,
      coords[i * 3],
      coords[i * 3 + 1],
      coords[i * 3 + 2],
      coords,
    )
  }
  { nodes, }
}

///|
/// Computes unnormalized Barnes-Hut repulsive forces `(N * 3)` and normalization `Z`.
/// Set `theta = 0.0` to force exact evaluation over all leaf nodes.
pub fn OctTree::compute_repulsive_forces(
  self : OctTree,
  embedding : Matrix,
  theta : Double,
) -> (Array[Double], Double) raise ManifoldError {
  if embedding.cols != 3 {
    raise ManifoldError::InvalidShape("OctTree requires 3D embedding")
  }
  let n = embedding.rows
  let rep = Array::make(n * 3, 0.0)
  if n <= 1 {
    return (rep, 1.0)
  }
  let coords = embedding.data
  let theta_sq = theta * theta
  let mut z_sum = 0.0
  let stack : Array[Int32] = Array(capacity=256)
  for i = 0; i < n; i = i + 1 {
    let px = coords[i * 3]
    let py = coords[i * 3 + 1]
    let pz = coords[i * 3 + 2]
    let mut rx = 0.0
    let mut ry = 0.0
    let mut rz = 0.0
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
      let dz = pz - node.com_z
      let dist_sq = dx * dx + dy * dy + dz * dz
      let width = node.half_width * 2.0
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
          rz = rz + mult * dz
        }
      } else {
        if node.c000 >= 0 {
          stack.push(node.c000)
        }
        if node.c100 >= 0 {
          stack.push(node.c100)
        }
        if node.c010 >= 0 {
          stack.push(node.c010)
        }
        if node.c110 >= 0 {
          stack.push(node.c110)
        }
        if node.c001 >= 0 {
          stack.push(node.c001)
        }
        if node.c101 >= 0 {
          stack.push(node.c101)
        }
        if node.c011 >= 0 {
          stack.push(node.c011)
        }
        if node.c111 >= 0 {
          stack.push(node.c111)
        }
      }
    }
    rep[i * 3] = rx
    rep[i * 3 + 1] = ry
    rep[i * 3 + 2] = rz
  }
  (rep, z_sum)
}
