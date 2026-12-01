//! A surface mesh of the solid for drawing, by surface nets.
//!
//! The solid (1 - pore) is smoothed with a [1 2 1] filter along each axis and padded with
//! pore outside the image, so the surface closes over the faces of the box. Each cell between
//! eight voxel centres that straddles the 0.5 level gets one vertex, at the mean of the points
//! where its edges cross the level, and each voxel-to-voxel edge that crosses it gets a quad
//! joining the four cells around it. Voxels in a cut-away region are emptied before meshing,
//! so cuts come out as closed caps.
//!
//! Output is in the viewer's world frame: numpy axis 0 along x, axis 1 along z, axis 2 up y,
//! the longest side of the box 1 and its centre at the origin.

use crate::core::*;

pub struct Mesh {
    /// x, y, z, nx, ny, nz, ambient occlusion: seven floats per vertex.
    pub verts: Vec<f32>,
    pub tris: Vec<u32>,
}

/// What to cut away before meshing.
#[derive(Clone, Copy)]
pub enum Cut {
    None,
    /// The octant above the centre on every axis.
    Corner,
    /// Every voxel beyond index `at` along `axis`, on the side `sign` (+1 above, -1 below).
    Half { axis: usize, at: usize, sign: i32 },
}

fn kept(cut: Cut, d: Shape, c: [usize; 3]) -> bool {
    match cut {
        Cut::None => true,
        Cut::Corner => !(0..3).all(|k| 2 * c[k] >= d[k]),
        Cut::Half { axis, at, sign } => {
            if sign > 0 {
                c[axis] <= at
            } else {
                c[axis] >= at
            }
        }
    }
}

/// The smoothed solid fraction, padded by one voxel of pore on every side.
struct Field {
    p: Shape,
    v: Vec<f32>,
}

impl Field {
    fn new(im: &[u8], d: Shape, cut: Cut) -> Field {
        let p = [d[0] + 2, d[1] + 2, d[2] + 2];
        let mut v = vec![0.0f32; vol(p)];
        for i in 0..im.len() {
            let c = coords(d, i);
            if im[i] == 0 && kept(cut, d, c) {
                v[idx(p, c[0] + 1, c[1] + 1, c[2] + 1)] = 1.0;
            }
        }
        // [1 2 1] / 4 along each axis, inside the padding only (the padding stays pore).
        let mut t = v.clone();
        for axis in 0..3 {
            lines(p, axis, |base, st, n| {
                for q in 1..n - 1 {
                    let i = base + q * st;
                    t[i] = 0.25 * v[i - st] + 0.5 * v[i] + 0.25 * v[i + st];
                }
            });
            std::mem::swap(&mut v, &mut t);
        }
        // Keep the padding exactly pore so the box faces close cleanly.
        for i in 0..v.len() {
            let c = coords(p, i);
            if (0..3).any(|k| c[k] == 0 || c[k] == p[k] - 1) {
                v[i] = 0.0;
            }
        }
        Field { p, v }
    }

    #[inline]
    fn at(&self, a: usize, b: usize, c: usize) -> f32 {
        self.v[idx(self.p, a, b, c)]
    }

    /// Trilinear sample at padded-grid coordinates, zero outside.
    fn sample(&self, x: [f32; 3]) -> f32 {
        let mut i0 = [0usize; 3];
        let mut f = [0.0f32; 3];
        for k in 0..3 {
            let xk = x[k].clamp(0.0, (self.p[k] - 1) as f32 - 1e-4);
            i0[k] = xk.floor() as usize;
            f[k] = xk - i0[k] as f32;
        }
        let mut s = 0.0;
        for corner in 0..8 {
            let o = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
            let w: f32 = (0..3).map(|k| if o[k] == 1 { f[k] } else { 1.0 - f[k] }).product();
            let a = [(i0[0] + o[0]).min(self.p[0] - 1), (i0[1] + o[1]).min(self.p[1] - 1), (i0[2] + o[2]).min(self.p[2] - 1)];
            s += w * self.at(a[0], a[1], a[2]);
        }
        s
    }
}

const ISO: f32 = 0.5;

pub fn surface(im: &[u8], d: Shape, cut: Cut) -> Mesh {
    let f = Field::new(im, d, cut);
    let p = f.p;
    // Cells sit between padded voxels: cell (a, b, c) has corners a..=a+1 etc.
    let cd = [p[0] - 1, p[1] - 1, p[2] - 1];
    let mut cell_vert = vec![u32::MAX; vol(cd)];
    let m = *d.iter().max().unwrap() as f32;
    let mut verts: Vec<f32> = Vec::new();
    const EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    for ci in 0..vol(cd) {
        let c = coords(cd, ci);
        let mut val = [0.0f32; 8];
        let mut inside = 0;
        for (k, v) in val.iter_mut().enumerate() {
            *v = f.at(c[0] + (k & 1), c[1] + ((k >> 1) & 1), c[2] + ((k >> 2) & 1));
            if *v > ISO {
                inside += 1;
            }
        }
        if inside == 0 || inside == 8 {
            continue;
        }
        let mut sum = [0.0f32; 3];
        let mut cnt = 0.0;
        for &(e0, e1) in &EDGES {
            let (v0, v1) = (val[e0], val[e1]);
            if (v0 > ISO) != (v1 > ISO) {
                let t = (ISO - v0) / (v1 - v0);
                for k in 0..3 {
                    let a = ((e0 >> k) & 1) as f32;
                    let b = ((e1 >> k) & 1) as f32;
                    sum[k] += a + t * (b - a);
                }
                cnt += 1.0;
            }
        }
        // Position in padded-grid coordinates, then the normal from the field's gradient
        // across the cell (pointing from solid into pore).
        let x = [c[0] as f32 + sum[0] / cnt, c[1] as f32 + sum[1] / cnt, c[2] as f32 + sum[2] / cnt];
        let mut g = [0.0f32; 3];
        for (k, &v) in val.iter().enumerate() {
            for (a, ga) in g.iter_mut().enumerate() {
                *ga += if (k >> a) & 1 == 1 { v } else { -v };
            }
        }
        let gl = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-9);
        let n = [-g[0] / gl, -g[1] / gl, -g[2] / gl];
        // Ambient occlusion: how much solid lies a little way out along the normal.
        let mut occ = 0.0;
        for s in [1.5f32, 3.0, 5.0] {
            occ += f.sample([x[0] + n[0] * s, x[1] + n[1] * s, x[2] + n[2] * s]);
        }
        let ao = (1.0 - 0.45 * occ).clamp(0.2, 1.0);
        // Padded coordinate x is voxel index x - 1, whose centre is at (x - 1 + 0.5) / m in a
        // box from 0 to d / m; then centre the box and swap to the world axes.
        let w = |k: usize| (x[k] - 0.5) / m - d[k] as f32 / (2.0 * m);
        cell_vert[ci] = (verts.len() / 7) as u32;
        verts.extend_from_slice(&[w(0), w(2), w(1), n[0], n[2], n[1], ao]);
    }
    // Quads across every voxel edge whose ends straddle the level. The edge from padded voxel
    // v to v + e_a is shared by the four cells v - (0 or 1) along the other two axes.
    let mut tris = Vec::new();
    for vi in 0..vol(p) {
        let v = coords(p, vi);
        let a0 = f.v[vi] > ISO;
        for axis in 0..3 {
            if v[axis] + 1 >= p[axis] {
                continue;
            }
            let mut w = v;
            w[axis] += 1;
            let a1 = f.at(w[0], w[1], w[2]) > ISO;
            if a0 == a1 {
                continue;
            }
            let (u, t) = ((axis + 1) % 3, (axis + 2) % 3);
            if v[u] == 0 || v[t] == 0 {
                continue;
            }
            let cell = |du: usize, dt: usize| {
                let mut c = v;
                c[u] -= du;
                c[t] -= dt;
                cell_vert[idx(cd, c[0], c[1], c[2])]
            };
            let q = [cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)];
            if q.contains(&u32::MAX) {
                continue;
            }
            // Wind so the face points from solid to pore.
            if a0 {
                tris.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
            } else {
                tris.extend_from_slice(&[q[0], q[2], q[1], q[0], q[3], q[2]]);
            }
        }
    }
    Mesh { verts, tris }
}
