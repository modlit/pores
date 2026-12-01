//! PoreSpy's image generators and a few of its measurements, in Rust for the browser.
//!
//! JS writes [kind, n0, n1, n2, seed, p0, p1, ...] into the input buffer and calls
//! `generate`; `shape(k)` then gives the shape it made (some generators round it). The image
//! is u8 in numpy C order, 1 = pore. `analyse` then measures it.

pub mod core;
pub mod gen;
pub mod mesh;
pub mod metrics;
#[cfg(test)]
mod testdata;
#[cfg(test)]
mod tests;

use crate::core::{Rng, Shape};
use gen::Img;

static mut INPUT: Vec<f64> = Vec::new();
static mut IMG: Vec<u8> = Vec::new();
static mut SHAPE: Shape = [0; 3];
static mut COUNT: f64 = 0.0;
static mut OUT: Vec<f64> = Vec::new();
static mut LT: Vec<u8> = Vec::new();
static mut MESH: mesh::Mesh = mesh::Mesh { verts: Vec::new(), tris: Vec::new() };

/// Runs a generator from its parameter list. Returns the image and, for the packings and
/// fibres, the number of objects placed (else 0).
pub fn run(kind: u32, d: Shape, seed: u64, p: &[f64]) -> (Img, usize) {
    let mut rng = Rng::new(seed);
    let g = |i: usize| p.get(i).copied().unwrap_or(0.0);
    match kind {
        0 => (gen::blobs(d, g(0), g(1).max(0.05), &mut rng), 0),
        1 => (gen::overlapping_spheres(d, g(0).max(0.5), g(1), &mut rng), 0),
        2 => {
            let rs = gen::polydisperse_radii(g(5) as u32, g(1), g(2), (g(3) as usize).max(2), g(4));
            (gen::polydisperse_spheres(d, g(0), &rs, &mut rng), 0)
        }
        3 => gen::random_spheres(d, g(0), g(1), g(2), g(3) == 0.0, &mut rng),
        4 => gen::gravity_packing(d, g(0), g(1), 2, g(2), g(3) as usize, &mut rng),
        5 => {
            let ncyl = if g(5) > 0.0 { Some(g(5) as usize) } else { None };
            let len = if g(4) > 0.0 { Some(g(4)) } else { None };
            gen::cylinders(d, g(0), ncyl, g(1), g(2), g(3), len, &mut rng)
        }
        6 => (gen::voronoi_edges(d, (g(0) as usize).max(1), g(1), &mut rng), 0),
        7 => (gen::fractal_noise(d, g(0), g(1), (g(2) as usize).max(1), g(3), &mut rng), 0),
        8 => {
            let r = g(0);
            let sp = if g(1) > 0.0 { g(1) as usize } else { (2.0 * r) as usize }.max(1);
            let off = if g(3) >= 0.0 { g(3) as usize } else { r as usize };
            (gen::lattice_spheres(d, r, sp, off, g(2) as u32), 0)
        }
        9 => {
            // Cells along the shortest side; the others take as many whole cells as fit.
            let cells = (g(3) as usize).max(1);
            let cell = (d.iter().min().unwrap() / cells).max(4);
            let reps = d.map(|n| (n as f64 / cell as f64).round().max(1.0) as usize);
            (gen::tpms(cell, reps, g(0) as usize, g(1), g(2)), 0)
        }
        10 => (gen::sierpinski_foam(d, (g(0) as usize).clamp(1, 6)), 0),
        _ => (gen::cantor_dust(d, (g(0) as usize).max(1), (g(1) as usize).max(2), g(2), &mut rng), 0),
    }
}

/// # Safety
/// Single-threaded wasm; the returned pointer is valid until the next call.
#[no_mangle]
pub unsafe extern "C" fn input_buffer(len: usize) -> *mut f64 {
    let b = &mut *std::ptr::addr_of_mut!(INPUT);
    b.clear();
    b.resize(len, 0.0);
    b.as_mut_ptr()
}

/// Largest image accepted, in voxels (some generators round the shape up a little more).
pub const MAX_VOXELS: usize = 8_000_000;

/// Generates the image described by the input buffer. Returns its voxel count, or -1.
///
/// # Safety
/// Single-threaded wasm.
#[no_mangle]
pub unsafe extern "C" fn generate() -> i32 {
    let inp = &*std::ptr::addr_of!(INPUT);
    if inp.len() < 5 {
        return -1;
    }
    let d = [inp[1], inp[2], inp[3]].map(|x| (x as usize).clamp(8, 512));
    if core::vol(d) > MAX_VOXELS {
        return -1;
    }
    let (img, count) = run(inp[0] as u32, d, inp[4] as u64, &inp[5..]);
    SHAPE = img.d;
    COUNT = count as f64;
    *std::ptr::addr_of_mut!(IMG) = img.v;
    (*std::ptr::addr_of_mut!(LT)).clear();
    core::vol(SHAPE) as i32
}

/// The shape of the current image along axis k.
#[no_mangle]
pub unsafe extern "C" fn shape(k: usize) -> usize {
    SHAPE[k.min(2)]
}

#[no_mangle]
pub unsafe extern "C" fn image() -> *const u8 {
    (*std::ptr::addr_of!(IMG)).as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn count() -> f64 {
    COUNT
}

/// Flips pore and solid in place.
#[no_mangle]
pub unsafe extern "C" fn invert() {
    for v in (*std::ptr::addr_of_mut!(IMG)).iter_mut() {
        *v = 1 - *v;
    }
    (*std::ptr::addr_of_mut!(LT)).clear();
}

/// Measures the current image. Layout of the output (all f64):
/// [porosity, percolating fraction (vertical), face area per voxel, mean chord,
///  L, s2[0..L], C, chords[0..C], R, thickness[0..R] (pore volume fraction by radius),
///  P, profile[0..P] (porosity by height)]
#[no_mangle]
pub unsafe extern "C" fn analyse() -> *const f64 {
    let im = &*std::ptr::addr_of!(IMG);
    let d = SHAPE;
    let out = &mut *std::ptr::addr_of_mut!(OUT);
    out.clear();
    let lt = metrics::local_thickness(im, d);
    let ch = metrics::chords(im, d);
    let nch: u64 = ch.iter().sum();
    let mean_chord = if nch > 0 { ch.iter().enumerate().map(|(l, &c)| l as f64 * c as f64).sum::<f64>() / nch as f64 } else { 0.0 };
    out.push(core::porosity(im));
    out.push(metrics::percolating_fraction(im, d, 2));
    out.push(metrics::face_area(im, d));
    out.push(mean_chord);
    let s2 = metrics::two_point_axes(im, d, d.iter().min().unwrap() / 2);
    out.push(s2.len() as f64);
    out.extend(&s2);
    out.push(ch.len() as f64);
    out.extend(ch.iter().map(|&c| c as f64));
    let maxr = lt.iter().copied().max().unwrap_or(0) as usize;
    let mut th = vec![0.0; maxr + 1];
    let pore = im.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
    for &r in &lt {
        if r > 0 {
            th[r as usize] += 1.0 / pore;
        }
    }
    out.push(th.len() as f64);
    out.extend(&th);
    let pr = metrics::profile(im, d, 2);
    out.push(pr.len() as f64);
    out.extend(&pr);
    *std::ptr::addr_of_mut!(LT) = lt;
    out.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn out_len() -> usize {
    (*std::ptr::addr_of!(OUT)).len()
}

/// Local thickness from the last `analyse`, one byte per voxel (radius, 0 in solid).
#[no_mangle]
pub unsafe extern "C" fn thickness() -> *const u8 {
    (*std::ptr::addr_of!(LT)).as_ptr()
}

/// Meshes the solid of the current image for drawing, after cutting away: mode 0 nothing,
/// 1 the upper octant, 2 everything beyond voxel `at` along `axis` on side `sign`. Returns the
/// number of vertices; `mesh_verts` (7 floats each) and `mesh_tris` (`mesh_tri_len` indices)
/// hold the result until the next call.
#[no_mangle]
pub unsafe extern "C" fn mesh(mode: u32, axis: u32, at: u32, sign: i32) -> usize {
    let cut = match mode {
        1 => mesh::Cut::Corner,
        2 => mesh::Cut::Half { axis: (axis as usize).min(2), at: at as usize, sign },
        _ => mesh::Cut::None,
    };
    let m = mesh::surface(&*std::ptr::addr_of!(IMG), SHAPE, cut);
    let n = m.verts.len() / 7;
    *std::ptr::addr_of_mut!(MESH) = m;
    n
}

#[no_mangle]
pub unsafe extern "C" fn mesh_verts() -> *const f32 {
    (*std::ptr::addr_of!(MESH)).verts.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn mesh_tris() -> *const u32 {
    (*std::ptr::addr_of!(MESH)).tris.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn mesh_tri_len() -> usize {
    (*std::ptr::addr_of!(MESH)).tris.len()
}
