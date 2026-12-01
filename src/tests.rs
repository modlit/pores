//! Checks against PoreSpy 3.3 (reference/ref.py writes testdata.rs).

use crate::core::*;
use crate::gen;
use crate::metrics;
use crate::testdata as td;

fn checksum<T: Copy + Into<f64>>(v: &[T]) -> [f64; 3] {
    let mut c = [0.0; 3];
    for (i, &x) in v.iter().enumerate() {
        let x: f64 = x.into();
        c[0] += x;
        c[1] += x * (i % 7) as f64;
        c[2] += x * (i % 13) as f64;
    }
    c
}

fn hashed(n: usize) -> Vec<f64> {
    (0..(n * n * n) as u64).map(|i| ((i * 2654435761) % (1u64 << 32)) as f64 / (1u64 << 32) as f64).collect()
}

fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "{what}: {a:?} vs {b:?}");
    }
}

#[test]
fn edt_matches_scipy() {
    let u = hashed(24);
    let fg: Vec<u8> = u.iter().map(|&x| (x > 0.3) as u8).collect();
    let d = edt_sq(&fg, [24; 3]);
    close(&checksum(&d), td::EDT_CHECK, 0.0, "edt");
}

#[test]
fn gaussian_matches_scipy() {
    let mut u = hashed(24);
    gaussian_wrap(&mut u, [24; 3], 1.7);
    close(&checksum(&u), td::GAUSS_CHECK, 1e-12, "gauss");
}

#[test]
fn lattices_match() {
    for (lat, r, sp, want) in [(0, 5.0, 10, td::LAT_SC), (1, 4.0, 12, td::LAT_BCC), (2, 4.0, 14, td::LAT_FCC)] {
        let im = gen::lattice_spheres([40; 3], r, sp, r as usize, lat);
        close(&checksum(&im.v), want, 0.0, "lattice");
    }
}

#[test]
fn tpms_match() {
    for (m, want) in [(0, td::TPMS_SCHOEN), (1, td::TPMS_PRIMITIVE), (2, td::TPMS_DIAMOND), (11, td::TPMS_IWP), (7, td::TPMS_NEOVIUS)] {
        let im = gen::tpms(20, [2; 3], m, 0.2, 0.6);
        close(&checksum(&im.v), want, 0.0, gen::TPMS[m]);
    }
}

#[test]
fn sierpinski_matches() {
    close(&checksum(&gen::sierpinski_foam([81; 3], 3).v), td::SIERP_81_3, 0.0, "sierpinski 81");
    close(&checksum(&gen::sierpinski_foam([50; 3], 4).v), td::SIERP_50_4, 0.0, "sierpinski 50");
}

#[test]
fn local_thickness_matches() {
    let n = 40;
    let im: Vec<u8> = (0..n * n * n).map(|i| (td::LT_IMAGE[i / 8] >> (7 - i % 8)) & 1).collect();
    let lt = metrics::local_thickness(&im, [n; 3]);
    let mut h = vec![0.0; td::LT_HIST.len()];
    for &r in &lt {
        h[r as usize] += 1.0;
    }
    close(&h, td::LT_HIST, 0.0, "local thickness");
}

#[test]
fn non_cubic_shapes_match() {
    let d = [20, 24, 28];
    let u: Vec<f64> = (0..vol(d) as u64).map(|i| ((i * 2654435761) % (1u64 << 32)) as f64 / (1u64 << 32) as f64).collect();
    let fg: Vec<u8> = u.iter().map(|&x| (x > 0.3) as u8).collect();
    close(&checksum(&edt_sq(&fg, d)), td::EDT_NC, 0.0, "edt");
    let mut g = u.clone();
    gaussian_wrap(&mut g, d, 1.3);
    close(&checksum(&g), td::GAUSS_NC, 1e-12, "gauss");
    close(&checksum(&gen::lattice_spheres([40, 30, 50], 4.0, 12, 4, 1).v), td::LAT_NC, 0.0, "lattice");
    let t = gen::tpms(16, [2, 3, 1], 2, 0.1, 0.5);
    assert_eq!(t.d, [32, 48, 16]);
    close(&checksum(&t.v), td::TPMS_NC, 0.0, "tpms");
    close(&checksum(&gen::sierpinski_foam([50, 40, 30], 3).v), td::SIERP_NC, 0.0, "sierpinski");
    let d = [30, 40, 24];
    let im: Vec<u8> = (0..vol(d)).map(|i| (td::LT_NC_IMAGE[i / 8] >> (7 - i % 8)) & 1).collect();
    let mut h = vec![0.0; td::LT_NC_HIST.len()];
    for &r in &metrics::local_thickness(&im, d) {
        h[r as usize] += 1.0;
    }
    close(&h, td::LT_NC_HIST, 0.0, "local thickness");
}

#[test]
fn polydisperse_radii_match() {
    // The inverse normal is good to about 1e-7 here, well below a voxel.
    close(&gen::polydisperse_radii(0, 6.0, 2.0, 4, 3.0), td::POLY_RADII, 1e-6, "radii");
}

/// Mean and standard error over 12 seeds.
fn stat(f: impl Fn(&mut Rng) -> f64) -> (f64, f64) {
    let v: Vec<f64> = (0..12).map(|s| f(&mut Rng::new(100 + s))).collect();
    let m = v.iter().sum::<f64>() / 12.0;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 12.0).sqrt();
    (m, sd / 12f64.sqrt())
}

#[test]
fn blobs_statistics() {
    let mut s2 = vec![0.0; 17];
    for s in 0..4 {
        let im = gen::blobs([64; 3], 0.5, 1.5, &mut Rng::new(s));
        assert!((porosity(&im.v) - 0.5).abs() < 1e-4);
        for (a, b) in s2.iter_mut().zip(metrics::two_point_axes(&im.v, [64; 3], 16)) {
            *a += b / 4.0;
        }
    }
    close(&s2, td::BLOBS_S2, 0.03, "blobs s2");
}

/// Each random generator's mean porosity over 12 seeds agrees with PoreSpy's within three
/// combined standard errors (plus 0.003 for the small differences in method noted in gen.rs).
#[test]
fn random_generators_reach_porespy_statistics() {
    let poly = |r: &mut Rng| {
        let rs = gen::polydisperse_radii(0, 6.0, 2.0, 4, 3.0);
        crate::core::porosity(&gen::polydisperse_spheres([64; 3], 0.6, &rs, r).v)
    };
    let checks: Vec<(&str, (f64, f64), &[f64])> = vec![
        ("overlapping", stat(|r| porosity(&gen::overlapping_spheres([64; 3], 5.0, 0.6, r).v)), td::OVERLAP_PHI),
        ("random spheres", stat(|r| porosity(&gen::random_spheres([64; 3], 4.0, 0.0, 1.0, true, r).0.v)), td::RSA_PHI),
        ("gravity", stat(|r| porosity(&gen::gravity_packing([64; 3], 4.0, 0.0, 2, 1.0, 1000, r).0.v)), td::GRAV_PHI),
        ("voronoi", stat(|r| porosity(&gen::voronoi_edges([64; 3], 30, 2.0, r).v)), td::VOR_PHI),
        ("polydisperse", stat(poly), td::POLY_PHI),
        ("cantor", stat(|r| porosity(&gen::cantor_dust([64; 3], 5, 2, 0.8, r).v)), td::CANTOR_PHI),
    ];
    let mut bad = Vec::new();
    for (name, (m, se), want) in &checks {
        let tol = 3.0 * (se * se + want[1] * want[1]).sqrt() + 0.003;
        println!("{name:16} ours {m:.4} +- {se:.4}  porespy {:.4} +- {:.4}  tol {tol:.4}", want[0], want[1]);
        if (m - want[0]).abs() > tol {
            bad.push(*name);
        }
    }
    assert!(bad.is_empty(), "off: {bad:?}");
}

/// Fibres go in until the target is reached (PoreSpy's own loop falls short, see gen.rs).
#[test]
fn cylinders_reach_target() {
    for s in 0..6 {
        let (im, k) = gen::cylinders([64; 3], 3.0, None, 0.8, 0.0, 90.0, None, &mut Rng::new(s));
        let p = porosity(&im.v);
        assert!(p <= 0.8 && p > 0.79, "seed {s}: {p} with {k} fibres");
    }
    println!("porespy's mean for the same request: {:.4}", td::CYL_PHI[0]);
}

#[test]
fn chords_and_s2_basics() {
    // A single pore tube along each axis through solid: chords of the tube length are cut
    // by the boundary, so nothing is counted; a closed pore box of side 5 gives 3 x 25 chords.
    let n = 12;
    let mut im = vec![0u8; n * n * n];
    for a in 3..8 {
        for b in 3..8 {
            for c in 3..8 {
                im[(a * n + b) * n + c] = 1;
            }
        }
    }
    let h = metrics::chords(&im, [n; 3]);
    assert_eq!(h[5], 75);
    assert_eq!(h.iter().sum::<u64>(), 75);
    let s2 = metrics::two_point_axes(&im, [n; 3], 6);
    assert!((s2[0] - porosity(&im)).abs() < 1e-12);
    assert_eq!(s2[5], 0.0);
    assert!((metrics::percolating_fraction(&im, [n; 3], 2)).abs() < 1e-12);
}

fn mesh_area_and_open_edges(m: &crate::mesh::Mesh) -> (f64, usize) {
    use std::collections::HashMap;
    let v = |i: u32| {
        let k = i as usize * 7;
        [m.verts[k] as f64, m.verts[k + 1] as f64, m.verts[k + 2] as f64]
    };
    let mut area = 0.0;
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in m.tris.chunks(3) {
        let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
        let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
        area += 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        for (p, q) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((p.min(q), p.max(q))).or_insert(0) += 1;
        }
    }
    // Edges used once are holes. (Where two solid voxels touch only along an edge, surface nets
    // joins four quads there, which is closed but not a manifold.)
    (area, edges.values().filter(|&&n| n % 2 == 1).count())
}

/// A solid ball meshes to a closed surface (no edge in an odd number of triangles) whose area
/// is close to 4 pi r^2; cutting it in half adds a closed cap of area close to pi r^2.
#[test]
fn mesh_is_closed_and_measures_a_ball() {
    let d = [40, 40, 40];
    let r = 12.0;
    let im: Vec<u8> = (0..vol(d))
        .map(|i| {
            let c = coords(d, i);
            let s: f64 = (0..3).map(|k| (c[k] as f64 - 19.5).powi(2)).sum();
            (s.sqrt() >= r) as u8
        })
        .collect();
    let to_vox = 40.0f64; // world units are voxels / 40 here
    let m = crate::mesh::surface(&im, d, crate::mesh::Cut::None);
    let (a, open) = mesh_area_and_open_edges(&m);
    let a = a * to_vox * to_vox;
    let want = 4.0 * std::f64::consts::PI * r * r;
    println!("ball: {} triangles, area {a:.0} vs {want:.0}, open edges {open}", m.tris.len() / 3);
    assert_eq!(open, 0);
    assert!((a / want - 1.0).abs() < 0.05);
    let h = crate::mesh::surface(&im, d, crate::mesh::Cut::Half { axis: 2, at: 19, sign: 1 });
    let (ah, open) = mesh_area_and_open_edges(&h);
    let ah = ah * to_vox * to_vox;
    let want = 2.0 * std::f64::consts::PI * r * r + std::f64::consts::PI * r * r;
    println!("half ball: area {ah:.0} vs {want:.0}, open edges {open}");
    assert_eq!(open, 0);
    assert!((ah / want - 1.0).abs() < 0.06);
}

/// Solid touching the box faces is closed over them too.
#[test]
fn mesh_closes_at_the_box() {
    let d = [20, 24, 16];
    let mut rng = Rng::new(3);
    let im = gen::blobs(d, 0.5, 1.0, &mut rng).v;
    let m = crate::mesh::surface(&im, d, crate::mesh::Cut::Corner);
    let (_, open) = mesh_area_and_open_edges(&m);
    assert_eq!(open, 0);
}
