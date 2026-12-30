//! A shot from Blender looks as in Cycles. `tests/reference/blender.py` makes it and its pictures.

use fframes_three_d::*;

#[allow(dead_code)]
mod common;

fn folder() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference/blender")
}

fn shot() -> BlenderShot {
    BlenderShot::open(folder().join("shot")).unwrap()
}

/// The means of the blocks of 8 x 8 pixels.
fn blocks(image: &LinearPixels) -> Vec<Vec3> {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut sums = vec![Vec3::ZERO; w / 8 * (h / 8)];
    for (i, [r, g, b, _]) in image.rgba.iter().enumerate() {
        sums[(i / w) / 8 * (w / 8) + (i % w) / 8] += vec3(*r, *g, *b) / 64.0;
    }
    sums
}

fn compare(frame: usize) {
    let film = shot();
    let plain = PathTracing {
        clamp: 0.0,
        bounces: 12,
        denoise: false,
        ..PathTracing::samples(1)
    };
    let renderer = film.renderer().path_traced(plain);
    let samples = match (renderer.uses_gpu(), cfg!(debug_assertions)) {
        (true, _) => 4096,
        (_, false) => 512,
        _ => 32,
    };
    let renderer = renderer.path_traced(PathTracing { samples, ..plain });
    let (scene, camera) = film.at((frame - 1) as f32);
    let image = renderer.render_linear(&scene, &camera);
    if let Some(dir) = std::env::var_os("FFRAMES_3D_OUT") {
        let light: Vec<u8> = (image.rgba.iter().flatten())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(
            std::path::Path::new(&dir).join(format!("f{frame}.f32")),
            light,
        )
        .unwrap();
    }
    let text = std::fs::read_to_string(folder().join(format!("{frame}.txt"))).unwrap();
    let expected: Vec<Vec3> = (text.lines().skip(1))
        .map(|line| {
            let mut v = line.split(' ').map(|v| v.parse().unwrap());
            vec3(v.next().unwrap(), v.next().unwrap(), v.next().unwrap())
        })
        .collect();
    let found = blocks(&image);
    let sum = |v: &[Vec3]| v.iter().sum::<Vec3>();
    let whole = (sum(&found) / sum(&expected) - 1.0).abs().max_element();
    let mut each: Vec<f32> = (found.iter().zip(&expected))
        .map(|(a, b)| (*a - *b).abs().element_sum() / (b.element_sum() + 0.01))
        .collect();
    each.sort_by(f32::total_cmp);
    let most = each[each.len() * 95 / 100];
    eprintln!(
        "frame {frame}: mean {:.2} %, 95 % of the blocks {:.2} %",
        whole * 100.0,
        most * 100.0
    );
    let limit = if cfg!(debug_assertions) { 0.2 } else { 0.05 };
    assert!(whole < 0.02 && most < limit, "{whole} {most}");
}

#[test]
fn the_first_frame_looks_as_in_cycles() {
    compare(1);
}

#[test]
fn the_last_frame_looks_as_in_cycles() {
    compare(9);
}

#[test]
fn everything_moves() {
    let film = shot();
    assert_eq!((film.frames(), film.frame_rate()), (9, 24.0));
    assert!(film.notes().is_empty(), "{:?}", film.notes());
    let cone = |frame: f32| {
        let (scene, _) = film.at(frame);
        let node = scene.find("Cone").unwrap();
        scene[node].visible
    };
    assert!(!cone(3.0) && cone(4.0));
    // The camera is on a rail.
    let eye = |frame: f32| film.at(frame).1;
    assert!((eye(8.0).position - eye(0.0).position - vec3(0.6, 0.1, -0.2)).length() < 1e-4);
    // Half a frame is in between, also for a mesh with a file of its own.
    let ball = |frame: f32| {
        let (scene, _) = film.at(frame);
        let round = |n: &Node| n.as_mesh().is_some_and(|m| m.material.clearcoat == 0.5);
        let (id, _) = scene
            .nodes()
            .find(|(_, n)| round(n) && n.parent().is_none())
            .unwrap();
        scene[id].as_mesh().unwrap().geometry.positions.clone()
    };
    let (a, b, c) = (ball(4.0), ball(4.5), ball(5.0));
    assert!(a.iter().zip(&c).any(|(a, c)| a.distance(*c) > 1e-3));
    assert!((0..a.len()).all(|i| ((a[i] + c[i]) * 0.5).distance(b[i]) < 1e-5));
    // A drop with other vertices in each frame goes on by its speed: 0.1 m up in a frame.
    let drop = |frame: f32| {
        let (scene, _) = film.at(frame);
        // It is the only thing behind the camera.
        let behind = |n: &&Node| {
            n.as_mesh()
                .is_some_and(|m| m.geometry.bounds().center().z > 8.0)
        };
        let node = scene.nodes().map(|(_, n)| n).find(behind).unwrap();
        let g = &node.as_mesh().unwrap().geometry;
        (g.vertex_count(), g.bounds().center().y)
    };
    let (a, b) = (drop(3.0), drop(4.0));
    assert!(a.0 < b.0 && (b.1 - a.1 - 0.1).abs() < 1e-3, "{a:?} {b:?}");
    for (part, vertices) in [(0.25, a.0), (0.49, a.0), (0.75, b.0)] {
        let now = drop(3.0 + part);
        assert!(
            now.0 == vertices && (now.1 - a.1 - 0.1 * part).abs() < 1e-3,
            "{part}: {now:?}"
        );
    }
    // Outside of the shot it stands still.
    assert_eq!(eye(-3.0).position, eye(0.0).position);
    assert_eq!(eye(99.0).position, eye(8.0).position);
}

#[test]
fn broken_shots_are_errors() {
    let dir = std::env::temp_dir().join(format!("fframes_blender_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for file in std::fs::read_dir(folder().join("shot")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
    }
    assert!(BlenderShot::open(&dir).is_ok());
    let json = std::fs::read_to_string(dir.join("scene.json")).unwrap();
    let outside = json.replace("\"puff.smoke\"", "\"../puff.smoke\"");
    assert_ne!(json, outside);
    std::fs::write(dir.join("scene.json"), outside).unwrap();
    assert!(matches!(
        BlenderShot::open(&dir),
        Err(BlenderError::Format(_))
    ));
    std::fs::write(dir.join("scene.json"), &json).unwrap();
    let mesh = std::fs::read(dir.join("Sphere.mesh")).unwrap();
    std::fs::write(dir.join("Sphere.mesh"), &mesh[..mesh.len() - 4]).unwrap();
    let error = BlenderShot::open(&dir).unwrap_err().to_string();
    assert!(error.contains("too short"), "{error}");
    assert!(matches!(
        BlenderShot::open(dir.join("no")),
        Err(BlenderError::File(..))
    ));
}
