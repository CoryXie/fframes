//! Materials by name, drawings of sets, and signs.
#![allow(clippy::unreadable_literal)]

use fframes_three_d::*;
use std::f32::consts::PI;
use std::sync::Arc;

const ALL: [Pattern; 7] = [
    Pattern::Wood,
    Pattern::Planks,
    Pattern::Stone,
    Pattern::Marble,
    Pattern::Cloth,
    Pattern::Straw,
    Pattern::Plaster,
];

fn texels(node: &Node) -> Vec<f32> {
    let mesh = node.as_mesh().unwrap();
    let map = mesh.material.map.as_ref().unwrap();
    (mesh.geometry.uvs.iter())
        .map(|uv| map.sample(*uv).x)
        .collect()
}

fn deviation(v: &[f32]) -> (f32, f32) {
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
    (mean, var.sqrt())
}

/// A board with many vertices, so that they show the texture.
fn board() -> Geometry {
    Geometry::cuboid(0.4, 0.03, 1.2).tessellate(0.01)
}

#[test]
fn patterns_keep_the_color_and_change_it_a_little() {
    for pattern in ALL {
        let color = Material::standard(0x8b4f2a).pattern(pattern);
        let node = Node::mesh(board(), color);
        let (mean, change) = deviation(&texels(&node));
        assert!((0.45..=1.0).contains(&mean), "{pattern:?}: mean {mean}");
        assert!(
            (0.004..0.3).contains(&change),
            "{pattern:?}: change {change}"
        );
        // The mesh is the same shape.
        let report = node.as_mesh().unwrap().geometry.report();
        assert!(report.is_closed() && (report.volume - 0.4 * 0.03 * 1.2).abs() < 1e-6);
    }
}

#[test]
fn the_grain_goes_along_the_longest_side() {
    for turned in [false, true] {
        let board = if turned {
            board().rotate_y(PI / 2.0)
        } else {
            board()
        };
        let node = Node::mesh(board, Material::standard(0xffffff).pattern(Pattern::Wood));
        let mesh = node.as_mesh().unwrap();
        let map = mesh.material.map.as_ref().unwrap();
        // Differences along each edge of the upper side
        let (mut along, mut across) = ((0.0, 0), (0.0, 0));
        for t in mesh.geometry.indices.as_chunks::<3>().0 {
            for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let g = &mesh.geometry;
                let d = g.positions[j as usize] - g.positions[i as usize];
                let (l, w) = if turned { (d.x, d.z) } else { (d.z, d.x) };
                let [a, b] = [i, j].map(|i| map.sample(g.uvs[i as usize]).x);
                let sum = if l.abs() > 5.0 * w.abs() {
                    &mut along
                } else if w.abs() > 5.0 * l.abs() {
                    &mut across
                } else {
                    continue;
                };
                sum.0 += (a - b).abs() / d.length();
                sum.1 += 1;
            }
        }
        let (along, across) = (along.0 / along.1 as f32, across.0 / across.1 as f32);
        assert!(across > 2.0 * along, "{across} across, {along} along");
    }
}

#[test]
fn solids_and_copies_have_patterns_too() {
    let mut scene = Scene::new();
    let wood = Material::standard(0x8b4f2a).pattern(Pattern::Wood);
    let stone = Material::standard(0x909090).pattern(Pattern::Stone);
    let top = Solid::new(&Geometry::cuboid(1.0, 0.04, 0.6))
        .unwrap()
        .paint(wood.clone());
    let foot = Solid::new(&Geometry::cuboid(0.1, 0.3, 0.1))
        .unwrap()
        .paint(stone);
    let table = top + foot.translate(0.0, -0.15, 0.0);
    let id = table.add_to(&mut scene, None);
    let meshes: Vec<_> = scene
        .descendants(id)
        .into_iter()
        .filter_map(|n| scene[n].as_mesh())
        .collect();
    assert_eq!(meshes.len(), 2);
    assert!(meshes.iter().all(|m| m.material.map.is_some()));
    let places = Instances::new([Mat4::IDENTITY]);
    let node = Node::instanced(board(), wood, places);
    assert!(node.as_mesh().unwrap().material.map.is_some());
    // A picture that is there stays.
    let own = Arc::new(Texture::from_fn(2, 2, |_, _| Rgb::WHITE));
    let mesh = Node::mesh(
        board(),
        Material::standard(0xffffff)
            .map(own.clone())
            .pattern(Pattern::Wood),
    );
    assert!(Arc::ptr_eq(
        mesh.as_mesh().unwrap().material.map.as_ref().unwrap(),
        &own
    ));
}

#[test]
fn a_set_turns_into_a_drawing() {
    let mut scene = Scene::new();
    let red = scene.add(Node::mesh(
        Geometry::cuboid(1.0, 1.0, 1.0),
        Material::standard(0xc83232),
    ));
    let cup = scene.add(Node::mesh(
        Geometry::cuboid(0.02, 0.02, 0.02),
        Material::standard(0xffffff),
    ));
    let glass = scene.add(Node::mesh(
        Geometry::sphere(0.1, 16, 8),
        Material::glass(0.0),
    ));
    let screen = scene.add(Node::mesh(
        Geometry::plane(1.0, 1.0),
        Material::unlit(0xffffff),
    ));
    let wood = scene.add(Node::mesh(
        board(),
        Material::standard(0x8b4f2a).pattern(Pattern::Wood),
    ));
    let own = Material::toon(0x112233, 0x001122);
    let own = scene.add(Node::mesh(Geometry::sphere(0.1, 16, 8), own));
    let before = texels(&scene[wood]);
    let drawing = Drawing::default();
    let scene = scene.drawn(&drawing);
    let toon = |id: NodeId| scene[id].as_mesh().unwrap().material.toon.clone();
    let red = toon(red).unwrap();
    assert!((red.shade.0 - Rgb::hex(0xc83232).0 * drawing.shade.0).length() < 1e-6);
    let width = |id: NodeId| toon(id).unwrap().outline.unwrap().width;
    assert!((red.outline.unwrap().width - drawing.line).abs() < 1e-9);
    assert!(width(cup) < 0.0004, "small things have thin lines");
    assert!(toon(glass).is_none() && toon(screen).is_none());
    assert!(toon(own).unwrap().outline.is_none(), "drawings stay");
    // Wood has few tones now, in the shade as well.
    let after = texels(&scene[wood]);
    let flat = |v: &[f32]| v.iter().filter(|x| **x > 0.99).count() as f32 / v.len() as f32;
    assert!(
        flat(&after) > 0.5 && flat(&before) < 0.3,
        "{} {}",
        flat(&after),
        flat(&before)
    );
    let map = &scene[wood].as_mesh().unwrap().material.map;
    assert!(Arc::ptr_eq(
        map.as_ref().unwrap(),
        toon(wood).unwrap().shade_map.as_ref().unwrap()
    ));
}

#[test]
fn all_renderers_show_the_same_drawing() {
    let mut scene = Scene::new().background(Background::Color(Rgb::hex(0xf6e7c8)));
    for (i, pattern) in ALL.into_iter().enumerate() {
        let material = Material::standard(0xa07050).pattern(pattern);
        let at = vec3(
            (i % 4) as f32 * 0.5 - 0.75,
            (i / 4) as f32 * 0.5 - 0.25,
            0.0,
        );
        let block = Geometry::cuboid(0.4, 0.4, 0.2).rotate_y(0.5);
        scene.add(Node::mesh(block, material).with_position(at));
    }
    scene.add(Node::light(Light::ambient(Rgb::WHITE, 0.3 * PI)));
    scene.add(Node::light(Light::directional(
        Rgb::WHITE,
        0.7 * PI,
        vec3(-1.0, 1.0, 2.0),
    )));
    let scene = scene.drawn(&Drawing::default());
    let camera = Camera::perspective(30.0)
        .at(0.0, 0.2, 3.4)
        .look_at(Vec3::ZERO);
    let plain = Renderer::new(320, 180).tone_mapping(ToneMapping::Linear);
    let mut settings = PathTracing::samples(64);
    (settings.denoise, settings.clamp) = (false, 0.0);
    let traced = plain.clone().path_traced(settings);
    let all = [
        plain.clone().cpu(),
        traced.clone().cpu(),
        plain.gpu(),
        traced.gpu(),
    ];
    let pictures: Vec<Pixels> = all
        .iter()
        .map(|r| r.render_pixels(&scene, &camera))
        .collect();
    for p in &pictures[1..] {
        let far = (p.rgba.iter().zip(&pictures[0].rgba))
            .filter(|(a, b)| a.abs_diff(**b) > 24)
            .count();
        let part = far as f32 / p.rgba.len() as f32;
        assert!(part < 0.02, "{part} of the picture differs");
    }
}

/// A font with Japanese letters, if this computer has one.
fn japanese() -> Option<Vec<u8>> {
    [
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
    ]
    .iter()
    .find_map(|p| std::fs::read(p).ok())
}

#[test]
fn signs_go_from_top_to_bottom_and_right_to_left() {
    let font = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../examples/conference-splash-screen/media/Inter_18pt-ExtraBold.ttf"
    ))
    .unwrap();
    let b = Geometry::text_vertical(&font, "HHH\nH", 0.1, 0.01, 0.0)
        .unwrap()
        .bounds();
    // The first column is around 0 and has three letters, the second one is 15 cm to the left.
    assert!(
        b.max.y < 0.0 && b.max.y > -0.03 && b.min.y < -0.2 && b.min.y > -0.3,
        "{b:?}"
    );
    assert!((b.max.x + b.min.x + 0.15).abs() < 0.01, "{b:?}");
    assert!(matches!(
        Geometry::text_vertical(&font, "茶", 0.1, 0.01, 0.0),
        Err(TextError::MissingGlyph('茶'))
    ));

    let Some(font) = japanese() else { return };
    let size = |text: &str| {
        Geometry::text_vertical(&font, text, 1.0, 0.1, 0.0)
            .unwrap()
            .bounds()
    };
    for one in ["茶", "道", "の", "」"] {
        let b = size(one);
        assert!(
            b.min.x > -0.55 && b.max.x < 0.55 && b.min.y > -1.05 && b.max.y < 0.05,
            "{one} {b:?}"
        );
    }
    // The long mark stands, and the period is in the upper right corner of its square.
    let long = size("ー").size();
    assert!(long.y > 3.0 * long.x, "{long}");
    let period = size("。").center();
    assert!(period.x > 0.1 && period.y > -0.5, "{period}");
}
