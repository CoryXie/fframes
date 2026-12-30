//! Anime surfaces: exact colors, and the same picture from all renderers.
#![allow(clippy::unreadable_literal)]

use std::f32::consts::PI;
use std::sync::Arc;

use fframes_three_d::*;

#[allow(dead_code)]
mod common;

/// The four renderers that there are on this computer.
fn renderers(width: u32, height: u32, samples: u32) -> Vec<(&'static str, Renderer)> {
    let plain = Renderer::new(width, height).tone_mapping(ToneMapping::Linear);
    let mut settings = PathTracing::samples(samples);
    (settings.denoise, settings.clamp) = (false, 0.0);
    let traced = plain.clone().path_traced(settings);
    let mut all = vec![
        ("raster cpu", plain.clone().cpu()),
        ("traced cpu", traced.clone().cpu()),
    ];
    for (name, renderer) in [("raster gpu", plain.gpu()), ("traced gpu", traced.gpu())] {
        if renderer.uses_gpu() {
            all.push((name, renderer));
        }
    }
    all
}

/// The mean linear light of the pixels around `x`, `y`, parts of the picture.
fn light(p: &Pixels, x: f32, y: f32) -> Vec3 {
    let (cx, cy) = ((x * p.width as f32) as i32, (y * p.height as f32) as i32);
    let mut sum = Vec3::ZERO;
    for (dx, dy) in (-2..=2).flat_map(|dx| (-2..=2).map(move |dy| (dx, dy))) {
        let at = ((cy + dy) as u32 * p.width + (cx + dx) as u32) as usize * 4;
        let c = u32::from(p.rgba[at]) << 16 | u32::from(p.rgba[at + 1]) << 8;
        sum += Rgb::hex(c | u32::from(p.rgba[at + 2])).0;
    }
    sum / 25.0
}

fn assert_close(name: &str, got: Vec3, want: Vec3, most: f32) {
    let off = (got - want).abs().max_element();
    assert!(off <= most, "{name}: {got} instead of {want}");
}

/// The middle of a floor seen from above.
fn floor(scene: &Scene, want: Vec3, what: &str) {
    let camera = Camera::perspective(5.0)
        .at(0.0, 4.0, 0.001)
        .look_at(Vec3::ZERO);
    for (name, renderer) in renderers(32, 32, 64) {
        let got = light(&renderer.render_pixels(scene, &camera), 0.5, 0.5);
        assert_close(&format!("{what}, {name}"), got, want, 0.02);
    }
}

fn paper(change: impl FnOnce(&mut Toon)) -> Scene {
    let mut material = Material::toon(Rgb::linear(0.8, 0.6, 0.4), Rgb::linear(0.4, 0.2, 0.1));
    change(material.toon.as_mut().unwrap());
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(4.0, 4.0), material));
    scene
}

const LIT: Vec3 = vec3(0.8, 0.6, 0.4);
const SHADE: Vec3 = vec3(0.4, 0.2, 0.1);

fn sun(scene: &mut Scene, from: Vec3) {
    scene.add(Node::light(Light::directional(Rgb::WHITE, PI, from)));
}

#[test]
fn there_are_two_colors_with_an_edge() {
    // The slope of the light does not matter, up to the edge.
    for from in [vec3(0.2, 1.0, 0.0), vec3(1.0, 0.3, 0.0)] {
        let mut scene = paper(|_| {});
        sun(&mut scene, from);
        floor(&scene, LIT, "in the light");
    }
    let mut scene = paper(|_| {});
    sun(&mut scene, vec3(1.0, -0.3, 0.0));
    floor(&scene, SHADE, "in the shade");
    let mut scene = paper(|t| t.shift = 0.5);
    sun(&mut scene, vec3(1.0, -0.3, 0.0));
    floor(&scene, LIT, "with the edge moved");
    // Halfway: the cosine is 0.
    let mut scene = paper(|t| (t.hardness, t.shift) = (0.5, 0.25));
    sun(&mut scene, vec3(1.0, 1e-4, 0.0));
    floor(&scene, LIT * 0.75 + SHADE * 0.25, "on the edge");
}

#[test]
fn shadows_have_the_color_of_the_shade() {
    let mut scene = paper(|_| {});
    let from = vec3(0.8, 1.0, 0.0).normalize();
    let light = Light::directional(Rgb::WHITE, PI, from).with_shadow(Shadow::default());
    scene.add(Node::light(light));
    let lid = Material::toon(Rgb::WHITE, Rgb::WHITE);
    let lid = Node::mesh(Geometry::cuboid(1.0, 0.1, 1.0), lid);
    scene.add(lid.with_position(from * 3.0));
    floor(&scene, SHADE, "in a shadow");
}

#[test]
fn the_sky_is_even_and_a_drawing_is_not_in_its_own_way() {
    let sky: Vec<Vec3> = (0..32 * 16)
        .map(|i| {
            if i < 32 * 8 {
                Vec3::ONE
            } else {
                Vec3::splat(0.2)
            }
        })
        .collect();
    let sky = Arc::new(EnvironmentMap::from_linear(32, 16, sky));
    for (evenness, want) in [(1.0, 0.6), (0.0, 1.0), (0.5, 0.8)] {
        let mut scene =
            paper(|t| t.evenness = evenness).environment(Environment::map(Arc::clone(&sky), 1.0));
        // Part of the same drawing, close above it but beside the view.
        let wall = Material::toon(Rgb::BLACK, Rgb::BLACK);
        scene.add(Node::mesh(Geometry::cuboid(0.2, 3.0, 4.0), wall).at(1.9, 1.5, 0.0));
        let camera = Camera::perspective(20.0)
            .at(0.0, 4.0, 0.01)
            .look_at(Vec3::ZERO);
        for (name, renderer) in renderers(32, 32, 1024) {
            let got = light(&renderer.render_pixels(&scene, &camera), 0.5, 0.5);
            assert_close(&format!("{evenness}, {name}"), got, LIT * want, 0.03);
        }
    }
}

#[test]
fn rims_and_balls_glow_or_need_light() {
    let view =
        |t: &mut Toon| (t.rim, t.rim_power, t.rim_lift) = (Rgb::linear(0.2, 0.1, 0.3), 1.0, 0.5);
    let rim = vec3(0.1, 0.05, 0.15);
    let scene = paper(|t| {
        view(t);
        t.rim_lighting = 0.0;
    });
    floor(&scene, rim, "a rim that glows");
    let mut scene = paper(view);
    floor(&scene, Vec3::ZERO, "a rim in the dark");
    sun(&mut scene, Vec3::Y);
    floor(&scene, LIT + rim, "a rim in the light");
    // The picture of the ball is brighter at the top: it has v = 0 there.
    let ball = Texture::from_fn_data(64, 64, false, |u, v| {
        [(u * 255.0) as u8, (v * 255.0) as u8, 0, 255]
    });
    let ball = Arc::new(ball);
    let scene = paper(|t| {
        t.matcap = Some(Arc::clone(&ball));
        t.matcap_color = Rgb::linear(0.5, 1.0, 1.0);
        t.rim_lighting = 0.0;
    });
    floor(&scene, vec3(0.25, 0.5, 0.0), "a ball");
}

#[test]
fn textures_move_turn_and_hold_still() {
    // Red grows with U and green with V.
    let place = |time: f32, still: bool| {
        let map = Texture::from_fn_data(128, 128, false, |u, v| {
            [(u * 255.0) as u8, (v * 255.0) as u8, 0, 255]
        });
        let mask = Texture::from_fn_data(1, 1, false, |_, _| [255, 255, 0, 255]);
        let mut material = Material::toon(Rgb::WHITE, Rgb::WHITE).map(map);
        let toon = material.toon.as_mut().unwrap();
        (toon.scroll, toon.spin, toon.time) = (vec2(0.1, 0.05), PI / 4.0, time);
        toon.motion_map = still.then(|| Arc::new(mask));
        // The middle of the picture is at 0.75, 0.5.
        let mut floor = Geometry::plane(1.0, 1.0).rotate_x(-PI / 2.0);
        floor.uvs.iter_mut().for_each(|uv| uv.x += 0.25);
        let mut scene = Scene::new();
        scene.add(Node::mesh(floor, material));
        sun(&mut scene, Vec3::Y);
        scene
    };
    floor(&place(0.0, false), vec3(0.75, 0.5, 0.0), "at the start");
    // Two seconds are a quarter turn: +U goes to -V, as KHR_texture_transform turns.
    floor(&place(2.0, false), vec3(0.7, 0.35, 0.0), "later");
    floor(&place(2.0, true), vec3(0.75, 0.5, 0.0), "held still");
}

#[test]
fn outlines_are_as_wide_as_they_say() {
    let ball = |outline: Outline, scale: f32| {
        let look = Material::toon(Rgb::WHITE, Rgb::WHITE).outline(outline);
        let mut scene = Scene::new().background(Background::Color(Rgb::linear(0.0, 0.0, 1.0)));
        scene.add(Node::mesh(Geometry::sphere(1.0, 96, 48), look).scaled(scale));
        scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
        scene
    };
    // The number of red pixels on the right half of the middle row.
    let width = |name: &str, r: &Renderer, scene: &Scene, camera: &Camera| {
        let p = r.render_pixels(scene, camera);
        common::save(&format!("outline_{}", name.replace(' ', "_")), &p);
        let row = (p.height / 2 * p.width) as usize * 4;
        let right = (p.width / 2..p.width).map(|x| &p.rgba[row + x as usize * 4..][..3]);
        right.filter(|c| c[0] > 128 && c[1] < 128).count() as i32
    };
    let mut camera = Camera::perspective(30.0).at(0.0, 0.0, 10.0);
    camera.ortho_height = Some(4.0);
    let red = Rgb::linear(1.0, 0.0, 0.0);
    let meters = Outline::new(0.2, red);
    let mut screen = Outline::new(0.05, red);
    screen.on_screen = true;
    for (name, renderer) in renderers(400, 400, 16) {
        // 100 pixels for a meter.
        let near = width(name, &renderer, &ball(meters.clone(), 1.0), &camera);
        assert!((near - 20).abs() <= 1, "{name}: {near}");
        let half = width(name, &renderer, &ball(meters.clone(), 0.5), &camera);
        assert!((half - 20).abs() <= 1, "{name}, small: {half}");
        let part = width(name, &renderer, &ball(screen.clone(), 1.0), &camera);
        assert!((part - 20).abs() <= 1, "{name}, on screen: {part}");
        for distance in [6.0, 12.0] {
            let camera = Camera::perspective(40.0).at(0.0, 0.0, distance);
            let part = width(name, &renderer, &ball(screen.clone(), 1.0), &camera);
            // A ball shows its edge a little nearer than its middle.
            assert!((part - 20).abs() <= 2, "{name}, at {distance}: {part}");
        }
        // No line where the map is black.
        let mut none = meters.clone();
        none.width_map = Some(Arc::new(Texture::from_values(1, 1, |_, _| 0.0)));
        assert_eq!(
            width(name, &renderer, &ball(none, 1.0), &camera),
            0,
            "{name}"
        );
    }
}

/// A head-like group with all that a drawing can have.
fn portrait() -> (Scene, Camera) {
    let checks = |a: [u8; 4], b: [u8; 4], srgb: bool| {
        Arc::new(Texture::from_fn_data(64, 64, srgb, move |u, v| {
            if ((u * 8.0) as u32 + (v * 4.0) as u32).is_multiple_of(2) {
                a
            } else {
                b
            }
        }))
    };
    let mut skin = Material::toon(Rgb::linear(1.0, 0.8, 0.7), Rgb::linear(0.8, 0.45, 0.45));
    skin.map = Some(checks([255, 240, 230, 255], [230, 200, 190, 255], true));
    skin.normal_map = Some(checks([150, 128, 240, 255], [110, 140, 240, 255], false));
    let toon = skin.toon.as_mut().unwrap();
    toon.shade_map = Some(checks([255, 200, 200, 255], [200, 255, 200, 255], true));
    toon.shift_map = Some(checks([0, 0, 0, 255], [255, 0, 0, 255], false));
    (toon.shift, toon.shift_scale, toon.hardness) = (-0.1, 0.3, 0.7);
    (toon.rim, toon.rim_power, toon.rim_lighting) = (Rgb::linear(0.2, 0.3, 0.5), 3.0, 0.5);
    toon.rim_map = Some(checks([255; 4], [90, 90, 90, 255], true));
    toon.matcap = Some(Arc::new(Texture::from_fn(64, 64, |u, v| {
        let d = (u - 0.35).hypot(v - 0.3);
        Rgb::linear(0.0, 0.0, 0.0).lerp(Rgb::linear(0.4, 0.4, 0.3), (1.0 - 5.0 * d).max(0.0))
    })));
    (toon.scroll, toon.spin, toon.time) = (vec2(0.1, 0.2), 0.3, 1.0);
    toon.motion_map = Some(checks([0, 0, 255, 255], [0, 0, 255, 255], false));
    toon.outline = Some(Outline {
        lighting: 0.5,
        ..Outline::new(0.02, Rgb::linear(0.3, 0.1, 0.1))
    });
    let mut scene = Scene::new()
        .environment(Environment::studio())
        .background(Background::Color(Rgb::linear(0.5, 0.6, 0.7)));
    scene.add(Node::mesh(Geometry::sphere(0.7, 96, 48), skin).at(-0.8, 0.8, 0.0));
    let mut hair = Material::toon(Rgb::linear(0.4, 0.2, 0.1), Rgb::linear(0.15, 0.05, 0.1))
        .outline(Outline::new(0.03, Rgb::BLACK));
    hair.emissive = Rgb::linear(0.0, 0.05, 0.1);
    scene.add(Node::mesh(Geometry::torus(0.5, 0.2, 32, 64), hair).at(0.8, 0.8, 0.0));
    scene.add(Node::light(
        Light::directional(Rgb::WHITE, 2.0, vec3(1.0, 1.5, 2.0)).with_shadow(Shadow::default()),
    ));
    scene.add(Node::light(Light::point(Rgb::linear(1.0, 0.7, 0.4), 6.0, 0.0)).at(-2.0, 2.0, 1.0));
    let camera = Camera::perspective(35.0)
        .at(0.0, 1.2, 5.0)
        .look_at(vec3(0.0, 0.8, 0.0));
    (scene, camera)
}

#[test]
fn all_renderers_draw_the_same_portrait() {
    let (scene, camera) = portrait();
    let pictures: Vec<_> = renderers(320, 180, 256)
        .into_iter()
        .map(|(name, r)| (name, r.render_pixels(&scene, &camera)))
        .collect();
    for (name, picture) in &pictures {
        common::save(&format!("portrait_{}", name.replace(' ', "_")), picture);
    }
    let (_, first) = &pictures[0];
    for (name, other) in &pictures[1..] {
        let sum: u64 = (first.rgba.iter().zip(&other.rgba))
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        let mean = sum as f32 / first.rgba.len() as f32;
        eprintln!("{name}: mean difference {mean:.2} / 255");
        assert!(mean < 1.5, "{name}: {mean}");
    }
}

/// A map that makes the line thousands of times thinner than usual does not tear the surface.
#[test]
fn lines_without_width_leave_the_surface_whole() {
    let mut material = Material::toon(Rgb::linear(0.8, 0.6, 0.4), Rgb::linear(0.4, 0.2, 0.1));
    let mut outline = Outline::new(0.002, Rgb::BLACK);
    outline.width_map = Some(Arc::new(Texture::from_rgba8(1, 1, &[1, 1, 1, 255], false)));
    material.toon.as_mut().unwrap().outline = Some(outline);
    let all = pictures(Geometry::sphere(1.0, 14, 9), &material);
    for (name, p) in &all[1..] {
        let off = differing(p, &all[0].1);
        assert!(off < 250, "{name}: {off} pixels differ");
    }
}

/// Faces have few triangles. Their corners do not show in the shadows.
#[test]
fn shadows_of_coarse_meshes_look_round() {
    let mut material = Material::toon(Rgb::linear(0.8, 0.6, 0.4), Rgb::linear(0.4, 0.2, 0.1));
    material.toon.as_mut().unwrap().hardness = 0.98;
    // The rasterizer draws no shadows here, so what differs from it is in the shadow.
    let shadows = |rings: u32, parts: u32| -> Vec<usize> {
        let all = pictures(Geometry::torus(0.8, 0.35, rings, parts), &material);
        let traced = all.iter().filter(|(name, _)| name.starts_with("traced"));
        traced.map(|(_, p)| differing(p, &all[0].1)).collect()
    };
    let (coarse, fine) = (shadows(10, 24), shadows(100, 240));
    for (coarse, fine) in coarse.iter().zip(&fine) {
        assert!(*coarse <= fine + 10, "{coarse} instead of {fine}");
    }
}

/// A mesh in the light of a lamp, by all renderers.
fn pictures(mesh: Geometry, material: &Material) -> Vec<(&'static str, Pixels)> {
    let mut scene = Scene::new();
    scene.add(Node::mesh(mesh, material.clone()));
    let sun = Light::directional(Rgb::WHITE, PI, vec3(1.0, 0.6, 0.9));
    scene.add(Node::light(sun));
    let camera = Camera::perspective(30.0)
        .at(0.0, 0.0, 4.5)
        .look_at(Vec3::ZERO);
    (renderers(200, 200, 16).into_iter())
        .map(|(name, renderer)| (name, renderer.render_pixels(&scene, &camera)))
        .collect()
}

/// The number of pixels that clearly have another color.
fn differing(a: &Pixels, b: &Pixels) -> usize {
    (a.rgba.as_chunks::<4>().0.iter())
        .zip(b.rgba.as_chunks::<4>().0)
        .filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 40))
        .count()
}

#[test]
fn unlit_letters_do_not_darken_the_shadow_of_their_board() {
    let mut scene = Scene::new();
    scene.add(Node::mesh(
        Geometry::floor(4.0, 4.0),
        Material::toon(Rgb(LIT), Rgb(SHADE)),
    ));
    let board = Geometry::cuboid(1.0, 0.02, 1.0);
    scene.add(Node::mesh(board, Material::toon(Rgb(LIT), Rgb(SHADE))).at(0.0, 1.0, 0.0));
    let letter = Geometry::cuboid(0.5, 0.01, 0.5);
    scene.add(Node::mesh(letter, Material::unlit(0x222222)).at(0.0, 1.03, 0.0));
    sun(&mut scene, vec3(1.0, 1.0, 0.0));
    // The middle of the shadow, seen past the board
    let camera = Camera::perspective(5.0)
        .at(-3.0, 3.0, 0.0)
        .look_at(vec3(-1.0, 0.0, 0.0));
    for (name, renderer) in renderers(32, 32, 64) {
        if name.starts_with("traced") {
            let got = light(&renderer.render_pixels(&scene, &camera), 0.5, 0.5);
            assert_close(name, got, SHADE, 0.02);
        }
    }
}
