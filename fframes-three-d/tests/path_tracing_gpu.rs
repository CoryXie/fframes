//! Compares the path tracer on the GPU with the one on the CPU. It needs the `gpu` feature,
//! and skips on computers without ray tracing hardware.
#![cfg(feature = "gpu")]
#![allow(clippy::unreadable_literal)]

use std::f32::consts::PI;
use std::sync::Arc;

use fframes_three_d::*;

#[allow(dead_code)]
mod common;

/// A texture with a color for each 1/8 of its width and height.
fn checks(srgb: bool, color: impl Fn(u32, u32) -> [u8; 4]) -> Arc<Texture> {
    let texels: Vec<u8> = (0..64).flat_map(|i| color(i % 8, i / 8)).collect();
    Arc::new(Texture::from_rgba8(8, 8, &texels, srgb))
}

/// Every feature of the path tracer in one picture.
fn everything() -> (Scene, Camera) {
    let panorama = (0..64 * 32)
        .map(|i| {
            let (x, y) = (i % 64, i / 64);
            let sun = if (20..23).contains(&x) && (6..8).contains(&y) {
                60.0
            } else {
                0.0
            };
            vec3(0.2 + sun, 0.3 + sun, 0.5 + sun) * (1.5 - y as f32 / 32.0)
        })
        .collect();
    let panorama = Arc::new(EnvironmentMap::from_linear(64, 32, panorama));
    let mut scene = Scene::new()
        .environment(Environment::map(panorama, 0.6).rotated(0.8))
        .background(Background::Environment { blur: 0.3 });
    let tiles = checks(true, |x, y| {
        let c = if (x + y) % 2 == 0 { 230 } else { 60 };
        [c, c, 200, 255]
    });
    let bumps = checks(false, |x, y| {
        [128 + 60 * (x % 2) as u8, 128 - 50 * (y % 2) as u8, 220, 255]
    });
    let holes = checks(true, |x, y| {
        [250, 120, 40, if (x ^ y) & 1 == 0 { 255 } else { 60 }]
    });
    let shine = checks(false, |x, y| {
        [0, 60 + 20 * y as u8, if x < 4 { 255 } else { 0 }, 255]
    });
    let floor = Material::standard(Rgb::WHITE)
        .roughness(0.6)
        .map(tiles)
        .normal_map(bumps);
    scene.add(Node::mesh(Geometry::floor(8.0, 8.0), floor));
    let mut worn = Material::metal(Rgb::linear(0.9, 0.8, 0.6), 1.0);
    worn.metal_rough_map = Some(shine);
    let mut screen = Material::standard(Rgb::BLACK).emissive(Rgb::WHITE, 3.0);
    screen.emissive_map = Some(checks(true, |x, _| [30 * x as u8, 200, 90, 255]));
    let balls = [
        worn,
        Material::standard(Rgb::hex(0xb01020))
            .roughness(0.5)
            .clearcoat(0.8),
        Material::standard(Rgb::WHITE)
            .map(holes)
            .transparent()
            .double_sided(),
        screen,
        Material::metal(Rgb::hex(0x6080c0), 0.3).flat(),
        Material::unlit(Rgb::linear(0.6, 0.4, 0.1)),
        Material::glow(Rgb::linear(0.2, 0.5, 0.9), 0.8),
        Material::normals(),
        Material::glass(0.0).attenuation(0x40c080, 0.3),
        Material::glass(0.35).color(0xffd0a0).ior(1.7),
        Material::glass(0.1).transmission(0.6).clearcoat(0.5),
        Material::glass(0.05).color(0xd0e0ff).thin(),
        Material::skin(0xe0a080, 10.0),
        Material::cloth(0x203080, 1.0),
        Material::skin(0xf0f0e0, 20.0)
            .sheen(0.5, 0xffc0c0, 0.3)
            .subsurface(0.6, vec3(0.05, 0.03, 0.02)),
    ];
    for (i, material) in balls.into_iter().enumerate() {
        let (x, z) = ((i % 4) as f32 - 1.5, (i / 4) as f32 - 1.0);
        let ball = Geometry::sphere(0.42, 24, 12);
        scene.add(Node::mesh(ball, material).at(x, 0.45, z * 1.1));
    }
    let copies = Instances::new((0..5).map(|i| {
        Mat4::from_translation(vec3(i as f32 * 0.5 - 1.0, 0.15, 1.3)) * Mat4::from_rotation_y(0.3)
    }))
    .colors((0..5).map(|i| Rgb::linear(0.2 * i as f32, 0.5, 0.3)));
    let cube = Geometry::cuboid(0.25, 0.3, 0.25);
    scene.add(Node::instanced(
        cube,
        Material::standard(Rgb::WHITE),
        copies,
    ));
    let ghost = Node::mesh(
        Geometry::cuboid(3.0, 0.1, 0.1),
        Material::standard(0x80ff80),
    );
    scene.add(ghost.at(0.0, 1.3, 0.0).shadows(false, false));
    let sun = Light::sun(Rgb::linear(1.0, 0.9, 0.7), 2.0, vec3(1.0, 2.0, 1.0));
    scene.add(Node::light(sun.softness(0.1)));
    let spot = Light::spot(Rgb::linear(0.4, 1.0, 0.5), 9.0, 0.5, 0.4).softness(0.1);
    scene.add(Node::light(spot).at(-1.5, 2.5, 0.8).rotate_x(0.2));
    let mut bulb = Light::point(Rgb::linear(1.0, 0.3, 0.3), 3.0, 4.0);
    if let Light::Point(light) = &mut bulb {
        light.decay = 1.5;
    }
    scene.add(Node::light(bulb).at(1.8, 1.0, 1.4));
    scene.add(Node::light(Light::hemisphere(0x90b0ff, 0x604020, 0.7)));
    let mut camera = Camera::perspective(38.0)
        .at(0.8, 1.9, 4.6)
        .look_at(vec3(0.0, 0.35, 0.2))
        .roll(0.05)
        .focus_on(vec3(0.0, 0.4, 0.5), 9.0);
    camera.shift = vec2(0.05, -0.08);
    (scene, camera)
}

/// A room that the camera looks into through the culled side of its wall.
/// Fog, particles, a shadow catcher, a lens and panes in front of them.
fn effects() -> (Scene, Camera) {
    let (mut scene, _) = everything();
    scene.background = Background::Color(Rgb::linear(0.5, 0.6, 0.7));
    scene.fog = Some(Fog::Exp2 {
        color: Rgb::linear(0.5, 0.6, 0.7),
        density: 0.12,
    });
    let items = |blending, x: f32| {
        let items = (0..40).map(|i| {
            let i = i as f32;
            let at = vec3(x + (i * 2.4).sin(), 0.3 + i * 0.04, (i * 1.7).cos() * 1.5);
            let color = Rgb::linear(2.0, 0.3 + 0.04 * i, 0.5);
            Particle::new(at, 0.05 + 0.005 * i, color).opacity(0.6)
        });
        Node::particles(items.collect(), blending)
    };
    scene.add(items(Blending::Additive, -0.5));
    scene.add(items(Blending::Normal, 1.0));
    let paper = Geometry::floor(20.0, 20.0);
    scene.add(Node::mesh(paper, Material::shadow_catcher(0.7)).at(0.0, -0.05, 0.0));
    let glass = Material::glass(0.0).thin().color(0xd0ffe0);
    scene.add(Node::mesh(Geometry::plane(1.5, 1.5), glass.double_sided()).at(0.8, 0.9, 2.4));
    let camera = Camera::perspective(38.0)
        .at(2.5, 2.4, 6.0)
        .look_at(vec3(0.0, 0.3, 0.0))
        .focus(6.0, 10.0);
    (scene, camera)
}

/// Air with everything else in it.
fn dusty() -> (Scene, Camera) {
    let (mut scene, camera) = effects();
    let dust = Air::new(0.15, vec3(-2.5, 0.0, -2.0), vec3(2.0, 2.5, 3.0));
    scene.air = Some(dust.color(Rgb::linear(0.9, 0.8, 0.6)).forward(0.6));
    scene.fog = None;
    (scene, camera)
}

/// Light through water and glass.
fn pool() -> (Scene, Camera) {
    let mut scene = Scene::new();
    let tiles = checks(true, |x, y| {
        let c = if (x + y) % 2 == 0 { 230 } else { 120 };
        [c, c, 230, 255]
    });
    let ground = Material::standard(Rgb::WHITE).roughness(0.4).map(tiles);
    scene.add(Node::mesh(Geometry::floor(4.0, 4.0), ground));
    let water = Material::glass(0.0).ior(1.33).attenuation(0x60c0d0, 1.0);
    let waves = Geometry::water(2.0, 3.0, 64, &Waves::ripples(0.01), 1.0);
    scene.add(Node::mesh(waves, water).at(-1.0, 0.5, 0.0));
    let ball = Material::glass(0.1).attenuation(0xffa040, 0.5);
    scene.add(Node::mesh(Geometry::sphere(0.4, 48, 24), ball).at(0.9, 0.6, 0.3));
    let pane = Material::glass(0.0).thin().color(0xffe0e0);
    scene.add(Node::mesh(Geometry::floor(0.8, 4.0), pane.double_sided()).at(-1.0, 0.8, 0.0));
    scene.add(Node::light(
        Light::sun(Rgb::WHITE, 2.0, vec3(0.4, 1.0, 0.2)).softness(0.02),
    ));
    let bulb = Light::point(Rgb::linear(1.0, 0.7, 0.4), 4.0, 0.0);
    scene.add(Node::light(bulb).at(1.4, 1.8, -0.8));
    let camera = Camera::perspective(40.0)
        .at(0.0, 2.4, 4.0)
        .look_at(vec3(0.0, 0.2, 0.0));
    (scene, camera)
}

/// Fur and a feather in the light of everything that shines.
fn hairy() -> (Scene, Camera) {
    let (mut scene, camera) = everything();
    let ball = Geometry::sphere(0.4, 24, 12);
    let fur = ball.fur(&Fur::new(1500, 0.3, 0.006));
    scene.add(Node::mesh(fur, Material::hair(0xb07040, 0.3)).at(-0.8, 1.2, 1.2));
    let feather = Geometry::feather(1.4, 0.5, 60, 1);
    scene.add(Node::mesh(feather, Material::hair(0xf0f0ff, 0.5)).at(0.8, 0.8, 1.4));
    (scene, camera)
}

/// Brushed metal, films and rainbows.
fn shiny() -> (Scene, Camera) {
    let (mut scene, camera) = everything();
    let sun = Light::sun(Rgb::WHITE, 2.0, vec3(0.4, 1.0, 0.2)).softness(0.02);
    scene.add(Node::light(sun));
    let shades = checks(false, |x, y| [30 * x as u8, 30 * y as u8, 200, 255]);
    let materials = [
        Material::brushed(0xd0c0b0, 0.4),
        Material::metal(0x808080, 0.2).film(300.0, 2.0),
        Material::standard(0x101010).film(500.0, 1.4),
        Material::glass(0.05).film(400.0, 1.33),
        Material::glass(0.0).ior(1.7).dispersion(1.5),
        Material::bubble(450.0),
        Material::standard(0xc0a080)
            .bump(Texture::from_values(16, 16, |u, v| u * v), 0.02)
            .wrinkle(Texture::from_values(16, 16, |u, v| u * (1.0 - v)), 0.02, 0)
            .value_map(MaterialValue::Roughness, shades.clone())
            .value_map(MaterialValue::Clearcoat, shades.clone())
            .clearcoat(1.0),
        Material::glass(0.1).value_map(MaterialValue::Transmission, shades),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let ball = Geometry::sphere(0.25, 24, 12);
        let at = vec3(i as f32 * 0.55 - 1.9, 0.3, 1.9);
        let mut node = Node::mesh(ball, material).with_position(at);
        node.mesh_mut().unwrap().morph_weights = vec![0.7];
        scene.add(node);
    }
    (scene, camera)
}

/// A wood of copies. They share their triangles on the GPU, and the CPU has them all.
fn copies() -> (Scene, Camera) {
    let (mut scene, camera) = everything();
    let sun = Light::sun(Rgb::WHITE, 2.0, vec3(0.4, 1.0, 0.2)).softness(0.02);
    scene.add(Node::light(sun));
    let stripes = checks(true, |x, _| {
        [if x % 2 == 0 { 255 } else { 90 }, 200, 120, 255]
    });
    let bumps = checks(false, |x, y| {
        [100 + 60 * (x % 2) as u8, 150 - 50 * (y % 2) as u8, 220, 255]
    });
    let place = |count: usize, z: f32| {
        (0..count).map(move |i| {
            let at = vec3((i % 12) as f32 * 0.3 - 1.7, 0.1, z + (i / 12) as f32 * 0.25);
            let turn = Quat::from_rotation_y(i as f32) * Quat::from_rotation_x(0.4);
            Mat4::from_scale_rotation_translation(
                vec3(0.1, 0.05 + 0.01 * (i % 9) as f32, 0.08),
                turn,
                at,
            )
        })
    };
    let ball = Arc::new(Geometry::sphere(1.0, 40, 20));
    let looks = [
        Material::standard(Rgb::WHITE)
            .map(stripes)
            .normal_map(bumps)
            .clearcoat(0.5),
        Material::brushed(0xd0a060, 0.4),
        Material::skin(0xe0a080, 3.0),
        Material::standard(0x4080ff).opacity(0.5),
    ];
    for (i, look) in looks.into_iter().enumerate() {
        let copies = Instances::new(place(24, 1.2 + 0.2 * i as f32))
            .colors((0..24).map(|i| Rgb::linear(1.0, 0.04 * i as f32, 0.5)));
        let node = Node::instanced(ball.clone(), look, copies);
        // The last ones are mirrored.
        scene.add(node.scaled3(if i == 3 { -1.0 } else { 1.0 }, 1.0, 1.0));
    }
    // The same mesh in nodes of its own.
    for i in 0..3 {
        let half = Material::metal(0xc0c0c0, 0.3).side(Side::Back);
        scene.add(
            Node::mesh(ball.clone(), half)
                .at(i as f32 - 1.0, 1.6, 0.0)
                .scaled(0.15),
        );
    }
    let fur = Geometry::sphere(1.0, 24, 12).fur(&Fur::new(800, 0.4, 0.02));
    scene.add(Node::instanced(
        fur,
        Material::hair(0xb07040, 0.3),
        Instances::new(place(12, 2.3)),
    ));
    (scene, camera)
}

/// Smoke, a cloud and a fire between everything else.
fn smoky() -> (Scene, Camera) {
    let (mut scene, camera) = everything();
    let sun = Light::sun(Rgb::WHITE, 2.0, vec3(0.4, 1.0, 0.2)).softness(0.02);
    scene.add(Node::light(sun));
    let mut plume =
        Smoke::plume(vec3(-0.4, 0.0, -0.4), vec3(0.4, 1.6, 0.4), 40, 1.7).color(0xc0b0a0);
    plume.transform = Mat4::from_translation(vec3(-1.2, 0.2, 1.4))
        * Mat4::from_rotation_z(-0.3)
        * plume.transform;
    let cloud = Smoke::cloud(vec3(-0.4, 0.9, 0.9), vec3(1.0, 1.7, 1.9), 40, 3).density(0.3);
    let fire = Smoke::fire(vec3(0.7, 0.0, 1.4), vec3(1.5, 1.0, 2.2), 40, 0.6);
    let dust = Air::new(0.1, vec3(-2.5, 0.0, -2.0), vec3(0.5, 2.5, 3.0));
    (
        scene.smoke(plume).smoke(cloud).smoke(fire).air(dust),
        camera,
    )
}

fn culled() -> (Scene, Camera) {
    let mut scene = Scene::new();
    let inside = Material::standard(Rgb::linear(0.7, 0.6, 0.5)).side(Side::Back);
    scene.add(Node::mesh(Geometry::cuboid(3.0, 2.0, 3.0), inside));
    let lamp = Material::standard(Rgb::BLACK).emissive(Rgb::WHITE, 20.0);
    scene.add(Node::mesh(Geometry::sphere(0.15, 16, 8), lamp).at(0.4, 0.5, 0.0));
    scene.add(Node::mesh(
        Geometry::sphere(0.4, 24, 12),
        Material::metal(0xffffff, 0.2),
    ));
    (scene, Camera::perspective(40.0).at(0.0, 0.0, 5.0))
}

fn orthographic() -> (Scene, Camera) {
    let (scene, _) = everything();
    let camera = Camera::orthographic(3.0)
        .at(2.0, 2.0, 4.0)
        .look_at(vec3(0.0, 0.3, 0.0));
    (scene, camera)
}

fn means(image: &LinearPixels) -> Vec<Vec3> {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut sums = vec![Vec3::ZERO; w / 8 * (h / 8)];
    for (i, [r, g, b, _]) in image.rgba.iter().enumerate() {
        sums[(i / w) / 8 * (w / 8) + (i % w) / 8] += vec3(*r, *g, *b) / 64.0;
    }
    sums
}

#[track_caller]
fn assert_same(name: &str, (scene, camera): (Scene, Camera), limit: f32) {
    let settings = PathTracing {
        denoise: false,
        ..PathTracing::samples(if cfg!(debug_assertions) { 24 } else { 256 })
    };
    let renderer = Renderer::new(192, 128).path_traced(settings);
    if !renderer.uses_gpu() {
        eprintln!("no GPU with ray tracing, skipped");
        return;
    }
    let [gpu, cpu] = [renderer.clone().gpu(), renderer.cpu()];
    let start = std::time::Instant::now();
    let a = gpu.render_linear(&scene, &camera);
    let first = start.elapsed();
    let b = cpu.render_linear(&scene, &camera);
    common::save(
        &format!("tracer_{name}_gpu"),
        &gpu.render_pixels(&scene, &camera),
    );
    common::save(
        &format!("tracer_{name}_cpu"),
        &cpu.render_pixels(&scene, &camera),
    );
    let alpha = |image: &LinearPixels| image.rgba.iter().map(|p| p[3]).sum::<f32>();
    assert!(
        (alpha(&a) - alpha(&b)).abs() < 1.0 + 0.001 * alpha(&b),
        "{name}"
    );
    let (a, b) = (means(&a), means(&b));
    let sum = |v: &[Vec3]| v.iter().sum::<Vec3>();
    let whole = ((sum(&a) - sum(&b)) / sum(&b)).abs().max_element();
    let mut each: Vec<f32> = (a.iter().zip(&b))
        .map(|(a, b)| (*a - *b).abs().element_sum() / (b.element_sum() + 0.01))
        .collect();
    each.sort_by(f32::total_cmp);
    let most = each[each.len() * 95 / 100];
    eprintln!("{name}: whole {whole:.5}, 95 % of the blocks {most:.5}, {first:?}");
    assert!(whole < 0.005 && most < limit, "{name}: {whole} {most}");
}

#[test]
fn every_feature_is_the_same_on_the_gpu() {
    assert_same("everything", everything(), 0.005);
    assert_same("effects", effects(), 0.005);
    assert_same("hairy", hairy(), 0.01);
    assert_same("shiny", shiny(), 0.01);
    assert_same("pool", pool(), 0.01);
    assert_same("dusty", dusty(), 0.005);
    assert_same("orthographic", orthographic(), 0.005);
    // Light goes from wall to wall here. Rounding soon sends it elsewhere, so the grain of the
    // two pictures differs.
    let limit = if cfg!(debug_assertions) { 0.2 } else { 0.05 };
    assert_same("culled", culled(), limit);
}

#[test]
fn clean_blocks_stop_early() {
    let (scene, camera) = everything();
    let picture = |samples: u32, noise: f32, cpu: bool| {
        let settings = PathTracing {
            noise,
            denoise: false,
            ..PathTracing::samples(samples)
        };
        let renderer = Renderer::new(160, 96).path_traced(settings);
        let renderer = if cpu { renderer.cpu() } else { renderer };
        let start = std::time::Instant::now();
        let image = renderer.render_linear(&scene, &camera);
        (image, start.elapsed().as_secs_f32())
    };
    let (truth, _) = picture(4096, 0.0, false);
    let error = |image: &LinearPixels| {
        let part = |(a, b): (&[f32; 4], &[f32; 4])| {
            let bright = (b[0] + b[1] + b[2]).max(0.0) / 3.0;
            (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>() / (bright + 0.01)
        };
        (image.rgba.iter().zip(&truth.rgba).map(part).sum::<f32>() / 3.0 / truth.rgba.len() as f32)
            .sqrt()
    };
    // Both versions stop at the same places.
    let (found, _) = picture(128, 0.06, false);
    let (expected, _) = picture(128, 0.06, true);
    let apart = |a: &LinearPixels, b: &LinearPixels| {
        let (a, b) = (means(a), means(b));
        a.iter()
            .zip(&b)
            .map(|(a, b)| (*a - *b).abs().element_sum())
            .sum::<f32>()
            / a.len() as f32
    };
    assert!(
        apart(&found, &expected) < 1e-3,
        "{}",
        apart(&found, &expected)
    );
    // Everything that stops is as clean as asked, and without a limit it is the same as before.
    let (all, all_time) = picture(2048, 0.0, false);
    let (some, some_time) = picture(2048, 0.03, false);
    eprintln!(
        "error {} in {all_time} s, {} in {some_time} s",
        error(&all),
        error(&some)
    );
    assert!(error(&some) < 0.045, "{}", error(&some));
    // `adaptive` in cycles.rs measures the time. Here other tests may run next to this one.
    assert!(some.rgba != all.rgba, "nothing stopped");
    assert!(apart(&picture(128, 1e-6, false).0, &picture(128, 0.0, false).0) < 1e-6);
}

#[test]
fn smoke_is_the_same_on_the_gpu() {
    assert_same("smoky", smoky(), 0.02);
}

#[test]
fn copies_that_share_triangles_look_the_same() {
    assert_same("copies", copies(), 0.01);
}

/// 200 million triangles, which would take 20 GB without sharing.
#[test]
fn a_forest_fits_into_the_memory() {
    let settings = PathTracing::samples(4);
    let renderer = Renderer::new(320, 180).path_traced(settings);
    if !renderer.uses_gpu() {
        return;
    }
    let bush = Geometry::sphere(0.4, 100, 50).fur(&Fur {
        segments: 3,
        ..Fur::new(1600, 0.2, 0.01)
    });
    let count = 200_000_000 / bush.triangle_count();
    let side = (count as f32).sqrt() as usize;
    let places = (0..side * side).map(|i| {
        let (x, z) = ((i % side) as f32, (i / side) as f32);
        Mat4::from_translation(vec3(x - side as f32 * 0.5, 0.3, -z))
            * Mat4::from_rotation_y(i as f32)
    });
    let mut scene = Scene::new()
        .environment(Environment::studio())
        .background(Background::Color(Rgb::hex(0x88aacc)));
    let leaves = Material::hair(0x408030, 0.4);
    scene.add(Node::instanced(bush, leaves, Instances::new(places)));
    let shot = TracedShot::new(renderer, 0..3);
    let start = std::time::Instant::now();
    let image = shot.render_linear(1, |i| {
        let camera = Camera::perspective(40.0).at(i as f32 * 0.05, 3.0, 4.0);
        (scene.clone(), camera.look_at(vec3(0.0, 0.0, -8.0)))
    });
    eprintln!(
        "{} copies, three frames in {:?}",
        side * side,
        start.elapsed()
    );
    common::save("forest", &to_pixels(&image));
    let green = image.rgba.iter().filter(|p| p[1] > p[2]).count();
    assert!(green > image.rgba.len() / 3, "{green}");
}

#[test]
fn an_empty_scene_is_transparent_on_the_gpu() {
    let renderer = Renderer::new(8, 8).path_traced(PathTracing::samples(1));
    let image = renderer.render_pixels(&Scene::new(), &Camera::default());
    assert!(image.rgba.iter().all(|&v| v == 0));
}

#[test]
fn a_white_ball_vanishes_in_a_white_sky_on_the_gpu() {
    let mut scene = Scene::new();
    let ball = Material::metal(Rgb::WHITE, 0.6);
    scene.add(Node::mesh(Geometry::sphere(1.0, 96, 48), ball));
    scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
    let image = Renderer::new(32, 32)
        .path_traced(PathTracing::samples(1024))
        .render_linear(&scene, &Camera::perspective(12.0));
    let mean = image.rgba.iter().map(|p| p[0]).sum::<f32>() / 1024.0;
    assert!((mean - 1.0).abs() < 0.005, "{mean}");
}

#[test]
fn the_denoiser_removes_the_grain_and_keeps_the_picture() {
    let (scene, camera) = everything();
    let render = |samples, denoise| {
        let settings = PathTracing {
            denoise,
            ..PathTracing::samples(samples)
        };
        Renderer::new(384, 256)
            .path_traced(settings)
            .render_linear(&scene, &camera)
    };
    if !PathTracing::can_denoise()
        || !Renderer::new(1, 1)
            .path_traced(PathTracing::default())
            .uses_gpu()
    {
        eprintln!("no denoiser or no GPU with ray tracing, skipped");
        return;
    }
    let exact = render(4096, false);
    // Another size in between makes the denoiser prepare itself again.
    let mut small = Renderer::new(64, 64).path_traced(PathTracing::samples(1));
    small.render_linear(&scene, &camera);
    small.width = 72;
    small.render_linear(&scene, &camera);
    let (grain, clean) = (render(8, false), render(8, true));
    let (before, after) = (common::error(&grain, &exact), common::error(&clean, &exact));
    eprintln!("grain {before:.4}, denoised {after:.4}");
    assert!(after < before * 0.5, "{before} {after}");
    let alpha = |image: &LinearPixels| image.rgba.iter().map(|p| p[3]).collect::<Vec<_>>();
    assert_eq!(alpha(&grain), alpha(&clean));
}

#[test]
fn a_shot_flickers_less_than_its_frames() {
    if !PathTracing::can_denoise()
        || !Renderer::new(1, 1)
            .path_traced(PathTracing::default())
            .uses_gpu()
    {
        eprintln!("no denoiser or no GPU with ray tracing, skipped");
        return;
    }
    // The camera moves, a cube turns, and its shadow and its reflections go with it.
    let (scene, camera) = everything();
    let pose = |index: usize| {
        let t = index as f32 / 24.0;
        let mut scene = scene.clone();
        let cube = Node::mesh(
            Geometry::cuboid(0.6, 0.6, 0.6),
            Material::standard(0xdd9933),
        );
        scene.add(cube.at(0.0, 1.0, 1.0).rotate_y(t * 2.0));
        let mut camera = camera.at(0.8 + t, 1.9, 4.6);
        camera.focus = None;
        (scene, camera)
    };
    let settings = |samples, seed, denoise| PathTracing {
        seed,
        denoise,
        ..PathTracing::samples(samples)
    };
    let renderer = Renderer::new(384, 256);
    let (now, view) = pose(2);
    let render = |s| renderer.clone().path_traced(s).render_linear(&now, &view);
    let exact = render(settings(4096, 1, false));
    // What changes between two renders of one moment is what flickers in a film.
    let measure = |name: &str, images: [LinearPixels; 2]| {
        common::save(&format!("shot_{name}"), &to_pixels(&images[0]));
        let flicker = common::error(&images[0], &images[1]) / 2f64.sqrt();
        let error = common::error(&images[0], &exact);
        eprintln!("{name}: error {error:.4}, flicker {flicker:.4}");
        (error, flicker)
    };
    let single = measure(
        "single",
        [100, 200].map(|seed| render(settings(16, seed, true))),
    );
    let even = measure(
        "even",
        [100, 200].map(|seed| {
            let renderer = renderer.clone().path_traced(settings(16, seed, true));
            TracedShot::new(renderer, 0..5).render_linear(2, pose)
        }),
    );
    common::save("shot_exact", &to_pixels(&exact));
    // The scene is small and full of edges, which only more samples make calmer. `flicker` in
    // tests/cycles.rs measures pictures of a film.
    assert!(even.1 < single.1 * 0.85);
    assert!(even.0 < single.0);
}

fn to_pixels(image: &LinearPixels) -> Pixels {
    let byte = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
    Pixels {
        width: image.width,
        height: image.height,
        rgba: (image.rgba.iter())
            .flat_map(|p| [byte(p[0]), byte(p[1]), byte(p[2]), 255])
            .collect(),
    }
}

/// A ball above paper that is not there.
fn ball_on_paper(x: f32) -> (Scene, Camera) {
    let mut scene = Scene::new();
    let paper = Geometry::floor(12.0, 12.0);
    scene.add(Node::mesh(paper, Material::shadow_catcher(0.9)));
    let ball = Material::standard(Rgb::linear(0.7, 0.2, 0.1)).roughness(0.4);
    scene.add(Node::mesh(Geometry::sphere(0.5, 64, 32), ball).at(x, 0.6, 0.0));
    scene.add(Node::light(Light::ambient(Rgb::WHITE, 1.0)));
    let sun = Light::sun(Rgb::WHITE, 2.0, vec3(-0.8, 1.0, 0.3));
    scene.add(Node::light(sun.softness(0.3)));
    let camera = Camera::perspective(30.0)
        .at(0.0, 2.0, 4.5)
        .look_at(vec3(0.0, 0.3, 0.0));
    (scene, camera)
}

/// The mean difference of all four channels.
fn difference(a: &LinearPixels, b: &LinearPixels) -> f32 {
    let each = a.rgba.iter().zip(&b.rgba);
    let sum: f32 = each
        .map(|(a, b)| (0..4).map(|k| (a[k] - b[k]).abs()).sum::<f32>())
        .sum();
    sum / (a.rgba.len() * 4) as f32
}

#[test]
fn shadows_on_a_catcher_get_clean_too() {
    if !PathTracing::can_denoise() {
        eprintln!("no Open Image Denoise, skipped");
        return;
    }
    let (scene, camera) = ball_on_paper(0.0);
    let render = |samples, denoise| {
        let settings = PathTracing {
            denoise,
            seed: samples,
            ..PathTracing::samples(samples)
        };
        Renderer::new(256, 160)
            .path_traced(settings)
            .render_linear(&scene, &camera)
    };
    let exact = render(2048, false);
    let (grainy, clean) = (render(16, false), render(16, true));
    common::save(
        "clean_shadow",
        &Renderer::new(256, 160)
            .path_traced(PathTracing::samples(16))
            .render_pixels(&scene, &camera),
    );
    let (before, after) = (difference(&grainy, &exact), difference(&clean, &exact));
    eprintln!("shadow: {before:.5} before, {after:.5} after");
    assert!(after < before * 0.5, "{before} {after}");
}

#[test]
fn a_shot_blurs_motion() {
    let renderer = |samples| {
        let settings = PathTracing {
            denoise: false,
            ..PathTracing::samples(samples)
        };
        Renderer::new(192, 128).path_traced(settings)
    };
    let pose = |index: usize, offset: f32| ball_on_paper((index as f32 - 2.0 + offset) * 0.4);
    let exact = renderer(2048).render_motion_blur_linear(16, |offset| pose(2, offset));
    let still = renderer(2048).render_linear(&pose(2, 0.0).0, &pose(2, 0.0).1);
    let shot = TracedShot::new(renderer(256), 0..5);
    let found = shot.render_motion_blur_linear(2, 16, pose);
    let (blurred, sharp) = (difference(&found, &exact), difference(&still, &exact));
    eprintln!("motion: {blurred:.5}, without blur {sharp:.5}");
    assert!(blurred < sharp * 0.4, "{blurred} {sharp}");
}

#[test]
fn many_frames_at_the_same_time_come_to_an_end() {
    // As an export does it. A lock that a thread waits for while it holds it would stop this.
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let settings = PathTracing::samples(2);
        let renderer = Renderer::new(640, 360).path_traced(settings);
        let shot = TracedShot::new(renderer, 0..120);
        std::thread::scope(|scope| {
            for first in 0..12 {
                let shot = &shot;
                scope.spawn(move || {
                    for index in (first..120).step_by(12) {
                        shot.render_motion_blur_linear(index, 2, |index, offset| {
                            ball_on_paper((index as f32 + offset) * 0.01 - 1.0)
                        });
                    }
                });
            }
        });
        let _ = sender.send(());
    });
    let ended = receiver.recv_timeout(std::time::Duration::from_secs(360));
    assert!(ended.is_ok(), "the frames wait for each other");
}
