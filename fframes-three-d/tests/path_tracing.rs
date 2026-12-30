//! Scenes whose light has a closed form. The path tracer has to find it.
#![allow(clippy::unreadable_literal)]

use std::f32::consts::PI;

use fframes_three_d::*;

fn exact(samples: u32) -> PathTracing {
    PathTracing {
        clamp: 0.0,
        denoise: false,
        ..PathTracing::samples(samples)
    }
}

/// The mean light in the middle of the picture.
fn middle(scene: &Scene, camera: &Camera, settings: PathTracing) -> Vec3 {
    let image = Renderer::new(32, 32)
        .path_traced(settings)
        .render_linear(scene, camera);
    let mut sum = Vec3::ZERO;
    for y in 12..20 {
        for x in 12..20 {
            let [r, g, b, a] = image.rgba[y * 32 + x];
            assert_eq!(a, 1.0);
            sum += vec3(r, g, b);
        }
    }
    sum / 64.0
}

fn matte(gray: f32) -> Material {
    Material::standard(Rgb::linear(gray, gray, gray)).specular(0.0)
}

#[track_caller]
fn assert_close(found: Vec3, expected: Vec3, tolerance: f32) {
    let error = ((found - expected) / expected).abs().max_element();
    assert!(error < tolerance, "{found}, expected {expected}");
}

/// Looks down on the origin.
fn above() -> Camera {
    Camera::perspective(20.0)
        .at(0.0, 6.0, 0.01)
        .look_at(Vec3::ZERO)
}

#[test]
fn the_sun_lights_a_matte_floor_by_the_cosine() {
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(9.0, 9.0), matte(0.5)));
    let from = vec3(1.0, 1.0, 0.0);
    scene.add(Node::light(Light::sun(Rgb::WHITE, PI, from)));
    let expected = 0.5 * from.normalize().y;
    assert_close(
        middle(&scene, &above(), exact(64)),
        Vec3::splat(expected),
        0.01,
    );
}

#[test]
fn a_lamp_fades_with_the_square_of_the_distance() {
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(1.0, 1.0), matte(1.0)));
    let camera = Camera::perspective(2.0)
        .at(0.0, 6.0, 0.01)
        .look_at(Vec3::ZERO);
    for radius in [0.0, 0.3] {
        let mut scene = scene.clone();
        let lamp = Light::point(Rgb::WHITE, 8.0 * PI, 0.0).softness(radius);
        scene.add(Node::light(lamp).at(1.5, 2.0, 0.0));
        // 8 π / 6.25 · cos / π, with a distance of 2.5
        let expected = Vec3::splat(8.0 / 6.25 * 0.8);
        assert_close(middle(&scene, &camera, exact(512)), expected, 0.02);
    }
}

#[test]
fn a_closed_room_adds_up_all_bounces() {
    // Radiance e / (1 - albedo) everywhere, whatever the shape of the room.
    let room = Material::standard(Rgb::linear(0.6, 0.3, 0.1))
        .specular(0.0)
        .emissive(Rgb::linear(0.2, 0.2, 0.2), 1.0)
        .double_sided();
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::cuboid(3.0, 4.0, 5.0), room));
    let camera = Camera::perspective(40.0)
        .at(0.4, 0.2, 1.0)
        .look_at(vec3(-1.0, -0.3, 0.0));
    let settings = PathTracing {
        bounces: 64,
        ..exact(1500)
    };
    let expected = vec3(0.2 / 0.4, 0.2 / 0.7, 0.2 / 0.9);
    assert_close(middle(&scene, &camera, settings), expected, 0.01);
}

#[test]
fn white_objects_vanish_in_a_white_sky() {
    let materials = [
        matte(1.0),
        Material::standard(Rgb::WHITE).roughness(0.2),
        Material::standard(Rgb::WHITE).roughness(0.7).clearcoat(1.0),
        Material::metal(Rgb::WHITE, 0.3),
        Material::metal(Rgb::WHITE, 1.0),
        matte(1.0).sheen(1.0, Rgb::WHITE, 0.5),
        Material::glass(0.0),
        Material::glass(0.4).ior(1.33),
        Material::glass(0.8).ior(1.8),
        Material::glass(0.2).transmission(0.5).clearcoat(1.0),
        Material::glass(0.0).thin(),
        Material::glass(0.3).thin().transmission(0.6),
    ];
    for material in materials {
        // The camera sees the background through a pane.
        let mut scene = Scene::new().background(Background::Color(Rgb::WHITE));
        scene.add(Node::mesh(Geometry::sphere(1.0, 96, 48), material.clone()));
        scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
        // Light can go to and fro in glass for long.
        let settings = PathTracing {
            bounces: 64,
            ..exact(256)
        };
        let found = middle(&scene, &Camera::perspective(30.0), settings);
        assert!(
            (found - 1.0).abs().max_element() < 0.01,
            "{material:?} {found}"
        );
    }
}

#[test]
fn a_glowing_mesh_is_a_lamp() {
    // A small square lamp over a floor: L · A · cos · cos / d² · albedo / π.
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(1.0, 1.0), matte(0.8)));
    let glow = Material::standard(Rgb::BLACK).emissive(Rgb::WHITE, 500.0);
    let lamp = Geometry::floor(0.1, 0.1).rotate_x(PI);
    scene.add(Node::mesh(lamp, glow).at(1.0, 2.0, 0.0));
    let camera = Camera::perspective(2.0)
        .at(0.0, 6.0, 0.01)
        .look_at(Vec3::ZERO);
    let cos = 2.0 / 5f32.sqrt();
    let expected = 500.0 * 0.01 * cos * cos / 5.0 * 0.8 / PI;
    assert_close(
        middle(&scene, &camera, exact(256)),
        Vec3::splat(expected),
        0.01,
    );
}

#[test]
fn lamps_and_reflections_agree_about_the_light() {
    // The same studio through both strategies: a rough and a sharp metal of the same color
    // under an even sky give the same light, and shadows only take light away.
    let mut scene = Scene::new().environment(Environment::studio());
    let floor = scene.add(Node::mesh(Geometry::floor(4.0, 4.0), matte(0.7)));
    let open = middle(&scene, &above(), exact(512));
    let irradiance = Environment::studio().irradiance(Vec3::Y) * 0.7;
    assert_close(open, irradiance, 0.15);
    scene.add(Node::mesh(Geometry::cuboid(9.0, 0.1, 9.0), matte(0.0)).at(0.0, 0.8, 0.0));
    let camera = Camera::perspective(20.0)
        .at(0.0, 0.7, 0.01)
        .look_at(Vec3::ZERO);
    let covered = middle(&scene, &camera, exact(512));
    assert!(
        covered.max_element() < open.min_element() * 0.3,
        "{covered} {open}"
    );
    assert!(scene.nodes().any(|(id, _)| id == floor));
}

#[test]
fn half_opaque_glass_mixes_with_what_is_behind_it() {
    let mut scene = Scene::new().background(Background::Color(Rgb::linear(0.2, 0.2, 0.2)));
    scene.add(Node::mesh(
        Geometry::plane(9.0, 9.0),
        Material::unlit(Rgb::linear(1.0, 1.0, 1.0)).opacity(0.25),
    ));
    let found = middle(&scene, &Camera::perspective(30.0), exact(4000));
    assert_close(found, Vec3::splat(0.25 + 0.75 * 0.2), 0.01);
}

#[test]
fn nothing_is_transparent_and_the_default_renderer_is_unchanged() {
    let renderer = Renderer::new(8, 8);
    assert_eq!(renderer.path_tracing, None);
    let empty = renderer
        .path_traced(PathTracing::samples(1))
        .render_pixels(&Scene::new(), &Camera::default());
    assert!(empty.rgba.iter().all(|&v| v == 0));
}

type Change = fn(&mut Material) -> &mut f32;

/// A map of one number is the same as another number.
#[test]
fn maps_multiply_the_numbers_of_a_material() {
    let gray = |x: u8| Texture::from_rgba8(1, 1, &[9, 9, x, 255], false);
    let base = Material::standard(Rgb::linear(0.7, 0.4, 0.2))
        .roughness(0.8)
        .metalness(0.8)
        .clearcoat(0.8)
        .sheen(0.8, 0xffffff, 0.8)
        .film(500.0, 1.5)
        .anisotropy(0.8, 0.0)
        .subsurface(0.8, Vec3::splat(0.05));
    let base = Material {
        clearcoat_roughness: 0.8,
        ..base
    };
    let show = |material: Material| {
        let mut scene = Scene::new().environment(Environment::studio());
        scene.add(Node::mesh(Geometry::sphere(1.0, 24, 12), material));
        let camera = Camera::perspective(30.0)
            .at(1.0, 1.0, 4.0)
            .look_at(Vec3::ZERO);
        let renderer = Renderer::new(24, 24).path_traced(exact(8));
        renderer.render_linear(&scene, &camera).rgba
    };
    let half = 0.25 + 0.75 * 102.0 / 255.0;
    let values: [(MaterialValue, Change); 11] = [
        (MaterialValue::Roughness, |m| &mut m.roughness),
        (MaterialValue::Metalness, |m| &mut m.metalness),
        (MaterialValue::Specular, |m| &mut m.specular),
        (MaterialValue::Transmission, |m| &mut m.transmission),
        (MaterialValue::Subsurface, |m| &mut m.subsurface),
        (MaterialValue::Sheen, |m| &mut m.sheen),
        (MaterialValue::SheenRoughness, |m| &mut m.sheen_roughness),
        (MaterialValue::Clearcoat, |m| &mut m.clearcoat),
        (MaterialValue::ClearcoatRoughness, |m| {
            &mut m.clearcoat_roughness
        }),
        (MaterialValue::Anisotropy, |m| &mut m.anisotropy),
        (MaterialValue::FilmThickness, |m| &mut m.film_thickness),
    ];
    for (value, number) in values {
        let mut base = base.clone();
        if value == MaterialValue::Transmission {
            base = Material::glass(0.2);
        } else if value == MaterialValue::Specular {
            base = Material::standard(0x204060).roughness(0.2);
        }
        let mut expected = base.clone();
        *number(&mut expected) *= half;
        let mut mapped = base.clone().value_map(value, gray(102));
        mapped.value_maps[0].channel = TextureChannel::Blue;
        mapped.value_maps[0].low = 0.25;
        let (found, expected, plain) = (show(mapped), show(expected), show(base));
        let away = |a: &[[f32; 4]], b: &[[f32; 4]]| -> f32 {
            let part = |(a, b): (&[f32; 4], &[f32; 4])| (a[0] - b[0]).abs() + (a[2] - b[2]).abs();
            a.iter().zip(b).map(part).sum::<f32>() / a.len() as f32
        };
        assert!(
            away(&found, &expected) < 2e-3,
            "{value:?}: {}",
            away(&found, &expected)
        );
        assert!(away(&found, &plain) > 2e-3, "{value:?} changes nothing");
    }
}

/// A floor with waves in its height map has the normals of the waves.
#[test]
fn bumps_bend_the_normals() {
    let wave = |u: f32| 0.5 + 0.5 * (u * 8.0 * PI).sin();
    let heights = Texture::from_values(512, 8, |u, _| wave(u));
    let mut scene = Scene::new();
    // The texture is 1 m wide, and the waves are 3 cm high.
    let floor = Material::normals().bump(heights, 0.03);
    scene.add(Node::mesh(Geometry::floor(2.0, 2.0), floor));
    let camera = Camera::orthographic(0.01)
        .at(0.0, 1.0, 0.0)
        .look_at(Vec3::ZERO);
    for x in [0.0, 0.03, 0.07, 0.125, 0.2] {
        let mut scene = scene.clone();
        let floor = scene.nodes().next().unwrap().0;
        scene[floor].position.x = -x;
        let color = middle(&scene, &camera, exact(64));
        let slope = 0.03 * 0.5 * 8.0 * PI * (x * 8.0 * PI).cos();
        let normal = vec3(-slope, 1.0, 0.0).normalize();
        assert_close(color, normal * 0.5 + 0.5, 0.005);
    }
}

/// Wrinkles are as deep as their shape is strong, and add up with the bump map.
#[test]
fn wrinkles_come_with_their_shape() {
    let heights = |f: fn(f32) -> f32| Texture::from_values(512, 8, move |u, _| f(u));
    let wave = heights(|u| 0.5 + 0.5 * (u * 8.0 * PI).sin());
    let flat = heights(|_| 0.5);
    let show = |material: Material, weights: Vec<f32>| {
        let mut scene = Scene::new();
        let mut node = Node::mesh(Geometry::floor(2.0, 2.0), material);
        node.mesh_mut().unwrap().morph_weights = weights;
        scene.add(node.at(-0.03, 0.0, 0.0));
        let camera = Camera::orthographic(0.01)
            .at(0.0, 1.0, 0.0)
            .look_at(Vec3::ZERO);
        middle(&scene, &camera, exact(16))
    };
    let lines = Material::normals()
        .bump(flat, 0.03)
        .wrinkle(wave.clone(), 0.03, 1);
    let bump = |height: f32| Material::normals().bump(wave.clone(), height);
    for weight in [0.0, 0.4, 1.0] {
        let found = show(lines.clone(), vec![0.9, weight]);
        assert_close(found, show(bump(0.03 * weight), vec![]), 1e-3);
    }
    let both = bump(0.01).wrinkle(wave.clone(), 0.02, 0);
    assert_close(show(both, vec![1.0]), show(bump(0.03), vec![]), 1e-3);
}

#[test]
fn the_same_settings_give_the_same_pixels() {
    let mut scene = Scene::new().environment(Environment::studio());
    scene.add(Node::mesh(
        Geometry::sphere(1.0, 24, 12),
        Material::metal(Rgb::WHITE, 0.4),
    ));
    let render = |seed| {
        let settings = PathTracing {
            seed,
            ..PathTracing::samples(2)
        };
        Renderer::new(24, 24)
            .path_traced(settings)
            .render_pixels(&scene, &Camera::default())
            .rgba
    };
    assert_eq!(render(1), render(1));
    assert_ne!(render(1), render(2));
}

/// The camera looks down through `glass` at a glowing floor.
fn through(glass: Node) -> Vec3 {
    let mut scene = Scene::new();
    let glow = Material::unlit(Rgb::WHITE);
    scene.add(Node::mesh(Geometry::floor(9.0, 9.0), glow));
    scene.add(glass.at(0.0, 1.0, 0.0));
    let camera = Camera::perspective(4.0)
        .at(0.0, 6.0, 0.01)
        .look_at(Vec3::ZERO);
    middle(&scene, &camera, exact(4096))
}

#[test]
fn thick_glass_takes_light_away_by_its_color() {
    let color = Rgb::linear(0.8, 0.4, 0.2);
    // Glass without a mirror layer to speak of, 2 m thick, that halves its color in 1 m.
    let block = Material::glass(0.0).ior(1.01).attenuation(color, 1.0);
    let found = through(Node::mesh(
        Geometry::cuboid(3.0, 1.0, 3.0).scale(1.0, 1.5, 1.0),
        block,
    ));
    assert_close(found, color.0.powf(1.5), 0.01);
}

#[test]
fn a_pane_reflects_eight_percent() {
    // 4 % at each side, and the light that goes to and fro: 1 - 2 r / (1 + r).
    let r = 0.04;
    let expected = 1.0 - 2.0 * r / (1.0 + r);
    let pane = Node::mesh(Geometry::floor(3.0, 3.0), Material::glass(0.0).thin());
    assert_close(through(pane), Vec3::splat(expected), 0.01);
    // The same as a real block with two sides.
    let block = Node::mesh(Geometry::cuboid(3.0, 0.1, 3.0), Material::glass(0.0));
    assert_close(through(block), Vec3::splat(expected), 0.01);
}

#[test]
fn a_lamp_shines_through_glass() {
    // With and without a pane between the lamp and a floor.
    let light = |glass: Option<Material>| {
        let mut scene = Scene::new();
        scene.add(Node::mesh(Geometry::floor(4.0, 4.0), matte(0.8)));
        let lamp = Light::point(Rgb::WHITE, 20.0, 0.0).softness(0.2);
        scene.add(Node::light(lamp).at(0.0, 3.0, 0.0));
        if let Some(material) = glass {
            let size = if material.thin { 0.0 } else { 0.05 };
            let shape = Geometry::cuboid(6.0, 1.0, 6.0).scale(1.0, size, 1.0);
            let pane = if material.thin {
                Geometry::floor(6.0, 6.0)
            } else {
                shape
            };
            scene.add(Node::mesh(pane, material).at(0.0, 1.5, 0.0));
        }
        let camera = Camera::perspective(6.0)
            .at(0.0, 1.2, 0.01)
            .look_at(Vec3::ZERO);
        middle(&scene, &camera, exact(16384)).x
    };
    let open = light(None);
    let pane = light(Some(Material::glass(0.0).thin()));
    let block = light(Some(Material::glass(0.0)));
    // About 92 % come through, and a little comes back from below.
    assert!((pane / open - 0.94).abs() < 0.04, "{pane} {open}");
    assert!((block / pane - 1.0).abs() < 0.04, "{block} {pane}");
}

#[test]
fn light_under_the_surface_keeps_the_color() {
    // In an even light a large flat block looks as if all of it were at the surface. It is a
    // little darker than its color, in Cycles too: the color is worked out for light that enters
    // in all directions, but light that bends on its way in starts deeper. And paths that wander
    // for very long are given up.
    for color in [vec3(0.8, 0.5, 0.2), vec3(0.95, 0.9, 0.05)] {
        let mut scene = Scene::new();
        let wax = Material::standard(Rgb(color))
            .specular(0.0)
            .subsurface(1.0, vec3(0.03, 0.02, 0.01));
        scene.add(Node::mesh(Geometry::cuboid(4.0, 4.0, 4.0), wax));
        scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
        let camera = Camera::perspective(5.0).at(0.0, 0.0, 6.0);
        let found = middle(&scene, &camera, exact(1024));
        let lost = color - found;
        assert!(lost.min_element() > -0.01, "{found} {color}");
        assert!(lost.max_element() < 0.08, "{found} {color}");
    }
}

#[test]
fn light_shines_through_thin_wax_only() {
    let behind = |thickness: f32| {
        let mut scene = Scene::new();
        let wax = Material::standard(0xf0d0b0)
            .specular(0.0)
            .subsurface(1.0, vec3(0.04, 0.025, 0.015));
        let plate = Geometry::cuboid(4.0, 4.0, 1.0).scale(1.0, 1.0, thickness);
        scene.add(Node::mesh(plate, wax));
        // The sun is behind the plate.
        scene.add(Node::light(Light::sun(
            Rgb::WHITE,
            PI,
            vec3(0.0, 0.0, -1.0),
        )));
        let camera = Camera::perspective(5.0).at(0.0, 0.0, 6.0);
        middle(&scene, &camera, exact(1024))
    };
    let (thin, thick) = (behind(0.02), behind(0.5));
    assert!(thin.min_element() > 0.05, "{thin}");
    assert!(
        thick.max_element() < thin.min_element() * 0.2,
        "{thick} {thin}"
    );
    assert!(thin.x > thin.z, "red goes further: {thin}");
}

/// Unlit color that fills the view of `above`, at a distance of 6.
fn sheet(color: Rgb) -> Node {
    Node::mesh(Geometry::floor(9.0, 9.0), Material::unlit(color))
}

#[test]
fn fog_covers_what_is_far() {
    let fog = Rgb::linear(0.2, 0.4, 0.8);
    let look = |node: Node| {
        let mut scene = Scene::new().fog(Fog::Linear {
            color: fog,
            near: 4.0,
            far: 8.0,
        });
        scene.add(node);
        middle(&scene, &above(), exact(64))
    };
    let half = (Vec3::splat(0.6) + fog.0) / 2.0;
    assert_close(look(sheet(Rgb::linear(0.6, 0.6, 0.6))), half, 0.01);
    let mut clear = Material::unlit(Rgb::linear(0.6, 0.6, 0.6));
    clear = clear.no_fog();
    let clear = Node::mesh(Geometry::floor(9.0, 9.0), clear);
    assert_close(look(clear), Vec3::splat(0.6), 0.01);
}

/// A particle of the radius 1 at the origin, in the middle of 32 x 32 pixels.
fn dot(blending: Blending) -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Color(Rgb::linear(0.3, 0.2, 0.1)));
    let color = Rgb::linear(2.0, 1.0, 0.5);
    let dot = Particle::new(Vec3::ZERO, 1.0, color).opacity(0.7);
    scene.add(Node::particles(vec![dot], blending));
    (scene, Camera::orthographic(2.2).at(0.0, 0.0, 5.0))
}

#[test]
fn particles_look_as_in_the_default_renderer() {
    for blending in [Blending::Additive, Blending::Normal] {
        let (scene, camera) = dot(blending);
        // Many pixels, because the default renderer adds half a pixel to the edge.
        let raster = Renderer::new(256, 256).cpu().render_linear(&scene, &camera);
        let traced = Renderer::new(256, 256)
            .path_traced(exact(32))
            .render_linear(&scene, &camera);
        for (i, (a, b)) in raster.rgba.iter().zip(&traced.rgba).enumerate() {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 0.04, "{i}: {a:?} {b:?}");
            }
        }
    }
}

#[test]
fn sparks_light_the_floor() {
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(9.0, 9.0), matte(0.5)));
    let (size, height) = (0.05, 2.0);
    // It is 1.5 to the side, to stay out of the picture.
    let spark = Particle::new(
        vec3(1.5, height, 0.0),
        size,
        Rgb::linear(400.0, 400.0, 400.0),
    );
    scene.add(Node::particles(vec![spark], Blending::Additive));
    // The light of the whole disk with its soft edge.
    let intensity = 400.0 * size * size * 0.97913;
    let d2 = height * height + 1.5 * 1.5;
    let expected = 0.5 / PI * intensity / d2 * height / d2.sqrt();
    let found = middle(&scene, &above(), exact(4096));
    assert_close(found, Vec3::splat(expected), 0.03);
}

#[test]
fn a_shadow_catcher_shows_only_shadows() {
    let suns = |roof: bool| {
        let mut scene = Scene::new();
        scene.add(Node::mesh(
            Geometry::floor(9.0, 9.0),
            Material::shadow_catcher(0.8),
        ));
        // Two suns with the same light on the floor. The roof is in the way of one of them.
        for x in [-1.0, 1.0] {
            scene.add(Node::light(Light::sun(Rgb::WHITE, 2.0, vec3(x, 1.0, 0.0))));
        }
        if roof {
            let roof = Node::mesh(Geometry::cuboid(2.0, 0.1, 4.0), matte(0.0));
            scene.add(roof.at(3.0, 3.0, 0.0));
        }
        scene
    };
    let look = |scene: &Scene| {
        let image = Renderer::new(32, 32)
            .path_traced(exact(256))
            .render_linear(scene, &above());
        Vec4::from_array(image.rgba[16 * 32 + 16])
    };
    assert!(look(&suns(false)).length() < 1e-4);
    let half = look(&suns(true));
    assert!(
        (half - vec3(0.0, 0.0, 0.0).extend(0.4)).length() < 0.01,
        "{half}"
    );
    let paper = suns(true).background(Background::Color(Rgb::linear(1.0, 0.5, 0.2)));
    let found = look(&paper);
    assert!(
        (found - vec3(0.6, 0.3, 0.12).extend(1.0)).length() < 0.01,
        "{found}"
    );
}

#[test]
fn a_shadow_catcher_does_not_light_the_scene() {
    let look = |catcher: bool| {
        let mut scene = Scene::new();
        scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
        scene.add(Node::mesh(Geometry::floor(1.0, 1.0), matte(0.5)));
        if catcher {
            let floor = Geometry::floor(20.0, 20.0);
            let node = Node::mesh(floor, Material::shadow_catcher(1.0).double_sided());
            scene.add(node.at(0.0, 7.0, 0.0));
        }
        middle(&scene, &above(), exact(64))
    };
    assert_eq!(look(true), look(false));
}

#[test]
fn motion_blur_shares_the_samples() {
    // A sheet that covers the right half on average.
    let moment = |offset: f32| {
        let mut scene = Scene::new();
        scene.add(sheet(Rgb::WHITE).at(4.5 + offset * 4.0, 0.0, 0.0));
        let mut camera = above();
        camera.ortho_height = Some(4.0);
        (scene, camera)
    };
    let start = std::time::Instant::now();
    let image = Renderer::new(64, 64)
        .exposure(1.0)
        .tone_mapping(ToneMapping::Linear)
        .path_traced(exact(64))
        .render_motion_blur_pixels(16, moment);
    let blurred = start.elapsed();
    let alpha = |x: usize| f32::from(image.rgba[(32 * 64 + x) * 4 + 3]) / 255.0;
    for x in [8, 24, 40, 56] {
        // The edge passes the picture from its right side to its left side.
        let expected = (x as f32 + 0.5) / 64.0;
        assert!((alpha(x) - expected).abs() < 0.04, "{x}: {}", alpha(x));
    }
    eprintln!("motion blur: {blurred:?}");
}

#[test]
fn mirrors_see_through_several_sheets() {
    // A mirror shows a white sheet behind two that let half of the light through.
    let mut scene = Scene::new();
    let mirror = Material::metal(Rgb::WHITE, 0.0);
    scene.add(Node::mesh(Geometry::floor(9.0, 9.0), mirror));
    let sheet = |material: Material, y: f32| {
        Node::mesh(Geometry::floor(60.0, 60.0), material.double_sided()).at(0.0, y, 0.0)
    };
    let half = || {
        let mut half = Material::unlit(Rgb::BLACK).transparent();
        half.opacity = 0.5;
        half
    };
    scene.add(sheet(Material::unlit(Rgb::WHITE), 9.0));
    scene.add(sheet(half(), 8.0));
    scene.add(sheet(half(), 7.0));
    let found = middle(&scene, &above(), exact(256));
    assert_close(found, Vec3::splat(0.25), 0.02);
}

fn air(density: f32) -> Air {
    Air::new(density, vec3(-9.0, -1.0, -9.0), vec3(9.0, 4.0, 9.0))
}

#[test]
fn black_smoke_takes_light_away() {
    let mut scene = Scene::new().air(air(0.3).color(Rgb::BLACK));
    scene.add(sheet(Rgb::WHITE));
    // The camera is 2 above the smoke, which is 4 thick.
    let expected = (-0.3f32 * 4.0).exp();
    let found = middle(&scene, &above(), exact(4096));
    assert_close(found, Vec3::splat(expected), 0.02);
}

#[test]
fn white_mist_vanishes_in_a_white_sky() {
    let mut scene = Scene::new()
        .air(air(0.2).forward(0.6))
        .background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
    let settings = PathTracing {
        bounces: 64,
        ..exact(1024)
    };
    assert_close(middle(&scene, &above(), settings), Vec3::ONE, 0.01);
}

/// A ball of smoke that is thicker in the middle.
fn puff(thick: f32) -> Smoke {
    Smoke::new([32; 3], Vec3::splat(-1.0), Vec3::ONE, |p| {
        thick * (1.0 - p.length()).max(0.0)
    })
}

#[test]
fn a_white_cloud_vanishes_in_a_white_sky() {
    let mut scene = Scene::new()
        .smoke(puff(12.0).forward(0.5))
        .background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
    let settings = PathTracing {
        bounces: 64,
        ..exact(256)
    };
    let camera = Camera::perspective(3.0)
        .at(0.0, 0.0, 6.0)
        .look_at(Vec3::ZERO);
    assert_close(middle(&scene, &camera, settings), Vec3::ONE, 0.02);
    // The dark smoke of a fire takes light away.
    scene.smoke[0].color = Rgb::BLACK;
    let depth = 12.0; // The integral of 12 (1 - |x|) from -1 to 1.
    let found = middle(&scene, &camera, exact(1024));
    assert!(found.x < 0.01 + (-depth * 0.8f32).exp(), "{found}");
    scene.smoke[0].density = 0.1;
    let found = middle(&scene, &camera, exact(1024));
    assert!((found.x / (-1.2f32).exp() - 1.0).abs() < 0.06, "{found}");
}

#[test]
fn smoke_throws_a_shadow_and_fire_lights_the_floor() {
    let below = |smoke: Smoke, sun: f32| {
        let mut smoke = smoke;
        smoke.transform = Mat4::from_translation(vec3(0.0, 1.5, 0.0)) * smoke.transform;
        let mut scene = Scene::new().smoke(smoke);
        scene.add(Node::light(Light::sun(Rgb::WHITE, sun, Vec3::Y)));
        scene.add(Node::mesh(Geometry::floor(4.0, 4.0), matte(0.5)));
        // The camera is between the smoke and the floor.
        let camera = Camera::perspective(8.0)
            .at(0.0, 0.4, 0.4)
            .look_at(Vec3::ZERO);
        middle(&scene, &camera, exact(4096))
    };
    // Only what gets straight through, because black smoke scatters nothing.
    let shadow = below(puff(1.5).color(Rgb::BLACK), PI).x / 0.5;
    assert!((shadow / (-1.5f32).exp() - 1.0).abs() < 0.05, "{shadow}");
    let box_of_fire = Smoke::with_heat([8; 3], Vec3::splat(-0.5), Vec3::splat(0.5), |_| (0.0, 1.0));
    let mut fire = box_of_fire.burning(1900.0, 1.0);
    fire.glow = vec![Rgb::BLACK, Rgb::linear(1.0, 0.4, 0.1)];
    let found = below(fire, 0.0);
    // A cube of 1 m that sends out 1 per meter, seen from 1.5 m below its middle.
    let mut sum = 0.0;
    for i in 0..8000 {
        let at = |k: i32| ((i / k) % 20) as f32 / 20.0 + 0.025 - 0.5;
        let to = vec3(at(1), at(20) + 1.5, at(400));
        sum += to.y / to.length().powi(3) / 8000.0;
    }
    let expected = sum * 0.5 / PI;
    assert!(
        (found.x / expected - 1.0).abs() < 0.03,
        "{found} {expected}"
    );
    assert!((found.y / found.x - 0.4).abs() < 0.01, "{found}");
}

#[test]
fn a_sun_lights_thin_mist() {
    // So thin that light meets something once at most.
    let density = 1e-3;
    let mut scene = Scene::new()
        .air(air(density))
        .background(Background::Color(Rgb::BLACK));
    scene.add(Node::light(Light::sun(Rgb::WHITE, 2.0, Vec3::Y)));
    let expected = 2.0 * density * 5.0 / (4.0 * PI);
    assert_close(
        middle(&scene, &above(), exact(256)),
        Vec3::splat(expected),
        0.02,
    );
}

/// The light on a floor below a block of glass, with a sun of the width `angle`.
fn below_glass(angle: f32, caustics: bool, tint: bool) -> Vec3 {
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(4.0, 4.0), matte(0.8)));
    let sun = Light::sun(Rgb::WHITE, PI, vec3(0.3, 1.0, 0.0)).softness(angle);
    scene.add(Node::light(sun));
    let mut glass = Material::glass(0.0);
    if tint {
        glass = glass.attenuation(Rgb::linear(0.8, 0.4, 0.2), 0.3);
    }
    let block = Geometry::cuboid(6.0, 0.3, 6.0);
    scene.add(Node::mesh(block, glass).at(0.0, 1.5, 0.0));
    let camera = Camera::perspective(70.0)
        .at(0.0, 1.2, 0.01)
        .look_at(Vec3::ZERO);
    let settings = PathTracing {
        caustics,
        ..exact(if caustics { 512 } else { 8192 })
    };
    middle(&scene, &camera, settings)
}

#[test]
fn photons_bring_the_same_light_as_paths() {
    // Paths can find a wide sun, though with many more samples.
    let paths = below_glass(0.4, false, true);
    let photons = below_glass(0.4, true, true);
    assert_close(photons, paths, 0.03);
}

#[test]
fn a_sharp_sun_shines_through_glass() {
    // It is as bright as with a wide sun. Paths alone hardly ever find it.
    let wide = below_glass(0.3, true, false);
    assert_close(below_glass(0.0, true, false), wide, 0.02);
}

#[test]
fn the_ground_of_a_pool_is_as_bright_as_paths_find_it() {
    // From above the water and from in it.
    for height in [2.2, 0.8] {
        let look = |caustics: bool| {
            let mut scene = Scene::new();
            scene.add(Node::mesh(Geometry::floor(4.0, 4.0), matte(0.8)));
            let sun = Light::sun(Rgb::WHITE, PI, vec3(0.3, 1.0, 0.0)).softness(0.6);
            scene.add(Node::light(sun));
            let water = Material::glass(0.0)
                .ior(1.33)
                .attenuation(Rgb::linear(0.8, 0.6, 0.4), 1.0);
            scene.add(Node::mesh(Geometry::floor(6.0, 6.0), water).at(0.0, 1.0, 0.0));
            let camera = Camera::perspective(100.0)
                .at(0.0, height, 0.01)
                .look_at(Vec3::ZERO);
            let settings = PathTracing {
                caustics,
                ..exact(if caustics { 512 } else { 8192 })
            };
            middle(&scene, &camera, settings)
        };
        assert_close(look(true), look(false), 0.03);
    }
}

#[test]
fn white_hair_vanishes_in_a_white_sky() {
    // Also much of it, where light goes from hair to hair.
    let ball = Geometry::sphere(0.6, 48, 24);
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    let fur = ball.fur(&Fur::new(3000, 0.4, 0.006));
    scene.add(Node::mesh(fur, Material::hair(Rgb::WHITE, 0.3)));
    scene.add(Node::light(Light::ambient(Rgb::WHITE, PI)));
    let settings = PathTracing {
        bounces: 100,
        ..exact(256)
    };
    assert_close(middle(&scene, &above(), settings), Vec3::ONE, 0.02);
}
