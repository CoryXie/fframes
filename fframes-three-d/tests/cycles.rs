//! Compares the path tracer with Blender Cycles. The reference values are in
//! `tests/reference`, so the comparison needs no Blender. `tests/reference/cycles.py` says
//! how to make them again.
#![allow(clippy::unreadable_literal)]

use std::f32::consts::{PI, TAU};
use std::fmt::Write;

use fframes_three_d::*;

#[allow(dead_code)]
mod common;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 144;

fn gray(value: f32) -> Rgb {
    Rgb::linear(value, value, value)
}

/// A room with a lamp in the ceiling: light that bounces, and colors that spill.
fn room() -> (Scene, Camera) {
    let mut scene = Scene::new();
    let matte = |color: Rgb| Material::standard(color).specular(0.0);
    let mut wall = |at: Vec3, size: Vec3, color: Rgb| {
        let geometry = Geometry::cuboid(size.x, size.y, size.z);
        scene.add(Node::mesh(geometry, matte(color)).with_position(at));
    };
    let white = gray(0.73);
    wall(vec3(0.0, -0.05, 0.0), vec3(3.4, 0.1, 2.2), white);
    wall(vec3(0.0, 2.05, 0.0), vec3(3.4, 0.1, 2.2), white);
    wall(vec3(0.0, 1.0, -1.05), vec3(3.4, 2.2, 0.1), white);
    wall(
        vec3(-1.65, 1.0, 0.0),
        vec3(0.1, 2.2, 2.2),
        Rgb::linear(0.65, 0.05, 0.05),
    );
    wall(
        vec3(1.65, 1.0, 0.0),
        vec3(0.1, 2.2, 2.2),
        Rgb::linear(0.12, 0.45, 0.15),
    );
    let lamp = Material::standard(gray(0.0))
        .specular(0.0)
        .emissive(Rgb::linear(1.0, 0.85, 0.6), 12.0);
    scene.add(Node::mesh(Geometry::cuboid(0.9, 0.02, 0.5), lamp).at(0.0, 1.985, 0.0));
    scene.add(
        Node::mesh(
            Geometry::sphere(0.42, 64, 32),
            Material::metal(Rgb::linear(0.95, 0.7, 0.35), 0.2),
        )
        .at(-0.75, 0.42, -0.2),
    );
    scene.add(
        Node::mesh(
            Geometry::sphere(0.35, 64, 32),
            Material::standard(Rgb::linear(0.1, 0.25, 0.7)).roughness(0.25),
        )
        .at(0.75, 0.35, 0.25),
    );
    scene.add(
        Node::mesh(Geometry::cuboid(0.5, 0.9, 0.5), matte(white))
            .at(0.15, 0.45, -0.5)
            .rotate_y(0.4),
    );
    let camera = Camera::perspective(40.0)
        .at(0.0, 1.0, 3.6)
        .look_at(vec3(0.0, 0.95, 0.0));
    (scene, camera)
}

/// Products in the studio: sharp and wide reflections of softboxes.
fn studio() -> (Scene, Camera) {
    let mut scene = Scene::new()
        .environment(Environment::studio().intensity(1.5))
        .background(Background::Environment { blur: 0.0 });
    let materials = [
        Material::metal(gray(0.9), 0.1),
        Material::metal(Rgb::linear(0.9, 0.5, 0.25), 0.45),
        Material::standard(Rgb::linear(0.6, 0.04, 0.03))
            .roughness(0.5)
            .clearcoat(1.0),
        Material::standard(gray(0.8)).roughness(0.9),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let x = (i as f32 - 1.5) * 1.05;
        scene.add(Node::mesh(Geometry::sphere(0.48, 64, 32), material).at(x, 0.48, 0.0));
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.35)).roughness(0.4),
    ));
    let camera = Camera::perspective(28.0)
        .at(0.6, 1.3, 5.2)
        .look_at(vec3(0.0, 0.4, 0.0));
    (scene, camera)
}

/// Outside in the sun.
fn sunlight() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(
        Rgb::linear(0.35, 0.5, 0.8),
        PI * 0.6,
    )));
    let sun = Light::sun(Rgb::linear(1.0, 0.92, 0.8), 6.0, vec3(2.0, 2.5, 1.5));
    scene.add(Node::light(sun.softness(3f32.to_radians())));
    scene.add(Node::mesh(
        Geometry::cuboid(20.0, 0.02, 20.0).translate(0.0, -0.01, 0.0),
        Material::standard(Rgb::linear(0.45, 0.4, 0.3)).specular(0.0),
    ));
    scene.add(
        Node::mesh(
            Geometry::torus(0.5, 0.2, 32, 64),
            Material::standard(Rgb::linear(0.8, 0.2, 0.05)).roughness(0.35),
        )
        .at(-0.9, 0.7, 0.0)
        .rotate_y(0.5),
    );
    scene.add(
        Node::mesh(
            Geometry::cylinder(0.4, 0.4, 1.4, 48),
            Material::metal(Rgb::linear(0.6, 0.65, 0.7), 0.35),
        )
        .at(0.6, 0.7, -0.3),
    );
    let camera = Camera::perspective(34.0)
        .at(0.0, 1.8, 5.0)
        .look_at(vec3(0.0, 0.6, 0.0));
    (scene, camera)
}

/// Two bulbs over a row of materials from smooth to rough.
fn bulbs() -> (Scene, Camera) {
    let mut scene = Scene::new();
    let warm = Light::point(Rgb::linear(1.0, 0.75, 0.5), 5.0, 0.0).softness(0.12);
    let cold = Light::point(Rgb::linear(0.5, 0.7, 1.0), 4.0, 0.0).softness(0.05);
    scene.add(Node::light(warm).at(-1.4, 1.9, 1.0));
    scene.add(Node::light(cold).at(1.6, 1.5, 0.8));
    for i in 0..5 {
        let roughness = 0.2 + 0.2 * i as f32;
        let x = (i as f32 - 2.0) * 0.8;
        for (z, y, material) in [
            (0.35, 0.3, Material::standard(gray(0.5))),
            (-0.5, 0.3, Material::metal(gray(0.8), 0.0)),
        ] {
            let ball = Geometry::sphere(0.3, 48, 24);
            scene.add(Node::mesh(ball, material.roughness(roughness)).at(x, y, z));
        }
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.5)).specular(0.0),
    ));
    let camera = Camera::perspective(32.0)
        .at(0.0, 2.2, 5.0)
        .look_at(vec3(0.0, 0.25, 0.0));
    (scene, camera)
}

/// Clear, frosted and colored glass over tiles, with a bright spot behind each ball.
fn glass() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(
        Rgb::linear(0.9, 0.95, 1.0),
        PI * 0.35,
    )));
    let lamp = Material::standard(gray(0.0))
        .specular(0.0)
        .emissive(Rgb::linear(1.0, 0.9, 0.75), 9.0);
    scene.add(Node::mesh(Geometry::cuboid(1.6, 0.02, 1.6), lamp).at(-1.2, 3.2, 0.6));
    for x in -5..5 {
        for z in -5..5 {
            let color = if (x + z) % 2 == 0 {
                Rgb::linear(0.6, 0.55, 0.5)
            } else {
                Rgb::linear(0.08, 0.12, 0.2)
            };
            scene.add(
                Node::mesh(
                    Geometry::cuboid(0.6, 0.02, 0.6),
                    Material::standard(color).specular(0.0),
                )
                .at(x as f32 * 0.6 + 0.3, -0.01, z as f32 * 0.6 + 0.3),
            );
        }
    }
    let materials = [
        Material::glass(0.0),
        Material::glass(0.35).ior(1.45),
        Material::glass(0.0)
            .ior(1.33)
            .attenuation(Rgb::linear(0.1, 0.6, 0.35), 0.5),
        Material::glass(0.15).color(Rgb::linear(0.9, 0.5, 0.2)),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let x = (i as f32 - 1.5) * 1.0;
        let ball = Geometry::sphere(0.45, 128, 64);
        scene.add(Node::mesh(ball, material).at(x, 0.46, 0.0));
    }
    let camera = Camera::perspective(30.0)
        .at(0.3, 1.9, 4.6)
        .look_at(vec3(0.0, 0.3, 0.0));
    (scene, camera)
}

/// Skin, wax and marble next to a lamp, one of them lit from behind.
fn skin() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.08)));
    let lamp = Material::standard(gray(0.0))
        .specular(0.0)
        .emissive(gray(1.0), 14.0);
    let panel = Geometry::cuboid(1.2, 1.2, 0.02);
    scene.add(Node::mesh(panel.clone(), lamp.clone()).at(-0.2, 1.0, -1.8));
    scene.add(
        Node::mesh(panel, lamp)
            .at(-2.2, 1.6, 1.4)
            .rotate_y(PI * 0.35),
    );
    let materials = [
        Material::skin(Rgb::linear(0.7, 0.35, 0.22), 12.0),
        Material::standard(Rgb::linear(0.85, 0.75, 0.5))
            .specular(0.0)
            .subsurface(1.0, vec3(0.15, 0.1, 0.05)),
        Material::standard(gray(0.8))
            .roughness(0.2)
            .subsurface(0.7, vec3(0.02, 0.02, 0.02)),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let x = (i as f32 - 1.0) * 1.05;
        let ball = Geometry::sphere(0.45, 128, 64);
        scene.add(Node::mesh(ball, material).at(x, 0.46, 0.0));
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.3)).specular(0.0),
    ));
    let camera = Camera::perspective(28.0)
        .at(0.0, 1.2, 4.6)
        .look_at(vec3(0.0, 0.42, 0.0));
    (scene, camera)
}

/// Cloth with short and long fibers.
fn cloth() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.15)));
    let sun = Light::sun(gray(1.0), 3.0, vec3(-1.0, 1.2, -0.6));
    scene.add(Node::light(sun.softness(0.2)));
    let materials = [
        Material::cloth(Rgb::linear(0.02, 0.03, 0.15), 1.0).sheen(1.0, gray(1.0), 0.3),
        Material::cloth(Rgb::linear(0.4, 0.03, 0.05), 0.8),
        Material::cloth(Rgb::linear(0.3, 0.3, 0.3), 1.0).sheen(
            1.0,
            Rgb::linear(1.0, 0.7, 0.4),
            0.8,
        ),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let x = (i as f32 - 1.0) * 1.05;
        let ring = Geometry::torus(0.32, 0.16, 64, 128);
        scene.add(Node::mesh(ring, material).at(x, 0.5, 0.0).rotate_x(-0.5));
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.3)).specular(0.0),
    ));
    let camera = Camera::perspective(28.0)
        .at(0.0, 1.2, 4.6)
        .look_at(vec3(0.0, 0.45, 0.0));
    (scene, camera)
}

/// Balls near and far from what is sharp, and one that moves while the shutter is open.
fn lens() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.3)));
    let sun = Light::sun(gray(1.0), 3.0, vec3(-0.6, 1.0, 0.8));
    scene.add(Node::light(sun.softness(0.1)));
    let matte = |r, g, b| Material::standard(Rgb::linear(r, g, b)).specular(0.0);
    let ball = || Geometry::sphere(0.35, 128, 64);
    for (x, z, material) in [
        (-0.9, 1.6, matte(0.7, 0.2, 0.1)),
        (-0.35, 0.0, Material::metal(gray(0.8), 0.25)),
        (0.9, -2.5, matte(0.15, 0.3, 0.7)),
        (-1.6, -4.5, matte(0.7, 0.7, 0.1)),
    ] {
        scene.add(Node::mesh(ball(), material).at(x, 0.35, z));
    }
    let mover = Node::mesh(ball(), matte(0.2, 0.6, 0.25)).at(0.75, 0.6, 0.3);
    scene.add(mover.named("mover"));
    for x in -4..4 {
        for z in -8..4 {
            let color = if (x + z) % 2 == 0 { 0.6 } else { 0.1 };
            let tile = Geometry::cuboid(0.8, 0.02, 0.8);
            let tile = Node::mesh(tile, matte(color, color, color));
            scene.add(tile.at(x as f32 * 0.8 + 0.4, -0.01, z as f32 * 0.8 + 0.4));
        }
    }
    let camera = Camera::perspective(32.0)
        .at(0.2, 1.2, 4.6)
        .look_at(vec3(0.0, 0.3, 0.0))
        .focus(4.6, 40.0);
    (scene, camera)
}
/// How far the node with the name `mover` goes while the shutter is open.
const MOTION: Vec3 = vec3(0.6, 0.25, 0.0);

/// Glowing particles that light a floor and show in a mirror.
fn sparks() -> (Scene, Camera) {
    let mut scene = Scene::new();
    let floor = Material::standard(gray(0.6)).specular(0.0);
    let floor = Node::mesh(Geometry::cuboid(8.0, 0.02, 8.0), floor);
    scene.add(floor.at(0.0, -0.01, 0.0));
    let mirror = Node::mesh(
        Geometry::sphere(0.5, 128, 64),
        Material::metal(gray(0.9), 0.1),
    );
    scene.add(mirror.at(0.0, 0.5, 0.0));
    let items = (0..24)
        .map(|i| {
            let i = i as f32;
            let (sin, cos) = (i * 2.4).sin_cos();
            let far = 0.8 + 0.05 * i;
            let at = vec3(cos * far, 0.35 + 0.05 * ((i * 7.0) % 24.0), sin * far);
            let warm = (i * 5.0) % 24.0 / 24.0;
            let color = Rgb::linear(3.0, 1.0 + warm, 0.3 + 2.0 * warm);
            Particle::new(at, 0.08 + 0.004 * i, color)
        })
        .collect();
    scene.add(Node::particles(items, Blending::Additive));
    let camera = Camera::perspective(32.0)
        .at(0.0, 1.6, 4.6)
        .look_at(vec3(0.0, 0.5, 0.0));
    (scene, camera)
}

/// Dark things on white paper that is not there. Light that they reflect would confuse the
/// comparison: Cycles puts it on the paper too.
fn catcher() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Color(gray(1.0)));
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.4)));
    let sun = Light::sun(gray(1.0), 2.0, vec3(-0.8, 1.0, 0.3));
    scene.add(Node::light(sun.softness(0.15)));
    scene.add(Node::light(Light::point(gray(1.0), 1.5, 0.0).softness(0.1)).at(1.2, 1.5, 0.8));
    let paper = Node::mesh(Geometry::floor(12.0, 12.0), Material::shadow_catcher(1.0));
    scene.add(paper);
    let black = || Material::standard(gray(0.0)).specular(0.0);
    let box_ = Geometry::cuboid(0.6, 0.8, 0.6);
    scene.add(Node::mesh(box_, black()).at(-0.6, 0.4, 0.0).rotate_y(0.5));
    let ring = Geometry::torus(0.35, 0.1, 64, 128);
    scene.add(Node::mesh(ring, black()).at(0.6, 0.7, 0.0).rotate_x(0.6));
    let camera = Camera::perspective(32.0)
        .at(0.0, 1.9, 4.4)
        .look_at(vec3(0.0, 0.3, 0.0));
    (scene, camera)
}

/// Dusty air with a beam through a hole, a lamp in it, and shadows in both.
fn beams() -> (Scene, Camera) {
    // It goes into the floor a little, because Cycles loses light where two surfaces are at the
    // same place.
    let dust = Air::new(0.12, vec3(-3.0, -0.05, -3.0), vec3(3.0, 3.0, 2.0));
    let mut scene = Scene::new().air(dust.color(gray(0.9)).forward(0.4));
    let matte = |v: f32| Material::standard(gray(v)).specular(0.0);
    let mut block = |at: Vec3, size: Vec3, v: f32| {
        let block = Geometry::cuboid(size.x, size.y, size.z);
        scene.add(Node::mesh(block, matte(v)).with_position(at));
    };
    block(vec3(0.0, -0.05, 0.0), vec3(8.0, 0.1, 8.0), 0.4);
    block(vec3(0.0, 1.5, -3.1), vec3(8.0, 3.2, 0.1), 0.4);
    // A roof with a hole for the sun.
    block(vec3(-2.3, 3.1, 0.0), vec3(3.0, 0.1, 8.0), 0.4);
    block(vec3(2.2, 3.1, 0.0), vec3(4.0, 0.1, 8.0), 0.4);
    block(vec3(-0.3, 3.1, -2.6), vec3(1.0, 0.1, 3.0), 0.4);
    block(vec3(-0.3, 3.1, 2.4), vec3(1.0, 0.1, 5.0), 0.4);
    block(vec3(1.3, 0.5, -0.5), vec3(0.5, 1.0, 0.5), 0.6);
    let sun = Light::sun(Rgb::linear(1.0, 0.9, 0.75), 12.0, vec3(0.35, 1.0, -0.1));
    scene.add(Node::light(sun.softness(0.03)));
    let bulb = Light::point(Rgb::linear(0.4, 0.6, 1.0), 2.0, 0.0);
    scene.add(Node::light(bulb.softness(0.08)).at(1.9, 1.5, -1.2));
    let camera = Camera::perspective(40.0)
        .at(0.0, 1.4, 5.5)
        .look_at(vec3(0.0, 1.3, 0.0));
    (scene, camera)
}

/// Water in a pool with light patterns on the ground, and a glass ball beside it. The sun is
/// large, because Cycles only finds it by chance.
fn water() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.2)));
    let sun = Light::sun(gray(1.0), 3.0, vec3(0.5, 1.0, 0.3));
    scene.add(Node::light(sun.softness(0.16)));
    let matte = |v: f32| Material::standard(gray(v)).specular(0.0);
    let mut block = |at: Vec3, size: Vec3, v: f32| {
        let block = Geometry::cuboid(size.x, size.y, size.z);
        scene.add(Node::mesh(block, matte(v)).with_position(at));
    };
    block(vec3(0.0, -0.05, 0.0), vec3(6.0, 0.1, 6.0), 0.6);
    // The walls of the pool stand above the water, which goes into them.
    block(vec3(-1.95, 0.3, 0.0), vec3(0.1, 0.6, 2.2), 0.5);
    block(vec3(0.55, 0.3, 0.0), vec3(0.1, 0.6, 2.2), 0.5);
    block(vec3(-0.7, 0.3, -1.15), vec3(2.6, 0.6, 0.1), 0.5);
    block(vec3(-0.7, 0.3, 1.15), vec3(2.6, 0.6, 0.1), 0.5);
    let waves = Waves {
        length: 0.9,
        ..Waves::ripples(0.012)
    };
    let surface = Geometry::water(2.45, 2.25, 160, &waves, 1.0);
    let material = Material::glass(0.0)
        .ior(1.33)
        .attenuation(Rgb::linear(0.3, 0.75, 0.8), 1.0);
    scene.add(Node::mesh(surface, material).at(-0.7, 0.45, 0.0));
    let ball = Geometry::sphere(0.35, 128, 64);
    scene.add(Node::mesh(ball, Material::glass(0.0)).at(1.3, 0.5, 0.3));
    let camera = Camera::perspective(34.0)
        .at(0.0, 3.2, 3.6)
        .look_at(vec3(0.0, 0.1, 0.0));
    (scene, camera)
}

/// A ball with long fur, in the sun and in front of a pale ground.
fn fur() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.25)));
    let sun = Light::sun(gray(1.0), 3.0, vec3(-0.7, 1.0, 0.5));
    scene.add(Node::light(sun.softness(0.1)));
    let ground = Material::standard(gray(0.5)).specular(0.0);
    let ground = Node::mesh(Geometry::cuboid(8.0, 0.02, 8.0), ground);
    scene.add(ground.at(0.0, -0.01, 0.0));
    let skin = Material::standard(gray(0.05)).specular(0.0);
    scene.add(Node::mesh(Geometry::sphere(BALL, 64, 32), skin).at(0.0, 0.75, 0.0));
    let hair = Material::hair(Rgb::linear(0.55, 0.28, 0.12), 0.3);
    let hairs = Geometry::strands(&hairs());
    scene.add(Node::mesh(hairs, hair).named("fur").at(0.0, 0.75, 0.0));
    let camera = Camera::perspective(26.0)
        .at(0.0, 1.3, 4.2)
        .look_at(vec3(0.0, 0.7, 0.0));
    (scene, camera)
}
const BALL: f32 = 0.45;
fn hairs() -> Vec<Strand> {
    let fur = Fur {
        segments: 10,
        ..Fur::new(9000, 0.3, 0.003)
    };
    Geometry::sphere(BALL, 64, 32).fur_strands(&fur)
}

/// Brushed metal: a pan, a can and a ball, with marks in different directions.
fn brushed() -> (Scene, Camera) {
    let mut scene = Scene::new()
        .environment(Environment::studio().intensity(1.5))
        .background(Background::Environment { blur: 0.0 });
    let items = [
        (
            Geometry::cylinder(0.42, 0.42, 0.9, 96),
            Material::metal(gray(0.85), 0.35).anisotropy(0.9, PI / 2.0),
        ),
        (
            Geometry::sphere(0.46, 96, 48),
            Material::metal(Rgb::linear(0.9, 0.55, 0.3), 0.45).anisotropy(0.8, 0.0),
        ),
        (
            Geometry::sphere(0.46, 96, 48),
            Material::standard(Rgb::linear(0.02, 0.05, 0.3))
                .roughness(0.4)
                .anisotropy(0.7, 0.6),
        ),
    ];
    for (i, (geometry, material)) in items.into_iter().enumerate() {
        scene.add(Node::mesh(geometry, material).at((i as f32 - 1.0) * 1.15, 0.5, 0.0));
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::metal(gray(0.6), 0.5).anisotropy(0.6, 0.3),
    ));
    let camera = Camera::perspective(26.0)
        .at(0.5, 1.5, 5.2)
        .look_at(vec3(0.0, 0.42, 0.0));
    (scene, camera)
}

/// Films of oil on plastic, of oxide on steel and on glass.
fn films() -> (Scene, Camera) {
    let mut scene = Scene::new()
        .environment(Environment::studio().intensity(1.5))
        .background(Background::Environment { blur: 0.0 });
    let materials = [
        Material::standard(gray(0.02))
            .roughness(0.15)
            .film(380.0, 1.45),
        Material::metal(gray(0.55), 0.2).film(260.0, 2.2),
        Material::metal(Rgb::linear(0.9, 0.6, 0.3), 0.35).film(450.0, 1.8),
        Material::glass(0.0).film(520.0, 1.33),
    ];
    for (i, material) in materials.into_iter().enumerate() {
        let x = (i as f32 - 1.5) * 1.05;
        scene.add(Node::mesh(Geometry::sphere(0.48, 96, 48), material).at(x, 0.49, 0.0));
    }
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.35)).specular(0.0),
    ));
    let camera = Camera::perspective(28.0)
        .at(0.6, 1.3, 5.2)
        .look_at(vec3(0.0, 0.4, 0.0));
    (scene, camera)
}

/// Glass that splits light: a prism and a ball in front of a bright slit.
fn rainbow() -> (Scene, Camera) {
    let mut scene = Scene::new().background(Background::Environment { blur: 0.0 });
    scene.add(Node::light(Light::ambient(gray(1.0), PI * 0.12)));
    let lamp = || {
        Material::standard(gray(0.0))
            .specular(0.0)
            .emissive(gray(1.0), 6.0)
    };
    for x in -3..=3 {
        let bar = Geometry::cuboid(0.12, 2.4, 0.02);
        scene.add(Node::mesh(bar, lamp()).at(x as f32 * 0.6, 1.0, -2.0));
    }
    let prism = Geometry::cylinder(0.55, 0.55, 1.1, 3);
    let glass = Material::glass(0.0).ior(1.6).dispersion(1.0);
    scene.add(
        Node::mesh(prism.flat(), glass.clone())
            .at(-0.75, 0.6, 0.0)
            .rotate_y(0.4),
    );
    scene.add(Node::mesh(Geometry::sphere(0.5, 128, 64), glass.roughness(0.05)).at(0.7, 0.6, 0.0));
    scene.add(Node::mesh(
        Geometry::cuboid(12.0, 0.02, 12.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.4)).specular(0.0),
    ));
    let camera = Camera::perspective(30.0)
        .at(0.0, 1.0, 4.6)
        .look_at(vec3(0.0, 0.55, 0.0));
    (scene, camera)
}

/// A cloud, a dark plume and a fire over the ground in the sun.
fn smoke() -> (Scene, Camera) {
    let cloud = Smoke::cloud(vec3(-2.3, 0.9, -0.8), vec3(-0.1, 2.1, 0.8), 64, 2).density(0.35);
    let plume = Smoke::plume(vec3(0.0, 0.0, -0.6), vec3(1.2, 2.4, 0.6), 64, 1.0)
        .color(gray(0.6))
        .forward(0.3)
        .density(1.5);
    let mut fire = Smoke::fire(vec3(1.2, 0.0, 0.0), vec3(2.2, 1.4, 1.0), 48, 0.7);
    // As much light as heat, which is simple to do in Blender.
    fire.glow = vec![Rgb::BLACK, Rgb::linear(8.0, 3.0, 0.6)];
    fire.color = gray(0.2);
    let mut scene = Scene::new()
        .background(Background::Environment { blur: 0.0 })
        .smoke(cloud)
        .smoke(plume)
        .smoke(fire);
    scene.add(Node::light(Light::ambient(
        Rgb::linear(0.35, 0.5, 0.8),
        PI * 0.4,
    )));
    let sun = Light::sun(Rgb::linear(1.0, 0.92, 0.8), 3.0, vec3(-1.0, 2.0, 1.2));
    scene.add(Node::light(sun.softness(3f32.to_radians())));
    scene.add(Node::mesh(
        Geometry::cuboid(20.0, 0.02, 20.0).translate(0.0, -0.01, 0.0),
        Material::standard(gray(0.4)).specular(0.0),
    ));
    let camera = Camera::perspective(32.0)
        .at(0.0, 1.5, 6.0)
        .look_at(vec3(0.0, 1.0, 0.0));
    (scene, camera)
}

type Build = fn() -> (Scene, Camera);
const SCENES: [(&str, Build); 17] = [
    ("smoke", smoke),
    ("brushed", brushed),
    ("films", films),
    ("rainbow", rainbow),
    ("fur", fur),
    ("water", water),
    ("beams", beams),
    ("lens", lens),
    ("sparks", sparks),
    ("catcher", catcher),
    ("room", room),
    ("studio", studio),
    ("sunlight", sunlight),
    ("bulbs", bulbs),
    ("glass", glass),
    ("skin", skin),
    ("cloth", cloth),
];
/// Enough for light to get through two glass balls, as in `cycles.py`.
const BOUNCES: u32 = 12;

/// The means of the 8 x 8 pixel blocks.
fn blocks(image: &LinearPixels) -> Vec<Vec3> {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut sums = vec![Vec3::ZERO; w / 8 * (h / 8)];
    for (i, [r, g, b, _]) in image.rgba.iter().enumerate() {
        sums[(i / w) / 8 * (w / 8) + (i % w) / 8] += vec3(*r, *g, *b) / 64.0;
    }
    sums
}

/// What glass takes away per meter.
fn absorption(material: &Material) -> Vec3 {
    if material.attenuation_distance.is_finite() {
        (material.attenuation_color.0).map(|c| -c.ln() / material.attenuation_distance)
    } else {
        Vec3::ZERO
    }
}

fn reference(name: &str) -> Vec<Vec3> {
    let path = format!("{}/tests/reference/{name}.txt", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .skip(1)
        .map(|line| {
            let mut v = line.split(' ').map(|v| v.parse().unwrap());
            vec3(v.next().unwrap(), v.next().unwrap(), v.next().unwrap())
        })
        .collect()
}

/// The error of the mean of the picture, and the error that 95 % of the blocks stay below.
/// Both are relative; `+ 0.01` keeps black blocks from counting.
fn errors(found: &[Vec3], expected: &[Vec3]) -> (f32, f32) {
    assert_eq!(found.len(), expected.len());
    let mean = |v: &[Vec3]| v.iter().sum::<Vec3>() / v.len() as f32;
    let whole = ((mean(found) - mean(expected)) / mean(expected)).abs();
    let mut each: Vec<f32> = found
        .iter()
        .zip(expected)
        .map(|(a, b)| (*a - *b).abs().element_sum() / (b.element_sum() + 0.01))
        .collect();
    each.sort_by(f32::total_cmp);
    (whole.max_element(), each[each.len() * 95 / 100])
}

/// The number of moments that a scene needs, and the scene at an offset in the shutter time.
fn shutter(scene: &Scene, camera: Camera) -> (usize, impl Fn(f32) -> (Scene, Camera)) {
    let mover = scene.find("mover");
    let moment = move |offset: f32| {
        let mut scene = scene.clone();
        if let Some(mover) = mover {
            scene[mover].position += MOTION * offset;
        }
        (scene, camera)
    };
    (if mover.is_some() { 32 } else { 1 }, moment)
}

fn compare(name: &str) {
    let (scene, camera) = SCENES.iter().find(|s| s.0 == name).unwrap().1();
    // Debug builds are about 50 times slower. They only look for large mistakes.
    let (samples, limit) = if cfg!(debug_assertions) {
        (48, 0.12)
    } else {
        (1024, 0.05)
    };
    let samples = if Renderer::new(1, 1)
        .path_traced(PathTracing::default())
        .uses_gpu()
    {
        8192
    } else {
        samples
    };
    let settings = PathTracing {
        clamp: 0.0,
        bounces: BOUNCES,
        denoise: false,
        ..PathTracing::samples(samples)
    };
    let renderer = Renderer::new(WIDTH, HEIGHT).path_traced(settings);
    let start = std::time::Instant::now();
    let (moments, moment) = shutter(&scene, camera);
    let image = renderer.render_motion_blur_linear(moments, &moment);
    let seconds = start.elapsed();
    common::save(
        &format!("traced_{name}"),
        &renderer
            .clone()
            .path_traced(PathTracing::samples(samples / 4))
            .render_motion_blur_pixels(moments, &moment),
    );
    if let Some(dir) = std::env::var_os("FFRAMES_3D_OUT") {
        // The light itself, to look for differences.
        let light: Vec<u8> = (image.rgba.iter().flatten())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(
            std::path::Path::new(&dir).join(format!("{name}.f32")),
            light,
        )
        .unwrap();
    }
    let (whole, most) = errors(&blocks(&image), &reference(name));
    let device = if renderer.uses_gpu() { "GPU" } else { "CPU" };
    eprintln!(
        "{name} on the {device}: mean {:.2} %, 95 % of the blocks {:.2} %, {seconds:.1?}",
        whole * 100.0,
        most * 100.0
    );
    // Blender loses up to 15 % of the light on brushed metal, see `wide_alpha` in `bsdf.rs`.
    let (mean_limit, limit) = if name == "brushed" {
        (0.035, limit + 0.02)
    } else {
        (0.02, limit)
    };
    assert!(whole < mean_limit && most < limit, "{name}: {whole} {most}");
}

#[test]
fn room_matches_cycles() {
    compare("room");
}

#[test]
fn studio_matches_cycles() {
    compare("studio");
}

#[test]
fn sunlight_matches_cycles() {
    compare("sunlight");
}

#[test]
fn bulbs_match_cycles() {
    compare("bulbs");
}

/// The time of 1080p pictures with 64 samples and their error, with and without the denoiser.
/// The errors are of pictures of 960 x 540 against 4096 samples.
#[test]
#[ignore = "a benchmark"]
fn speed() {
    for (name, build) in SCENES {
        let (scene, camera) = build();
        let render = |(w, h), samples, seed, denoise| {
            let settings = PathTracing {
                clamp: 0.0,
                denoise,
                seed,
                ..PathTracing::samples(samples)
            };
            let start = std::time::Instant::now();
            let (moments, moment) = shutter(&scene, camera);
            let image = Renderer::new(w, h)
                .path_traced(settings)
                .render_motion_blur_linear(moments, moment);
            (image, start.elapsed())
        };
        let (large, small) = ((1920, 1080), (960, 540));
        render(large, 1, 0, true);
        let (exact, _) = render(small, 4096, 2, false);
        for (denoise, what) in [(false, "grain"), (true, "denoised")] {
            let (_, time) = render(large, 64, 1, denoise);
            let (image, _) = render(small, 64, 1, denoise);
            let error = common::error(&image, &exact);
            println!("{name}: {time:.2?}, {what} {error:.4}");
        }
    }
}

/// How much the pictures of a shot with a moving camera differ between two sets of random
/// numbers, which is what flickers. 960 x 540 with 64 samples.
/// The time and the error with and without a limit for the grain, all with the denoiser.
#[test]
#[ignore = "a benchmark"]
fn adaptive() {
    let only = std::env::var("SCENES").unwrap_or_default();
    for (name, build) in SCENES {
        if name == "lens" || name == "catcher" || !(only.is_empty() || only.contains(name)) {
            continue;
        }
        let (scene, camera) = build();
        let render = |samples, noise, denoise, seed| {
            let settings = PathTracing {
                noise,
                denoise,
                seed,
                ..PathTracing::samples(samples)
            };
            let renderer = Renderer::new(1280, 720).path_traced(settings);
            let start = std::time::Instant::now();
            let image = renderer.render_linear(&scene, &camera);
            (image, start.elapsed().as_secs_f32())
        };
        render(1, 0.0, true, 0);
        let (exact, _) = render(4096, 0.0, false, 2);
        let mut line = format!("{name}:");
        for (samples, noise) in [(128, 0.0), (256, 0.0), (256, 0.04), (512, 0.04)] {
            let (image, time) = render(samples, noise, true, 1);
            let error = common::error(&image, &exact);
            write!(line, "  {samples}/{noise} {time:.2} s {error:.4}").unwrap();
        }
        println!("{line}");
    }
}

#[test]
#[ignore = "a benchmark"]
fn flicker() {
    for (name, build) in SCENES {
        let (scene, camera) = build();
        let pose = |index: usize| {
            let mut camera = camera;
            camera.position.x += 0.02 * (index as f32 - 2.0);
            (scene.clone(), camera)
        };
        let renderer = |seed| {
            Renderer::new(960, 540).path_traced(PathTracing {
                clamp: 0.0,
                seed,
                ..PathTracing::samples(64)
            })
        };
        let exact = PathTracing {
            clamp: 0.0,
            denoise: false,
            ..PathTracing::samples(4096)
        };
        let exact = renderer(0)
            .path_traced(exact)
            .render_linear(&scene, &camera);
        let single = [1, 9].map(|seed| renderer(seed).render_linear(&scene, &camera));
        let start = std::time::Instant::now();
        let shot = [1, 9].map(|seed| TracedShot::new(renderer(seed), 0..5).render_linear(2, pose));
        let time = start.elapsed() / 10;
        for (what, [a, b]) in [("single frames", single), ("a shot", shot)] {
            println!(
                "{name}, {what}: error {:.4}, flicker {:.4}",
                common::error(&a, &exact),
                common::error(&a, &b) / 2f64.sqrt()
            );
        }
        println!("{name}: {time:.2?} for each frame of the shot");
    }
}

#[test]
fn smoke_matches_cycles() {
    compare("smoke");
}

#[test]
fn brushed_metal_matches_cycles() {
    compare("brushed");
}

#[test]
fn films_match_cycles() {
    compare("films");
}

#[test]
fn rainbows_match_cycles() {
    compare("rainbow");
}

#[test]
fn skin_matches_cycles() {
    compare("skin");
}

#[test]
fn cloth_matches_cycles() {
    compare("cloth");
}

#[test]
fn lens_and_motion_blur_match_cycles() {
    compare("lens");
}

#[test]
fn beams_match_cycles() {
    compare("beams");
}

#[test]
fn water_matches_cycles() {
    compare("water");
}

#[test]
fn fur_matches_cycles() {
    compare("fur");
}

#[test]
fn sparks_match_cycles() {
    compare("sparks");
}

#[test]
fn shadow_catchers_match_cycles() {
    compare("catcher");
}

#[test]
fn glass_matches_cycles() {
    compare("glass");
}

/// Writes the scenes for `tests/reference/cycles.py`.
#[test]
#[ignore = "writes the scenes for Blender"]
fn export() {
    let dir = std::env::temp_dir().join("fframes_cycles");
    std::fs::create_dir_all(&dir).unwrap();
    let list = |v: &[Vec3]| {
        let mut text = String::from("[");
        for (i, p) in v.iter().enumerate() {
            let comma = if i > 0 { "," } else { "" };
            write!(text, "{comma}{},{},{}", p.x, p.y, p.z).unwrap();
        }
        text + "]"
    };
    for (name, build) in SCENES {
        let (scene, camera) = build();
        let (mut meshes, mut lights) = (Vec::new(), Vec::new());
        let mut particles = Vec::new();
        let mut strands = Vec::new();
        let mut ambient = Vec3::ZERO;
        for (_, node) in scene.nodes() {
            let m = node.local_matrix();
            match &node.object {
                Object::Mesh(mesh) if mesh.material.hair => {
                    let color = list(&[mesh.material.color.0]);
                    let roughness = mesh.material.roughness;
                    strands.extend(hairs().iter().map(|s| {
                        let points: Vec<Vec3> =
                            (s.points.iter()).map(|p| m.transform_point3(*p)).collect();
                        format!(
                            r#"{{"points":{},"root":{},"tip":{},"color":{color},"roughness":{roughness}}}"#,
                            list(&points),
                            s.root,
                            s.tip
                        )
                    }));
                }
                Object::Mesh(mesh) => {
                    let g = &mesh.geometry;
                    let place = |p: &Vec3| m.transform_point3(*p);
                    let turn = |n: &Vec3| m.transform_vector3(*n).normalize();
                    let positions: Vec<Vec3> = g.positions.iter().map(place).collect();
                    let normals: Vec<Vec3> = g.normals.iter().map(turn).collect();
                    let s = &mesh.material;
                    let emissive = s.emissive.0 * s.emissive_intensity;
                    meshes.push(format!(
                        r#"{{"motion":{},"catcher":{},"positions":{},"normals":{},"indices":{:?},"material":{{"color":{},"metalness":{},"roughness":{},"specular":{},"clearcoat":{},"clearcoat_roughness":{},"transmission":{},"ior":{},"absorption":{},"subsurface":{},"radius":{},"sheen":{},"sheen_color":{},"sheen_roughness":{},"emissive":{},"anisotropy":{},"turn":{},"film":{},"film_ior":{},"dispersion":{}}},"uvs":{:?}}}"#,
                        list(&[if node.name.as_deref() == Some("mover") { MOTION } else { Vec3::ZERO }]),
                        s.shading == Shading::ShadowCatcher,
                        list(&positions),
                        list(&normals),
                        g.indices,
                        list(&[s.color.0]),
                        s.metalness,
                        s.roughness,
                        s.specular,
                        s.clearcoat,
                        s.clearcoat_roughness,
                        s.transmission,
                        s.ior,
                        list(&[absorption(s)]),
                        s.subsurface,
                        list(&[s.subsurface_radius]),
                        s.sheen,
                        list(&[s.sheen_color.0]),
                        s.sheen_roughness,
                        list(&[emissive]),
                        s.anisotropy,
                        s.anisotropy_rotation / TAU,
                        s.film_thickness,
                        s.film_ior,
                        s.dispersion,
                        g.uvs.iter().flat_map(Vec2::to_array).collect::<Vec<_>>(),
                    ));
                }
                Object::Light(Light::Ambient { color, intensity }) => {
                    ambient += color.0 * *intensity / PI;
                }
                Object::Light(Light::Directional(l)) => lights.push(format!(
                    r#"{{"kind":"SUN","color":{},"intensity":{},"direction":{},"angle":{}}}"#,
                    list(&[l.color.0]),
                    l.intensity,
                    list(&[l.direction]),
                    l.angle,
                )),
                Object::Light(Light::Point(l)) => lights.push(format!(
                    r#"{{"kind":"POINT","color":{},"intensity":{},"position":{},"radius":{}}}"#,
                    list(&[l.color.0]),
                    l.intensity,
                    list(&[node.position]),
                    l.radius,
                )),
                Object::Particles(p) => particles.extend(p.items.iter().map(|p| {
                    format!(
                        r#"{{"position":{},"size":{},"color":{}}}"#,
                        list(&[m.transform_point3(p.position)]),
                        p.size,
                        list(&[p.color.0 * p.opacity])
                    )
                })),
                _ => {}
            }
        }
        let backdrop = match scene.background {
            Background::Color(color) => color.0,
            _ => Vec3::ZERO,
        };
        let air = scene.air.map_or("null".into(), |air| {
            format!(
                r#"{{"density":{},"color":{},"forward":{},"min":{},"max":{}}}"#,
                air.density,
                list(&[air.color.0]),
                air.forward,
                list(&[air.bounds.min]),
                list(&[air.bounds.max]),
            )
        });
        // Each cell of the smoke as density and heat, X first.
        let mut smoke = Vec::new();
        for (i, s) in scene.smoke.iter().enumerate() {
            let (size, cells) = s.cells();
            let bytes: Vec<u8> = (cells.flat_map(|c| c.to_array()))
                .flat_map(f32::to_le_bytes)
                .collect();
            std::fs::write(dir.join(format!("{name}.{i}.smoke")), bytes).unwrap();
            let corner = |x: f32| s.transform.transform_point3(Vec3::splat(x));
            let glow = s.glow.last().map_or(Vec3::ZERO, |c| c.0);
            smoke.push(format!(
                r#"{{"size":{size:?},"min":{},"max":{},"density":{},"color":{},"forward":{},"glow":{}}}"#,
                list(&[corner(0.0)]),
                list(&[corner(1.0)]),
                s.density,
                list(&[s.color.0]),
                s.forward,
                list(&[glow]),
            ));
        }
        // The radius of the lens, as in the documentation of `Focus::blur`.
        let (aperture, focus) = camera.focus.map_or((0.0, 1.0), |f| {
            let half = (camera.fov.to_radians() * 0.5).tan();
            (f.blur / 540.0 * half * f.distance, f.distance)
        });
        let json = format!(
            r#"{{"name":"{name}","width":{WIDTH},"height":{HEIGHT},"samples":8192,"meshes":[{}],"particles":[{}],"strands":[{}],"backdrop":{},"smoke":[{}],"air":{air},"lights":[{}],"camera":{{"aperture":{aperture},"focus":{focus},"fov":{},"at":{},"right":{},"up":{},"forward":{}}}}}"#,
            meshes.join(","),
            particles.join(","),
            strands.join(","),
            list(&[backdrop]),
            smoke.join(","),
            lights.join(","),
            camera.fov,
            list(&[camera.position]),
            list(&[camera.right()]),
            list(&[camera.up_vector()]),
            list(&[camera.forward()]),
        );
        std::fs::write(dir.join(format!("{name}.json")), json).unwrap();

        // The sky in the panorama layout of Blender, whose up is +Z, from the bottom row up.
        let (w, h) = (2048, 1024);
        let mut sky = Vec::with_capacity(w * h * 12);
        for i in 0..w * h {
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            let (azimuth, height) = ((0.5 - u) * TAU, (v - 0.5) * PI);
            let dir = vec3(
                height.cos() * azimuth.cos(),
                height.cos() * azimuth.sin(),
                height.sin(),
            );
            let color = scene.environment.radiance(dir, 0.0) + ambient;
            sky.extend(color.to_array().iter().flat_map(|c| c.to_le_bytes()));
        }
        std::fs::write(dir.join(format!("{name}.sky")), sky).unwrap();
    }
    println!("{}", dir.display());
}
