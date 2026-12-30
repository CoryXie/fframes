//! A chick with 120,000 hairs looks at a feather.

use std::f32::consts::FRAC_PI_2;

use fframes::three_d::*;

use crate::Shot;

pub struct Chick {
    scene: Scene,
    chick: NodeId,
    feather: NodeId,
}

/// A part of the body with its fur.
fn furry(scene: &mut Scene, chick: NodeId, shape: Geometry, hairs: u32, length: f32) {
    let fur = shape.fur(&Fur {
        droop: 0.35,
        mess: 0.45,
        seed: hairs,
        ..Fur::new(hairs, length, 0.0011)
    });
    let yellow = Material::hair(Rgb::linear(0.93, 0.66, 0.12), 0.35);
    let skin = Material::standard(Rgb::linear(0.5, 0.3, 0.05)).roughness(0.9);
    scene.add_to(chick, Node::mesh(shape, skin));
    scene.add_to(chick, Node::mesh(fur, yellow));
}

impl Chick {
    pub fn new() -> Self {
        let sky = Rgb::linear(0.16, 0.24, 0.3);
        let mut s = Scene::new().background(Background::Color(sky));
        s.add(Node::light(Light::ambient(
            Rgb::linear(0.75, 0.88, 1.0),
            0.55,
        )));
        // The low sun behind it shines through the tips of the hairs.
        let sun = Light::sun(Rgb::linear(1.0, 0.86, 0.66), 4.2, vec3(-0.9, 0.75, -0.55));
        s.add(Node::light(sun.softness(0.05)));
        let front = Light::sun(Rgb::linear(1.0, 0.93, 0.85), 1.5, vec3(0.7, 0.9, 1.2));
        s.add(Node::light(front.softness(0.3)));
        let ground = Material::standard(Rgb::linear(0.3, 0.42, 0.46)).roughness(0.7);
        s.add(Node::mesh(Geometry::cuboid(40.0, 0.1, 40.0), ground).at(0.0, -0.05, 0.0));

        let chick = s.add(Node::group().at(-0.35, 0.0, 0.0));
        let ball = |radius: f32| Geometry::sphere(radius, 64, 32);
        let body = ball(0.42).scale(1.0, 0.92, 1.08).translate(0.0, 0.5, 0.0);
        furry(&mut s, chick, body, 60_000, 0.12);
        furry(
            &mut s,
            chick,
            ball(0.3).translate(0.0, 1.06, 0.12),
            34_000,
            0.085,
        );
        for (side, hairs) in [(-1.0, 13_000), (1.0, 13_001)] {
            let wing = ball(0.24).scale(0.32, 0.75, 1.05).rotate_z(side * 0.25);
            furry(
                &mut s,
                chick,
                wing.translate(side * 0.43, 0.55, -0.04),
                hairs,
                0.12,
            );
            let black = Material::standard(Rgb::linear(0.008, 0.006, 0.006))
                .roughness(0.05)
                .clearcoat(1.0);
            let eye = Node::mesh(Geometry::sphere(0.052, 48, 24), black);
            s.add_to(chick, eye.at(side * 0.165, 1.12, 0.415));
            for turn in [-0.45, 0.0, 0.45] {
                let toe = Geometry::capsule(0.022, 0.13, 8, 16)
                    .rotate_x(FRAC_PI_2)
                    .translate(0.0, 0.0, 0.08)
                    .rotate_y(turn);
                let orange = Material::standard(Rgb::linear(0.85, 0.32, 0.06)).roughness(0.5);
                s.add_to(chick, Node::mesh(toe, orange).at(side * 0.17, 0.024, 0.28));
            }
        }
        let orange = Material::standard(Rgb::linear(0.95, 0.4, 0.06))
            .roughness(0.35)
            .clearcoat(0.5);
        let beak = Geometry::cone(0.055, 0.15, 32).rotate_x(FRAC_PI_2);
        s.add_to(chick, Node::mesh(beak, orange).at(0.0, 1.045, 0.51));

        let feather = Geometry::feather(0.62, 0.2, 420, 7).translate(0.0, -0.31, 0.0);
        let white = Material::hair(Rgb::linear(0.95, 0.95, 0.98), 0.4);
        let feather = s.add(Node::mesh(feather, white));
        Self {
            scene: s,
            chick,
            feather,
        }
    }
}

impl Shot for Chick {
    fn title(&self) -> [&'static str; 2] {
        [
            "120,000 hairs",
            "Light goes around them, through them and back out",
        ]
    }

    fn exposure(&self) -> f32 {
        0.95
    }

    fn pose(&self, t: f32) -> (Scene, Camera) {
        let mut scene = self.scene.clone();
        // The feather swings from side to side while it falls.
        let swing = (t * 2.6).sin();
        let feather = &mut scene[self.feather];
        feather.position = vec3(
            0.62 + swing * 0.22,
            1.72 - t * 0.3 - 0.05 * (t * 5.2).cos(),
            0.35,
        );
        feather.rotation = euler(
            0.45 + 0.2 * (t * 2.6).cos(),
            0.15 + t * 0.2,
            -0.8 - swing * 0.5,
        );
        let sway = 0.05 * (t * 1.3).sin();
        scene[self.chick].rotation = euler(0.0, 0.42 + 0.06 * (t * 1.7).sin(), sway);
        let camera = Camera::perspective(27.0)
            .orbit(vec3(0.05, 0.66, 0.0), 4.9, -3.0 + t * 2.0, 7.0)
            .focus_on(vec3(-0.2, 0.9, 0.4), 11.0);
        (scene, camera)
    }
}
