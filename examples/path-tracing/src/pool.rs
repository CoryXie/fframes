//! The sun draws moving lines on the ground of a pool.

use std::f32::consts::{FRAC_PI_2, PI};

use fframes::three_d::*;

use crate::{Shot, block, tiles};

pub struct Pool {
    scene: Scene,
    /// The glass ball that swims in it.
    float: NodeId,
}

impl Pool {
    pub fn new() -> Self {
        let mut s = Scene::new().background(Background::Environment { blur: 0.0 });
        s.add(Node::light(Light::ambient(
            Rgb::linear(0.5, 0.72, 1.0),
            1.1,
        )));
        let sun = Light::sun(Rgb::linear(1.0, 0.93, 0.8), 7.5, vec3(-0.55, 1.0, -0.35));
        s.add(Node::light(sun.softness(0.012)));

        let map = tiles(5.0);
        let tile = || {
            Material::standard(Rgb::WHITE)
                .roughness(0.3)
                .map(map.clone())
        };
        s.add(Node::mesh(Geometry::floor(4.4, 4.4), tile()));
        let walls = [
            (0.0, -2.0, 0.0),
            (0.0, 2.0, PI),
            (-2.0, 0.0, FRAC_PI_2),
            (2.0, 0.0, -FRAC_PI_2),
        ];
        for (x, z, turn) in walls {
            let wall = Node::mesh(Geometry::plane(4.0, 1.1), tile().double_sided());
            s.add(wall.at(x, 0.55, z).rotate_y(turn));
        }
        let stone = || Material::standard(Rgb::linear(0.62, 0.56, 0.48)).roughness(0.8);
        for (x, z, width, depth) in [
            (0.0, -2.4, 5.6, 0.78),
            (0.0, 2.4, 5.6, 0.78),
            (-2.4, 0.0, 0.78, 4.02),
            (2.4, 0.0, 0.78, 4.02),
        ] {
            let edge = Geometry::rounded_box(width, 0.16, depth, 0.03, 4);
            s.add(Node::mesh(edge, stone()).at(x, 1.12, z));
        }
        let grass = Material::standard(Rgb::linear(0.2, 0.32, 0.12)).roughness(1.0);
        block(
            &mut s,
            vec3(-15.0, -0.3, -15.0),
            vec3(15.0, -0.2, 15.0),
            grass,
        );

        let toy = |color: Rgb| Material::standard(color).roughness(0.3).clearcoat(1.0);
        let ring = Geometry::torus(0.42, 0.13, 48, 96).rotate_x(FRAC_PI_2);
        let red = toy(Rgb::linear(0.85, 0.1, 0.06));
        s.add(Node::mesh(ring, red).at(-0.5, 0.13, 0.2));
        for (color, radius, x, z) in [
            (Rgb::linear(0.95, 0.65, 0.05), 0.2, 0.9, 0.7),
            (Rgb::linear(0.05, 0.3, 0.75), 0.15, 0.55, -0.9),
        ] {
            let ball = Geometry::sphere(radius, 96, 48);
            s.add(Node::mesh(ball, toy(color)).at(x, radius, z));
        }
        let float = Node::mesh(Geometry::sphere(0.27, 128, 64), Material::glass(0.0));
        let float = s.add(float.at(1.25, 1.0, -0.2));
        Self { scene: s, float }
    }
}

impl Shot for Pool {
    fn title(&self) -> [&'static str; 2] {
        [
            "Water that bends it",
            "Waves, caustics, clear and tinted glass",
        ]
    }

    fn exposure(&self) -> f32 {
        0.5
    }

    fn pose(&self, t: f32) -> (Scene, Camera) {
        let mut scene = self.scene.clone();
        // The surface is a new mesh in each frame.
        let waves = Waves {
            length: 0.95,
            ..Waves::ripples(0.006)
        };
        let surface = Geometry::water(4.02, 4.02, 384, &waves, t);
        let water = Material::glass(0.0)
            .ior(1.33)
            .attenuation(Rgb::linear(0.45, 0.85, 0.9), 2.4);
        scene.add(Node::mesh(surface, water).at(0.0, 0.92, 0.0));
        scene[self.float].position.y = 0.97 + 0.02 * (t * 2.2).sin();
        let camera =
            Camera::perspective(38.0).orbit(vec3(0.15, 0.35, 0.0), 5.2, 14.0 + t * 4.0, 47.0);
        (scene, camera)
    }
}
