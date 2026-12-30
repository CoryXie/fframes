//! Evening sun through the windows of a dusty room.

use fframes::three_d::*;

use crate::{FONT, Shot, block, turned};

pub struct Room {
    scene: Scene,
}

fn wood(shade: f32) -> Material {
    Material::standard(Rgb::linear(0.32 * shade, 0.17 * shade, 0.09 * shade)).roughness(0.55)
}

impl Room {
    pub fn new() -> Self {
        // The air goes into the floor a little, and stays below the ceiling.
        let dust = Air::new(0.055, vec3(-4.0, -0.05, -5.0), vec3(4.0, 4.2, 3.0)).forward(0.45);
        let mut s = Scene::new()
            .background(Background::Color(Rgb::BLACK))
            .air(dust);
        let plaster = || Material::standard(Rgb::linear(0.42, 0.38, 0.33)).roughness(0.9);
        for i in 0..16 {
            let x = -4.0 + i as f32 * 0.5;
            let shade = 0.7 + 0.12 * ((i * 7) % 5) as f32;
            block(
                &mut s,
                vec3(x, -0.1, -5.0),
                vec3(x + 0.49, 0.0, 7.0),
                wood(shade),
            );
        }
        let mut wall = |low: Vec3, high: Vec3| block(&mut s, low, high, plaster());
        wall(vec3(-4.2, 0.0, -5.2), vec3(4.2, 4.6, -5.0));
        wall(vec3(-4.2, 0.0, -5.0), vec3(-4.0, 4.6, 7.0));
        wall(vec3(-4.0, 4.2, -5.0), vec3(4.0, 4.4, 7.0));
        // The right wall has two windows.
        let (sill, top) = (1.0, 3.7);
        wall(vec3(4.0, 0.0, -5.0), vec3(4.2, sill, 7.0));
        wall(vec3(4.0, top, -5.0), vec3(4.2, 4.6, 7.0));
        for (from, to) in [(-5.0, -3.9), (-2.3, -1.3), (0.3, 7.0)] {
            wall(vec3(4.0, sill, from), vec3(4.2, top, to));
        }
        for z in [-3.9f32, -1.3] {
            for k in [1.0, 2.0] {
                let bar = z + 1.6 * k / 3.0;
                let low = vec3(4.05, sill, bar - 0.03);
                block(&mut s, low, vec3(4.12, top, bar + 0.03), wood(0.6));
            }
            for k in [1.0, 2.0, 3.0] {
                let bar = sill + (top - sill) * k / 4.0;
                let low = vec3(4.05, bar - 0.03, z);
                block(&mut s, low, vec3(4.12, bar + 0.03, z + 1.6), wood(0.6));
            }
        }

        // A table with the word and a vase.
        block(
            &mut s,
            vec3(-1.7, 0.72, -2.6),
            vec3(1.0, 0.8, -1.4),
            wood(1.2),
        );
        for (x, z) in [(-1.6, -2.5), (0.82, -2.5), (-1.6, -1.58), (0.82, -1.58)] {
            let leg = vec3(x, 0.0, z);
            block(&mut s, leg, leg + vec3(0.09, 0.72, 0.09), wood(1.0));
        }
        if let Ok(word) = Geometry::text(FONT, "light", 0.72, 0.2, 0.02) {
            let middle = word.bounds().center();
            let gold = Material::metal(Rgb::linear(1.0, 0.74, 0.36), 0.25);
            let word = word.translate(-middle.x, 0.0, -middle.z);
            s.add(Node::mesh(word, gold).at(-0.62, 0.95, -1.95).rotate_y(0.35));
        }
        let vase = turned(&[
            (0.0, 0.0),
            (0.16, 0.0),
            (0.2, 0.03),
            (0.23, 0.2),
            (0.18, 0.42),
            (0.1, 0.55),
            (0.13, 0.64),
            (0.115, 0.64),
            (0.085, 0.55),
            (0.165, 0.42),
            (0.212, 0.2),
            (0.18, 0.05),
            (0.0, 0.04),
        ]);
        let glass = Material::glass(0.0).attenuation(Rgb::linear(0.3, 0.75, 0.9), 0.15);
        s.add(Node::mesh(vase, glass).at(0.62, 0.801, -1.9));
        s.add(Node::light(Light::ambient(
            Rgb::linear(0.35, 0.5, 0.8),
            0.35,
        )));
        Self { scene: s }
    }
}

impl Shot for Room {
    fn title(&self) -> [&'static str; 2] {
        [
            "Air that catches light",
            "Beams, soft shadows, light that bounces",
        ]
    }

    fn exposure(&self) -> f32 {
        1.5
    }

    fn pose(&self, t: f32) -> (Scene, Camera) {
        let mut scene = self.scene.clone();
        // The sun goes down.
        let from = vec3(1.0, 0.62 - t * 0.04, 0.12 + t * 0.03);
        let sun = Light::sun(Rgb::linear(1.0, 0.8, 0.55), 26.0, from);
        scene.add(Node::light(sun.softness(0.012)));
        let camera = Camera::perspective(46.0)
            .at(-1.6 + t * 0.14, 1.55, 4.6 - t * 0.26)
            .look_at(vec3(0.15, 1.5, -2.0));
        (scene, camera)
    }
}
