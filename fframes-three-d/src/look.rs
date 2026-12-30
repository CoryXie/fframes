//! Wood, stone and cloth by name, and sets that turn into drawings.

use crate::noise::{cells, fbm, noise, wood};
use crate::{Geometry, Material, Object, Outline, Rgb, Scene, Shading, Texture, Vec3, vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// What a surface is made of, for [`Material::pattern`]. The color of the material is that of the
/// whole, and the pattern makes places lighter and darker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pattern {
    /// One piece of wood. The grain goes along the longest side of the mesh.
    Wood,
    /// Boards side by side, 12 cm wide, along the longest side of the mesh: floors, doors, walls.
    Planks,
    /// Grains and clouds.
    Stone,
    /// White veins become dark ones: marble.
    Marble,
    /// Threads that cross.
    Cloth,
    /// The rush of a tatami, with stripes across the longest side.
    Straw,
    /// Walls of clay or plaster, and paper: almost even.
    Plaster,
}

impl Material {
    /// Shows what the surface is made of. The mesh needs no texture coordinates: the pattern goes
    /// through it, so the end of a beam has the rings of its sides.
    ///
    /// ```rust,ignore
    /// let table = top.paint(Material::standard(0x8b4f2a).pattern(Pattern::Wood)) + legs;
    /// scene.add(Node::mesh(floor, Material::standard(0xb9bd7c).pattern(Pattern::Straw)));
    /// ```
    ///
    /// [`Node::mesh`](crate::Node::mesh) and [`Solid::add_to`](crate::Solid::add_to) paint it into a
    /// texture, for a mesh in meters without a skeleton. That takes a moment, so build the scene once
    /// in the constructor. For many equal things use [`Node::instanced`](crate::Node::instanced).
    pub fn pattern(mut self, pattern: Pattern) -> Self {
        self.pattern = Some(pattern);
        self.roughness = match pattern {
            Pattern::Wood | Pattern::Planks => 0.45,
            Pattern::Marble => 0.15,
            Pattern::Stone | Pattern::Straw => 0.7,
            Pattern::Cloth | Pattern::Plaster => 0.9,
        };
        self
    }
}

/// How [`Scene::drawn`] draws.
#[derive(Debug, Clone)]
pub struct Drawing {
    /// The width of the lines in meters. Small things get thinner ones. 0 for none. Default 0.0012.
    pub line: f32,
    /// What the shade multiplies the color with. Default a warm violet.
    pub shade: Rgb,
    /// What the lines multiply the color with. Default 0.12, almost black.
    pub ink: f32,
}

impl Default for Drawing {
    fn default() -> Self {
        Self {
            line: 0.0012,
            shade: Rgb::linear(0.62, 0.52, 0.60),
            ink: 0.12,
        }
    }
}

impl Scene {
    /// Turns the set into a drawing, to go with anime characters: one color in the light, one in the
    /// shade, and lines around the things. [`Pattern`]s become a few strokes. What is a drawing
    /// already stays, and so do glass, lamps without shading, hair and shadow catchers.
    ///
    /// Call it once after building the set. The light should be one [`Light::directional`] and
    /// some [`Light::ambient`], with [`ToneMapping::Linear`].
    ///
    /// [`Light::directional`]: crate::Light::directional
    /// [`Light::ambient`]: crate::Light::ambient
    /// [`ToneMapping::Linear`]: crate::ToneMapping::Linear
    pub fn drawn(mut self, drawing: &Drawing) -> Self {
        let ids: Vec<_> = self.nodes().map(|(id, _)| id).collect();
        let mut done: HashMap<_, Arc<Texture>> = HashMap::new();
        for id in ids {
            let Object::Mesh(mesh) = &mut self[id].object else {
                continue;
            };
            let m = &mut mesh.material;
            let is_clear = m.transmission > 0.5 || m.transparent || m.opacity < 1.0;
            if m.toon.is_some() || m.shading != Shading::Standard || m.hair || is_clear {
                continue;
            }
            if let Some(pattern) = m.pattern
                && m.map.is_some()
            {
                let key = (Arc::as_ptr(&mesh.geometry), pattern);
                let strokes = || Arc::new(paint(&mesh.geometry, pattern, true));
                m.map = Some(done.entry(key).or_insert_with(strokes).clone());
            }
            let color = m.color.0;
            let mut toon = Material::toon(m.color, Rgb(color * drawing.shade.0)).toon;
            if let Some(toon) = &mut toon {
                toon.shade_map.clone_from(&m.map);
                let size = mesh.geometry.bounds().size().max_element();
                let line = drawing.line.min(size * 0.015);
                if line > 0.0 {
                    toon.outline = Some(Outline::new(line, Rgb(color * drawing.ink)));
                }
            }
            m.toon = toon;
        }
        self
    }
}

/// Paints the pattern of a material on a mesh that has one.
pub(crate) fn painted(
    geometry: Arc<Geometry>,
    mut material: Material,
) -> (Arc<Geometry>, Material) {
    let Some(pattern) = material.pattern else {
        return (geometry, material);
    };
    let is_plain = geometry.skin.is_none() && geometry.morph_targets.is_empty();
    if !is_plain || material.map.is_some() || geometry.indices.is_empty() {
        return (geometry, material);
    }
    let geometry = Arc::unwrap_or_clone(geometry).unwrapped();
    material.map = Some(Arc::new(paint(&geometry, pattern, material.toon.is_some())));
    if let Some(toon) = &mut material.toon {
        toon.shade_map.clone_from(&material.map);
    }
    (Arc::new(geometry), material)
}

/// The pattern as a texture, white where the color stays.
fn paint(geometry: &Geometry, pattern: Pattern, drawn: bool) -> Texture {
    let bounds = geometry.bounds();
    let size = bounds.size();
    let area: f32 = (geometry.indices.as_chunks::<3>().0.iter())
        .map(|t| {
            let [a, b, c] = t.map(|i| geometry.positions[i as usize]);
            (b - a).cross(c - a).length() * 0.5
        })
        .sum();
    // A texel for each millimeter, within reason.
    let texels = (area.sqrt() * 1100.0) as u32;
    let texels = texels.clamp(128, 2048).next_multiple_of(64);
    let texel = area.sqrt() * 1.1 / texels as f32;
    // The longest side is Y, the next one is X.
    let long = size.max_position();
    let wide = (0..3)
        .filter(|i| *i != long)
        .max_by(|a, b| size[*a].total_cmp(&size[*b]).then(b.cmp(a)))
        .unwrap_or(0);
    let thin = 3 - long - wide;
    let low = bounds.min;
    // Things of different sizes are from different trees.
    let tree = vec3(size.x * 37.0, 0.0, size.z * 53.0 + size.y * 11.0);
    let tree = vec3(tree.x.fract(), 0.0, tree.z.fract());
    Texture::bake(geometry, texels, |p, n| {
        let p = p - low;
        let p = vec3(p[wide], p[long], p[thin]);
        let n = vec3(n[wide], n[long], n[thin]);
        let gray = shade(pattern, p, n, tree, texel, drawn);
        Rgb(Vec3::splat(gray.clamp(0.0, 1.0)))
    })
}

/// How bright a place is, 1 for the color itself. Y goes along the thing.
fn shade(pattern: Pattern, p: Vec3, n: Vec3, tree: Vec3, texel: f32, drawn: bool) -> f32 {
    // Rings of 1 cm, away from the middle of the trunk
    let grain = |p: Vec3| {
        let light = wood(p * vec3(90.0, 14.0, 90.0) + vec3(4.0, 0.0, 6.0) + tree * 9.0)
            .0
            .x;
        ((light - 0.21) / 0.29).clamp(0.0, 1.0)
    };
    let strokes = |light: f32| if light < 0.42 { 0.82 } else { 1.0 };
    match pattern {
        Pattern::Wood if drawn => strokes(grain(p)),
        Pattern::Wood => 0.6 + 0.4 * grain(p),
        Pattern::Planks => {
            const BOARD: f32 = 0.12;
            let board = (p.x / BOARD).floor();
            let from_edge = (p.x / BOARD - board).min(board + 1.0 - p.x / BOARD) * BOARD;
            // The ends of the boards are at different places.
            let start = (board * 0.618).fract() * 1.8;
            let along = (p.y + start) / 1.8;
            let from_end = (along.fract()).min(1.0 - along.fract()) * 1.8;
            let gap = 0.0015f32.max(texel);
            if from_edge.min(from_end) < gap && n.z.abs() > 0.5 {
                return if drawn { 0.45 } else { 0.25 };
            }
            let own = vec3(board * 3.7, along.floor() * 5.3, board * 1.9);
            let tone = 0.88 + 0.12 * (own.x * 7.13 + own.y * 3.7).sin().abs();
            let light = grain(vec3(p.x, p.y, p.z) + own);
            tone * if drawn {
                strokes(light)
            } else {
                0.68 + 0.32 * light
            }
        }
        Pattern::Stone => {
            let clouds = fbm(p * 9.0 + tree, 4);
            if drawn {
                return if clouds > 0.16 { 0.88 } else { 1.0 };
            }
            let grain = cells(p / 0.004f32.max(texel * 3.0)).id;
            (0.72 + 0.28 * grain) * (0.9 + 0.35 * clouds)
        }
        Pattern::Marble => {
            let q = p * 5.0 + tree * 9.0;
            let bent = q + vec3(fbm(q, 4), fbm(q + 13.1, 4), fbm(q + 47.9, 4)) * 1.4;
            let vein = (1.0 - noise(bent * 0.8).abs()).powi(14);
            if drawn {
                return if vein > 0.6 { 0.75 } else { 1.0 };
            }
            1.0 - 0.6 * vein - 0.1 * (0.5 + 0.5 * fbm(q * 0.7, 3))
        }
        Pattern::Cloth => {
            if drawn {
                return 1.0;
            }
            // The two directions on the surface
            let (u, v) = match n.abs().max_position() {
                0 => (p.y, p.z),
                1 => (p.x, p.z),
                _ => (p.x, p.y),
            };
            let thread = 0.002f32.max(texel * 3.0);
            let (a, b) = (u / thread, v / thread);
            let over = (a.floor() + b.floor()).rem_euclid(2.0) < 1.0;
            let round = |x: f32| (x.fract().abs() * std::f32::consts::PI).sin();
            let height = if over { round(a) } else { round(b) };
            (0.78 + 0.22 * height) * (0.95 + 0.1 * fbm(p * 14.0, 3))
        }
        Pattern::Straw => {
            let stem = 0.005f32.max(texel * 3.0);
            let at = p.x / stem;
            let own = noise(vec3(at.floor() * 1.7, p.y * 6.0, 0.5));
            let edge = (at.fract() - 0.5).abs() * 2.0;
            if drawn {
                let few = noise(vec3(at.floor() * 5.3, (p.y * 9.0).floor() * 0.77, 2.5));
                return if few > 0.42 { 0.9 } else { 1.0 };
            }
            (0.9 + 0.2 * own) * (1.0 - 0.3 * edge * edge)
        }
        Pattern::Plaster if drawn => 1.0,
        Pattern::Plaster => 0.96 + 0.08 * fbm(p * 6.0, 5) + 0.03 * noise(p * 140.0),
    }
}
