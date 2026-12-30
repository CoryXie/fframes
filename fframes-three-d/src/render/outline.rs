//! The lines around anime characters. A line is a copy of the mesh, a little larger, of which only
//! the inside shows. It is a mesh of its own, so that all renderers draw it alike.

use std::borrow::Cow;

use glam::{Mat3, Mat4, Vec3};

use super::prepare::deformed;
use crate::scene::Object;
use crate::{Camera, Geometry, Node, Rgb, Scene, Side};

/// The width of a line that nobody sees, as a part of the height of the picture.
const THIN: f32 = 1e-4;

/// The scene with the lines as meshes. They are as wide as `camera` needs them.
pub(crate) fn with_outlines<'s>(scene: &'s Scene, camera: &Camera) -> Cow<'s, Scene> {
    let visible = scene.visibilities();
    let lined: Vec<_> = (scene.nodes())
        .filter(|(id, _)| visible[id.index()])
        .filter_map(|(id, node)| match &node.object {
            Object::Mesh(mesh) => {
                let outline = mesh.material.drawn()?.outline.as_ref()?;
                Some((id, mesh, outline))
            }
            _ => None,
        })
        .collect();
    if lined.is_empty() {
        return Cow::Borrowed(scene);
    }
    let worlds = scene.world_matrices();
    let mut result = scene.clone();
    for (id, mesh, outline) in lined {
        // With this, lines are not added twice.
        if let Some(toon) = result[id].material_mut().and_then(|m| m.toon.as_mut()) {
            toon.outline = None;
        }
        if outline.width <= 0.0 {
            continue;
        }
        let g = &*mesh.geometry;
        let world = worlds[id.index()];
        let copies = match mesh.instances.as_deref() {
            Some(copies) => copies.transforms.iter().map(|t| world * *t).collect(),
            None => vec![world],
        };
        let mut lines = Vec::new();
        for m in copies {
            let (mut positions, normals) =
                deformed(mesh, &m, &worlds).unwrap_or_else(|| placed(g, m));
            let part = |i: usize| match (&outline.width_map, g.uvs.get(i)) {
                (Some(map), Some(uv)) => map.sample(*uv).y,
                _ => 1.0,
            };
            // A line that is much thinner than a pixel is not visible, and it would lie so close to
            // the mesh that a ray could not tell them apart.
            let mut has_line = vec![false; positions.len()];
            for (i, (p, n)) in positions.iter_mut().zip(&normals).enumerate() {
                let height = height_at(camera, *p);
                let scale = if outline.on_screen { height } else { 1.0 };
                let width = outline.width * part(i) * scale;
                has_line[i] = width > height * THIN;
                *p += *n * width.max(height * THIN);
            }
            let has_line = |t: &&[u32; 3]| {
                (t.iter()).any(|i| has_line.get(*i as usize).is_some_and(|line| *line))
            };
            let triangles = g.indices.as_chunks::<3>().0.iter().filter(has_line);
            let mut indices: Vec<u32> = triangles.flatten().copied().collect();
            if mesh.skin.is_none() && m.determinant() < 0.0 {
                indices
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .for_each(|t| t.swap(1, 2));
            }
            let mut line = Geometry::new(positions, normals, g.uvs.clone(), indices);
            line.colors.clone_from(&g.colors);
            lines.push(line);
        }
        let line = if lines.len() == 1 {
            lines.remove(0)
        } else {
            Geometry::merge(lines)
        };
        let mut material = mesh.material.clone();
        material.side = Side::Back;
        material.emissive = Rgb(material.emissive.0 * outline.color.0 * outline.lighting);
        if let Some(toon) = &mut material.toon {
            toon.outline = None;
            toon.ink = Some((outline.color, outline.lighting));
        }
        let mut node = Node::mesh(line, material);
        if let Some(line) = node.mesh_mut() {
            line.cast_shadow = false;
            line.receive_shadow = mesh.receive_shadow;
        }
        result.add(node);
    }
    Cow::Owned(result)
}

fn placed(g: &Geometry, m: Mat4) -> (Vec<Vec3>, Vec<Vec3>) {
    let turn = Mat3::from_mat4(m).inverse().transpose();
    let normal = |i: usize| g.normals.get(i).copied().unwrap_or(Vec3::Y);
    (
        g.positions.iter().map(|p| m.transform_point3(*p)).collect(),
        (0..g.positions.len())
            .map(|i| (turn * normal(i)).normalize_or(Vec3::Y))
            .collect(),
    )
}

/// The height of the picture at the distance of `p`, in meters.
fn height_at(camera: &Camera, p: Vec3) -> f32 {
    camera.ortho_height.unwrap_or_else(|| {
        let depth = (p - camera.position).dot(camera.forward()).max(0.0);
        2.0 * (camera.fov.to_radians() * 0.5).tan() * depth
    })
}
