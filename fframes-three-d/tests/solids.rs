//! Shapes that are joined and cut, and mistakes that are found.
#![allow(clippy::unreadable_literal)]

use std::f32::consts::PI;

use fframes_three_d::*;

fn solid(g: &Geometry) -> Solid {
    Solid::new(g).unwrap()
}

fn block(x: f32, y: f32, z: f32) -> Solid {
    solid(&Geometry::cuboid(x, y, z))
}

fn close(got: f32, want: f32) {
    assert!(
        (got - want).abs() <= want.abs() * 1e-4 + 1e-6,
        "{got} instead of {want}"
    );
}

#[test]
fn closed_shapes_are_solids() {
    let square = [
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(1.0, 1.0),
        vec2(0.0, 1.0),
    ];
    let cup = [
        vec2(0.0, 0.0),
        vec2(0.4, 0.0),
        vec2(0.5, 1.0),
        vec2(0.45, 1.0),
        vec2(0.35, 0.1),
        vec2(0.0, 0.1),
    ];
    for (name, g, pieces, holes) in [
        ("cuboid", Geometry::cuboid(1.0, 2.0, 3.0), 1, 0),
        (
            "rounded box",
            Geometry::rounded_box(1.0, 1.0, 1.0, 0.1, 4),
            1,
            0,
        ),
        ("sphere", Geometry::sphere(1.0, 24, 16), 1, 0),
        ("cylinder", Geometry::cylinder(0.5, 1.0, 2.0, 24), 1, 0),
        ("cone", Geometry::cone(1.0, 2.0, 24), 1, 0),
        ("capsule", Geometry::capsule(0.5, 1.0, 8, 24), 1, 0),
        ("torus", Geometry::torus(1.0, 0.3, 12, 36), 1, 1),
        ("icosahedron", Geometry::icosahedron(1.0, 2), 1, 0),
        ("extrude", Geometry::extrude(&square, 0.5, 0.05), 1, 0),
        ("lathe", Geometry::lathe(&cup, 32), 1, 0),
        (
            "two",
            Geometry::merge([
                Geometry::cuboid(1.0, 1.0, 1.0),
                Geometry::cuboid(1.0, 1.0, 1.0).translate(3.0, 0.0, 0.0),
            ]),
            2,
            0,
        ),
    ] {
        let was = g.report();
        assert!(was.is_closed(), "{name}: {was}");
        assert_eq!(
            (was.pieces, was.holes, was.hollows),
            (pieces, Some(holes), 0),
            "{name}: {was}"
        );
        assert!(was.volume > 0.0, "{name}: {was}");
        let now = solid(&g).report();
        assert_eq!(
            (now.pieces, now.holes),
            (pieces, Some(holes)),
            "{name}: {now}"
        );
        close(now.volume, was.volume);
        close(now.area, was.area);
    }
}

#[test]
fn volumes_are_exact() {
    let (a, b) = (block(2.0, 2.0, 2.0), block(1.0, 1.0, 4.0));
    close((&a + &b).volume(), 8.0 + 2.0);
    close((&a - &b).volume(), 8.0 - 2.0);
    close((&a & &b).volume(), 2.0);
    let cut = (&a - &b).report();
    assert_eq!(
        (cut.pieces, cut.holes, cut.hollows),
        (1, Some(1), 0),
        "{cut}"
    );
    close(cut.area, 24.0 - 2.0 + 8.0);
    // A space inside
    let hollow = (&a - &block(1.0, 1.0, 1.0)).report();
    assert_eq!((hollow.pieces, hollow.hollows), (1, 1), "{hollow}");
    close(hollow.volume, 7.0);
    // Things that only touch, share a face, or are the same
    let beside = &a + &block(2.0, 2.0, 2.0).translate(2.0, 0.0, 0.0);
    assert_eq!(beside.report().pieces, 1);
    close(beside.volume(), 16.0);
    close(beside.report().area, 40.0);
    close((&a + &a).volume(), 8.0);
    assert!((&a - &a).is_empty());
    assert!((&a & &a.clone().translate(9.0, 0.0, 0.0)).is_empty());
    // Many cuts at once, in a wall as long as a house
    let wall = block(20.0, 2.5, 0.1);
    let windows = wall.cut_at(
        &block(0.5, 1.0, 0.3),
        (0..30).map(|i| vec3(i as f32 * 0.6 - 8.7, 0.0, 0.0)),
    );
    assert_eq!(windows.report().holes, Some(30));
    close(windows.volume(), 5.0 - 30.0 * 0.05);
    // Half a ball
    let ball = solid(&Geometry::sphere(1.0, 64, 32));
    let half = ball.trim(Vec3::ZERO, vec3(0.0, 3.0, 0.0));
    close(half.volume(), ball.volume() / 2.0);
    close(half.bounds().max.y, 0.0);
}

#[test]
fn parts_of_a_mesh_that_overlap_become_one() {
    let barbell = Geometry::merge([
        Geometry::cuboid(1.0, 1.0, 1.0),
        Geometry::cuboid(1.0, 1.0, 1.0).translate(2.0, 0.0, 0.0),
        Geometry::cuboid(2.0, 0.2, 0.2).translate(1.0, 0.0, 0.0),
    ]);
    let one = solid(&barbell);
    assert_eq!(one.report().pieces, 1);
    close(one.volume(), 2.0 + 0.04);
}

#[test]
fn open_meshes_say_where() {
    let sheet = Solid::new(&Geometry::plane(1.0, 1.0)).unwrap_err();
    assert!(matches!(sheet, SolidError::Open(_)), "{sheet}");
    let mut cube = Geometry::cuboid(2.0, 2.0, 2.0);
    let report = cube.report();
    assert_eq!(report.open_at, None);
    cube.indices.truncate(cube.indices.len() - 3);
    let report = cube.report();
    assert_eq!((report.open_edges, report.holes), (3, None));
    assert!(report.to_string().starts_with("OPEN near ("), "{report}");
    let Err(SolidError::Open(at)) = Solid::new(&cube) else {
        panic!("it is open");
    };
    assert!((at.abs().max_element() - 1.0).abs() < 1e-6, "{at}");
    assert_eq!(
        Solid::new(&Geometry::default()).unwrap_err(),
        SolidError::Empty
    );
}

#[test]
fn surfaces_keep_their_materials_and_normals() {
    let cake = solid(&Geometry::cylinder(1.0, 1.0, 1.0, 48)).paint(Material::standard(0xffffff));
    let filling = Material::standard(0xff0000);
    let cut = &cake - &block(2.0, 3.0, 2.0).paint(filling).translate(1.0, 0.0, 1.0);
    let parts = cut.parts();
    assert_eq!(parts.len(), 2);
    let red = &parts[1].1;
    // Two sides of the slice, a radius wide
    close(red.report().area, 2.0);
    for (i, n) in red.normals.iter().enumerate() {
        // They look out of the cake into the gap.
        assert!(
            n.x > 0.99 && red.positions[i].x.abs() < 1e-5
                || n.z > 0.99 && red.positions[i].z.abs() < 1e-5,
            "{n} {}",
            red.positions[i]
        );
    }
    // The round side stays round.
    for (p, n) in parts[0].1.positions.iter().zip(&parts[0].1.normals) {
        if n.y.abs() < 0.5 {
            let out = vec3(p.x, 0.0, p.z).normalize();
            assert!(n.dot(out) > 0.999, "{n} at {p}");
        }
    }
    // The same material is one mesh, also when it comes from both.
    assert_eq!(
        (&cake + &cake.clone().translate(0.5, 0.0, 0.0))
            .parts()
            .len(),
        1
    );
    // Textures of the same size are not the same.
    let picture = |c: u8| Texture::from_rgba8(1, 1, &[c, c, c, 255], true);
    let [a, b] = [10, 200].map(|c| {
        cake.clone()
            .paint(Material::standard(0xffffff).map(picture(c)))
    });
    assert_eq!((&a + &b.translate(0.5, 0.0, 0.0)).parts().len(), 2);
}

#[test]
fn normals_turn_with_the_shape() {
    let ball = solid(&Geometry::sphere(1.0, 32, 16))
        .scale(1.0, 2.0, 1.0)
        .rotate(Quat::from_rotation_z(PI / 2.0))
        .translate(5.0, 0.0, 0.0);
    let g = ball.geometry();
    close(ball.bounds().size().x, 4.0);
    for (p, n) in g.positions.iter().zip(&g.normals) {
        let p = *p - vec3(5.0, 0.0, 0.0);
        let want = vec3(p.x / 4.0, p.y, p.z).normalize();
        assert!(n.dot(want) > 0.995, "{n} instead of {want}");
    }
    let mirrored = block(1.0, 1.0, 1.0).scale(-1.0, 1.0, 1.0);
    close(mirrored.volume(), 1.0);
    close(
        (&block(1.0, 1.0, 1.0) - &mirrored.translate(0.5, 0.0, 0.0)).volume(),
        0.5,
    );
}

fn node(name: &str, g: Geometry, x: f32, y: f32, z: f32) -> Node {
    let mut node = Node::mesh(g, Material::standard(0xffffff)).at(x, y, z);
    node.name = Some(name.into());
    node
}

/// A table with a cup on a floor. All is in order.
fn room() -> Scene {
    let mut scene = Scene::new();
    scene.add(node("floor", Geometry::floor(4.0, 4.0), 0.0, 0.0, 0.0));
    scene.add(node(
        "leg",
        Geometry::cylinder(0.05, 0.05, 0.7, 16),
        0.0,
        0.35,
        0.0,
    ));
    scene.add(node(
        "table",
        Geometry::cuboid(1.0, 0.04, 0.6),
        0.0,
        0.72,
        0.0,
    ));
    scene.add(node(
        "cup",
        Geometry::cylinder(0.04, 0.03, 0.08, 24),
        0.2,
        0.78,
        0.0,
    ));
    scene
}

#[test]
fn mistakes_in_a_set_are_found() {
    assert_eq!(room().findings(), []);

    // A handle that does not reach the cup
    let mut scene = room();
    scene.add(node(
        "handle",
        Geometry::torus(0.02, 0.005, 8, 16),
        0.275,
        0.78,
        0.0,
    ));
    let findings = scene.findings();
    let [
        Finding::Loose {
            names,
            nearest,
            gap,
            ..
        },
    ] = &findings[..]
    else {
        panic!("{findings:?}");
    };
    assert_eq!(
        (names.as_slice(), nearest.as_str()),
        (&["handle".to_owned()][..], "cup")
    );
    assert!((0.012..0.018).contains(gap), "{gap}");
    let text = findings[0].to_string();
    assert!(
        text.starts_with("handle touches nothing: cup is 1"),
        "{text}"
    );

    // A lamp and its bulb float together, and are one finding.
    let mut scene = room();
    scene.add(node("lamp", Geometry::cuboid(0.3, 0.3, 0.3), 0.0, 2.0, 0.0));
    scene.add(node(
        "cord",
        Geometry::cylinder(0.01, 0.01, 0.2, 8),
        0.0,
        2.25,
        0.0,
    ));
    let findings = scene.findings();
    let [
        Finding::Loose {
            names,
            nearest,
            gap,
            ..
        },
    ] = &findings[..]
    else {
        panic!("{findings:?}");
    };
    assert_eq!((names.len(), nearest.as_str()), (2, "cup"));
    close(*gap, 1.85 - 0.82);

    // A mat in the plane of the floor
    let mut scene = room();
    scene.add(node("mat", Geometry::floor(1.0, 1.0), 1.2, 0.0, 1.0));
    let findings = scene.findings();
    assert!(
        matches!(&findings[..], [Finding::Flickers { a, b, at }]
        if a == "floor" && b == "mat" && at.y == 0.0),
        "{findings:?}"
    );

    // The undersides of two boxes on a thick floor are in one plane too, but nobody sees them. The
    // tops of these do flicker.
    let mut scene = Scene::new();
    scene.add(node(
        "ground",
        Geometry::cuboid(4.0, 0.2, 4.0),
        0.0,
        -0.1,
        0.0,
    ));
    scene.add(node("a", Geometry::cuboid(1.0, 1.0, 1.0), 0.0, 0.5, 0.0));
    let b = scene.add(node("b", Geometry::cuboid(1.0, 0.6, 1.0), 0.5, 0.3, 0.3));
    assert_eq!(scene.findings(), []);
    scene[b] = node("b", Geometry::cuboid(1.0, 1.0, 1.0), 0.5, 0.5, 0.3);
    let findings = scene.findings();
    assert!(
        matches!(&findings[..], [Finding::Flickers { at, .. }] if at.y == 1.0),
        "{findings:?}"
    );

    // Without a floor below them, they are the ground themselves.
    let mut scene = Scene::new();
    scene.add(node("a", Geometry::cuboid(1.0, 1.0, 1.0), 0.0, 0.5, 0.0));
    scene.add(node("b", Geometry::cuboid(1.0, 0.6, 1.0), 0.5, 0.3, 0.3));
    assert_eq!(scene.findings(), []);

    // A ball inside of a box
    let mut scene = room();
    scene.add(node("box", Geometry::cuboid(0.4, 0.4, 0.4), 1.0, 0.2, 0.0));
    scene.add(node("ball", Geometry::sphere(0.1, 16, 12), 1.0, 0.2, 0.0));
    let findings = scene.findings();
    assert!(
        findings.contains(&Finding::Hidden {
            name: "ball".into(),
            inside: "box".into()
        }),
        "{findings:?}"
    );
    // Invisible things do not count.
    let ball = scene.find("ball").unwrap();
    scene[ball].visible = false;
    assert_eq!(scene.findings(), []);
}

#[test]
fn a_mug_is_one_piece_with_a_hole() {
    let clay = Material::standard(0xe9e2d0);
    let body = solid(&Geometry::cylinder(0.04, 0.035, 0.1, 48)).paint(clay.clone());
    let handle = solid(&Geometry::torus(0.028, 0.006, 12, 32)).paint(clay.clone());
    let inside = solid(&Geometry::cylinder(0.036, 0.031, 0.1, 48)).paint(clay);
    // First the handle, then the inside, so that the handle does not stick into the tea
    let mug = &(&body + &handle.translate(0.045, 0.0, 0.0)) - &inside.translate(0.0, 0.005, 0.0);
    let report = mug.report();
    assert_eq!(
        (report.pieces, report.holes, report.hollows),
        (1, Some(1), 0),
        "{report}"
    );
    assert_eq!(mug.parts().len(), 1);
}

#[test]
fn lids_close_tubes() {
    let path = [
        vec3(0.0, 0.0, 0.0),
        vec3(0.5, 0.2, 0.0),
        vec3(1.0, 1.0, 0.3),
    ];
    for (g, holes) in [
        (Geometry::tube(&path, 0.1, 16), 0),
        (Geometry::cylinder_open(0.5, 0.5, 2.0, 32), 0),
    ] {
        assert!(!g.report().is_closed());
        assert!(Solid::new(&g).unwrap_err().to_string().contains("capped"));
        let closed = g.capped();
        let report = closed.report();
        assert_eq!(
            (report.open_at, report.holes),
            (None, Some(holes)),
            "{report}"
        );
        close(solid(&closed).volume(), report.volume);
        assert!(report.volume > 0.0);
        // The lids look out.
        for t in closed.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| closed.positions[i as usize]);
            let n = (b - a).cross(c - a);
            assert!(n.length() < 1e-9 || n.dot(closed.normals[t[2] as usize]) > 0.0);
        }
    }
    let pipe = Geometry::cylinder_open(0.5, 0.5, 2.0, 64).capped().report();
    close(
        pipe.volume,
        Geometry::cylinder(0.5, 0.5, 2.0, 64).report().volume,
    );
    // A closed mesh stays as it is.
    let cube = Geometry::cuboid(1.0, 1.0, 1.0);
    assert_eq!(cube.clone().capped().indices, cube.indices);
}

#[test]
fn round_edges_have_their_radius() {
    let r = 0.1;
    let cube = block(1.0, 1.0, 1.0).rounded(r);
    // Six plates, a quarter of a tube at each edge and an eighth of a ball at each corner
    let inner = 1.0 - 2.0 * r;
    let want = inner.powi(3)
        + 6.0 * inner * inner * r
        + 3.0 * inner * PI * r * r
        + 4.0 / 3.0 * PI * r.powi(3);
    assert!(
        (cube.volume() - want).abs() < 0.003,
        "{} instead of {want}",
        cube.volume()
    );
    let report = cube.report();
    assert_eq!((report.pieces, report.holes), (1, Some(0)), "{report}");
    assert!((cube.bounds().size() - Vec3::ONE).abs().max_element() < 1e-5);
    // The middle of a side is flat, and the round parts look round.
    let g = cube.geometry();
    for (p, n) in g.positions.iter().zip(&g.normals) {
        let core = p.clamp(Vec3::splat(r - 0.5), Vec3::splat(0.5 - r));
        let want = (*p - core).normalize();
        assert!(n.dot(want) > 0.9, "{n} instead of {want} at {p}");
    }
    // They turn with it.
    let turn = Quat::from_rotation_z(1.0) * Quat::from_rotation_x(0.7);
    let cutter = block(1.0, 1.0, 1.0).rounded(r).rotate(turn);
    for g in [
        cutter.geometry(),
        (&block(3.0, 3.0, 3.0) - &cutter).geometry(),
    ] {
        for (p, n) in g.positions.iter().zip(&g.normals) {
            let p = turn.inverse() * *p;
            if p.length() < 0.95 {
                let core = p.clamp(Vec3::splat(r - 0.5), Vec3::splat(0.5 - r));
                let want = turn * (p - core).normalize();
                assert!(n.dot(want).abs() > 0.9, "{n} instead of {want}");
            }
        }
    }
    let cut = block(1.0, 1.0, 1.0).chamfered(r);
    // Prisms at the edges
    assert!((cut.volume() - 0.943).abs() < 0.003, "{}", cut.volume());
    // An inner corner stays sharp, and too thin parts go away.
    let l = &block(1.0, 1.0, 1.0) - &block(1.0, 1.0, 2.0).translate(0.5, 0.5, 0.0);
    let round = l.rounded(0.05);
    assert!(round.volume() < l.volume() && round.volume() > l.volume() * 0.97);
    let corner = round
        .geometry()
        .positions
        .iter()
        .map(|p| p.truncate().length())
        .fold(9.0, f32::min);
    assert!(corner < 1e-3, "{corner}");
    assert!(block(1.0, 0.1, 1.0).rounded(0.06).is_empty());
}

#[test]
fn hollow_bodies_have_even_walls() {
    let red = Material::standard(0xff0000);
    let shut = block(1.0, 2.0, 3.0).hollow(0.1);
    close(shut.volume(), 6.0 - 0.8 * 1.8 * 2.8);
    assert_eq!(shut.report().hollows, 1);
    for (side, inside) in [(Vec3::Y, 0.8 * 1.9 * 2.8), (Vec3::NEG_Z, 0.8 * 1.8 * 2.9)] {
        let open = block(1.0, 2.0, 3.0)
            .paint(red.clone())
            .hollow_open(0.1, side);
        let report = open.report();
        assert_eq!(
            (report.pieces, report.hollows, report.holes),
            (1, 0, Some(0)),
            "{report}"
        );
        assert!(
            (open.volume() - (6.0 - inside)).abs() < 2e-3,
            "{}",
            open.volume()
        );
        assert_eq!(open.parts().len(), 1);
        assert!(
            (open.bounds().size() - vec3(1.0, 2.0, 3.0))
                .abs()
                .max_element()
                < 1e-4
        );
    }
    // A round pot, whose walls lean
    let pot = solid(&Geometry::cylinder(0.5, 0.3, 1.0, 48)).hollow_open(0.05, Vec3::Y);
    let report = pot.report();
    assert_eq!((report.pieces, report.holes), (1, Some(0)), "{report}");
    let full = PI / 3.0 * (0.25 + 0.15 + 0.09);
    assert!(
        pot.volume() > 0.2 * full && pot.volume() < 0.35 * full,
        "{}",
        pot.volume()
    );
}

#[test]
fn tubes_become_thinner() {
    let path = [
        vec3(0.0, 0.0, 0.0),
        vec3(0.0, 1.0, 0.0),
        vec3(0.0, 2.0, 0.0),
    ];
    let leg = Geometry::tube_tapered(&path, |t| 0.2 - 0.1 * t, 64)
        .capped()
        .report();
    close(
        leg.volume,
        Geometry::cylinder(0.1, 0.2, 2.0, 64).report().volume,
    );
}

#[test]
fn borders_go_around_with_cut_corners() {
    let window = [
        vec2(-1.0, -0.5),
        vec2(1.0, -0.5),
        vec2(1.0, 0.5),
        vec2(-1.0, 0.5),
    ];
    let bar = |w: f32, h: f32| [vec2(0.0, 0.0), vec2(w, 0.0), vec2(w, h), vec2(0.0, h)];
    // Outside of the shape as a frame, inside as a skirting board, and both the other way around
    for (w, h) in [(0.1, 0.05), (-0.1, 0.05)] {
        for back in [false, true] {
            let mut around = window;
            if back {
                around.reverse();
            }
            let g = Geometry::border(&bar(w, h), &around);
            let report = g.report();
            assert_eq!((report.pieces, report.holes), (1, Some(1)), "{report}");
            close(
                report.volume,
                ((2.0 + 2.0 * w) * (1.0 + 2.0 * w) - 2.0).abs() * h,
            );
            close(report.bounds.size().x, if w > 0.0 { 2.2 } else { 2.0 });
            for t in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| g.positions[i as usize]);
                let n = (b - a).cross(c - a).normalize();
                assert!(n.dot(g.normals[t[0] as usize]) > 0.999);
            }
            close(solid(&g).volume(), report.volume);
        }
    }
}
