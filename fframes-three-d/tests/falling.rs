//! Things fall as real ones do: the numbers are those of a physics book.

use fframes_three_d::*;
use std::sync::Arc;

const G: f32 = 9.81;

fn floor(scene: &mut Scene) -> NodeId {
    let ground = Geometry::cuboid(20.0, 1.0, 20.0);
    scene.add(
        Node::mesh(ground, Material::default())
            .at(0.0, -0.5, 0.0)
            .named("floor"),
    )
}

fn put(scene: &mut Scene, name: &str, g: impl Into<Arc<Geometry>>, at: Vec3) -> NodeId {
    scene.add(
        Node::mesh(g, Material::default())
            .with_position(at)
            .named(name),
    )
}

/// Where a node is at a time.
fn at(falling: &Falling, scene: &Scene, node: NodeId, time: f32) -> Vec3 {
    let mut scene = scene.clone();
    falling.apply(&mut scene, time);
    scene.world_position(node)
}

fn close(got: f32, want: f32, by: f32) {
    assert!((got - want).abs() <= by, "{got} instead of {want} ± {by}");
}

#[test]
fn a_throw_is_a_parabola() {
    let mut scene = Scene::new();
    let ball = put(
        &mut scene,
        "ball",
        Geometry::sphere(0.1, 24, 12),
        vec3(0.0, 50.0, 0.0),
    );
    let falling = Falling::new(&scene, 2.0, [Body::new(ball).speed(3.0, 4.0, 0.0)]);
    for time in [0.0, 0.31, 1.0, 1.77, 2.0] {
        let p = at(&falling, &scene, ball, time);
        close(p.x, 3.0 * time, 0.01);
        close(p.y, 50.0 + 4.0 * time - 0.5 * G * time * time, 0.02);
    }
    let landing = &falling.landings()[0];
    assert!(!landing.is_good() && landing.rest.is_none());
}

#[test]
fn a_ball_bounces_as_high_as_its_bounce_says() {
    for bounce in [0.0, 0.5, 0.8] {
        let mut scene = Scene::new();
        floor(&mut scene);
        let ball = put(
            &mut scene,
            "ball",
            Geometry::sphere(0.1, 32, 16),
            vec3(0.0, 1.1, 0.0),
        );
        let falling = Falling::new(&scene, 3.0, [Body::new(ball).bounce(bounce)]);
        // It falls by 1 m.
        let hit = falling.hits()[0].clone();
        close(hit.time, (2.0 / G).sqrt(), 0.015);
        close(hit.speed, (2.0 * G).sqrt(), 0.1);
        close(hit.at.y, 0.0, 0.01);
        assert_eq!(hit.names, ["ball", "floor"]);
        let again = 2.0 * bounce * hit.speed / G;
        let top = (0..60)
            .map(|i| {
                at(
                    &falling,
                    &scene,
                    ball,
                    hit.time + 0.02 + again * i as f32 / 60.0,
                )
                .y
            })
            .fold(0.0, f32::max);
        close(top - 0.1, bounce * bounce, 0.03);
    }
}

#[test]
fn things_never_win_energy() {
    // A tower that a ball knocks over
    let mut scene = Scene::new();
    floor(&mut scene);
    let cube = Arc::new(Geometry::cuboid(0.2, 0.2, 0.2));
    let mut nodes: Vec<NodeId> = (0..6)
        .map(|i| {
            put(
                &mut scene,
                &format!("cube {i}"),
                cube.clone(),
                vec3(0.0, 0.1 + 0.2 * i as f32, 0.0),
            )
        })
        .collect();
    nodes.push(put(
        &mut scene,
        "ball",
        Geometry::sphere(0.1, 24, 12),
        vec3(-2.0, 0.9, 0.0),
    ));
    let bodies = nodes.iter().map(|n| Body::new(*n));
    let bodies = bodies
        .enumerate()
        .map(|(i, b)| if i == 6 { b.speed(6.0, 0.0, 0.0) } else { b });
    let falling = Falling::new(&scene, 6.0, bodies);
    let mass = |i: usize| {
        if i == 6 {
            4.0 / 3.0 * std::f32::consts::PI * 1e-3
        } else {
            8e-3
        }
    };
    let energy = |time: f32| -> f32 {
        (nodes.iter().enumerate())
            .map(|(i, n)| {
                let (a, b) = (
                    at(&falling, &scene, *n, time),
                    at(&falling, &scene, *n, time + 0.01),
                );
                let v = (b - a).length() / 0.01;
                mass(i) * (G * a.y + 0.5 * v * v)
            })
            .sum()
    };
    let mut before = energy(0.0);
    for i in 1..60 {
        let now = energy(i as f32 * 0.1);
        assert!(now < before + 2e-3, "{now} after {before} at step {i}");
        before = before.min(now);
    }
    assert!(falling.landings().iter().filter(|l| l.is_good()).count() >= 6);
    // The floor holds all.
    for n in &nodes {
        assert!(at(&falling, &scene, *n, 6.0).y > 0.095);
    }
}

#[test]
fn a_tower_stands_still() {
    let mut scene = Scene::new();
    floor(&mut scene);
    // The size of toys, where a millimeter is seen
    let brick = Arc::new(Geometry::cuboid(0.06, 0.03, 0.03));
    let places: Vec<Vec3> = (0..10)
        .map(|i| vec3(0.0, 0.015 + 0.03 * i as f32, 0.0))
        .collect();
    let nodes: Vec<NodeId> = (places.iter())
        .map(|p| put(&mut scene, "brick", brick.clone(), *p))
        .collect();
    let falling = Falling::new(&scene, 5.0, nodes.iter().map(|n| Body::new(*n)));
    for (node, place) in nodes.iter().zip(places) {
        let moved = at(&falling, &scene, *node, 5.0).distance(place);
        assert!(
            moved < 1e-3,
            "moved by {moved} to {}",
            at(&falling, &scene, *node, 5.0)
        );
    }
    for landing in falling.landings() {
        assert!(
            landing.is_good() && landing.rest.unwrap() < 1.5,
            "{landing}"
        );
    }
    assert!(falling.hits().is_empty(), "{:?}", falling.hits());
}

#[test]
fn friction_holds_until_its_angle() {
    // tan(20°) = 0.36
    let angle = 20f32.to_radians();
    for (friction, slides) in [(0.3, true), (0.42, false)] {
        let mut scene = Scene::new();
        let turn = Quat::from_rotation_z(-angle);
        let slope = Node::mesh(Geometry::cuboid(20.0, 1.0, 4.0), Material::default());
        scene.add(
            slope
                .with_rotation(turn)
                .with_position(turn * vec3(0.0, -0.5, 0.0)),
        );
        let cube = Node::mesh(Geometry::cuboid(0.2, 0.1, 0.2), Material::default());
        let cube = scene.add(
            cube.with_rotation(turn)
                .with_position(turn * vec3(0.0, 0.05, 0.0)),
        );
        let falling = Falling::new(&scene, 1.5, [Body::new(cube).friction(friction)]);
        let way = at(&falling, &scene, cube, 1.5).distance(at(&falling, &scene, cube, 0.0));
        let pull = if slides {
            G * (angle.sin() - friction * angle.cos())
        } else {
            0.0
        };
        close(way, 0.5 * pull * 1.5 * 1.5, 0.03);
    }
}

#[test]
fn a_ball_rolls_down_slower_than_it_slides() {
    let angle = 10f32.to_radians();
    let turn = Quat::from_rotation_z(-angle);
    let mut scene = Scene::new();
    let slope = Node::mesh(Geometry::cuboid(20.0, 1.0, 4.0), Material::default());
    scene.add(
        slope
            .with_rotation(turn)
            .with_position(turn * vec3(0.0, -0.5, 0.0)),
    );
    let ball = put(
        &mut scene,
        "ball",
        Geometry::icosahedron(0.1, 5),
        turn * vec3(0.0, 0.1, 0.0),
    );
    let falling = Falling::new(&scene, 1.5, [Body::new(ball).friction(1.0)]);
    let way = at(&falling, &scene, ball, 1.5).distance(at(&falling, &scene, ball, 0.0));
    // 5/7 of a slide, from the inertia of a ball, and 2 % of the friction
    let want = 0.5 * (5.0 / 7.0) * G * (angle.sin() - 0.02 * angle.cos()) * 1.5 * 1.5;
    close(way, want, want * 0.02);
    // On a flat floor it comes to rest.
    let mut scene = Scene::new();
    floor(&mut scene);
    let ball = put(
        &mut scene,
        "ball",
        Geometry::sphere(0.1, 24, 12),
        vec3(0.0, 0.1, 0.0),
    );
    let falling = Falling::new(&scene, 12.0, [Body::new(ball).speed(1.0, 0.0, 0.0)]);
    assert!(falling.landings()[0].is_good(), "{}", falling.landings()[0]);
}

fn mug() -> Geometry {
    let body = Solid::new(&Geometry::cylinder(0.04, 0.04, 0.1, 48)).unwrap();
    let handle = Geometry::torus(0.028, 0.006, 16, 32).translate(0.048, 0.0, 0.0);
    let inside = Solid::new(&Geometry::cylinder(0.036, 0.036, 0.1, 48).translate(0.0, 0.004, 0.0));
    ((body + Solid::new(&handle).unwrap()) - inside.unwrap()).geometry()
}

#[test]
fn a_mug_catches_a_marble() {
    let mut scene = Scene::new();
    floor(&mut scene);
    let cup = put(&mut scene, "mug", mug(), vec3(0.0, 0.055, 0.0));
    let marble = put(
        &mut scene,
        "marble",
        Geometry::sphere(0.008, 24, 12),
        vec3(0.01, 0.3, 0.0),
    );
    let bodies = [
        Body::new(cup).density(2300.0),
        Body::new(marble).density(2500.0),
    ];
    let falling = Falling::new(&scene, 4.0, bodies);
    let (c, m) = (
        at(&falling, &scene, cup, 4.0),
        at(&falling, &scene, marble, 4.0),
    );
    // The mug fell by 5 mm and stands. The marble lies on its bottom of 4 mm.
    close(c.y, 0.05, 1.5e-3);
    close(m.y, 0.012, 2.5e-3);
    assert!(vec2(m.x - c.x, m.z - c.z).length() < 0.03);
    assert!(
        falling
            .hits()
            .iter()
            .any(|h| h.names == ["marble", "mug"] || h.names == ["mug", "marble"])
    );
    for landing in falling.landings() {
        assert!(landing.starts_in.is_none(), "{landing}");
    }
}

#[test]
fn the_same_scene_falls_the_same_way_and_in_any_order() {
    let mut scene = Scene::new();
    floor(&mut scene);
    let cube = Arc::new(Geometry::cuboid(0.1, 0.1, 0.1));
    let nodes: Vec<NodeId> = (0..30)
        .map(|i| {
            let i = i as f32;
            put(
                &mut scene,
                "cube",
                cube.clone(),
                vec3((i * 1.7).sin() * 0.1, 0.2 + i * 0.12, (i * 2.3).cos() * 0.1),
            )
        })
        .collect();
    let run = || Falling::new(&scene, 3.0, nodes.iter().map(|n| Body::new(*n)));
    let (a, b) = (run(), run());
    let forward: Vec<Vec3> = (0..30)
        .map(|i| at(&a, &scene, nodes[i], i as f32 * 0.1))
        .collect();
    let back: Vec<Vec3> = (0..30)
        .rev()
        .map(|i| at(&b, &scene, nodes[i], i as f32 * 0.1))
        .collect();
    assert!(forward.iter().eq(back.iter().rev()));
}

#[test]
fn a_hand_lets_go_and_a_door_pushes() {
    let mut scene = Scene::new();
    floor(&mut scene);
    let hand = scene.add(Node::group().at(0.0, 1.0, 0.0).scaled(2.0));
    let ball = Node::mesh(Geometry::sphere(0.05, 24, 12), Material::default()).named("ball");
    let ball = scene.add_to(hand, ball);
    let door = put(
        &mut scene,
        "door",
        Geometry::cuboid(0.1, 1.0, 1.0),
        vec3(-3.0, 0.5, 3.0),
    );
    let cube = put(
        &mut scene,
        "box",
        Geometry::cuboid(0.2, 0.2, 0.2),
        vec3(-2.5, 0.1, 3.0),
    );
    let pose = |scene: &mut Scene, time: f32| {
        scene[hand].position.x = 2.0 * time;
        scene[door].position.x = -3.0 + time.min(1.0);
    };
    let bodies = [Body::new(ball).from(0.5), Body::new(cube)];
    let falling = Falling::with_pose(&scene, 2.0, bodies, pose);
    let show = |time: f32, node: NodeId| {
        let mut scene = scene.clone();
        pose(&mut scene, time);
        falling.apply(&mut scene, time);
        (
            scene.world_position(node),
            scene.world_matrix(node).to_scale_rotation_translation().0,
        )
    };
    // It moves with the hand, flies on with its speed, and keeps its size.
    close(show(0.4, ball).0.x, 0.8, 1e-4);
    let (p, size) = show(0.8, ball);
    close(p.x, 1.6, 0.02);
    close(p.y, 1.0 - 0.5 * G * 0.09, 0.02);
    close(size.x, 2.0, 1e-3);
    // The door ends at -2 with its middle, and the box is before it.
    assert!(show(2.0, cube).0.x > -1.86, "{}", show(2.0, cube).0);
}

#[test]
fn mistakes_are_said() {
    let mut scene = Scene::new();
    floor(&mut scene);
    let cube = || Geometry::cuboid(0.2, 0.2, 0.2);
    let deep = put(&mut scene, "deep", cube(), vec3(0.0, 0.05, 0.0));
    let lost = put(&mut scene, "lost", cube(), vec3(30.0, 1.0, 0.0));
    let good = put(&mut scene, "good", cube(), vec3(5.0, 0.3, 0.0));
    let falling = Falling::new(&scene, 3.0, [deep, lost, good].map(Body::new));
    let [deep, lost, good] = falling.landings() else {
        panic!()
    };
    let (name, depth) = deep.starts_in.clone().unwrap();
    assert_eq!(name, "floor");
    close(depth, 0.05, 0.01);
    assert!(
        lost.lost.is_some() && lost.to_string().contains("falls out"),
        "{lost}"
    );
    assert!(
        good.is_good() && good.to_string().contains("good lies still"),
        "{good}"
    );
}

#[test]
fn a_flat_floor_and_a_landscape_hold() {
    let mut scene = Scene::new();
    scene.add(Node::mesh(Geometry::floor(4.0, 4.0), Material::default()));
    let bowl = Geometry::floor_segments(2.0, 2.0, 40, 40)
        .displace(|p, _, _| 0.5 * vec2(p.x, p.z).length_squared())
        .translate(10.0, 0.0, 0.0);
    scene.add(Node::mesh(bowl, Material::default()));
    let cube = put(
        &mut scene,
        "cube",
        Geometry::cuboid(0.1, 0.1, 0.1),
        vec3(0.3, 2.0, 0.0),
    );
    let ball = put(
        &mut scene,
        "ball",
        Geometry::sphere(0.05, 24, 12),
        vec3(10.5, 0.2, 0.0),
    );
    let falling = Falling::new(
        &scene,
        8.0,
        [cube, ball].map(|n| Body::new(n).friction(0.8)),
    );
    close(at(&falling, &scene, cube, 8.0).y, 0.05, 2e-3);
    let ball = at(&falling, &scene, ball, 8.0);
    assert!(
        ball.y > 0.0 && vec2(ball.x - 10.0, ball.z).length() < 0.5,
        "{ball}"
    );
}

#[test]
fn hits_are_as_fast_as_the_things_are() {
    // A floor of many plates that are not in their middle, and a heap that is thrown over
    let mut scene = Scene::new();
    let plate = Geometry::cuboid(1.0, 0.05, 1.0).translate(0.0, -0.025, 0.0);
    let places = (0..25)
        .map(|i| Mat4::from_translation(vec3((i % 5) as f32 - 2.0, 0.0, (i / 5) as f32 - 2.0)));
    scene.add(Node::instanced(plate, Material::default(), Instances::new(places)).named("mats"));
    let block = Arc::new(Geometry::rounded_box(0.12, 0.08, 0.12, 0.006, 2));
    let mut nodes = Vec::new();
    for row in 0..5 {
        for i in 0..5 - row {
            let x = (i as f32 - (4 - row) as f32 * 0.5) * 0.125;
            nodes.push(put(
                &mut scene,
                "block",
                block.clone(),
                vec3(x, 0.046 + 0.0801 * row as f32, 0.0),
            ));
        }
    }
    let ball = put(
        &mut scene,
        "ball",
        Geometry::sphere(0.1, 32, 16),
        vec3(0.0, 0.5, 1.8),
    );
    let bodies = nodes.iter().map(|n| Body::new(*n).density(500.0));
    let bodies = bodies.chain([Body::new(ball)
        .bounce(0.6)
        .density(500.0)
        .speed(0.0, 0.0, -3.6)]);
    let falling = Falling::new(&scene, 5.0, bodies);
    nodes.push(ball);
    let fastest = |time: f32| {
        let speed = |n: &NodeId| {
            at(&falling, &scene, *n, time + 0.004).distance(at(&falling, &scene, *n, time - 0.004))
                / 0.008
        };
        nodes.iter().map(speed).fold(0.0, f32::max)
    };
    // sqrt(3.6² + 2 g 0.5 m)
    for i in 1..450 {
        let speed = fastest(i as f32 * 0.01);
        assert!(speed < 4.8, "{speed} at {}", i as f32 * 0.01);
    }
    for hit in falling.hits() {
        assert!(hit.speed < 5.5 && hit.at.y > -0.01, "{hit:?}");
        assert!(hit.time > 0.2 || hit.speed < 0.6, "{hit:?}");
    }
}

#[test]
fn fast_things_do_not_go_through_thin_ones() {
    let mut scene = Scene::new();
    floor(&mut scene);
    put(
        &mut scene,
        "sheet",
        Geometry::cuboid(0.004, 2.0, 2.0),
        vec3(2.0, 1.0, 0.0),
    );
    let ball = put(
        &mut scene,
        "ball",
        Geometry::sphere(0.02, 24, 12),
        vec3(0.0, 1.0, 0.0),
    );
    let falling = Falling::new(&scene, 1.0, [Body::new(ball).speed(30.0, 0.0, 0.0)]);
    let end = at(&falling, &scene, ball, 1.0);
    assert!(end.x < 1.99, "{end}");
}
