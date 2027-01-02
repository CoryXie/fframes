//! Actors keep their feet on the ground, reach what they take, and are in the picture.

use fframes_three_d::*;
use serde_json::{Value, json};

/// A character of bones and a few boxes, 1.6 m tall. It looks to -Z with `old`.
fn person(old: bool) -> Model {
    dressed(old, false)
}

/// `person`, with a long arm of a machine on the back if `machine`.
fn dressed(old: bool, machine: bool) -> Model {
    figure(old, machine, false)
}

/// `dressed`, with thick shoes if `shoes`, and then the plait is as long as a leg.
fn figure(old: bool, machine: bool, shoes: bool) -> Model {
    let side = if old { -1.0 } else { 1.0 };
    // The name, the bone above, and the place from it with +X to the left and +Z to the front
    let mut bones: Vec<(String, Option<usize>, [f32; 3])> = vec![
        ("hips".into(), None, [0.0, 0.88, 0.0]),
        ("spine".into(), Some(0), [0.0, 0.1, 0.0]),
        ("chest".into(), Some(1), [0.0, 0.14, 0.0]),
        ("neck".into(), Some(2), [0.0, 0.22, 0.0]),
        ("head".into(), Some(3), [0.0, 0.08, 0.0]),
    ];
    for (name, x) in [("left", 1.0), ("right", -1.0)] {
        let first = bones.len();
        let mut add = |part: &str, above: usize, at: [f32; 3]| {
            bones.push((
                format!("{name}{part}"),
                Some(above),
                [at[0] * x, at[1], at[2]],
            ));
        };
        add("UpperLeg", 0, [0.08, -0.03, 0.0]);
        add("LowerLeg", first, [0.0, -0.4, 0.0]);
        add("Foot", first + 1, [0.0, -0.38, 0.0]);
        add("Toes", first + 2, [0.0, -0.05, 0.12]);
        add("UpperArm", 2, [0.14, 0.16, 0.0]);
        add("LowerArm", first + 4, [0.24, 0.0, 0.0]);
        // Some characters have more bones than they name.
        add("Twist", first + 5, [0.1, 0.0, 0.0]);
        add("Hand", first + 6, [0.12, 0.0, 0.0]);
    }
    let mut nodes: Vec<Value> = (bones.iter().enumerate())
        .map(|(i, (name, _, at))| {
            let children: Vec<usize> = (0..bones.len())
                .filter(|c| bones[*c].1 == Some(i))
                .collect();
            let mut node =
                json!({ "name": name, "translation": [at[0] * side, at[1], at[2] * side] });
            if !children.is_empty() {
                node["children"] = json!(children);
            }
            node
        })
        .collect();
    // A triangle from the soles to the top of the hair
    let mesh = nodes.len();
    nodes.push(json!({ "name": "body", "mesh": 0 }));
    // A plait
    let hair = nodes.len();
    nodes.push(
        json!({ "name": "hair", "translation": [0.0, 0.1, -0.08 * side], "children": [hair + 1] }),
    );
    nodes.push(
        json!({ "name": "hairEnd", "translation": [0.0, if shoes { -0.9 } else { -0.3 }, 0.0] }),
    );
    nodes[4]["children"] = json!([hair]);
    if machine {
        let arm = nodes.len();
        for (i, at) in [[0.0, 0.1, -0.1], [0.0, 0.0, -0.3], [0.0, 0.0, -0.3]]
            .iter()
            .enumerate()
        {
            let mut node =
                json!({ "name": format!("arm{i}"), "translation": [at[0], at[1], at[2] * side] });
            if i < 2 {
                node["children"] = json!([arm + i + 1]);
            }
            nodes.push(node);
        }
        // The chest has it besides the neck and the arms.
        nodes[2]["children"]
            .as_array_mut()
            .unwrap()
            .push(json!(arm));
    }
    let mut floats = vec![-0.1f32, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.62, 0.0];
    // The sides of the heels and of the tips of the shoes, from the ankle and from the toes
    let z = side;
    for [back, front, top, sole] in [[-0.07, 0.12, 0.05, -0.07], [0.0, 0.1, 0.03, -0.02]] {
        floats.extend([
            0.0,
            sole,
            back * z,
            0.0,
            sole,
            front * z,
            0.0,
            top,
            front * z,
        ]);
    }
    if shoes {
        for (i, (name, _, _)) in bones.iter().enumerate() {
            let part = ["Foot", "Toes"].iter().position(|p| name.ends_with(p));
            if let Some(part) = part {
                nodes[i]["mesh"] = json!(part + 1);
            }
        }
    }
    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let data = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    };
    let extension = if old {
        let list: Vec<Value> = (bones.iter().enumerate())
            .filter(|(_, b)| !b.0.ends_with("Twist"))
            .map(|(i, b)| json!({ "bone": b.0, "node": i }))
            .collect();
        json!({ "VRM": { "humanoid": { "humanBones": list } } })
    } else {
        let list: serde_json::Map<String, Value> = (bones.iter().enumerate())
            .filter(|(_, b)| !b.0.ends_with("Twist"))
            .map(|(i, b)| (b.0.clone(), json!({ "node": i })))
            .collect();
        let joints = json!([
            { "node": hair, "stiffness": 0.6, "dragForce": 0.4, "hitRadius": 0.02 }, { "node": hair + 1 },
        ]);
        json!({
            "VRMC_vrm": { "humanoid": { "humanBones": list } },
            "VRMC_springBone": { "springs": [{ "joints": joints }] },
        })
    };
    let file = json!({
        "asset": { "version": "2.0" },
        "extensions": extension,
        "scene": 0,
        "scenes": [{ "nodes": [0, mesh] }],
        "buffers": [{ "byteLength": 108, "uri": format!("data:application/octet-stream;base64,{data}") }],
        "bufferViews": [{ "buffer": 0, "byteLength": 108 }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [-0.1, 0.0, 0.0], "max": [0.1, 1.62, 0.0] },
            { "bufferView": 0, "byteOffset": 36, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, -0.07, (-0.07 * z).min(0.12 * z)], "max": [0.0, 0.05, (-0.07 * z).max(0.12 * z)] },
            { "bufferView": 0, "byteOffset": 72, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, -0.02, (0.0 * z).min(0.1 * z)], "max": [0.0, 0.03, (0.0 * z).max(0.1 * z)] }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] },
            { "primitives": [{ "attributes": { "POSITION": 1 } }] },
            { "primitives": [{ "attributes": { "POSITION": 2 } }] }],
        "nodes": nodes,
    });
    Model::from_gltf(file.to_string().as_bytes()).unwrap()
}

/// A floor, a table with a cup, and a wall on the audience's left.
fn set() -> (Scene, NodeId) {
    let mut s = Scene::new();
    let mut add = |name: &str, g: Geometry, at: Vec3| {
        s.add(
            Node::mesh(g, Material::default())
                .with_position(at)
                .named(name),
        )
    };
    add(
        "floor",
        Geometry::cuboid(8.0, 0.1, 8.0),
        vec3(0.0, -0.05, 0.0),
    );
    add(
        "table",
        Geometry::cuboid(0.8, 0.04, 0.6),
        vec3(0.0, 0.33, 0.0),
    );
    add(
        "leg",
        Geometry::cuboid(0.1, 0.31, 0.1),
        vec3(0.0, 0.155, 0.0),
    );
    let cup = add(
        "cup",
        Geometry::cylinder(0.035, 0.035, 0.08, 24),
        vec3(-0.25, 0.39, 0.1),
    );
    (s, cup)
}

/// The places of bones of an actor for each 1/60 s.
fn bone(film: &Film, name: &str, bone: &str, from: f32, to: f32) -> Vec<Vec3> {
    (0..((to - from) * 60.0) as usize)
        .map(|i| {
            let scene = film.scene(from + i as f32 / 60.0);
            let root = scene.find(name).unwrap();
            let is = |id: &NodeId| scene[*id].name.as_deref() == Some(bone);
            let id = scene.descendants(root).into_iter().find(is).unwrap();
            scene.world_position(id)
        })
        .collect()
}

#[test]
fn feet_do_not_slide_and_marks_are_met() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play
            .cast("A", person(old), vec3(-2.5, 0.0, 2.0), vec3(0.0, 0.0, 2.0))
            .unwrap();
        let end = play.walk(a, 0.5, &[vec3(0.0, 0.0, 2.2), vec3(1.6, 0.0, 0.8)]);
        let end = play.turn(a, end, Vec3::ZERO);
        let film = play.ready(end + 1.0);
        let hips = bone(&film, "A", "hips", 0.0, end + 1.0);
        assert!(
            hips.last()
                .unwrap()
                .with_y(0.0)
                .distance(vec3(1.6, 0.0, 0.8))
                < 0.04
        );
        for w in hips.windows(2) {
            assert!(w[0].distance(w[1]) * 60.0 < 1.8, "the body jumps");
            assert!((0.78..0.9).contains(&w[0].y), "{}", w[0]);
        }
        for name in ["leftFoot", "rightFoot"] {
            let top = bone(&film, "A", name, 0.0, end + 1.0)
                .iter()
                .fold(0f32, |t, p| t.max(p.y));
            assert!((0.12..0.26).contains(&top), "{name} is raised to {top}");
        }
        // The balls of the feet stay on one place while they are down, in the picture as well.
        let feet = ["leftToes", "rightToes"].map(|n| bone(&film, "A", n, 0.0, end + 1.0));
        for i in 1..feet[0].len() {
            let slides = feet
                .iter()
                .map(|f| f[i].distance(f[i - 1]))
                .fold(f32::MAX, f32::min);
            assert!(
                slides < 0.003,
                "both feet slide at {}: {slides}",
                i as f32 / 60.0
            );
            assert!(
                feet.iter().all(|f| f[i].y > -0.01),
                "a foot is in the ground"
            );
        }
    }
}

#[test]
fn people_sit_and_kneel_where_they_should() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play
            .cast("A", person(old), vec3(-2.0, 0.0, 1.0), Vec3::ZERO)
            .unwrap();
        let t = play.kneel(a, 0.0, vec3(-0.8, 0.05, 0.0), Vec3::ZERO);
        let up = play.stand(a, t + 1.0);
        let seat = play.sit(a, up, vec3(1.5, 0.42, 1.0), vec3(1.5, 0.0, 3.0));
        let film = play.ready(seat + 1.0);
        let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
        let hips = at("hips", t + 0.5);
        assert!(
            hips.with_y(0.0).distance(vec3(-0.8, 0.0, 0.0)) < 0.05,
            "{hips}"
        );
        assert!((0.15..0.35).contains(&(hips.y - 0.05)), "{hips}");
        for part in ["left", "right"] {
            // Knees to the table and on the cushion, the feet under the body
            let knee = at(&format!("{part}LowerLeg"), t + 0.5);
            assert!(
                knee.x > hips.x + 0.2 && (0.05..0.2).contains(&knee.y),
                "{knee}"
            );
            let ankle = at(&format!("{part}Foot"), t + 0.5);
            assert!((ankle.x - hips.x).abs() < 0.2, "{ankle} under {hips}");
        }
        let hips = at("hips", seat + 0.5);
        assert!(
            hips.with_y(0.0).distance(vec3(1.5, 0.0, 1.0)) < 0.05,
            "{hips}"
        );
        assert!((0.48..0.62).contains(&hips.y), "{hips}");
        assert!(at("leftFoot", seat + 0.5).z > hips.z + 0.2);
        // Nothing jumps on the way.
        for name in ["hips", "head", "leftHand", "rightLowerLeg"] {
            for w in bone(&film, "A", name, 0.0, seat + 1.0).windows(2) {
                let speed = w[0].distance(w[1]) * 60.0;
                assert!(speed < 4.5, "{name} jumps: {speed} m/s");
            }
        }
    }
}

#[test]
fn a_cup_goes_along_with_the_hand() {
    for old in [false, true] {
        let (scene, cup) = set();
        let start = scene.world_position(cup);
        let mut play = Play::new(scene);
        let a = play
            .cast("A", person(old), vec3(-1.5, 0.0, 0.5), Vec3::ZERO)
            .unwrap();
        let t0 = play.kneel(a, 0.0, vec3(-0.75, 0.0, 0.0), Vec3::ZERO);
        let has = play.take(a, t0, Hand::Right, cup);
        let drunk = play.sip(a, has, Hand::Right);
        let end = play.put(a, drunk, Hand::Right, vec3(-0.2, 0.35, -0.15));
        let film = play.ready(end + 0.5);
        let place = |t: f32| film.scene(t).world_position(cup);
        assert!(place(t0).distance(start) < 1e-4);
        let head = bone(&film, "A", "head", has + 1.3, has + 1.32)[0];
        assert!(
            place(has + 1.3).distance(head) < 0.2,
            "it does not come to the mouth"
        );
        assert!(
            place(end).distance(vec3(-0.2, 0.39, -0.15)) < 1e-3,
            "{}",
            place(end)
        );
        let mut last = place(0.0);
        for i in 1..(end * 60.0) as usize {
            let now = place(i as f32 / 60.0);
            let step = now.distance(last);
            assert!(
                step < 0.05,
                "the cup jumps by {step} at {}",
                i as f32 / 60.0
            );
            last = now;
        }
    }
}

#[test]
fn shots_have_the_faces_in_them() {
    let (mut scene, _) = set();
    // A screen where the camera of a close shot would like to be
    scene.add(
        Node::mesh(Geometry::cuboid(0.05, 2.5, 1.0), Material::default())
            .at(-0.2, 1.25, 1.4)
            .named("screen"),
    );
    let mut play = Play::new(scene);
    let a = play
        .cast(
            "A",
            person(false),
            vec3(-1.2, 0.0, 0.4),
            vec3(1.2, 0.0, 0.4),
        )
        .unwrap();
    let b = play
        .cast("B", person(true), vec3(1.2, 0.0, 0.4), vec3(-1.2, 0.0, 0.4))
        .unwrap();
    play.look(a, 0.0, Look::Role(b));
    play.look(b, 0.0, Look::Role(a));
    let shots = [
        Shot::Wide,
        Shot::Two(a, b),
        Shot::Medium(a),
        Shot::Close(b),
        Shot::Over(a, b),
        Shot::Close(a),
    ];
    for (i, shot) in shots.iter().enumerate() {
        play.cut(i as f32, shot.clone());
    }
    let film = play.ready(6.0);
    let cast: [&[&str]; 6] = [&["A", "B"], &["A", "B"], &["A"], &["B"], &["B"], &["A"]];
    let mut sides = Vec::new();
    for (i, names) in cast.iter().enumerate() {
        let (scene, camera) = film.at(i as f32 + 0.5);
        assert!(
            camera.position.y > 0.2 && camera.position.z > 0.0,
            "{i}: {}",
            camera.position
        );
        for name in *names {
            let head = bone(&film, name, "head", i as f32 + 0.5, i as f32 + 0.52)[0];
            for y in [-0.02, 0.18] {
                let p = camera.project(head + Vec3::Y * y, 1600.0, 900.0).unwrap();
                assert!(
                    (40.0..1560.0).contains(&p.x) && (10.0..890.0).contains(&p.y),
                    "{name} in {i}: {p}"
                );
            }
        }
        // A stays left of B in all shots with both.
        if names.len() == 2 {
            let x = |n: &str| {
                camera
                    .project(scene.world_position(scene.find(n).unwrap()), 1.0, 1.0)
                    .unwrap()
                    .x
            };
            sides.push(x("A") < x("B"));
        }
    }
    assert_eq!(sides, [true, true]);
}

#[test]
fn eyes_meet_and_waves_end() {
    let mut play = Play::new(set().0);
    let a = play
        .cast(
            "A",
            person(false),
            vec3(-1.0, 0.0, 1.0),
            vec3(-1.0, 0.0, 3.0),
        )
        .unwrap();
    let b = play
        .cast("B", person(true), vec3(1.0, 0.0, 1.5), vec3(1.0, 0.0, 3.0))
        .unwrap();
    play.look(a, 0.5, Look::Role(b));
    let end = play.gesture(a, 1.0, Gesture::Wave);
    let film = play.ready(5.0);
    let front = |t: f32| {
        let scene = film.scene(t);
        let root = scene.find("A").unwrap();
        let is = |id: &NodeId| scene[*id].name.as_deref() == Some("head");
        let id = scene.descendants(root).into_iter().find(is).unwrap();
        scene
            .world_matrix(id)
            .transform_vector3(Vec3::Z)
            .normalize()
    };
    assert!(front(0.2).z > 0.99);
    // B is to the left of A, and the head goes most of the way.
    assert!(front(2.0).x > 0.75, "{}", front(2.0));
    let hand = bone(&film, "A", "rightHand", 0.0, 5.0);
    let high = |t: f32| hand[(t * 60.0) as usize].y;
    assert!(high(0.5) < 1.0 && high(2.0) > 1.2 && high(end + 0.1) < 1.0);
    let Err(error) = play_without_bones() else {
        panic!()
    };
    assert!(error.to_string().contains("hips"));
}

fn play_without_bones() -> Result<Role, CastError> {
    let model = Model::from_gltf(br#"{ "asset": { "version": "2.0" } }"#).unwrap();
    Play::new(Scene::new()).cast("box", model, Vec3::ZERO, Vec3::Z)
}

/// A voice: a buzz with the tones of the vowel A in each of these times.
fn voice(seconds: f32, loud: &[(f32, f32)]) -> Vec<f32> {
    let rate = 24_000.0;
    (0..(seconds * rate) as usize)
        .map(|i| {
            let t = i as f32 / rate;
            if !loud.iter().any(|(a, b)| (*a..*b).contains(&t)) {
                return 0.0;
            }
            let tone = |hz: f32| {
                let near = |f: f32| (-((hz - f) / 130.0).powi(2)).exp();
                near(800.0) + 0.7 * near(1250.0) + 0.05
            };
            let sum: f32 = (1..20)
                .map(|k| k as f32 * 200.0)
                .map(|hz| tone(hz) * (t * hz * std::f32::consts::TAU).sin())
                .sum();
            sum * 0.15
        })
        .collect()
}

fn scene_with_two() -> (Play, Role, Role) {
    let mut play = Play::new(set().0);
    let a = play
        .cast(
            "Aoi",
            person(false),
            vec3(-0.9, 0.0, 0.8),
            vec3(0.9, 0.0, 0.8),
        )
        .unwrap();
    let b = play
        .cast(
            "Ren",
            person(true),
            vec3(0.9, 0.0, 0.8),
            vec3(-0.9, 0.0, 0.8),
        )
        .unwrap();
    (play, a, b)
}

#[test]
fn lines_follow_each_other_with_subtitles_and_sound() {
    let (mut play, a, b) = scene_with_two();
    let first = Line::new("お茶をどうぞ。", &voice(1.5, &[(0.0, 1.5)]), 24_000);
    let long = "むかしむかし、あるところに、おじいさんとおばあさんが住んでいました。おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に行きました。";
    let second = Line::new(long, &voice(6.0, &[(0.0, 2.8), (3.2, 6.0)]), 24_000);
    let end = play.talk(1.0, &[(a, &first), (b, &second)]);
    assert!((end - (1.0 + 1.5 + 0.35 + 6.0)).abs() < 0.01, "{end}");
    // Nobody says two things at once.
    assert!(play.say(a, 1.2, &first) > 2.5 + 1.5);
    play.direct();
    let film = play.ready(end + 1.5);
    let subtitles = film.subtitles();
    let whole: String = subtitles
        .iter()
        .filter(|s| s.name == "Ren")
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(whole, long);
    assert!(
        subtitles.iter().all(|s| s.text.chars().count() <= 40),
        "{subtitles:?}"
    );
    assert!(subtitles.iter().any(|s| s.text.ends_with("いました。")));
    assert_eq!(film.subtitle(1.2).unwrap().text, "お茶をどうぞ。");
    assert!(film.subtitle(0.5).is_none());
    assert!(
        film.vtt()
            .starts_with("WEBVTT\n\n00:00:01.000 --> 00:00:02.600\n<v Aoi>お茶")
            && film.vtt().contains("<v Aoi>お茶")
    );

    // The voice is where the line is, in a file that can be read again.
    let wav = film.wav();
    let track = Line::from_wav("", &wav).unwrap();
    assert!((track.seconds() - end).abs() < 0.1 && (wav.len() - 44) as f32 / 96_000.0 > end + 1.4);
    let loud = |from: f32, to: f32| {
        let at = |t: f32| 44 + (t * 48_000.0) as usize * 2;
        wav[at(from)..at(to)]
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs())
            .max()
            .unwrap()
    };
    assert_eq!(loud(0.0, 0.99), 0);
    assert!(loud(1.0, 1.05) > 500);

    // The cuts: all first, never too short, a face for each speaker.
    let shots: Vec<_> = film.shots().map(|(a, b, s)| (a, b, s.clone())).collect();
    assert!(matches!(shots[0].2, Shot::Wide | Shot::Two(..)));
    assert!(shots.iter().all(|(a, b, _)| b - a > 0.99), "{shots:?}");
    assert!(
        shots
            .iter()
            .any(|s| matches!(s.2, Shot::Over(_, r) | Shot::Close(r) if r == b))
    );
}

#[test]
fn mouths_and_heads_move_with_the_voice() {
    let (mut play, a, b) = scene_with_two();
    // Quiet, a word, quiet, a word
    let line = Line::new("あ、あ", &voice(3.6, &[(0.5, 1.2), (2.4, 3.1)]), 24_000);
    play.say(a, 1.0, &line);
    let film = play.ready(6.0);
    let mouth = |t: f32| film.mouth(a, t).open;
    // Within a frame of the sound
    for (t, open) in [
        (1.4, false),
        (1.6, true),
        (2.1, true),
        (2.4, false),
        (3.3, false),
        (3.5, true),
        (4.0, true),
        (4.3, false),
    ] {
        assert_eq!(mouth(t) > 0.25, open, "{} at {t}", mouth(t));
    }
    assert!(film.mouth(b, 2.0).open < 0.01);
    // Ren looks at Aoi, and nods in the pause.
    let down = |name: &str, t: f32| {
        let scene = film.scene(t);
        let root = scene.find(name).unwrap();
        let is = |id: &NodeId| scene[*id].name.as_deref() == Some("head");
        let id = scene.descendants(root).into_iter().find(is).unwrap();
        let front = if name == "Ren" { Vec3::NEG_Z } else { Vec3::Z };
        -scene
            .world_matrix(id)
            .transform_vector3(front)
            .normalize()
            .y
    };
    let nod = down("Ren", 4.42) - down("Ren", 3.9);
    assert!(nod > 0.08, "{nod}");
}

#[test]
fn sounds_of_all_kinds_are_read() {
    let wav = |kind: u16, bits: u16, channels: u16, data: &[u8]| {
        let mut w = b"RIFF\0\0\0\0WAVE".to_vec();
        // Something else comes first.
        w.extend(b"LIST\x03\0\0\0abc\0fmt \x10\0\0\0");
        w.extend(kind.to_le_bytes());
        w.extend(channels.to_le_bytes());
        w.extend(8000u32.to_le_bytes());
        w.extend(0u32.to_le_bytes());
        w.extend(0u16.to_le_bytes());
        w.extend(bits.to_le_bytes());
        w.extend(b"data");
        w.extend((data.len() as u32).to_le_bytes());
        w.extend(data);
        w
    };
    for (bits, channels) in [(8, 1), (16, 1), (16, 2), (24, 2), (32, 1)] {
        let data = vec![0u8; 8000 * bits as usize / 8 * channels as usize];
        let line = Line::from_wav("", &wav(1, bits, channels, &data)).unwrap();
        assert!((line.seconds() - 1.0).abs() < 1e-4);
    }
    assert_eq!(
        Line::from_wav("", b"ID3...").unwrap_err(),
        SoundError::NoWav
    );
    assert_eq!(
        Line::from_wav("", &wav(2, 4, 1, &[0; 100])).unwrap_err(),
        SoundError::NoWav
    );
    assert_eq!(
        Line::from_wav("", &wav(6, 8, 1, &[0; 100])).unwrap_err(),
        SoundError::Packed
    );
}

fn kinds(film: &Film) -> Vec<FlawKind> {
    film.review().into_iter().map(|f| f.kind).collect()
}

#[test]
fn a_good_film_has_no_flaws() {
    let (mut play, a, b) = scene_with_two();
    let line = |s: f32| {
        Line::new(
            "お茶をどうぞ、おいしいですよ。",
            &voice(s, &[(0.1, s)]),
            24_000,
        )
    };
    play.gesture(b, 0.2, Gesture::Bow);
    let t = play.talk(0.5, &[(a, &line(2.0)), (b, &line(2.5)), (a, &line(2.0))]);
    let t = play.kneel(a, t, vec3(-0.75, 0.0, 0.0), Vec3::ZERO);
    let cup = play.set().find("cup").unwrap();
    let t = play.take(a, t, Hand::Right, cup);
    let t = play.sip(a, t, Hand::Right);
    let t = play.say(b, t, &line(2.0));
    play.direct();
    let film = play.ready(t + 1.0);
    let flaws = film.review();
    assert!(
        flaws.is_empty(),
        "{}",
        flaws
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn planted_mistakes_are_found() {
    let line = Line::new("お茶をどうぞ。", &voice(2.0, &[(0.1, 1.9)]), 24_000);

    // Through the table, and out of the picture of a camera that stands still
    let (mut play, a, b) = scene_with_two();
    let t = play.walk(
        a,
        0.0,
        &[
            vec3(-0.6, 0.0, 0.0),
            vec3(0.6, 0.0, 0.0),
            vec3(3.0, 0.0, -2.5),
        ],
    );
    play.cut(0.0, Shot::Close(b));
    play.cut(1.0, Shot::Over(b, a));
    let found = kinds(&play.ready(t));
    assert!(
        found.contains(&FlawKind::Inside {
            name: "Aoi".into(),
            thing: "table".into()
        }),
        "{found:?}"
    );
    assert!(
        found.contains(&FlawKind::OutOfPicture { name: "Aoi".into() }),
        "{found:?}"
    );

    // Sounds
    let (mut play, a, b) = scene_with_two();
    play.say(a, 0.0, &line);
    play.say(b, 0.5, &line);
    play.say(a, 4.0, &line);
    let found = kinds(&play.ready(5.0));
    assert!(
        found.contains(&FlawKind::AtOnce {
            a: "Aoi".into(),
            b: "Ren".into()
        }),
        "{found:?}"
    );
    assert!(found.iter().any(|f| matches!(f, FlawKind::CutOff { name, by } if name == "Aoi" && (*by - 0.95).abs() < 0.01)), "{found:?}");

    // A cup that is too far away, a wait, a short shot, and someone in the way
    let (mut play, a, b) = scene_with_two();
    let far = play.set().find("cup").unwrap();
    let t = play.walk(a, 0.0, &[vec3(-2.5, 0.0, 0.8)]);
    let t = play.take(a, t, Hand::Left, far);
    play.cut(0.0, Shot::Wide);
    play.cut(t + 2.0, Shot::Close(b));
    play.cut(t + 2.3, Shot::Wide);
    let film = play.ready(t + 6.0);
    let found = kinds(&film);
    assert!(
        found
            .iter()
            .any(|f| matches!(f, FlawKind::TooFar { by, .. } if *by > 0.5)),
        "{found:?}"
    );
    assert!(
        found.contains(&FlawKind::Still)
            && found.contains(&FlawKind::Short {
                shot: "Close".into()
            }),
        "{found:?}"
    );
    let text = film
        .review()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("cm too far away. Go nearer first"), "{text}");

    // A camera behind a board, one from behind, one in the floor
    let (mut scene, _) = set();
    scene.add(
        Node::mesh(Geometry::cuboid(1.0, 1.0, 0.05), Material::default())
            .at(-0.9, 1.4, 2.0)
            .named("board"),
    );
    let mut play = Play::new(scene);
    let a = play
        .cast(
            "Aoi",
            person(false),
            vec3(-0.9, 0.0, 0.8),
            vec3(-0.9, 0.0, 5.0),
        )
        .unwrap();
    play.say_to(a, None, 0.0, &line);
    play.say_to(a, None, 2.0, &line);
    play.say_to(a, None, 4.0, &line);
    let camera = |x: f32, y: f32, z: f32| {
        Shot::Fixed(
            Camera::perspective(40.0)
                .at(x, y, z)
                .look_at(vec3(-0.9, 1.4, 0.8)),
        )
    };
    play.cut(0.0, camera(-0.9, 1.4, 4.0));
    play.cut(2.0, camera(-0.9, 1.4, -2.0));
    play.cut(4.0, camera(0.0, -0.05, 2.0));
    let found = kinds(&play.ready(6.2));
    let name = String::from("Aoi");
    assert!(
        found.contains(&FlawKind::Hidden { name: name.clone() }),
        "{found:?}"
    );
    assert!(found.contains(&FlawKind::FromBehind { name }), "{found:?}");
    assert!(
        found.contains(&FlawKind::Camera {
            thing: "floor".into()
        }),
        "{found:?}"
    );
    // The board hangs in the air.
    assert!(
        found
            .iter()
            .any(|f| matches!(f, FlawKind::Set(Finding::Loose { .. }))),
        "{found:?}"
    );
}

#[test]
fn falling_things_are_part_of_a_play() {
    let mut scene = set().0;
    let ball = scene.add(
        Node::mesh(Geometry::sphere(0.1, 24, 12), Material::default())
            .at(-2.5, 0.1, 1.5)
            .named("ball"),
    );
    let build = |shot: fn(Role) -> Shot| {
        let mut play = Play::new(scene.clone());
        let a = play
            .cast(
                "Aoi",
                person(false),
                vec3(0.0, 0.0, 0.8),
                vec3(0.0, 0.0, 3.0),
            )
            .unwrap();
        play.fall(Body::new(ball).from(1.0).speed(2.0, 0.0, 0.0));
        play.look(a, 0.8, Look::Node(ball));
        play.cut(0.0, shot(a));
        play.ready(3.0)
    };
    let film = build(|_| {
        Shot::Fixed(
            Camera::perspective(50.0)
                .at(0.0, 1.2, 6.0)
                .look_at(vec3(0.0, 0.8, 0.0)),
        )
    });
    let place = |t: f32| film.scene(t).world_position(ball);
    assert!(place(0.9).distance(vec3(-2.5, 0.1, 1.5)) < 1e-4);
    assert!(place(2.0).x > -1.1, "{}", place(2.0));
    // The head follows it from the right to the left of the picture.
    let front = |t: f32| {
        let scene = film.scene(t);
        let root = scene.find("Aoi").unwrap();
        let is = |id: &NodeId| scene[*id].name.as_deref() == Some("head");
        let id = scene.descendants(root).into_iter().find(is).unwrap();
        scene
            .world_matrix(id)
            .transform_vector3(Vec3::Z)
            .normalize()
            .x
    };
    assert!(
        front(1.4) < -0.5 && front(3.0) > front(1.4) + 0.5,
        "{} {}",
        front(1.4),
        front(3.0)
    );
    let unseen = |film: &Film| {
        kinds(film)
            .iter()
            .any(|k| matches!(k, FlawKind::Unseen { name, .. } if name == "ball"))
    };
    assert!(!unseen(&film) && unseen(&build(Shot::Close)));
}

#[test]
fn moves_outside_of_the_picture_are_said() {
    let (mut play, a, b) = scene_with_two();
    play.gesture(a, 1.0, Gesture::Wave);
    play.kneel(b, 0.5, vec3(1.2, 0.0, 0.3), Vec3::ZERO);
    play.cut(0.0, Shot::Close(a));
    let found = kinds(&play.ready(8.0));
    let has = |who: &str, does: &str| {
        found.contains(&FlawKind::Unseen {
            name: who.into(),
            what: does.into(),
        })
    };
    assert!(has("Aoi", "waves") && has("Ren", "sits down"), "{found:?}");
}

#[test]
fn silence_at_the_end_of_a_voice_is_cut() {
    let line = Line::new("あ", &voice(3.0, &[(0.0, 1.0)]), 24_000);
    assert!((line.seconds() - 1.05).abs() < 0.02, "{}", line.seconds());
    assert!(Line::new("", &vec![0.0; 24_000], 24_000).seconds() > 0.9);
}

/// A floor, a stair of 5 steps up to a landing, and a slope down from it.
fn stair() -> Scene {
    let mut s = Scene::new();
    let mut add = |name: &str, g: Geometry, at: Vec3, tilt: f32| {
        let mut n = Node::mesh(g, Material::default())
            .with_position(at)
            .named(name);
        n.rotation = Quat::from_rotation_z(tilt);
        s.add(n);
    };
    let floor = Geometry::cuboid(20.0, 0.1, 6.0);
    add("floor", floor, vec3(0.0, -0.05, 0.0), 0.0);
    for i in 0..5 {
        let high = 0.17 * (i + 1) as f32;
        let at = vec3(0.28 * i as f32 + 0.14, high / 2.0, 0.0);
        add("tread", Geometry::cuboid(0.28, high, 2.0), at, 0.0);
    }
    add(
        "landing",
        Geometry::cuboid(1.6, 0.85, 2.0),
        vec3(2.2, 0.425, 0.0),
        0.0,
    );
    // From (3, 0.85) down to the floor at 15 degrees
    let (tilt, long) = (-15f32.to_radians(), 0.85 / 15f32.to_radians().sin());
    let middle = vec3(3.0 + long * tilt.cos() / 2.0, 0.425, 0.0);
    let down = Quat::from_rotation_z(tilt) * vec3(0.0, -0.05, 0.0);
    add(
        "slope",
        Geometry::cuboid(long, 0.1, 2.0),
        middle + down,
        tilt,
    );
    s
}

#[test]
fn stairs_and_slopes_are_walked() {
    let height = |x: f32| match x {
        x if x < 0.0 => 0.0,
        x if x < 1.4 => 0.17 * ((x / 0.28).floor() + 1.0),
        x if x < 3.0 => 0.85,
        x => (0.85 - (x - 3.0) * 15f32.to_radians().tan()).max(0.0),
    };
    for (from, to) in [(-1.5, 7.5), (7.5, -1.5)] {
        let mut play = Play::new(stair());
        let a = play
            .cast("A", person(false), vec3(from, 0.0, 0.0), vec3(to, 0.0, 0.0))
            .unwrap();
        let end = play.walk(a, 0.3, &[vec3(to, 0.0, 0.0)]);
        assert!((7.0..15.0).contains(&end), "{end}");
        let film = play.ready(end + 0.5);
        let hips = bone(&film, "A", "hips", 0.0, end + 0.5);
        for w in hips.windows(2) {
            assert!(w[0].distance(w[1]) * 60.0 < 2.0, "the body jumps");
            let high = w[0].y - height(w[0].x);
            assert!((0.6..1.1).contains(&high), "{high} over the ground");
        }
        assert!((hips.last().unwrap().x - to).abs() < 0.03);
        let feet = ["leftToes", "rightToes"].map(|n| bone(&film, "A", n, 0.0, end + 0.5));
        let heels = ["leftFoot", "rightFoot"].map(|n| bone(&film, "A", n, 0.0, end + 0.5));
        for i in 1..feet[0].len() {
            let slides = (feet.iter())
                .map(|f| f[i].distance(f[i - 1]))
                .fold(f32::MAX, f32::min);
            assert!(
                slides < 0.003,
                "both feet slide at {}: {slides}",
                i as f32 / 60.0
            );
            for (toe, heel) in feet.iter().zip(&heels) {
                // The toes are 2 cm above the sole, and the ankle 7 cm.
                let deep = height(toe[i].x) - toe[i].y;
                assert!(deep < 0.005, "toes {deep} in the ground at {}", toe[i]);
                let deep = height(heel[i].x) - heel[i].y;
                assert!(deep < 0.0, "an ankle {deep} in the ground at {}", heel[i]);
            }
        }
        assert!(
            film.review().iter().all(|f| matches!(
                f.kind,
                FlawKind::Set(_) | FlawKind::Still | FlawKind::Long { .. }
            )),
            "{:?}",
            film.review()
        );
    }
}

/// Two people who look at each other, `apart` meters from each other.
fn pair(set: Scene, apart: f32) -> (Play, Role, Role) {
    let (left, right) = (vec3(-apart / 2.0, 0.0, 1.0), vec3(apart / 2.0, 0.0, 1.0));
    let mut play = Play::new(set);
    let a = play.cast("A", person(false), left, right).unwrap();
    let b = play.cast("B", person(true), right, left).unwrap();
    (play, a, b)
}

/// The largest speed of a bone in m/s, and the least distance that one of the feet slides.
fn fastest(film: &Film, name: &str, joint: &str) -> f32 {
    let all = bone(film, name, joint, 0.0, film.seconds());
    let steps = all.windows(2).map(|w| w[0].distance(w[1]) * 60.0);
    steps.fold(0.0, f32::max)
}

#[test]
fn a_box_is_carried_in_both_hands_and_given_on() {
    let mut set = set().0;
    let mesh = Node::mesh(Geometry::cuboid(0.3, 0.2, 0.24), Material::default());
    let id = set.add(mesh.at(-0.4, 0.9, 1.0).named("box"));
    let (mut play, a, b) = pair(set, 1.5);
    let has = play.take(a, 0.2, Hand::Both, id);
    let near = play.walk(b, 0.2, &[vec3(0.12, 0.0, 1.0)]);
    let given = play.give(a, has.max(near), Hand::Both, b, Hand::Both);
    let away = play.walk(b, given, &[vec3(1.8, 0.0, 1.0)]);
    let down = play.put(b, away, Hand::Both, vec3(2.15, 0.6, 1.0));
    let film = play.ready(down + 0.5);
    let place = |t: f32| film.scene(t).world_position(id);
    // It is between the hands, which are as far from each other as it is wide.
    for (who, t) in [("A", has), ("B", away)] {
        let [l, r] = ["leftHand", "rightHand"].map(|h| bone(&film, who, h, t, t + 0.02)[0]);
        let wide = l.distance(r);
        assert!((0.24..0.42).contains(&wide), "{who} at {t}: {wide}");
        let middle = (l + r) * 0.5;
        assert!(
            middle.distance(place(t)) < 0.17,
            "{who} has it at {}",
            place(t)
        );
    }
    assert!(place(away).x > 1.9, "{}", place(away));
    assert!(
        place(down).distance(vec3(2.15, 0.7, 1.0)) < 1e-3,
        "{}",
        place(down)
    );
    let mut last = place(0.0);
    for i in 1..(down * 60.0) as usize {
        let now = place(i as f32 / 60.0);
        assert!(now.distance(last) < 0.05, "it jumps at {}", i as f32 / 60.0);
        last = now;
    }
    assert!(
        !kinds(&film)
            .iter()
            .any(|k| matches!(k, FlawKind::TooFar { .. })),
        "{:?}",
        kinds(&film)
    );
    // `take` from someone is the same as `give`.
    let mut set = Scene::new();
    let mesh = Node::mesh(
        Geometry::cylinder(0.035, 0.035, 0.08, 24),
        Material::default(),
    );
    let cup = set.add(mesh.at(-0.35, 1.0, 1.0));
    let (mut play, a, b) = pair(set, 0.8);
    let t = play.take(a, 0.0, Hand::Right, cup);
    let t = play.take(b, t, Hand::Left, cup);
    let film = play.ready(t + 0.5);
    let hand = bone(&film, "B", "leftHand", t, t + 0.02)[0];
    assert!(film.scene(t).world_position(cup).distance(hand) < 0.12);
}

#[test]
fn people_hold_each_other() {
    let hands = |film: &Film, a: &str, b: &str, t: f32| {
        let [p, q] = [("A", a), ("B", b)].map(|(n, h)| bone(film, n, h, t, t + 0.02)[0]);
        p.distance(q)
    };
    // Shaking hands
    let (mut play, a, b) = pair(set().0, 2.4);
    let end = play.shake_hands(a, b, 0.2);
    let film = play.ready(end + 0.5);
    let near = hands(&film, "rightHand", "rightHand", end - 1.2);
    assert!((0.05..0.2).contains(&near), "{near}");
    assert!(hands(&film, "rightHand", "rightHand", end) > 0.25);

    // A hug: near, but not in each other, with the hands on the back of the other one
    let (mut play, a, b) = pair(set().0, 2.4);
    let end = play.hug(a, b, 0.2, 2.0);
    let film = play.ready(end + 0.5);
    let t = end - 2.4;
    let chests = hands(&film, "chest", "chest", t);
    assert!((0.13..0.4).contains(&chests), "{chests}");
    for (who, other) in [("A", "B"), ("B", "A")] {
        for hand in ["leftHand", "rightHand"] {
            let own = bone(&film, who, "chest", t, t + 0.02)[0];
            let chest = bone(&film, other, "chest", t, t + 0.02)[0];
            let hand = bone(&film, who, hand, t, t + 0.02)[0];
            let way = (chest - own).with_y(0.0).normalize();
            let behind = (hand - chest).dot(way);
            assert!(
                (0.03..0.25).contains(&behind),
                "{who} is {behind} behind {other}"
            );
        }
    }
    let found = kinds(&film);
    let is_bad = |k: &&FlawKind| matches!(k, FlawKind::Together { .. } | FlawKind::Through { .. });
    assert_eq!(found.iter().find(is_bad), None);

    // Hand in hand
    let mut play = Play::new(set().0);
    let ahead = |x: f32| vec3(x, 0.0, 3.0);
    let a = play.cast("A", person(false), vec3(-0.27, 0.0, -2.0), ahead(-0.27));
    let b = play.cast("B", person(true), vec3(0.27, 0.0, -2.0), ahead(0.27));
    let (a, b) = (a.unwrap(), b.unwrap());
    let to = |x: f32| [vec3(x, 0.0, -1.2), vec3(x, 0.0, 1.5)];
    let end = play.walk(a, 0.8, &to(-0.27));
    play.walk(b, 0.8, &to(0.27));
    play.hold_hands(a, b, 0.0, end);
    let film = play.ready(end + 1.0);
    for i in 7..(end * 10.0) as usize {
        let far = hands(&film, "leftHand", "rightHand", i as f32 / 10.0);
        assert!(far < 0.12, "{far} at {}", i as f32 / 10.0);
    }
}

#[test]
fn people_dance_on_the_beat() {
    let (mut play, a, b) = pair(set().0, 2.4);
    let end = play.dance(a, 0.0, 8.0, Dance::Groove, 120.0);
    play.dance(b, 0.0, 8.0, Dance::Cheer, 120.0);
    let film = play.ready(end + 0.5);
    assert!((end - 8.0).abs() < 0.1, "{end}");
    let head = bone(&film, "B", "head", 0.0, end);
    let hand = bone(&film, "B", "leftHand", 0.0, end);
    assert!(
        hand.iter().zip(&head).any(|(h, p)| h.y > p.y),
        "no arm goes up"
    );
    for name in ["A", "B"] {
        // Low on the beat, and higher between
        let hips = bone(&film, name, "hips", 0.0, end);
        for beat in 4..12 {
            let at = |beats: f32| hips[(beats * 30.0) as usize].y;
            assert!(
                at(beat as f32) < at(beat as f32 + 0.5) - 0.005,
                "{name} {beat}"
            );
        }
        for joint in ["hips", "leftHand", "rightFoot"] {
            assert!(fastest(&film, name, joint) < 6.0, "{name} {joint}");
        }
    }

    let (mut play, a, b) = pair(Scene::new(), 2.4);
    let end = play.waltz(a, b, 0.2, 8.0, 90.0);
    let film = play.ready(end + 0.5);
    let mut turned = 0.0;
    let mut last: Option<Vec3> = None;
    for i in 0..60 {
        let t = 3.5 + i as f32 * 0.1;
        let at = |n: &str, j: &str| bone(&film, n, j, t, t + 0.02)[0];
        let way = (at("B", "chest") - at("A", "chest")).with_y(0.0);
        assert!(
            (0.15..0.6).contains(&way.length()),
            "{} at {t}",
            way.length()
        );
        assert!(
            at("A", "leftHand").distance(at("B", "rightHand")) < 0.2,
            "at {t}"
        );
        if let Some(last) = last {
            turned += last.angle_between(way);
        }
        last = Some(way);
    }
    assert!(turned > 2.5, "they turn by {turned} only");
}

#[test]
fn dull_shots_are_said() {
    let near = Camera::perspective(40.0)
        .at(0.0, 1.2, 4.0)
        .look_at(vec3(0.0, 1.0, 1.0));
    let build = |cuts: &[(f32, Camera)], seconds: f32| {
        let (mut play, a, _) = pair(set().0, 1.2);
        play.say(a, 0.2, &Line::new("あ", &voice(5.0, &[(0.0, 4.9)]), 24_000));
        for (t, camera) in cuts {
            play.cut(*t, Shot::Fixed(*camera));
        }
        kinds(&play.ready(seconds))
    };
    let has = |found: &[FlawKind], is: fn(&FlawKind) -> bool| found.iter().any(is);
    let long: fn(&FlawKind) -> bool = |k| matches!(k, FlawKind::Long { .. });
    let jump: fn(&FlawKind) -> bool = |k| *k == FlawKind::Jump;
    let small: fn(&FlawKind) -> bool = |k| matches!(k, FlawKind::Small { .. });
    let good = build(&[(0.0, near)], 6.0);
    assert!(
        ![long, jump, small].iter().any(|k| has(&good, *k)),
        "{good:?}"
    );
    assert!(has(&build(&[(0.0, near)], 14.0), long));
    let moved = near.at(0.2, 1.25, 4.1);
    assert!(has(&build(&[(0.0, near), (3.0, moved)], 6.0), jump));
    let other = near.at(-1.5, 1.4, 2.6);
    assert!(!has(&build(&[(0.0, near), (3.0, other)], 6.0), jump));
    assert!(has(&build(&[(0.0, near.at(0.0, 1.2, 14.0))], 6.0), small));
}

#[test]
fn pictures_without_light_are_said() {
    let look = |light: Option<u32>| {
        let mut set = set().0.background(Background::Color(Rgb::hex(0x000a_0a0a)));
        if let Some(color) = light {
            set = set.background(Background::Color(Rgb::hex(color)));
        }
        let mut play = Play::new(set);
        play.cut(
            0.0,
            Shot::Fixed(Camera::perspective(40.0).at(0.0, 1.2, 6.0)),
        );
        let small = Renderer::new(64, 36)
            .tone_mapping(ToneMapping::Linear)
            .cpu();
        let flaws = play.ready(1.0).review_pictures(&small);
        flaws.first().map_or_else(String::new, ToString::to_string)
    };
    assert!(look(None).contains("too dark"), "{}", look(None));
    assert!(look(Some(0x00ff_ffff)).contains("too bright"));
    assert_eq!(look(Some(0x0088_aacc)), "");
}

/// A speech engine that knows one voice and answers so many questions.
fn engine(questions: usize) -> (String, std::thread::JoinHandle<Vec<String>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let run = move || {
        let mut asked = Vec::new();
        for _ in 0..questions {
            let mut stream = listener.accept().unwrap().0;
            let mut bytes = Vec::new();
            let mut part = [0; 4096];
            let text = loop {
                let n = stream.read(&mut part).unwrap();
                bytes.extend_from_slice(&part[..n]);
                let text = String::from_utf8_lossy(&bytes).into_owned();
                let long = text
                    .split("Content-Length: ")
                    .nth(1)
                    .and_then(|t| t.lines().next()?.parse::<usize>().ok());
                if let (Some((_, body)), Some(long)) = (text.split_once("\r\n\r\n"), long)
                    && body.len() >= long
                {
                    break text;
                }
            };
            let mora = |t: &str, v: &str, c: f32| json!({ "text": t, "vowel": v, "consonant_length": c, "vowel_length": 0.3 });
            let body = if text.starts_with("GET /speakers ") {
                json!([{ "name": "Mei", "styles": [{ "name": "calm", "id": 7 }, { "name": "glad", "id": 8 }] }]).to_string().into_bytes()
            } else if text.starts_with("POST /audio_query?speaker=8&text=%E3%81%82%E3%81%BE ") {
                json!({ "prePhonemeLength": 0.1, "speedScale": 1.0, "accent_phrases": [{ "moras": [mora("ア", "a", 0.0), mora("マ", "a", 0.1)], "pause_mora": null }] }).to_string().into_bytes()
            } else if text.starts_with("POST /synthesis?speaker=8 ") {
                assert!(text.contains("\"speedScale\":2.0"), "{text}");
                wav(&voice(0.4, &[(0.05, 0.39)]))
            } else {
                stream
                    .write_all(b"HTTP/1.1 422 Bad\r\n\r\nno such thing")
                    .unwrap();
                continue;
            };
            stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n").unwrap();
            stream.write_all(&body).unwrap();
            asked.push(text.lines().next().unwrap().to_owned());
        }
        asked
    };
    (address, std::thread::spawn(run))
}

/// A WAV file of 16 bits with 24000 samples a second.
fn wav(samples: &[f32]) -> Vec<u8> {
    let long = samples.len() as u32 * 2;
    let mut all = b"RIFF".to_vec();
    all.extend((long + 36).to_le_bytes());
    all.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    all.extend(24_000u32.to_le_bytes());
    all.extend(48_000u32.to_le_bytes());
    all.extend(b"\x02\0\x10\0data");
    all.extend(long.to_le_bytes());
    all.extend(
        samples
            .iter()
            .flat_map(|s| ((s * 32000.0) as i16).to_le_bytes()),
    );
    all
}

#[test]
fn an_engine_speaks_and_its_voices_are_kept() {
    let folder = std::env::temp_dir().join(format!("fframes-voices-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let (address, server) = engine(5);
    let voices = Voices::new(&address, &folder);
    let error = voices.find("Taro").unwrap_err();
    assert!(error.to_string().contains("Mei/glad"), "{error}");
    let glad = voices.find("Mei/glad").unwrap().speed(2.0);
    let line = glad.say("あま").unwrap();
    assert!((line.seconds() - 0.4).abs() < 0.02, "{}", line.seconds());
    assert!(matches!(glad.say("い"), Err(VoiceError::Engine(t)) if t.contains("no such thing")));
    assert_eq!(server.join().unwrap().len(), 4);
    // The engine is off now. What was made is there, and other lines are not.
    let glad = voices.find("Mei/glad").unwrap().speed(2.0);
    assert_eq!(glad.say("あま").unwrap().seconds(), line.seconds());
    assert!(matches!(glad.say("う"), Err(VoiceError::NoEngine(_))));
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn knees_bend_for_what_lies_low() {
    let mut set = set().0;
    let mesh = Node::mesh(Geometry::cuboid(0.3, 0.2, 0.2), Material::default());
    let id = set.add(mesh.at(2.0, 0.1, 1.4).named("box"));
    let mut play = Play::new(set);
    let a = play.cast("A", person(false), vec3(2.0, 0.0, 1.0), vec3(2.0, 0.0, 3.0));
    let end = play.take(a.unwrap(), 0.2, Hand::Both, id);
    let film = play.ready(end + 0.5);
    let hips = bone(&film, "A", "hips", 0.0, end + 0.5);
    let low = hips.iter().fold(9.0f32, |a, p| a.min(p.y));
    assert!((0.25..0.75).contains(&low), "{low}");
    assert!(hips.last().unwrap().y > 0.82);
    assert!(fastest(&film, "A", "hips") < 2.2);
    let found = kinds(&film);
    assert!(
        !found.iter().any(|k| matches!(k, FlawKind::TooFar { .. })),
        "{found:?}"
    );
}

#[test]
fn people_run_with_both_feet_in_the_air() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play.cast("A", person(old), vec3(-3.5, 0.0, 2.0), vec3(3.0, 0.0, 2.0));
        let end = play.run(a.unwrap(), 0.2, &[vec3(3.5, 0.0, 2.0)]);
        assert!((2.4..4.2).contains(&end), "{end}");
        let film = play.ready(end + 0.5);
        let hips = bone(&film, "A", "hips", 0.0, end + 0.5);
        assert!((hips.last().unwrap().x - 3.5).abs() < 0.03);
        let top = fastest(&film, "A", "hips");
        assert!((2.6..4.2).contains(&top), "{top} m/s");
        for p in &hips {
            assert!((0.6..0.95).contains(&p.y), "{p}");
        }
        let feet = ["leftToes", "rightToes"].map(|n| bone(&film, "A", n, 0.0, end + 0.5));
        let mut flies = 0;
        for i in 1..feet[0].len() {
            let speeds =
                [0, 1].map(|s: usize| (feet[s][i] - feet[s][i - 1]).with_y(0.0).length() * 60.0);
            flies += usize::from(speeds.iter().all(|v| *v > 0.5));
            for f in &feet {
                assert!(f[i].y > -0.01, "a foot is in the ground: {}", f[i]);
            }
            // What is down stays.
            for (s, v) in speeds.iter().enumerate() {
                assert!(
                    feet[s][i].y > 0.024 || *v < 0.9,
                    "it slides at {}: {v}",
                    feet[s][i]
                );
            }
        }
        assert!(flies > 15, "{flies}");
    }
}

#[test]
fn people_lie_down_and_get_up() {
    for (high, old) in [(0.0, false), (0.45, false), (0.45, true)] {
        let mut set = set().0;
        if high > 0.0 {
            let bed = Node::mesh(Geometry::cuboid(1.0, high, 2.0), Material::default());
            set.add(bed.at(2.2, high / 2.0, 0.0).named("bed"));
        }
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(0.9, 0.0, 1.5), vec3(2.0, 0.0, 1.5));
        let (a, pillow) = (a.unwrap(), vec3(2.2, high, -0.8));
        let lies = play.lie(a, 0.0, vec3(2.2, high, 0.0), pillow);
        play.sleep(a, lies, lies + 1.5);
        let up = play.stand(a, lies + 2.0);
        let film = play.ready(up + 0.5);
        let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
        let t = lies + 1.0;
        let (head, hips, foot) = (at("head", t), at("hips", t), at("leftFoot", t));
        assert!((head - pillow).with_y(0.0).length() < 0.15, "{head}");
        assert!((0.02..0.25).contains(&(head.y - high)), "{head}");
        assert!((0.05..0.2).contains(&(hips.y - high)), "{hips}");
        assert!(foot.z - hips.z > 0.6 && foot.y - high < 0.2, "{foot}");
        assert!(at("hips", up).y > 0.8);
        for name in ["hips", "head", "leftHand", "rightFoot"] {
            assert!(fastest(&film, "A", name) < 5.2, "{name} jumps");
        }
        let is_bad = |k: &&FlawKind| matches!(k, FlawKind::Inside { .. } | FlawKind::Floats { .. });
        assert_eq!(kinds(&film).iter().find(is_bad), None);
    }
}

#[test]
fn a_dance_is_written_count_by_count() {
    let (mut play, a, b) = pair(set().0, 2.4);
    let phrase = [
        Count::new(1.0)
            .step(Foot::Right, -0.3, 0.0)
            .arms(Arm::Side)
            .down(0.08),
        Count::new(1.0)
            .step(Foot::Left, -0.3, 0.0)
            .left(Arm::Up)
            .right(Arm::Hip),
        Count::new(2.0).kick(Foot::Left, 0.5).arms(Arm::Clap),
        Count::new(1.0)
            .step(Foot::Left, 0.0, 0.0)
            .step(Foot::Right, 0.0, 0.0),
        Count::new(1.0)
            .turn(80.0)
            .step(Foot::Left, 0.0, 0.0)
            .step(Foot::Right, 0.0, 0.0),
        Count::new(2.0).arms(Arm::To(vec3(0.0, 0.0, 0.9))),
    ];
    let end = play.choreography(a, 1.0, 120.0, &phrase);
    let mirrored = phrase.map(|c| c.mirrored());
    play.choreography(b, 1.0, 120.0, &mirrored);
    assert!((end - 5.0).abs() < 1e-3, "{end}");
    let film = play.ready(end + 1.0);
    let at = |who: &str, name: &str, beat: f32| {
        let t = 1.0 + beat * 0.5;
        bone(&film, who, name, t, t + 0.02)[0]
    };
    // A looks to +X, so its left is at -Z.
    let mark = vec3(-1.2, 0.0, 1.0);
    let hand = at("A", "leftHand", 1.0) - at("A", "leftUpperArm", 1.0);
    assert!(hand.z < -0.4 && hand.y.abs() < 0.1, "{hand}");
    let up = at("A", "leftHand", 2.0) - at("A", "leftUpperArm", 2.0);
    assert!(up.y > 0.4, "{up}");
    assert!(
        (at("A", "hips", 2.0).z - 1.3).abs() < 0.05,
        "{}",
        at("A", "hips", 2.0)
    );
    let kick = at("A", "leftFoot", 2.99);
    assert!(kick.y > 0.42 && kick.x > mark.x + 0.4, "{kick}");
    assert!(at("A", "leftHand", 4.0).distance(at("A", "rightHand", 4.0)) < 0.14);
    assert!((at("A", "hips", 5.0) - mark).with_y(0.0).length() < 0.05);
    // After the turn the arms point to -Z, and those of the mirrored one, who looks to -X, too.
    for who in ["A", "B"] {
        let front = at(who, "leftHand", 8.0) - at(who, "leftUpperArm", 8.0);
        assert!(front.z < -0.35, "{who} {front}");
    }
    for name in ["hips", "leftHand", "rightFoot"] {
        assert!(fastest(&film, "A", name) < 7.0, "{name}");
    }
}

#[test]
fn a_fight_touches_nobody() {
    let (mut play, a, b) = pair(set().0, 2.4);
    play.guard(a, 0.0, b);
    let t = play.guard(b, 0.0, a);
    let hit = play.strike(a, b, t, Blow::Punch, Reply::Hit);
    let block = play.strike(b, a, hit, Blow::Punch, Reply::Block);
    let dodge = play.strike(a, b, block, Blow::Punch, Reply::Dodge);
    let kick = play.strike(a, b, dodge, Blow::Kick, Reply::Hit);
    let down = play.knock_down(b, kick);
    let up = play.stand(b, down + 0.5);
    let film = play.ready(up + 0.3);
    let near = |from: f32, to: f32, who: &str, what: &str, other: &str, goal: &str| {
        let [p, q] = [(who, what), (other, goal)].map(|(n, j)| bone(&film, n, j, from, to));
        p.iter()
            .zip(&q)
            .map(|(p, q)| p.distance(*q))
            .fold(9.0, f32::min)
    };
    // The head bone is 10 cm under the eyes and behind them, and a hand is 15 cm long.
    for (from, to, who, other) in [(t, hit, "A", "B"), (hit, block, "B", "A")] {
        let near = near(from, to, who, "rightHand", other, "head");
        assert!((0.12..0.42).contains(&near), "{who}: {near}");
    }
    let near = near(dodge, kick, "A", "rightFoot", "B", "chest");
    assert!((0.1..0.45).contains(&near), "{near}");
    let head = bone(&film, "B", "head", 0.0, up);
    let at = |t: f32| head[(t * 60.0) as usize];
    let low = (block * 60.0) as usize..(dodge * 60.0) as usize;
    let low = head[low].iter().fold(9.0f32, |a, p| a.min(p.y));
    assert!(low < at(t).y - 0.12, "{low}");
    assert!(at(down).y < 0.3 && head.last().unwrap().y > 1.2);
}

/// The loudness of a part of a WAV file with 48000 samples of 16 bits.
fn loudness(wav: &[u8], from: f32, to: f32) -> f32 {
    let all = wav[44..].as_chunks::<2>().0;
    let part = &all[(from * 48_000.0) as usize..(to * 48_000.0) as usize];
    let sum: f32 = part
        .iter()
        .map(|b| (f32::from(i16::from_le_bytes(*b)) / 32768.0).powi(2))
        .sum();
    (sum / part.len() as f32).sqrt()
}

#[test]
fn music_is_on_the_beat_and_gives_way_to_voices() {
    for tune in [Tune::Festival, Tune::Pop, Tune::Waltz, Tune::Calm] {
        let music = Music::new(tune, 120.0, 12.0);
        let (samples, rate) = music.samples();
        assert_eq!((samples.len(), rate), (576_000, 48_000));
        assert!(samples.iter().all(|v| v.abs() <= 0.9001));
        assert_eq!(samples, Music::new(tune, 120.0, 12.0).samples().0);
        if matches!(tune, Tune::Festival | Tune::Pop) {
            // The drum is louder than the moment before it.
            let sum = |t: f32| -> f32 {
                let i = (t * 48_000.0) as usize;
                samples[i..i + 1400].iter().map(|v| v * v).sum()
            };
            let on = (4..20).filter(|i| sum(*i as f32 * 0.5) > 1.5 * sum(*i as f32 * 0.5 - 0.04));
            assert!(on.count() > 12, "{tune:?}");
        }
    }
    let quiet = Line::new("あ", &vec![1e-4; 48_000], 24_000);
    let build = |level: f32, line: bool| {
        let mut play = Play::new(set().0);
        play.music(1.0, &Music::new(Tune::Calm, 80.0, 9.0), level);
        if line {
            play.narrate(4.0, &quiet);
        }
        play.ready(10.0).wav()
    };
    let (plain, talk) = (build(1.0, false), build(1.0, true));
    assert_eq!(loudness(&plain, 0.0, 0.95), 0.0);
    assert!(loudness(&plain, 4.3, 5.8) > 0.02);
    assert!(loudness(&talk, 4.3, 5.8) < 0.5 * loudness(&plain, 4.3, 5.8));
    assert!((loudness(&talk, 7.5, 8.5) - loudness(&plain, 7.5, 8.5)).abs() < 1e-3);
    // Steps are heard, and only when they are asked for.
    let steps = |level: f32| {
        let mut play = Play::new(set().0);
        let a = play.cast(
            "A",
            person(false),
            vec3(-2.0, 0.0, 2.0),
            vec3(3.0, 0.0, 2.0),
        );
        play.walk(a.unwrap(), 1.0, &[vec3(1.0, 0.0, 2.0)]);
        play.noises(level);
        play.ready(6.0).wav()
    };
    assert_eq!(loudness(&steps(0.0), 0.0, 5.9), 0.0);
    let loud = steps(1.0);
    assert!(loudness(&loud, 0.0, 0.9) < 1e-6 && loudness(&loud, 1.0, 4.0) > 0.002);
}

#[test]
fn a_run_goes_over_steps_without_a_stop() {
    let mut play = Play::new(stair());
    let a = play.cast(
        "A",
        person(false),
        vec3(-3.5, 0.0, 0.0),
        vec3(7.5, 0.0, 0.0),
    );
    let end = play.run(a.unwrap(), 0.2, &[vec3(9.0, 0.0, 0.0)]);
    let film = play.ready(end + 0.5);
    let hips = bone(&film, "A", "hips", 0.0, end + 0.5);
    assert!((hips.last().unwrap().x - 9.0).abs() < 0.03);
    // The speed over the ground, over half a second each
    let speeds: Vec<(f32, f32)> = (hips.windows(31))
        .map(|w| (w[15].x, (w[30].x - w[0].x) * 2.0))
        .collect();
    let on = |from: f32, to: f32| {
        let on = speeds.iter().filter(|(x, _)| (from..to).contains(x));
        on.fold((f32::MAX, 0.0f32), |a, (_, v)| (a.0.min(*v), a.1.max(*v)))
    };
    assert!(
        on(-3.0, -0.3).1 > 2.2,
        "no run before: {:?}",
        on(-3.0, -0.3)
    );
    assert!(on(4.0, 8.0).1 > 2.2, "no run behind: {:?}", on(4.0, 8.0));
    assert!(on(-2.5, 7.5).0 > 0.6, "a stop: {:?}", on(-2.5, 7.5));
    let ground = |x: f32| match x {
        x if x < 1.4 => (0.17 * ((x / 0.28).floor() + 1.0)).max(0.0),
        x if x < 3.0 => 0.85,
        x => (0.85 - (x - 3.0) * 15f32.to_radians().tan()).max(0.0),
    };
    for p in &hips {
        let high = p.y - ground(p.x);
        assert!((0.55..1.1).contains(&high), "{high} over the ground at {p}");
    }
    for w in hips.windows(2) {
        assert!(w[0].distance(w[1]) * 60.0 < 4.4, "it jumps at {}", w[0]);
    }
}

#[test]
fn a_film_can_begin_in_the_middle() {
    let make = |skip: f32| {
        let (mut play, a, b) = scene_with_two();
        let line = Line::new("お茶をどうぞ。", &voice(1.5, &[(0.0, 1.5)]), 24_000);
        play.walk(a, 0.0, &[vec3(-0.6, 0.0, 1.4)]);
        play.say(b, 3.0, &line);
        play.cut(0.0, Shot::Two(a, b));
        play.cut(4.0, Shot::Close(b));
        play.begin(skip);
        play.ready(6.0)
    };
    let (whole, part) = (make(0.0), make(2.0));
    assert!((part.seconds() - 4.0).abs() < 1e-4, "{}", part.seconds());
    for t in [0.0, 1.3, 3.9] {
        for name in ["hips", "head", "leftHand"] {
            let [p, q] =
                [(&part, t), (&whole, t + 2.0)].map(|(f, t)| bone(f, "Aoi", name, t, t + 0.02)[0]);
            assert!(p.distance(q) < 1e-3, "{name} at {t}: {p} {q}");
        }
        let (p, q) = (part.at(t).1.position, whole.at(t + 2.0).1.position);
        assert!(p.distance(q) < 1e-3, "the camera at {t}: {p} {q}");
    }
    assert!(part.subtitle(0.9).is_none());
    assert_eq!(part.subtitle(1.2).unwrap().text, "お茶をどうぞ。");
    assert!(part.vtt().contains("00:00:01.000 -->"), "{}", part.vtt());
    let starts: Vec<f32> = part.shots().map(|s| s.0).collect();
    assert_eq!(starts, [0.0, 2.0]);
    let wav = part.wav();
    assert!((loudness(&wav, 0.0, 0.95), loudness(&wav, 1.1, 2.0)).0 < 1e-4);
    assert!(loudness(&wav, 1.1, 2.0) > 0.01);
    assert!(((wav.len() - 44) as f32 / 96_000.0 - 4.0).abs() < 0.1);
    for flaw in part.review() {
        assert!(flaw.start >= 0.0 && flaw.end <= 4.01, "{flaw}");
    }
}

#[test]
fn a_hit_throws_someone_down_at_once() {
    let (mut play, a, b) = pair(set().0, 2.4);
    play.guard(a, 0.0, b);
    let t = play.guard(b, 0.0, a);
    let down = play.strike(a, b, t, Blow::Punch, Reply::Fall);
    let up = play.stand(b, down + 0.5);
    let film = play.ready(up + 0.3);
    let hand = bone(&film, "A", "rightHand", t, down);
    let far = |p: &Vec3| p.x;
    let hit = (0..hand.len()).max_by(|i, j| far(&hand[*i]).total_cmp(&far(&hand[*j])));
    let hit = t + hit.unwrap() as f32 / 60.0;
    let head = bone(&film, "B", "head", 0.0, up + 0.2);
    let at = |t: f32| head[(t * 60.0) as usize].y;
    assert!(
        at(hit + 0.5) < at(t) - 0.12,
        "it waits: {} {}",
        at(t),
        at(hit + 0.5)
    );
    assert!(at(down) < 0.3 && at(up) > 1.2);
    assert!(fastest(&film, "B", "hips") < 6.0);
}

#[test]
fn over_a_shoulder_the_other_face_is_free() {
    let (mut play, a, b) = pair(set().0, 1.3);
    play.look(a, 0.0, Look::Role(b));
    play.look(b, 0.0, Look::Role(a));
    play.cut(0.0, Shot::Over(a, b));
    play.cut(2.0, Shot::Over(b, a));
    let film = play.ready(4.0);
    for (t, near, far) in [(1.0, "A", "B"), (3.0, "B", "A")] {
        let camera = film.at(t).1;
        let [n, f] =
            [near, far].map(|who| bone(&film, who, "head", t, t + 0.02)[0] + Vec3::Y * 0.09);
        let on = |p: Vec3| camera.project(p, 1600.0, 900.0).unwrap();
        let size = |p: Vec3| on(p + Vec3::Y * 0.11).distance(on(p - Vec3::Y * 0.11)) / 2.0;
        assert!(on(n).distance(on(f)) > size(n), "{near} hides {far}");
        // A frame at the side, not a wall
        let part = std::f32::consts::PI * size(n).powi(2) / (1600.0 * 900.0);
        assert!((0.02..0.4).contains(&part), "{part}");
        assert!((60.0..1540.0).contains(&on(f).x) && (40.0..860.0).contains(&on(f).y));
    }
}

#[test]
fn who_lies_has_straight_legs_and_free_hands() {
    let mut play = Play::new(set().0);
    let a = play.cast("A", person(false), vec3(0.9, 0.0, 2.2), vec3(2.0, 0.0, 2.2));
    let lies = play.lie(a.unwrap(), 0.0, vec3(2.2, 0.0, 2.0), vec3(2.2, 0.0, 1.2));
    let film = play.ready(lies + 2.0);
    let at = |name: &str| bone(&film, "A", name, lies + 1.5, lies + 1.52)[0];
    for side in ["left", "right"] {
        let [hip, knee, foot, hand] =
            ["UpperLeg", "LowerLeg", "Foot", "Hand"].map(|n| at(&format!("{side}{n}")));
        let bend = (knee - hip).angle_between(foot - knee).to_degrees();
        assert!(bend < 14.0, "{side} knee: {bend}");
        let out = (hand - at("hips")).x.abs();
        assert!(out > 0.18, "{side} hand: {out}");
    }
}

/// How far a joint moves in 1/60 s while it is lower than `low`, at most.
fn slides(places: &[Vec3], low: f32) -> f32 {
    let steps = places.windows(2);
    steps
        .filter(|w| w[0].y < low && w[1].y < low)
        .map(|w| w[0].distance(w[1]))
        .fold(0.0, f32::max)
}

#[test]
fn people_crawl_on_hands_and_knees() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play.cast("A", person(old), vec3(-2.5, 0.0, 2.0), vec3(3.0, 0.0, 2.0));
        let a = a.unwrap();
        let end = play.crawl(a, 0.2, &[vec3(0.0, 0.0, 2.0), vec3(1.0, 0.0, 3.0)]);
        let up = play.stand(a, end);
        let film = play.ready(up + 0.5);
        // It kneels down first, and all four limbs are down between.
        let (from, to) = (3.4, end - 1.2);
        let get = |name: &str| bone(&film, "A", name, from, to);
        for h in &get("hips") {
            assert!((0.33..0.6).contains(&h.y), "{h}");
        }
        for name in ["leftLowerLeg", "rightLowerLeg", "leftHand", "rightHand"] {
            let all = get(name);
            let low = all.iter().map(|p| p.y).fold(9.0, f32::min);
            assert!((0.02..0.075).contains(&low), "{name} {low}");
            assert!(all.iter().all(|p| p.y < 0.2), "{name}");
            let slides = slides(&all, low + 0.001);
            assert!(slides < 0.006, "{name} slides {slides}");
        }
        for name in ["head", "hips", "leftHand", "rightFoot"] {
            assert!(fastest(&film, "A", name) < 4.0, "{name} jumps");
        }
        let last = *bone(&film, "A", "hips", up, up + 0.4).last().unwrap();
        assert!((last - vec3(1.0, last.y, 3.0)).length() < 0.06, "{last}");
        assert!(last.y > 0.8);
    }
}

#[test]
fn people_climb_ladders_up_and_down() {
    let mut set = Scene::new();
    let floor = Node::mesh(Geometry::cuboid(8.0, 0.1, 8.0), Material::default());
    set.add(floor.at(0.0, -0.05, 0.0).named("floor"));
    let above = Node::mesh(Geometry::cuboid(3.0, 0.1, 2.0), Material::default());
    set.add(above.at(0.0, 2.75, -2.05).named("above"));
    let ladder = Ladder::new(vec3(0.0, 0.0, -0.85), vec3(0.0, 2.8, -1.0), Vec3::NEG_Z);
    ladder.add_to(&mut set, &Material::default());
    let mut play = Play::new(set);
    let a = play.cast("A", person(false), vec3(1.0, 0.0, 1.0), Vec3::ZERO);
    let a = a.unwrap();
    let up = play.climb(a, 0.0, &ladder);
    let down = play.climb(a, up + 0.5, &ladder);
    let film = play.ready(down + 0.5);
    let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
    let (high, low) = (at("hips", up + 0.2), at("hips", down + 0.3));
    assert!((high.y - 3.68).abs() < 0.04 && high.z < -1.2, "{high}");
    assert!((low.y - 0.88).abs() < 0.04 && low.z > -0.7, "{low}");
    // Feet and hands that wait are on a rung, every 28 cm.
    for (from, to) in [(up - 5.0, up - 2.2), (up + 2.0, down - 2.5)] {
        for (name, off) in [("leftFoot", 0.066), ("rightFoot", 0.066)] {
            let all = bone(&film, "A", name, from, to);
            let still: Vec<&[Vec3]> = (all.windows(2))
                .filter(|w| w[0].distance(w[1]) < 1e-5)
                .collect();
            assert!(still.len() > 40, "{name} never waits");
            for w in still {
                let part = ((w[0].y - off) / 0.28).rem_euclid(1.0);
                assert!(
                    part.min(1.0 - part) < 0.12,
                    "{name} is between rungs: {}",
                    w[0]
                );
            }
        }
    }
    for name in ["hips", "head", "leftHand", "rightHand", "leftFoot"] {
        assert!(fastest(&film, "A", name) < 4.0, "{name} jumps");
    }
    let is_bad = |k: &&FlawKind| matches!(k, FlawKind::Floats { .. } | FlawKind::Inside { .. });
    assert_eq!(kinds(&film).iter().find(is_bad), None);
}

#[test]
fn people_swim_stand_where_it_is_shallow_and_take_a_ladder_where_it_is_deep() {
    let pool = || {
        let mut set = Scene::new();
        let mut add = |g: Geometry, at: Vec3| {
            set.add(Node::mesh(g, Material::default()).with_position(at));
        };
        // 1.1 m deep on the left, and 2.4 m on the right. The water is at 0.
        add(Geometry::cuboid(4.0, 0.1, 6.0), vec3(-4.0, -1.15, 0.0));
        add(Geometry::cuboid(10.0, 0.1, 6.0), vec3(3.0, -2.45, 0.0));
        add(Geometry::cuboid(3.0, 0.1, 6.0), vec3(9.5, 0.25, 0.0));
        // Nobody stands on the water itself.
        let sheet = Geometry::plane(14.0, 6.0).rotate_x(-std::f32::consts::FRAC_PI_2);
        let clear = Material::default().opacity(0.6);
        set.add(Node::mesh(sheet, clear).at(1.0, 0.0, 0.0).named("lake"));
        set
    };
    for stroke in [Stroke::Crawl, Stroke::Breast] {
        let mut play = Play::new(pool());
        let at = vec3(-4.0, -1.1, 0.0);
        let a = play.cast("A", person(false), at, Vec3::ZERO).unwrap();
        let there = play.swim(a, 0.0, &[vec3(4.0, 0.0, 0.0)], stroke);
        let ladder = Ladder::new(vec3(7.9, -1.0, 0.0), vec3(8.0, 0.3, 0.0), Vec3::X);
        let near = play.swim(a, there + 2.0, &[vec3(7.3, 0.0, 0.0)], stroke);
        let out = play.climb(a, near + 0.5, &ladder);
        let film = play.ready(out + 0.5);
        let hips = bone(&film, "A", "hips", 1.5, there - 1.5);
        for p in &hips {
            assert!((-0.2..0.0).contains(&p.y), "{p}");
        }
        for w in hips.windows(2) {
            let speed = (w[1].x - w[0].x) * 60.0;
            assert!((0.2..2.0).contains(&speed), "{speed} m/s at {}", w[0]);
        }
        // The arms of the crawl come over the water, those of the breast stroke do not.
        let hand = bone(&film, "A", "leftHand", 1.5, there - 1.5);
        let top = hand.iter().map(|p| p.y).fold(-9.0, f32::max);
        assert!(
            (top > 0.05) == (stroke == Stroke::Crawl),
            "{stroke:?}: {top}"
        );
        // The head is over the water between.
        for p in bone(&film, "A", "head", there + 0.6, there + 1.8) {
            assert!((0.02..0.3).contains(&p.y), "{p}");
        }
        let last = *bone(&film, "A", "hips", out, out + 0.4).last().unwrap();
        assert!((last.y - 1.18).abs() < 0.04 && last.x > 8.2, "{last}");
        for name in ["hips", "head", "leftFoot"] {
            assert!(fastest(&film, "A", name) < 5.0, "{name} jumps");
        }

        // Back to where it can stand
        let mut play = Play::new(pool());
        let a = play.cast("A", person(false), at, Vec3::ZERO).unwrap();
        play.float(a, vec3(2.0, 0.0, 0.0), vec3(-9.0, 0.0, 0.0));
        let end = play.swim(a, 1.0, &[vec3(-3.0, 0.0, 0.0)], stroke);
        let walks = play.walk(a, end, &[vec3(-4.5, 0.0, 0.0)]);
        let film = play.ready(walks + 0.3);
        let hips = bone(&film, "A", "hips", end, walks);
        assert!(
            hips.iter().all(|p| (p.y + 1.1 - 0.87).abs() < 0.06),
            "{:?}",
            hips[0]
        );
        assert!((hips.last().unwrap().x + 4.5).abs() < 0.05);
    }
}

#[test]
fn who_lies_rolls_onto_a_side_and_the_front() {
    let mut play = Play::new(set().0);
    let a = play.cast("A", person(false), vec3(0.9, 0.0, 2.2), vec3(2.0, 0.0, 2.2));
    let a = a.unwrap();
    let lies = play.lie(a, 0.0, vec3(2.2, 0.0, 2.0), vec3(2.2, 0.0, 1.2));
    let left = play.roll(a, lies, Lying::Left);
    let front = play.roll(a, left + 0.4, Lying::Front);
    let right = play.roll(a, front + 0.4, Lying::Right);
    let up = play.stand(a, right + 0.4);
    let film = play.ready(up + 0.3);
    let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
    let side = |t: f32| at("leftUpperArm", t).y - at("rightUpperArm", t).y;
    assert!(side(left + 0.2) < -0.2 && side(right + 0.2) > 0.2);
    assert!(side(front + 0.2).abs() < 0.05);
    // The feet are stretched.
    let toes = at("leftToes", front + 0.2) - at("leftFoot", front + 0.2);
    assert!(toes.z > 0.1 && toes.y.abs() < 0.05, "{toes}");
    for name in [
        "hips",
        "head",
        "leftHand",
        "rightHand",
        "leftLowerLeg",
        "rightFoot",
    ] {
        for p in bone(&film, "A", name, lies, right + 0.4) {
            assert!((0.0..0.5).contains(&p.y), "{name} at {p}");
        }
        assert!(fastest(&film, "A", name) < 5.2, "{name} jumps");
    }
    assert!(at("hips", up).y > 0.8);
}

#[test]
fn things_are_taken_off() {
    let (mut play, a, _) = scene_with_two();
    let all = play.wears(a);
    assert_eq!(all, ["body"]);
    play.take_off(a, 1.0, "body");
    play.put_on(a, 2.0, "body");
    let film = play.ready(3.0);
    let is_on = |t: f32| {
        let scene = film.scene(t);
        let root = scene.find("Aoi").unwrap();
        let body = scene.descendants(root).into_iter();
        let mut body = body.filter(|id| scene[*id].name.as_deref() == Some("body"));
        scene[body.next().unwrap()].visible
    };
    assert_eq!([0.5, 1.5, 2.5].map(is_on), [true, false, true]);
}

#[test]
fn music_has_a_form_and_keeps_its_level() {
    for (tune, bpm) in [
        (Tune::Festival, 100.0),
        (Tune::Pop, 118.0),
        (Tune::Waltz, 90.0),
        (Tune::Calm, 70.0),
        (Tune::Sad, 62.0),
        (Tune::Tense, 100.0),
        (Tune::Brave, 132.0),
    ] {
        let music = Music::new(tune, bpm, 40.0);
        let (samples, rate) = music.samples();
        assert_eq!(samples.len(), 40 * rate as usize);
        let level = |from: f32, to: f32| {
            let part = &samples[(from * rate as f32) as usize..(to * rate as f32) as usize];
            (part.iter().map(|v| v * v).sum::<f32>() / part.len() as f32).sqrt()
        };
        assert!(samples.iter().all(|v| v.abs() < 0.901));
        assert!(
            (0.1..0.25).contains(&level(0.0, 40.0)),
            "{tune:?} {}",
            level(0.0, 40.0)
        );
        for i in 0..18 {
            let t = i as f32 * 2.0;
            assert!(level(t, t + 2.0) > 0.03, "{tune:?} is silent at {t}");
        }
        assert!(level(39.9, 40.0) < 0.04, "{tune:?} is cut off");
        let same = Music::new(tune, bpm, 40.0);
        assert!(samples.iter().eq(same.samples().0));
        assert!(
            samples != Music::variation(tune, bpm, 40.0, 1).samples().0,
            "{tune:?}"
        );
    }
}

#[test]
fn hair_falls_to_the_bed_and_stays_on_it() {
    let mut set = set().0;
    let bed = Node::mesh(Geometry::cuboid(1.2, 0.4, 2.2), Material::default());
    set.add(bed.at(2.2, 0.2, 0.0).named("bed"));
    let mut play = Play::new(set);
    let a = play.cast("A", person(false), vec3(0.9, 0.0, 1.5), vec3(2.0, 0.0, 1.5));
    let a = a.unwrap();
    let lies = play.lie(a, 0.0, vec3(2.2, 0.4, 0.0), vec3(2.2, 0.4, -0.8));
    let left = play.roll(a, lies + 1.0, Lying::Left);
    let front = play.roll(a, left + 1.0, Lying::Front);
    let film = play.ready(front + 1.0);
    for t in [lies + 0.3, left + 0.6, front + 0.6] {
        let end = bone(&film, "A", "hairEnd", t, t + 0.3);
        for p in end {
            assert!((0.41..0.66).contains(&p.y), "{p} at {t}");
        }
    }
    // On its feet the hair hangs, and the bed is nothing for it.
    let end = bone(&film, "A", "hairEnd", 0.5, 0.52)[0];
    let head = bone(&film, "A", "head", 0.5, 0.52)[0];
    assert!(end.y < head.y - 0.1, "{end}");
}

/// A floor with a box, a ditch behind it, and a rock.
fn yard() -> Scene {
    let mut s = Scene::new();
    let mut add = |name: &str, g: Geometry, at: Vec3| {
        s.add(
            Node::mesh(g, Material::default())
                .with_position(at)
                .named(name),
        );
    };
    add(
        "floor",
        Geometry::cuboid(8.0, 1.0, 8.0),
        vec3(-2.0, -0.5, 0.0),
    );
    add(
        "other side",
        Geometry::cuboid(8.0, 1.0, 8.0),
        vec3(8.5, -0.5, 0.0),
    );
    add(
        "box",
        Geometry::cuboid(0.8, 0.5, 0.8),
        vec3(-1.0, 0.25, 2.0),
    );
    add(
        "trunk",
        Geometry::cylinder(0.2, 0.22, 2.2, 24),
        vec3(-3.0, 1.1, -2.0),
    );
    add(
        "branch",
        Geometry::cuboid(1.4, 0.12, 0.9),
        vec3(-3.0, 2.14, -2.4),
    );
    s
}

#[test]
fn people_jump_and_leap() {
    for old in [false, true] {
        let mut play = Play::new(yard());
        let a = play.cast("A", person(old), vec3(-2.2, 0.0, 2.0), vec3(3.0, 0.0, 2.0));
        let a = a.unwrap();
        let on = play.jump(a, 0.2, vec3(-1.0, 0.5, 2.0));
        let off = play.jump(a, on, vec3(0.3, 0.0, 2.0));
        let spot = play.jump(a, off, vec3(0.3, 0.0, 2.0));
        let film = play.ready(spot + 0.3);
        let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
        assert!(
            (at("hips", on) - vec3(-1.0, 1.375, 2.0)).length() < 0.04,
            "{}",
            at("hips", on)
        );
        assert!(
            (at("hips", off) - vec3(0.3, 0.875, 2.0)).length() < 0.04,
            "{}",
            at("hips", off)
        );
        // The feet stay until they leave, and are in the air at the same time.
        let feet = ["leftFoot", "rightFoot"].map(|n| bone(&film, "A", n, 0.0, spot));
        for f in &feet {
            for p in f {
                let ground = if (p.x + 1.0).abs() < 0.4 { 0.5 } else { 0.0 };
                assert!(p.y > ground + 0.05, "a foot is in the ground: {p}");
            }
        }
        let both = |p: &&(&Vec3, &Vec3)| p.0.y.min(p.1.y) > 0.17;
        let there: Vec<_> = feet[0].iter().zip(&feet[1]).collect();
        let part = &there[(off * 60.0) as usize..];
        assert!(part.iter().filter(both).count() > 12, "it does not fly");
        for name in ["hips", "head", "leftHand", "rightFoot"] {
            let speed = fastest(&film, "A", name);
            assert!(speed < 10.0, "{name} jumps: {speed}");
        }
        // In the air it falls as all things do.
        let hips = bone(&film, "A", "hips", off + 0.3, spot);
        let top = (1..hips.len() - 1).max_by(|i, j| hips[*i].y.total_cmp(&hips[*j].y));
        let i = top.unwrap();
        let fall = (hips[i - 4].y + hips[i + 4].y - 2.0 * hips[i].y) * 3600.0 / 16.0;
        assert!((fall + 9.81).abs() < 1.0, "{fall}");

        // The ditch is 2.5 m wide.
        let mut play = Play::new(yard());
        let a = play.cast("A", person(old), vec3(-3.0, 0.0, 0.0), vec3(3.0, 0.0, 0.0));
        let end = play.leap(a.unwrap(), 0.2, vec3(1.85, 0.0, 0.0), vec3(4.7, 0.0, 0.0));
        let film = play.ready(end + 0.3);
        let hips = bone(&film, "A", "hips", 0.0, end + 0.2);
        for p in &hips {
            assert!((0.6..1.45).contains(&p.y), "{p}");
        }
        for w in hips.windows(2) {
            assert!(
                w[1].x > w[0].x - 0.003 && w[0].distance(w[1]) * 60.0 < 8.0,
                "{}",
                w[0]
            );
        }
        for name in ["leftToes", "rightToes"] {
            for p in bone(&film, "A", name, 0.0, end) {
                assert!(
                    !(2.1..4.4).contains(&p.x) || p.y > 0.03,
                    "{name} in the ditch: {p}"
                );
            }
        }
        assert!((hips.last().unwrap().x - 6.2).abs() < 0.05);
    }
}

#[test]
fn people_climb_trees() {
    let mut play = Play::new(yard());
    let a = play.cast(
        "A",
        person(false),
        vec3(-3.0, 0.0, 0.0),
        vec3(-3.0, 0.0, -2.0),
    );
    let a = a.unwrap();
    let up = play.scramble(a, 0.0, vec3(-3.0, 2.2, -2.45));
    let down = play.scramble(a, up + 0.4, vec3(-3.0, 0.0, -0.5));
    let film = play.ready(down + 0.4);
    let at = |name: &str, t: f32| bone(&film, "A", name, t, t + 0.02)[0];
    assert!(
        (at("hips", up + 0.2).y - 3.08).abs() < 0.05,
        "{}",
        at("hips", up + 0.2)
    );
    assert!((at("hips", down + 0.2).y - 0.88).abs() < 0.05);
    // Palms and toes are on the trunk, which has a radius of 21 cm.
    for (name, far) in [
        ("leftHand", 0.12),
        ("rightHand", 0.12),
        ("leftToes", 0.13),
        ("rightToes", 0.13),
    ] {
        let all = bone(&film, "A", name, up - 5.5, up - 3.6);
        let still = all
            .windows(2)
            .filter(|w| w[0].distance(w[1]) < 1e-4)
            .map(|w| w[0]);
        for p in still.filter(|p| p.y < 1.95 && p.y > 0.15) {
            let off = (p - vec3(-3.0, p.y, -2.0)).length() - 0.21;
            assert!(
                (-0.01..far).contains(&off),
                "{name} is {off} from the trunk at {p}"
            );
        }
    }
    for name in ["hips", "head", "leftHand", "rightHand", "leftFoot"] {
        let speed = fastest(&film, "A", name);
        assert!(speed < 4.5, "{name} jumps: {speed}");
    }
}

#[test]
fn people_dive_and_jump_into_the_water() {
    for dives in [true, false] {
        let mut set = Scene::new();
        let mut add = |g: Geometry, at: Vec3| {
            set.add(Node::mesh(g, Material::default()).with_position(at));
        };
        add(Geometry::cuboid(4.0, 0.2, 3.0), vec3(-2.0, 0.4, 0.0));
        add(Geometry::cuboid(20.0, 0.2, 9.0), vec3(5.0, -2.6, 0.0));
        let mut play = Play::new(set);
        let a = play
            .cast("A", person(false), vec3(-0.25, 0.5, 0.0), Vec3::X)
            .unwrap();
        let t = if dives {
            play.dive(a, 0.0, vec3(2.3, 0.0, 0.0))
        } else {
            play.jump_in(a, 0.0, vec3(1.1, 0.0, 0.0))
        };
        let end = play.swim(a, t + 0.5, &[vec3(8.0, 0.0, 0.0)], Stroke::Crawl);
        let film = play.ready(end);
        let get = |name: &str| bone(&film, "A", name, 0.0, t + 0.5);
        let (head, hips, foot) = (get("head"), get("hips"), get("leftFoot"));
        let into = head.iter().position(|p| p.y < 0.0);
        if dives {
            // The head is in the water before the feet, and the hands before the head.
            let i = into.unwrap();
            assert!(
                foot[i].y > 0.5 && get("leftHand")[i].y < -0.2,
                "{} {}",
                foot[i],
                i
            );
        } else {
            let i = foot.iter().position(|p| p.y < 0.0).unwrap();
            assert!(head[i].y > 1.0, "{}", head[i]);
        }
        for p in head
            .iter()
            .chain(&hips)
            .chain(&foot)
            .chain(&get("rightHand"))
        {
            assert!(p.y > -2.48, "it hits the ground: {p}");
            assert!(
                p.x > -0.1 || p.y > 0.45 || p.y < -0.1,
                "it hits the pier: {p}"
            );
        }
        assert!(
            (0.0..0.3).contains(&head.last().unwrap().y),
            "{}",
            head.last().unwrap()
        );
        for name in ["hips", "head", "leftFoot", "rightHand"] {
            assert!(
                fastest(&film, "A", name) < 12.0,
                "{name} jumps: {}",
                fastest(&film, "A", name)
            );
        }
    }
}

#[test]
fn a_long_arm_of_a_machine_stays_above_the_ground() {
    let mut play = Play::new(set().0);
    let a = play.cast(
        "A",
        dressed(false, true),
        vec3(0.9, 0.0, 2.2),
        vec3(2.0, 0.0, 2.2),
    );
    let a = a.unwrap();
    let lies = play.lie(a, 1.0, vec3(2.2, 0.0, 2.0), vec3(2.2, 0.0, 1.2));
    let side = play.roll(a, lies + 1.0, Lying::Left);
    let film = play.ready(side + 1.0);
    for t in [lies + 0.3, side + 0.3] {
        for joint in ["arm1", "arm2"] {
            for p in bone(&film, "A", joint, t, t + 0.3) {
                assert!(p.y > -0.005, "{joint} {p} at {t}");
            }
        }
    }
    // It is only bent, not made longer, and on its feet it stands out as it was made.
    for (from, to) in [("arm0", "arm1"), ("arm1", "arm2")] {
        for t in [0.5, lies + 0.5, side + 0.5] {
            let [a, b] = [from, to].map(|n| bone(&film, "A", n, t, t + 0.02)[0]);
            assert!((a.distance(b) - 0.3).abs() < 1e-3, "{from} at {t}");
        }
    }
    let [a, b] = ["arm0", "arm2"].map(|n| bone(&film, "A", n, 0.5, 0.52)[0]);
    assert!(
        (a.distance(b) - 0.6).abs() < 1e-3 && (a - b).y.abs() < 0.1,
        "{a} {b}"
    );
}

#[test]
fn people_roll_turn_over_and_stand_on_their_hands() {
    let tricks = [
        (Trick::Roll, vec3(0.0, 0.0, 1.6)),
        (Trick::Cartwheel(Hand::Left), vec3(3.3, 0.0, 0.0)),
        (Trick::Cartwheel(Hand::Right), vec3(-3.3, 0.0, 0.0)),
        (Trick::Handstand(1.5), Vec3::ZERO),
        (Trick::Somersault, vec3(0.0, 0.0, 0.7)),
        (Trick::Backflip, vec3(0.0, 0.0, -0.35)),
        (Trick::Twist, vec3(0.0, 0.0, -0.5)),
        (Trick::DoubleTwist, vec3(0.0, 0.0, -0.5)),
        (Trick::DoubleBackflip, vec3(0.0, 0.0, -0.35)),
    ];
    for (trick, goes) in tricks {
        for old in [false, true] {
            let mut set = Scene::new();
            let floor = Node::mesh(Geometry::cuboid(12.0, 0.2, 12.0), Material::default());
            set.add(floor.at(0.0, 0.9, 0.0).named("floor"));
            let mut play = Play::new(set);
            let a = play.cast("A", person(old), Vec3::Y, vec3(0.0, 1.0, 5.0));
            let a = a.unwrap();
            let end = play.trick(a, 0.3, trick);
            let film = play.ready(end + 0.5);
            let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.4);
            let (hips, head) = (get("hips"), get("head"));
            // It goes over, and stands again where it should.
            let over = |i: &usize| head[*i].y < hips[*i].y - 0.2;
            let count = (0..hips.len()).filter(over).count();
            assert!(count > 8, "{trick:?} is not upside down");
            let last = hips.last().unwrap();
            let by = *last - vec3(0.0, 1.0, 0.0) - goes;
            assert!(by.with_y(0.0).length() < 0.3, "{trick:?} ends at {last}");
            assert!((last.y - 1.88).abs() < 0.03, "{trick:?} ends at {last}");
            let limbs = ["leftFoot", "rightFoot", "leftHand", "rightHand"].map(get);
            for (k, all) in limbs.iter().enumerate() {
                let low = if k < 2 { 1.045 } else { 1.02 };
                for p in all {
                    assert!(p.y > low - 0.02, "{trick:?}: limb {k} is in the floor: {p}");
                }
                // What is on the floor stays where it is, but for heels that roll over the toes.
                let on = all.windows(2).filter(|w| w[0].y.max(w[1].y) < low + 0.016);
                for w in on {
                    let slip = w[0].distance(w[1]) * 60.0;
                    assert!(
                        slip < 0.45,
                        "{trick:?}: limb {k} slips by {slip} m/s at {}",
                        w[0]
                    );
                }
            }
            assert!(
                head.iter().all(|p| p.y > 1.05),
                "{trick:?}: the head is in the floor"
            );
            for name in ["hips", "head", "leftHand", "rightHand", "leftFoot"] {
                let speed = fastest(&film, "A", name);
                assert!(speed < 18.0, "{trick:?}: {name} jumps: {speed}");
            }
            // The body goes softly from feet to hands, and only falls and lands hard.
            let is_double = matches!(trick, Trick::DoubleTwist | Trick::DoubleBackflip);
            for w in hips.windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                let most = if is_double {
                    170.0
                } else if matches!(trick, Trick::Somersault | Trick::Twist) {
                    130.0
                } else {
                    60.0
                };
                assert!(jerk < most, "{trick:?} jerks with {jerk} at {}", w[1]);
            }
            // Nothing holds a body in the air.
            let is_up = matches!(trick, Trick::Somersault | Trick::Backflip | Trick::Twist);
            if is_up || is_double {
                let free = |i: &usize| limbs[0][*i].y.min(limbs[1][*i].y) > 1.2;
                let count = (0..hips.len()).filter(free).count();
                let times = if is_double { 46..72 } else { 26..50 };
                assert!(times.contains(&count), "{trick:?} flies for {count}");
            }
            let flaws = kinds(&film);
            let is_inside = |k: &FlawKind| matches!(k, FlawKind::Inside { .. });
            assert!(!flaws.iter().any(is_inside), "{trick:?}: {flaws:?}");
        }
    }
}

/// Puts a stiff board of 0.8 m on the back of a character, straight to the back.
fn with_a_board(mut model: Model, is_skinned: bool) -> Model {
    let own = ModelInstance {
        root: NodeId(0),
        offset: 0,
        len: model.scene.len() as u32,
    };
    let chest = model.bone(&own, "chest").unwrap();
    let mut board = Geometry::cuboid(0.12, 0.03, 0.8);
    let middle = vec3(0.0, 0.05, -0.5) * model.front().z;
    if is_skinned {
        // As one with the body, and all of it moved by the breast
        let place = Mat4::from_translation(middle);
        board.skin = Some(SkinWeights {
            joints: vec![[0; 4]; board.positions.len()],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; board.positions.len()],
        });
        let mut node = Node::mesh(board, Material::default()).named("board");
        node.mesh_mut().unwrap().skin = Some(Skin {
            joints: vec![chest],
            inverse_bind_matrices: std::sync::Arc::new(vec![place]),
        });
        model.scene.add(node);
    } else {
        let node = Node::mesh(board, Material::default()).named("board");
        model.scene.add_to(chest, node.with_position(middle));
    }
    model
}

#[test]
fn stiff_things_turn_out_of_the_way_of_who_lies() {
    for (old, is_skinned) in [(false, true), (true, true), (false, false), (true, false)] {
        let mut set = Scene::new();
        let floor = Node::mesh(Geometry::cuboid(12.0, 0.2, 12.0), Material::default());
        set.add(floor.at(0.0, -0.1, 0.0).named("floor"));
        let mut play = Play::new(set);
        let model = with_a_board(person(old), is_skinned);
        let a = play
            .cast("A", model, Vec3::ZERO, vec3(0.0, 0.0, 5.0))
            .unwrap();
        let lies = play.lie(a, 0.5, vec3(1.5, 0.0, 0.0), vec3(1.5, 0.0, 0.9));
        let side = play.roll(a, lies + 0.5, Lying::Left);
        let up = play.stand(a, side + 0.5);
        let film = play.ready(up + 0.5);
        let board = |t: f32| -> Vec<Vec3> {
            let scene = film.scene(t);
            let id = scene.find("board").unwrap();
            let world = scene.world_matrix(id);
            match scene.pose(id) {
                Some(g) if is_skinned => g.positions,
                _ => (scene[id].as_mesh().unwrap().geometry.positions.iter())
                    .map(|p| world.transform_point3(*p))
                    .collect(),
            }
        };
        let first = board(0.2);
        let far = first.iter().map(|p| p.z).fold(9.0, f32::min);
        assert!(
            (-0.95..-0.8).contains(&far),
            "it stands off at first: {far}"
        );
        let mut last = first.clone();
        for i in 0..((up + 0.4) * 30.0) as usize {
            let t = i as f32 / 30.0;
            let now = board(t);
            let low = now.iter().map(|p| p.y).fold(9.0, f32::min);
            assert!(
                low > -0.02,
                "{old} {is_skinned}: {low} under the floor at {t}"
            );
            // It keeps its shape and does not jump.
            let size = |b: &[Vec3]| b[0].distance(b[b.len() - 1]);
            assert!((size(&now) - size(&first)).abs() < 1e-3);
            if i > 0 {
                let by = now.iter().zip(&last).map(|(a, b)| a.distance(*b));
                let by = by.fold(0.0, f32::max) * 30.0;
                assert!(
                    by < 9.0,
                    "{old} {is_skinned}: it jumps with {by} m/s at {t}"
                );
            }
            last = now;
        }
    }
}

#[test]
fn people_climb_around_what_sticks_out_and_into_low_rooms() {
    let cast = |set: Scene| {
        let mut play = Play::new(set);
        let a = play.cast(
            "A",
            person(false),
            vec3(-0.9, 0.0, 0.0),
            vec3(5.0, 0.0, 0.0),
        );
        (play, a.unwrap())
    };
    let yard = |blocks: &[(Vec3, Vec3)]| {
        let mut set = Scene::new();
        for (size, at) in blocks {
            let g = Geometry::cuboid(size.x, size.y, size.z);
            set.add(Node::mesh(g, Material::default()).with_position(*at));
        }
        set
    };
    let floor = (vec3(12.0, 0.2, 12.0), vec3(0.0, -0.1, 0.0));
    let hidden = |p: Vec3, (size, at): (Vec3, Vec3)| (p - at).abs().cmplt(size * 0.5 - 0.02).all();

    // A roof that sticks out by 0.4 m
    let rock = (vec3(1.6, 2.3, 2.4), vec3(1.3, 1.15, 0.0));
    let roof = (vec3(2.0, 0.3, 2.4), vec3(1.1, 2.45, 0.0));
    let (mut play, a) = cast(yard(&[floor, rock, roof]));
    let up = play.scramble(a, 0.0, vec3(0.55, 2.6, 0.0));
    let film = play.ready(up + 0.3);
    let hips = bone(&film, "A", "hips", 0.0, up + 0.2);
    assert!((hips.last().unwrap().y - 3.48).abs() < 0.05);
    for name in [
        "hips",
        "chest",
        "head",
        "leftHand",
        "rightHand",
        "leftFoot",
        "rightFoot",
    ] {
        for (i, p) in bone(&film, "A", name, 0.0, up).into_iter().enumerate() {
            let is_in = hidden(p, rock) || hidden(p, roof);
            assert!(
                !is_in,
                "{name} is in the rock at {} s: {p}",
                i as f32 / 60.0
            );
        }
        let speed = fastest(&film, "A", name);
        let most = if name.starts_with(['l', 'r']) {
            7.0
        } else {
            4.5
        };
        assert!(speed < most, "{name} jumps: {speed}");
    }

    // Nor is a leg in it between its joints.
    for side in ["left", "right"] {
        let get = |n: &str| bone(&film, "A", &format!("{side}{n}"), 0.0, up);
        let all = [get("UpperLeg"), get("LowerLeg"), get("Foot")];
        for i in 0..all[0].len() {
            for (a, b) in [(all[0][i], all[1][i]), (all[1][i], all[2][i])] {
                for k in 0..9 {
                    let p = a.lerp(b, k as f32 / 8.0);
                    assert!(
                        !hidden(p, rock) && !hidden(p, roof),
                        "the {side} leg is in the rock at {} s: {p}",
                        i as f32 / 60.0
                    );
                }
            }
        }
    }

    // A trunk that goes on above the branch: up beside it
    let mut set = yard(&[floor, (vec3(1.1, 0.14, 0.7), vec3(1.3, 1.93, 0.0))]);
    let trunk = Geometry::cylinder(0.17, 0.2, 4.4, 24);
    set.add(Node::mesh(trunk, Material::default()).at(0.8, 2.2, 0.0));
    let (mut play, a) = cast(set);
    let up = play.scramble(a, 0.0, vec3(1.45, 2.0, 0.0));
    let film = play.ready(up + 0.3);
    assert!((bone(&film, "A", "hips", up, up + 0.1)[0] - vec3(1.45, 2.88, 0.0)).length() < 0.06);
    for name in ["hips", "head"] {
        for p in bone(&film, "A", name, 0.0, up) {
            let off = (p - vec3(0.8, p.y, 0.0)).length();
            assert!(off > 0.22, "{name} is in the trunk at {p}");
        }
    }

    // Under a roof of 1.2 m, and on in there
    let block = (vec3(2.4, 1.6, 2.4), vec3(1.7, 0.8, 0.0));
    let roof = (vec3(2.4, 0.1, 2.4), vec3(1.7, 2.85, 0.0));
    let (mut play, a) = cast(yard(&[floor, block, roof]));
    let up = play.scramble(a, 0.0, vec3(1.0, 1.6, 0.0));
    let on = play.crawl(a, up, &[vec3(1.9, 1.6, 0.0)]);
    let film = play.ready(on + 0.2);
    for p in bone(&film, "A", "head", 0.0, on + 0.1) {
        // The top of the hair is 16 cm above the bone.
        assert!(p.x < 0.3 || p.y < 2.64, "the head is in the roof at {p}");
    }
    assert!((bone(&film, "A", "hips", on, on + 0.1)[0].x - 2.2).abs() < 0.35);
}

#[test]
fn bodies_turn_around_their_long_axis() {
    for (trick, turns) in [(Trick::Spin, 1), (Trick::Twist, 1), (Trick::DoubleTwist, 2)] {
        let most = 30.0;
        let mut play = Play::new(set().0);
        let a = play.cast(
            "A",
            person(false),
            vec3(-2.0, 0.0, 2.0),
            vec3(5.0, 0.0, 2.0),
        );
        let end = play.trick(a.unwrap(), 0.2, trick);
        let film = play.ready(end + 0.3);
        let [left, right] =
            ["leftUpperLeg", "rightUpperLeg"].map(|n| bone(&film, "A", n, 0.0, end));
        let across: Vec<Vec3> = (left.iter().zip(&right))
            .map(|(a, b)| (*a - *b).normalize())
            .collect();
        // The hips look to all sides, and at last to where they looked first.
        let back = across.iter().map(|d| d.dot(across[0])).fold(1.0, f32::min);
        assert!(back < -0.9, "{trick:?} only turns to {back}");
        assert!(across.last().unwrap().dot(across[0]) > 0.99);
        let sides: Vec<bool> = across.iter().map(|d| d.dot(across[0]) > 0.0).collect();
        let changes = sides.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(changes, 2 * turns, "{trick:?}");
        for w in across.windows(2) {
            let by = w[0].angle_between(w[1]) * 60.0;
            assert!(by < most, "{trick:?} turns with {by}");
        }
    }
}

#[test]
fn people_exercise_on_bars() {
    let tries = [
        (Exercise::PullUps(2), 2.05),
        (Exercise::Swings(2), 2.05),
        (Exercise::Giants(2), 2.2),
        (Exercise::BackHipCircle, 0.95),
    ];
    for (exercise, high) in tries {
        for old in [false, true] {
            let bar = Bar::new(vec3(-2.0, 0.0, 2.0), Vec3::Z, high, 1.4);
            let mut set = set().0;
            bar.add_to(&mut set, 0.0, &Material::default());
            let mut play = Play::new(set);
            let a = play.cast("A", person(old), vec3(-2.9, 0.0, 2.0), vec3(5.0, 0.0, 2.0));
            let end = play.exercise(a.unwrap(), 0.2, &bar, exercise);
            let film = play.ready(end + 0.3);
            let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
            let (hips, head) = (get("hips"), get("head"));
            let hands = ["leftHand", "rightHand"].map(get);
            // While the feet are off the ground both hands are at the bar.
            let feet = ["leftFoot", "rightFoot"].map(get);
            let free = |i: &usize| feet[0][*i].y.min(feet[1][*i].y) > 0.16;
            let all: Vec<usize> = (0..hips.len()).filter(free).collect();
            assert!(all.len() > 80, "{exercise:?} hangs for {}", all.len());
            for i in &all[12..all.len() - 14] {
                for hand in &hands {
                    let off = (hand[*i] - vec3(-2.0, high, hand[*i].z)).length();
                    assert!(
                        off < 0.14,
                        "{exercise:?}: a hand is {off} off at {}",
                        *i as f32 / 60.0
                    );
                }
            }
            let top = head.iter().map(|p| p.y).fold(0.0, f32::max);
            match exercise {
                Exercise::PullUps(_) => assert!(top > high - 0.06, "the chin is not up: {top}"),
                Exercise::Swings(_) => {
                    let far = feet[0].iter().map(|p| p.x + 2.0);
                    let (a, b) = far.fold((0.0f32, 0.0f32), |(a, b), x| (a.min(x), b.max(x)));
                    assert!(a < -0.7 && b > 0.7, "{a} {b}");
                }
                Exercise::Giants(count) => {
                    // All of it is above the bar, once in each turn.
                    let up: Vec<bool> = hips.iter().map(|p| p.y > high + 0.6).collect();
                    let tops = up.windows(2).filter(|w| !w[0] && w[1]).count();
                    assert_eq!(tops, count);
                    assert!(feet[0].iter().map(|p| p.y).fold(0.0, f32::max) > high + 1.5);
                }
                Exercise::BackHipCircle => {
                    let over = (0..hips.len())
                        .filter(|i| head[*i].y < hips[*i].y - 0.25)
                        .count();
                    assert!(over > 20, "it does not go around");
                    assert!(head.iter().all(|p| p.y > 0.2));
                    let flaws = kinds(&film);
                    let is_bad = |k: &FlawKind| matches!(k, FlawKind::Inside { .. });
                    assert!(!flaws.iter().any(is_bad), "{flaws:?}");
                }
            }
            for w in hips.windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                // From a higher bar the landing is harder.
                let most = if high > 2.1 { 100.0 } else { 70.0 };
                assert!(jerk < most, "{exercise:?} jerks with {jerk} at {}", w[1]);
            }
            for f in &feet {
                assert!(
                    f.iter().all(|p| p.y > 0.05),
                    "{exercise:?}: a foot is in the floor"
                );
            }
            let last = hips.last().unwrap();
            assert!((last.y - 0.86).abs() < 0.03, "{exercise:?} ends at {last}");
        }
    }
}

#[test]
fn people_leap_over_and_carry_each_other() {
    let start = || {
        let mut play = Play::new(set().0);
        let a = play.cast(
            "A",
            person(false),
            vec3(-3.4, 0.0, 2.2),
            vec3(5.0, 0.0, 2.2),
        );
        let b = play.cast("B", person(true), vec3(-1.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        (play, a.unwrap(), b.unwrap())
    };
    let (mut play, a, b) = start();
    let end = play.leapfrog(a, b, 0.2);
    let film = play.ready(end + 0.3);
    let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
    let (hips, below, head) = (get("A", "hips"), get("B", "hips"), get("B", "head"));
    let (left, right) = (get("A", "leftFoot"), get("A", "rightFoot"));
    for i in 0..hips.len() {
        if (hips[i].x - below[i].x).abs() < 0.2 {
            assert!(
                hips[i].y > below[i].y + 0.28,
                "through the back: {} {}",
                hips[i],
                below[i]
            );
            assert!(hips[i].y > head[i].y - 0.05);
        }
        for foot in [left[i], right[i]] {
            let near = (foot - below[i]).with_y(0.0).length();
            assert!(
                near > 0.17,
                "a foot is in the other one at {}",
                i as f32 / 60.0
            );
        }
    }
    let hand = get("A", "leftHand");
    let near = hand.iter().zip(&below).map(|(h, b)| (*h - *b).length());
    assert!(
        near.fold(9.0, f32::min) < 0.4,
        "the hands do not touch the back"
    );
    assert!(hips.last().unwrap().x > -0.6);

    let (mut play, a, b) = start();
    let end = play.piggyback(b, a, 0.2, &[vec3(1.5, 0.0, 2.2), vec3(2.2, 0.0, 3.0)]);
    let film = play.ready(end + 0.3);
    let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
    let (up, low) = (get("A", "hips"), get("B", "chest"));
    let feet = ["leftFoot", "rightFoot"].map(|n| get("A", n));
    let rides: Vec<usize> = (0..up.len())
        .filter(|i| feet[0][*i].y.min(feet[1][*i].y) > 0.2)
        .collect();
    assert!(rides.len() > 150, "carried for {}", rides.len());
    for i in &rides {
        let off = up[*i].distance(low[*i]);
        assert!(
            (0.15..0.5).contains(&off),
            "{off} from the back at {}",
            *i as f32 / 60.0
        );
    }
    for who in ["A", "B"] {
        for name in ["hips", "head", "leftHand", "rightFoot"] {
            let speed = fastest(&film, who, name);
            assert!(speed < 4.5, "{name} of {who} jumps: {speed}");
        }
    }
    let eyes = film.scene(end * 0.6).find("A").is_some();
    assert!(
        eyes && kinds(&film)
            .iter()
            .all(|k| !matches!(k, FlawKind::Together { .. }))
    );
}

#[test]
fn people_lift_and_throw_each_other() {
    for (lift, old) in [
        (Lift::High(2.0), false),
        (Lift::Around(1), true),
        (Lift::Toss(2), false),
    ] {
        let mut play = Play::new(set().0);
        let a = play.cast("A", person(old), vec3(-2.6, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let b = play.cast("B", person(!old), vec3(-1.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let (a, b) = (a.unwrap(), b.unwrap());
        let end = play.lift(a, b, 0.2, lift);
        let film = play.ready(end + 0.4);
        let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.3);
        let (up, low) = (get("B", "hips"), get("A", "hips"));
        let hands = ["leftHand", "rightHand"].map(|n| get("A", n));
        let feet = ["leftFoot", "rightFoot"].map(|n| get("B", n));
        let highest = up.iter().map(|p| p.y).fold(0.0, f32::max);
        let wanted = match lift {
            Lift::High(_) => 1.4,
            Lift::Around(_) => 1.0,
            Lift::Toss(_) | Lift::Flip => 1.75,
        };
        assert!(highest > wanted, "{lift:?} is only {highest} high");
        let free: Vec<usize> = (0..up.len())
            .filter(|i| feet[0][*i].y.min(feet[1][*i].y) > 0.16)
            .collect();
        assert!(free.len() > 60, "{lift:?}");
        let mut thrown = 0;
        for i in &free {
            // The hands are at the waist, or the body falls.
            let far = hands.iter().map(|h| h[*i].distance(up[*i]));
            if far.fold(0.0, f32::max) > 0.27 {
                thrown += 1;
            }
            let apart = (up[*i] - low[*i]).with_y(0.0).length();
            assert!((0.2..0.5).contains(&apart), "{lift:?}: {apart} apart");
        }
        match lift {
            Lift::Toss(count) => assert!((count * 15..count * 40).contains(&thrown), "{thrown}"),
            _ => assert_eq!(thrown, 0, "{lift:?} lets go"),
        }
        if matches!(lift, Lift::Around(_)) {
            let way = |i: usize| (up[i] - low[i]).with_y(0.0).normalize();
            let first = way(free[0]);
            let back = free.iter().map(|i| way(*i).dot(first)).fold(1.0, f32::min);
            assert!(back < -0.95, "it does not go around: {back}");
        }
        for (who, most) in [("A", 60.0), ("B", 75.0)] {
            for w in get(who, "hips").windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                assert!(jerk < most, "{lift:?}: {who} jerks with {jerk} at {}", w[1]);
            }
            for name in ["head", "leftHand", "rightFoot"] {
                let speed = fastest(&film, who, name);
                assert!(speed < 6.5, "{lift:?}: {name} of {who} jumps: {speed}");
            }
        }
        for p in [feet[0].last(), feet[1].last()].into_iter().flatten() {
            assert!((p.y - 0.07).abs() < 0.02, "{lift:?} ends at {p}");
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| {
            matches!(
                k,
                FlawKind::Together { .. } | FlawKind::Through { .. } | FlawKind::Floats { .. }
            )
        };
        assert!(!flaws.iter().any(is_bad), "{lift:?}: {flaws:?}");
    }
}

/// Puts a bag on the back of a character, and a lamp on it that shares a mesh with a ring on a hand.
fn with_a_bag(mut model: Model) -> Model {
    let own = ModelInstance {
        root: NodeId(0),
        offset: 0,
        len: model.scene.len() as u32,
    };
    let side = model.front().z;
    let bones = ["chest", "leftHand"].map(|b| model.bone(&own, b).unwrap());
    let mut add = |name: &str, parts: &[(Vec3, Vec3, u16)]| {
        let boxes = parts.iter().map(|(size, at, bone)| {
            // Each one is in the space of its bone, which has no turn at rest.
            let mut g = Geometry::cuboid(size.x, size.y, size.z);
            let at = vec3(at.x * side, at.y, at.z * side);
            g.positions.iter_mut().for_each(|p| *p += at);
            (g, *bone)
        });
        let (boxes, by): (Vec<Geometry>, Vec<u16>) = boxes.unzip();
        let joints: Vec<[u16; 4]> = (boxes.iter().zip(by))
            .flat_map(|(g, bone)| vec![[bone; 4]; g.positions.len()])
            .collect();
        let mut whole = Geometry::merge(boxes);
        whole.skin = Some(SkinWeights {
            weights: vec![[1.0, 0.0, 0.0, 0.0]; joints.len()],
            joints,
        });
        let mut node = Node::mesh(whole, Material::default()).named(name);
        node.mesh_mut().unwrap().skin = Some(Skin {
            joints: bones.to_vec(),
            inverse_bind_matrices: std::sync::Arc::new(vec![Mat4::IDENTITY; 2]),
        });
        model.scene.add(node);
    };
    add(
        "satchel",
        &[(vec3(0.3, 0.36, 0.28), vec3(0.0, 0.0, -0.22), 0)],
    );
    add(
        "glass",
        &[
            (vec3(0.05, 0.05, 0.04), vec3(0.0, 0.0, -0.37), 0),
            (Vec3::splat(0.03), Vec3::ZERO, 1),
        ],
    );
    model
}

#[test]
fn bags_are_put_down_and_taken_up_again() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let model = with_a_bag(person(old));
        let a = play.cast("A", model, vec3(-2.0, 0.0, 2.0), vec3(5.0, 0.0, 2.0));
        let a = a.unwrap();
        assert_eq!(play.wears(a).len(), 4, "{:?}", play.wears(a));
        let down = play.set_down(a, 0.2, "satchel", vec3(-1.9, 0.0, 2.4));
        let away = play.walk(a, down, &[vec3(-0.9, 0.0, 2.6)]);
        let up = play.take_up(a, away);
        let film = play.ready(up + 0.3);
        // All that is seen of a mesh, wherever it is
        let seen = |t: f32| {
            let scene = film.scene(t);
            let visible = scene.visibilities();
            let all = scene.nodes().filter(|(id, _)| visible[id.index()]);
            let all: Vec<Geometry> = all.filter_map(|(id, _)| scene.pose(id)).collect();
            let is_bag =
                |g: &&Geometry| g.bounds().size().min_element() > 0.2 && g.positions.len() == 24;
            let bags: Vec<Vec3> = all
                .iter()
                .filter(is_bag)
                .map(|g| g.bounds().center())
                .collect();
            assert_eq!(bags.len(), 1, "at {t} there are {} bags", bags.len());
            bags[0]
        };
        let lies = seen(f32::midpoint(down, away));
        assert!(
            (lies - vec3(-1.9, 0.18, 2.4)).length() < 0.03,
            "it lies at {lies}"
        );
        for t in [0.1, up + 0.2] {
            assert!(seen(t).y > 0.9, "it is not on the back at {t}");
        }
        // It never jumps.
        let count = (up * 30.0) as usize;
        let way: Vec<Vec3> = (0..count).map(|i| seen(i as f32 / 30.0)).collect();
        for w in way.windows(2) {
            let speed = w[0].distance(w[1]) * 30.0;
            assert!(speed < 3.5, "the bag jumps with {speed} at {}", w[0]);
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| matches!(k, FlawKind::Through { .. } | FlawKind::TooFar { .. });
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }

    // Who carries someone puts it down first.
    let mut play = Play::new(set().0);
    let model = with_a_bag(person(false));
    let a = play.cast("A", model, vec3(-1.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
    let b = play.cast("B", person(true), vec3(-2.6, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
    let (a, b) = (a.unwrap(), b.unwrap());
    let end = play.piggyback(a, b, 0.2, &[vec3(1.0, 0.0, 2.4)]);
    let film = play.ready(end);
    let (up, low) = (
        bone(&film, "B", "hips", 0.0, end),
        bone(&film, "A", "chest", 0.0, end),
    );
    let near = up.iter().zip(&low).map(|(a, b)| a.distance(*b));
    assert!(near.fold(9.0, f32::min) < 0.34);
    let flaws = kinds(&film);
    let is_bad = |k: &FlawKind| matches!(k, FlawKind::Through { .. });
    assert!(!flaws.iter().any(is_bad), "{flaws:?}");
}

#[test]
fn what_is_taken_off_goes_through_nobody() {
    let close = |off: bool| {
        let mut play = Play::new(set().0);
        let model = with_a_bag(person(false));
        let a = play.cast("A", model, vec3(-1.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let b = with_a_bag(person(true));
        let b = play.cast("B", b, vec3(-1.5, 0.0, 2.2), vec3(-5.0, 0.0, 2.2));
        for role in [a.unwrap(), b.unwrap()] {
            if off {
                play.take_off(role, 0.0, "satchel");
                play.take_off(role, 0.0, "bag");
            }
        }
        let flaws = kinds(&play.ready(1.0));
        flaws.iter().any(|k| matches!(k, FlawKind::Through { .. }))
    };
    assert!(close(false), "two bags in the same place are not found");
    assert!(!close(true), "a bag that is not worn is found");
}

/// How far a place is from a line between two others.
fn off_line(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let way = b - a;
    let x = ((p - a).dot(way) / way.length_squared()).clamp(0.0, 1.0);
    p.distance(a + way * x)
}

#[test]
fn toes_stay_over_the_ground_when_people_kneel() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let who = play.cast("A", person(old), vec3(-1.0, 0.0, 2.2), vec3(-1.0, 0.0, 9.0));
        let who = who.unwrap();
        let place = vec3(-1.0, 0.0, 2.1);
        let down = play.kneel(who, 0.2, place, vec3(-1.0, 0.0, 9.0));
        let end = play.stand(who, down + 0.3);
        let film = play.ready(end + 0.2);
        let stands = bone(&film, "A", "leftFoot", 0.0, 0.02)[0].y;
        for name in ["leftFoot", "rightFoot"] {
            let low = bone(&film, "A", name, 0.0, end)
                .iter()
                .map(|p| p.y)
                .fold(9.0, f32::min);
            assert!(
                low > 0.3 * stands,
                "{name} is at {low}, and stands at {stands}"
            );
        }
        for name in ["leftToes", "rightToes"] {
            let all = bone(&film, "A", name, 0.0, end);
            let low = all.iter().map(|p| p.y).fold(9.0, f32::min);
            assert!(
                low > all[0].y - 0.004,
                "{name} are at {low}, and stand at {}",
                all[0].y
            );
        }
    }
}

#[test]
fn shoes_and_long_hair_lie_on_the_ground_when_people_kneel() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let place = vec3(-1.0, 0.0, 2.1);
        let ahead = vec3(-1.0, 0.0, 9.0);
        let who = play.cast("A", figure(old, false, true), place, ahead);
        let who = who.unwrap();
        let down = play.kneel(who, 0.2, place, ahead);
        let end = play.stand(who, down + 0.8);
        let film = play.ready(end + 0.2);
        for i in 0..(end * 30.0) as usize {
            let time = i as f32 / 30.0;
            let scene = film.scene(time);
            let root = scene.find("A").unwrap();
            let mut lows = [9f32; 2];
            for id in scene.descendants(root) {
                let name = scene[id].name.as_deref().unwrap_or_default();
                let Some(side) = ["left", "right"].iter().position(|s| name.starts_with(s)) else {
                    continue;
                };
                if let (true, Object::Mesh(mesh)) = (
                    name.ends_with("Foot") || name.ends_with("Toes"),
                    &scene[id].object,
                ) {
                    let world = scene.world_matrix(id);
                    for p in &mesh.geometry.positions {
                        lows[side] = lows[side].min(world.transform_point3(*p).y);
                    }
                }
            }
            // On the way to the place a foot is up, but not while the knees go down.
            let kneels = time > down - 0.9 && time < down + 0.8;
            for low in lows {
                assert!(low > -0.012, "a shoe is {low} deep at {time}");
                assert!(!kneels || low < 0.012, "a shoe is {low} high at {time}");
            }
        }
        if !old {
            let all = bone(&film, "A", "hairEnd", 0.0, end);
            let low = all.iter().map(|p| p.y).fold(9.0, f32::min);
            assert!(
                (-0.02..0.1).contains(&low),
                "the end of the hair is at {low}"
            );
        }
    }
}

#[test]
fn hair_goes_around_who_is_very_near() {
    let mut play = Play::new(set().0);
    let a = play.cast(
        "A",
        person(false),
        vec3(-1.0, 0.0, 2.2),
        vec3(5.0, 0.0, 2.2),
    );
    let b = play.cast("B", person(true), vec3(-2.6, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
    let end = play.piggyback(a.unwrap(), b.unwrap(), 0.2, &[vec3(1.0, 0.0, 2.4)]);
    let film = play.ready(end);
    let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end);
    let (hair, low, high) = (get("A", "hairEnd"), get("B", "hips"), get("B", "neck"));
    let near = (0..hair.len()).map(|i| off_line(hair[i], low[i], high[i]));
    let near = near.fold(9.0, f32::min);
    assert!(near > 0.085, "the plait is in the other one: {near}");
}

#[test]
fn people_are_thrown_from_one_to_another() {
    for roof in [None, Some(2.35)] {
        let mut set = set().0;
        if let Some(y) = roof {
            let top = Geometry::cuboid(8.0, 0.1, 8.0);
            set.add(
                Node::mesh(top, Material::default())
                    .at(0.0, y + 0.05, 0.0)
                    .named("roof"),
            );
        }
        let mut play = Play::new(set);
        let mut cast = |name: &str, old: bool, x: f32| {
            let who = play.cast(name, person(old), vec3(x, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
            who.unwrap()
        };
        let (a, b, c) = (
            cast("A", false, -2.6),
            cast("B", true, -1.4),
            cast("C", false, 2.0),
        );
        let end = play.throw_to(a, b, c, 0.2);
        let film = play.ready(end + 0.3);
        let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
        let (up, head) = (get("B", "hips"), get("B", "head"));
        let hands = [
            ("A", "leftHand"),
            ("A", "rightHand"),
            ("C", "leftHand"),
            ("C", "rightHand"),
        ];
        let hands = hands.map(|(w, n)| get(w, n));
        let feet = ["leftFoot", "rightFoot"].map(|n| get("B", n));
        let free: Vec<usize> = (0..up.len())
            .filter(|i| feet[0][*i].y.min(feet[1][*i].y) > 0.16)
            .collect();
        // Nobody holds the body for a moment, and it goes from one to the other.
        let held = |i: usize, k: usize| {
            hands[k][i]
                .distance(up[i])
                .max(hands[k + 1][i].distance(up[i]))
                < 0.27
        };
        let alone = free
            .iter()
            .filter(|i| !held(**i, 0) && !held(**i, 2))
            .count();
        let least = if roof.is_some() { 4 } else { 15 };
        assert!((least..50).contains(&alone), "it flies for {alone}");
        assert!(held(free[0] + 5, 0) && held(free[free.len() - 6], 2));
        let highest = head.iter().map(|p| p.y).fold(0.0, f32::max);
        // The top of the hair is 16 cm above the bone.
        assert!(
            highest + 0.16 < roof.unwrap_or(9.0),
            "the head is at {highest}"
        );
        assert!(up.last().unwrap().distance(up[0]) > 0.5);
        assert!((feet[0].last().unwrap().y - 0.07).abs() < 0.02);
        for (who, most) in [("A", 60.0), ("B", 75.0), ("C", 60.0)] {
            for w in get(who, "hips").windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                assert!(jerk < most, "{who} jerks with {jerk} at {}", w[1]);
            }
            for name in ["head", "leftHand", "rightFoot"] {
                let speed = fastest(&film, who, name);
                assert!(speed < 7.0, "{name} of {who} jumps: {speed}");
            }
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| {
            matches!(
                k,
                FlawKind::Together { .. } | FlawKind::Through { .. } | FlawKind::Inside { .. }
            )
        };
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn tricks_below_a_low_roof_are_found() {
    let hits = |high: f32| {
        let mut set = set().0;
        let top = Geometry::cuboid(8.0, 0.1, 8.0);
        set.add(
            Node::mesh(top, Material::default())
                .at(0.0, high + 0.05, 0.0)
                .named("roof"),
        );
        let mut play = Play::new(set);
        let a = play.cast(
            "A",
            person(false),
            vec3(-2.0, 0.0, 2.2),
            vec3(5.0, 0.0, 2.2),
        );
        let end = play.trick(a.unwrap(), 0.2, Trick::DoubleBackflip);
        let flaws = kinds(&play.ready(end));
        flaws.iter().any(|k| matches!(k, FlawKind::Inside { .. }))
    };
    assert!(hits(2.3), "nobody says that the roof is too low");
    assert!(!hits(3.4));
}

#[test]
fn people_hold_themselves_on_rings() {
    for old in [false, true] {
        let rings = Rings::new(vec3(-2.0, 0.0, 2.0), Vec3::Z, 2.2, 3.6);
        let mut set = set().0;
        rings.add_to(&mut set, 0.0, &Material::default());
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(-3.0, 0.0, 2.0), vec3(5.0, 0.0, 2.0));
        let moves = [RingMove::LSit(0.8), RingMove::Cross(0.8)];
        let end = play.on_rings(a.unwrap(), 0.2, &rings, &moves);
        let film = play.ready(end + 0.3);
        let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
        let (hips, chest) = (get("hips"), get("chest"));
        let hands = ["leftHand", "rightHand"].map(get);
        let feet = ["leftFoot", "rightFoot"].map(get);
        let highest = hips.iter().map(|p| p.y).fold(0.0, f32::max);
        assert!(highest > 2.05, "it is not above the rings: {highest}");
        let apart = (0..hips.len()).map(|i| hands[0][i].distance(hands[1][i]));
        assert!(apart.fold(0.0, f32::max) > 1.1, "no cross");
        let sits = |i: &usize| (feet[0][*i] - hips[*i]).with_y(0.0).length() > 0.65;
        assert!((0..hips.len()).filter(sits).count() > 40, "no L");
        // A hand has its ring while the feet are free.
        let free: Vec<usize> = (0..hips.len())
            .filter(|i| feet[0][*i].y.min(feet[1][*i].y) > 0.3)
            .collect();
        for i in free[20..free.len() - 30].iter().step_by(6) {
            let scene = film.scene(*i as f32 / 60.0);
            let is_ring = |n: &Node| n.name.as_deref() == Some("ring");
            let all = scene.nodes().filter(|(_, n)| is_ring(n));
            let all: Vec<Vec3> = all.map(|(id, _)| scene.world_position(id)).collect();
            for hand in &hands {
                let near = all.iter().map(|r| r.distance(hand[*i])).fold(9.0, f32::min);
                assert!(near < 0.21, "a ring is {near} from its hand");
            }
        }
        for w in hips.windows(3) {
            let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
            assert!(jerk < 100.0, "it jerks with {jerk} at {}", w[1]);
        }
        assert!((hips.last().unwrap().y - 0.87).abs() < 0.03);
        assert!(chest.iter().all(|p| (p.z - 2.0).abs() < 0.3));
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| matches!(k, FlawKind::Through { .. } | FlawKind::Set(_));
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn people_balance_on_a_beam() {
    for old in [false, true] {
        let beam = Beam::new(vec3(-2.8, 0.0, 2.0), vec3(2.8, 0.0, 2.0), 0.4);
        let mut set = set().0;
        beam.add_to(&mut set, 0.0, &Material::default());
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(-3.7, 0.0, 2.4), vec3(5.0, 0.0, 2.4));
        let moves = [BeamMove::Cartwheel, BeamMove::Turn];
        let end = play.balance(a.unwrap(), 0.2, &beam, &moves);
        let film = play.ready(end + 0.3);
        let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
        let (hips, head) = (get("hips"), get("head"));
        let feet = ["leftFoot", "rightFoot"].map(get);
        let mut on = 0;
        for foot in &feet {
            for w in foot.windows(2) {
                // A foot that stands up there: its middle is over the beam.
                let stands = w[0].distance(w[1]) < 2e-4 && w[0].y > 0.35;
                if stands {
                    on += 1;
                    assert!(
                        (w[0].z - 2.0).abs() < 0.085,
                        "a foot is beside it: {}",
                        w[0]
                    );
                    assert!((w[0].y - 0.47).abs() < 0.02, "a foot is at {}", w[0]);
                    assert!(w[0].x.abs() < 2.85);
                }
            }
        }
        assert!(on > 400, "on the beam for {on}");
        assert!(
            (0..hips.len()).any(|i| head[i].y < hips[i].y - 0.3),
            "no cartwheel"
        );
        let far = hips.iter().map(|p| p.x).fold(-9.0, f32::max);
        assert!(far > 1.5, "it only gets to {far}");
        let last = hips.last().unwrap();
        assert!(
            last.x < -2.9 && (last.y - 0.87).abs() < 0.03,
            "it ends at {last}"
        );
        for name in ["hips", "head", "leftHand", "leftFoot"] {
            let speed = fastest(&film, "A", name);
            // The arms swing so fast for the jump onto it.
            assert!(speed < 9.0, "{name} jumps: {speed}");
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| matches!(k, FlawKind::Floats { .. } | FlawKind::Inside { .. });
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn people_build_a_pyramid() {
    let mut play = Play::new(set().0);
    let all: Vec<Role> = (0..6)
        .map(|i| {
            let at = vec3(-2.5 + 0.9 * i as f32, 0.0, if i < 3 { 1.6 } else { -1.2 });
            let who = play.cast(
                &format!("P{i}"),
                person(i % 2 == 0),
                at,
                vec3(0.0, 0.0, 9.0),
            );
            who.unwrap()
        })
        .collect();
    let rows: [&[Role]; 3] = [&all[..3], &all[3..5], &all[5..]];
    let place = vec3(0.0, 0.0, 2.6);
    let end = play.pyramid(&rows, 0.2, place, vec3(0.0, 0.0, 9.0), 1.0);
    let film = play.ready(end + 0.2);
    let hips: Vec<Vec<Vec3>> = (0..6)
        .map(|i| bone(&film, &format!("P{i}"), "hips", 0.0, end + 0.1))
        .collect();
    // When the last one is up, each row is on the one below.
    let top = (0..hips[5].len()).max_by(|a, b| hips[5][*a].y.total_cmp(&hips[5][*b].y));
    let top = top.unwrap();
    for (low, high) in [(0, 3), (1, 3), (1, 4), (2, 4), (3, 5), (4, 5)] {
        let by = hips[high][top].y - hips[low][top].y;
        assert!((0.4..0.75).contains(&by), "P{high} is {by} over P{low}");
    }
    let t = top as f32 / 60.0;
    for (i, below) in [(3, [0, 1]), (4, [1, 2]), (5, [3, 4])] {
        for side in ["left", "right"] {
            let knee = bone(
                &film,
                &format!("P{i}"),
                &format!("{side}LowerLeg"),
                t,
                t + 0.02,
            )[0];
            let near = below.map(|k| {
                let get = |n: &str| bone(&film, &format!("P{k}"), n, t, t + 0.02)[0];
                off_line(knee, get("hips"), get("chest"))
            });
            let near = near[0].min(near[1]);
            assert!(
                (0.1..0.24).contains(&near),
                "a knee of P{i} is {near} from a back"
            );
        }
    }
    for (i, hips) in hips.iter().enumerate() {
        let name = format!("P{i}");
        for part in ["hips", "head", "leftHand", "rightFoot"] {
            let speed = fastest(&film, &name, part);
            assert!(speed < 5.5, "{part} of {name} jumps: {speed}");
        }
        assert!(
            (hips.last().unwrap().y - 0.87).abs() < 0.03,
            "{name} does not stand"
        );
    }
    let flaws = kinds(&film);
    let is_bad = |k: &FlawKind| matches!(k, FlawKind::Through { .. });
    assert!(!flaws.iter().any(is_bad), "{flaws:?}");
}

#[test]
fn a_turn_after_a_walk_is_soft() {
    for toward in [
        vec3(-4.0, 0.0, 3.0),
        vec3(0.5, 0.0, -4.0),
        vec3(4.0, 0.0, 3.5),
        vec3(-4.0, 0.0, 1.0),
    ] {
        for far in [0.6, 1.1, 1.6, 2.0] {
            let mut play = Play::new(set().0);
            let a = play
                .cast(
                    "A",
                    person(false),
                    vec3(-1.5, 0.0, 2.2),
                    vec3(5.0, 0.0, 2.2),
                )
                .unwrap();
            let end = play.walk(a, 0.2, &[vec3(-1.5 + far, 0.0, 2.2)]);
            let end = play.turn(a, end, toward);
            let film = play.ready(end + 0.3);
            for w in bone(&film, "A", "hips", 0.0, end + 0.2).windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                // The weight goes from foot to foot.
                assert!(
                    jerk < 32.0,
                    "{far} m and {toward}: it jerks with {jerk} at {}",
                    w[1]
                );
            }
        }
    }
}

/// The way from the hips to the head, for all times.
fn tops(film: &Film, who: &str, end: f32) -> Vec<Vec3> {
    let (hips, head) = (
        bone(film, who, "hips", 0.0, end),
        bone(film, who, "head", 0.0, end),
    );
    hips.iter()
        .zip(&head)
        .map(|(a, b)| (*b - *a).normalize())
        .collect()
}

#[test]
fn people_go_around_each_other() {
    // Someone stands in the way, goes across it, or comes along it.
    for case in 0..3 {
        for runs in [false, true] {
            let mut play = Play::new(set().0);
            let a = play.cast(
                "A",
                person(false),
                vec3(-3.5, 0.0, 2.2),
                vec3(5.0, 0.0, 2.2),
            );
            let at = [
                vec3(-0.5, 0.0, 2.2),
                vec3(-0.4, 0.0, 0.4),
                vec3(3.0, 0.0, 2.2),
            ][case];
            let b = play.cast("B", person(true), at, vec3(-5.0, 0.0, 2.2));
            let (a, b) = (a.unwrap(), b.unwrap());
            let goes = match case {
                0 => 0.0,
                1 => play.walk(b, 1.2, &[vec3(-0.4, 0.0, 3.8)]),
                _ => play.walk(b, 0.3, &[vec3(-3.0, 0.0, 2.2)]),
            };
            let to = vec3(2.6, 0.0, 2.2);
            let end = if runs {
                play.run(a, 0.3, &[to])
            } else {
                play.walk(a, 0.3, &[to])
            };
            let end = end.max(goes);
            let film = play.ready(end + 0.2);
            let (one, other) = (
                bone(&film, "A", "hips", 0.0, end),
                bone(&film, "B", "hips", 0.0, end),
            );
            let near = one
                .iter()
                .zip(&other)
                .map(|(p, q)| (*p - *q).with_y(0.0).length());
            let near = near.fold(9.0, f32::min);
            assert!(
                near > 0.36,
                "case {case}, runs {runs}: {near} from each other"
            );
            assert!((*one.last().unwrap() - to).with_y(0.0).length() < 0.08);
        }
    }
    // In a narrow place it waits until the other one has gone on.
    let mut narrow = set().0;
    for z in [1.75, 2.65] {
        let wall = Node::mesh(Geometry::cuboid(7.0, 2.4, 0.1), Material::default());
        narrow.add(wall.at(-0.5, 1.2, z).named("side"));
    }
    let mut play = Play::new(narrow);
    let a = play.cast(
        "A",
        person(false),
        vec3(-3.0, 0.0, 2.2),
        vec3(5.0, 0.0, 2.2),
    );
    let b = play.cast("B", person(true), vec3(-1.5, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
    play.walk(b.unwrap(), 1.3, &[vec3(2.6, 0.0, 2.2)]);
    let end = play.walk(a.unwrap(), 0.3, &[vec3(1.0, 0.0, 2.2)]);
    let film = play.ready(end);
    let (one, other) = (
        bone(&film, "A", "hips", 0.0, end),
        bone(&film, "B", "hips", 0.0, end),
    );
    let near = one
        .iter()
        .zip(&other)
        .map(|(p, q)| p.distance(*q))
        .fold(9.0, f32::min);
    assert!(near > 0.4, "{near} behind the other one");
    assert!(one.iter().all(|p| (p.z - 2.2).abs() < 0.1));
    assert!((one.last().unwrap().x - 1.0).abs() < 0.08);
    // Out of a group of people it is not much longer than the straight way.
    let mut play = Play::new(set().0);
    let places = [
        (0.0, 1.9),
        (-0.6, 2.6),
        (0.55, 2.7),
        (-0.1, 3.3),
        (-0.9, 1.7),
    ];
    let all = places.map(|(x, z)| {
        let (at, toward) = (vec3(x - 1.0, 0.0, z), vec3(x - 1.0, 0.0, 9.0));
        play.cast(&format!("P{x}"), person(false), at, toward)
            .unwrap()
    });
    let end = play.walk(all[0], 0.3, &[vec3(-1.3, 0.0, 4.2)]);
    assert!(end < 6.5, "it takes until {end}");
    // A free way is straight.
    let mut play = Play::new(set().0);
    let a = play
        .cast(
            "A",
            person(false),
            vec3(-3.5, 0.0, 2.2),
            vec3(5.0, 0.0, 2.2),
        )
        .unwrap();
    play.cast("B", person(true), vec3(-0.5, 0.0, 3.2), vec3(5.0, 0.0, 2.2))
        .unwrap();
    let end = play.walk(a, 0.3, &[vec3(2.0, 0.0, 2.2)]);
    let film = play.ready(end);
    assert!(
        bone(&film, "A", "hips", 0.0, end)
            .iter()
            .all(|p| (p.z - 2.2).abs() < 0.08)
    );
}

#[test]
fn people_swing_on_rings() {
    for old in [false, true] {
        let rings = Rings::new(vec3(-2.0, 0.0, 2.0), Vec3::Z, 2.2, 3.6);
        let mut set = set().0;
        rings.add_to(&mut set, 0.0, &Material::default());
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(-3.0, 0.0, 2.0), vec3(5.0, 0.0, 2.0));
        let moves = [
            RingMove::Support(0.4),
            RingMove::Swings(3),
            RingMove::Support(0.4),
        ];
        let end = play.on_rings(a.unwrap(), 0.2, &rings, &moves);
        let film = play.ready(end + 0.3);
        let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
        let (hips, feet, hand) = (get("hips"), get("leftFoot"), get("leftHand"));
        let far = feet.iter().zip(&hand).map(|(f, h)| f.x - h.x);
        let (low, high) = far.fold((9.0f32, -9.0f32), |a, x| (a.0.min(x), a.1.max(x)));
        assert!(low < -0.9 && high > 0.9, "it swings from {low} to {high}");
        // Up, down for the swings, and up again
        let ups = hips
            .windows(2)
            .filter(|w| w[0].y < 2.0 && w[1].y >= 2.0)
            .count();
        assert_eq!(ups, 2);
        for w in hips.windows(3) {
            let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
            assert!(jerk < 100.0, "it jerks with {jerk} at {}", w[1]);
        }
        assert!((hips.last().unwrap().y - 0.87).abs() < 0.03);
    }
}

#[test]
fn people_turn_over_on_a_beam() {
    for old in [false, true] {
        let beam = Beam::new(vec3(-2.8, 0.0, 2.0), vec3(2.8, 0.0, 2.0), 0.4);
        let mut set = set().0;
        beam.add_to(&mut set, 0.0, &Material::default());
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(-3.7, 0.0, 2.4), vec3(5.0, 0.0, 2.4));
        let moves = [
            BeamMove::Somersault,
            BeamMove::Backflip,
            BeamMove::Turn,
            BeamMove::Somersault,
        ];
        let end = play.balance(a.unwrap(), 0.2, &beam, &moves);
        let film = play.ready(end + 0.3);
        let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
        let up = tops(&film, "A", end + 0.2);
        let over = up
            .windows(2)
            .filter(|w| w[0].y > 0.0 && w[1].y <= 0.0)
            .count();
        assert_eq!(over, 3, "so many turns");
        let feet = ["leftFoot", "rightFoot"].map(get);
        let mut on = 0;
        for i in 1..up.len() {
            let stands = |f: &Vec<Vec3>| f[i].distance(f[i - 1]) < 2e-4 && f[i].y > 0.35;
            for foot in &feet {
                if stands(foot) {
                    on += 1;
                    assert!(
                        (foot[i].z - 2.0).abs() < 0.085,
                        "a foot is beside it: {}",
                        foot[i]
                    );
                    assert!(foot[i].y < 0.5, "a foot is at {}", foot[i]);
                }
            }
            if stands(&feet[0]) && stands(&feet[1]) {
                let apart = (feet[0][i].x - feet[1][i].x).abs();
                assert!(
                    apart > 0.14 || (feet[0][i].z - feet[1][i].z).abs() > 0.14,
                    "a foot is in the other one: {} {}",
                    feet[0][i],
                    feet[1][i]
                );
            }
        }
        assert!(on > 400, "on the beam for {on}");
        for w in get("hips").windows(2) {
            let speed = w[0].distance(w[1]) * 60.0;
            assert!(speed < 6.0, "the hips jump with {speed} at {}", w[0]);
        }
        let last = *get("hips").last().unwrap();
        assert!(
            last.x < -2.9 && (last.y - 0.87).abs() < 0.03,
            "it ends at {last}"
        );
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| matches!(k, FlawKind::Floats { .. } | FlawKind::Inside { .. });
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn people_turn_over_out_of_a_throw() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play.cast("A", person(old), vec3(-2.6, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let b = play.cast("B", person(!old), vec3(-1.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let end = play.lift(a.unwrap(), b.unwrap(), 0.2, Lift::Flip);
        let film = play.ready(end + 0.3);
        let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
        let up = tops(&film, "B", end + 0.2);
        assert!(up.iter().any(|u| u.y < -0.8), "it does not turn over");
        let (hips, head) = (get("B", "hips"), get("B", "head"));
        let (low, high) = (get("A", "hips"), get("A", "head"));
        for i in 0..hips.len() {
            // Neither the head nor the feet hit the one below.
            for p in [head[i], get("B", "leftFoot")[i]]
                .into_iter()
                .filter(|_| up[i].y < 0.6)
            {
                let near = off_line(p, low[i], high[i] + Vec3::Y * 0.1);
                assert!(near > 0.24, "{near} from the one below");
            }
        }
        // It falls as things do: the middle of the body, as the hips turn around it.
        let middle: Vec<Vec3> = hips
            .iter()
            .zip(&head)
            .map(|(a, b)| a.lerp(*b, 0.15))
            .collect();
        for w in middle.windows(3) {
            let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
            assert!(jerk < 110.0, "it jerks with {jerk} at {}", w[1]);
        }
        let feet = ["leftFoot", "rightFoot"].map(|n| get("B", n));
        for foot in &feet {
            assert!(foot.iter().all(|p| p.y > 0.05), "a foot is in the ground");
            assert!((foot.last().unwrap().y - 0.07).abs() < 0.02);
        }
        assert!((hips.last().unwrap().y - 0.87).abs() < 0.03);
        for name in ["head", "leftHand", "rightFoot"] {
            let speed = fastest(&film, "B", name);
            // As in all somersaults
            assert!(speed < 18.0, "{name} jumps: {speed}");
        }
        let flaws = kinds(&film);
        let is_bad =
            |k: &FlawKind| matches!(k, FlawKind::Together { .. } | FlawKind::Inside { .. });
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn people_stand_on_shoulders() {
    for old in [false, true] {
        let mut play = Play::new(set().0);
        let a = play.cast("A", person(old), vec3(-2.0, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
        let b = play.cast(
            "B",
            person(!old),
            vec3(-0.6, 0.0, 2.2),
            vec3(-5.0, 0.0, 2.2),
        );
        let way = [vec3(0.5, 0.0, 2.2), vec3(1.4, 0.0, 3.0)];
        let end = play.on_shoulders(a.unwrap(), b.unwrap(), 0.2, &way);
        let film = play.ready(end + 0.3);
        let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
        let (hips, low) = (get("B", "hips"), get("A", "hips"));
        let arms = ["leftUpperArm", "rightUpperArm"].map(|n| get("A", n));
        let feet = ["leftFoot", "rightFoot"].map(|n| get("B", n));
        let hands = ["leftHand", "rightHand"].map(|n| get("A", n));
        let up: Vec<usize> = (0..hips.len()).filter(|i| hips[*i].y > 2.0).collect();
        assert!(up.len() > 180, "up there for {}", up.len());
        for i in &up {
            for side in 0..2 {
                let near = feet[side][*i].distance(arms[side][*i]);
                assert!(near < 0.22, "a foot is {near} from its shoulder");
                let held = hands[side][*i].distance(feet[side][*i]);
                assert!(held < 0.24, "a hand is {held} from the ankle");
            }
            assert!(
                (hips[*i] - low[*i]).with_y(0.0).length() < 0.2,
                "it is not over the other one"
            );
        }
        for (who, most) in [("A", 40.0), ("B", 40.0)] {
            for name in ["hips", "head", "leftHand", "rightFoot"] {
                let speed = fastest(&film, who, name);
                assert!(speed < 5.0, "{name} of {who} jumps: {speed}");
            }
            for w in get(who, "hips").windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                assert!(jerk < most, "{who} jerks with {jerk} at {}", w[1]);
            }
            assert!(
                (get(who, "hips").last().unwrap().y - 0.87).abs() < 0.03,
                "{who}"
            );
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| {
            matches!(
                k,
                FlawKind::Together { .. } | FlawKind::Through { .. } | FlawKind::Inside { .. }
            )
        };
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}

#[test]
fn who_comes_later_in_the_script_is_not_walked_into() {
    // B comes and stays in the way, or goes across it, and A was written first.
    for (from, to, when) in [
        (vec3(-0.5, 0.0, 0.3), vec3(-0.5, 0.0, 2.2), 0.3),
        (vec3(-0.5, 0.0, 0.3), vec3(-0.5, 0.0, 3.9), 1.3),
    ] {
        let mut play = Play::new(set().0);
        let a = play
            .cast(
                "A",
                person(false),
                vec3(-3.5, 0.0, 2.2),
                vec3(5.0, 0.0, 2.2),
            )
            .unwrap();
        let b = play
            .cast("B", person(true), from, vec3(-0.5, 0.0, 9.0))
            .unwrap();
        let goal = vec3(2.6, 0.0, 2.2);
        let end = play.walk(a, 0.3, &[goal]);
        play.walk(b, when, &[to]);
        let film = play.ready(end + 0.3);
        let (one, other) = (
            bone(&film, "A", "hips", 0.0, end),
            bone(&film, "B", "hips", 0.0, end),
        );
        let near = one
            .iter()
            .zip(&other)
            .map(|(p, q)| (*p - *q).with_y(0.0).length());
        let near = near.fold(9.0, f32::min);
        assert!(near > 0.34, "{near} from each other");
        assert!((*one.last().unwrap() - goal).with_y(0.0).length() < 0.08);
        for w in one.windows(3) {
            let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
            assert!(jerk < 32.0, "it jerks with {jerk} at {}", w[1]);
        }
        // The steps to the side are a bit faster.
        for name in ["leftFoot", "rightFoot"] {
            let speed = fastest(&film, "A", name);
            assert!(speed < 5.2, "{name} jumps: {speed}");
        }
    }
}

#[test]
fn people_are_upside_down_on_rings() {
    for (old, m) in [
        (false, RingMove::Handstand(1.0)),
        (true, RingMove::Handstand(1.0)),
        (false, RingMove::Giants(2)),
        (true, RingMove::Giants(1)),
    ] {
        let rings = Rings::new(vec3(-2.0, 0.0, 2.0), Vec3::Z, 2.2, 4.8);
        let mut set = set().0;
        rings.add_to(&mut set, 0.0, &Material::default());
        let mut play = Play::new(set);
        let a = play.cast("A", person(old), vec3(-3.0, 0.0, 2.0), vec3(5.0, 0.0, 2.0));
        let end = play.on_rings(a.unwrap(), 0.2, &rings, &[m, RingMove::Support(0.3)]);
        let film = play.ready(end + 0.3);
        let get = |name: &str| bone(&film, "A", name, 0.0, end + 0.2);
        let (hips, feet, hand) = (get("hips"), get("leftFoot"), get("leftHand"));
        let up = tops(&film, "A", end + 0.2);
        // Upside down and straight, above the hands
        let is_up = |i: &usize| {
            hips[*i].y > hand[*i].y + 0.6 && feet[*i].y > hips[*i].y + 0.6 && up[*i].y < -0.95
        };
        let down = (0..up.len()).filter(is_up).count();
        let over = up
            .windows(2)
            .filter(|w| w[0].y > 0.0 && w[1].y <= 0.0)
            .count();
        match m {
            RingMove::Giants(n) => assert!(over >= n && down > 4, "{over} times over"),
            _ => assert!(down > 60, "upside down for {down}"),
        }
        for w in hips.windows(3) {
            let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
            assert!(jerk < 100.0, "{m:?}: it jerks with {jerk} at {}", w[1]);
        }
        assert!((hips.last().unwrap().y - 0.87).abs() < 0.03);
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| matches!(k, FlawKind::Inside { .. } | FlawKind::Through { .. });
        assert!(!flaws.iter().any(is_bad), "{m:?}: {flaws:?}");
    }
}

#[test]
fn people_are_caught_after_a_somersault() {
    for (old, roof) in [(false, 9.0), (true, 9.0), (false, 2.9)] {
        let mut set = set().0;
        let top = Geometry::cuboid(8.0, 0.1, 8.0);
        set.add(
            Node::mesh(top, Material::default())
                .at(0.0, roof + 0.05, 0.0)
                .named("roof"),
        );
        let mut play = Play::new(set);
        let mut cast = |name: &str, old: bool, x: f32| {
            let who = play.cast(name, person(old), vec3(x, 0.0, 2.2), vec3(5.0, 0.0, 2.2));
            who.unwrap()
        };
        let (a, b, c) = (
            cast("A", old, -2.6),
            cast("B", !old, -1.4),
            cast("C", old, 2.0),
        );
        let end = play.flip_to(a, b, c, 0.2);
        let film = play.ready(end + 0.3);
        let get = |who: &str, name: &str| bone(&film, who, name, 0.0, end + 0.2);
        let up = tops(&film, "B", end + 0.2);
        let over = up
            .windows(2)
            .filter(|w| w[0].y > 0.0 && w[1].y <= 0.0)
            .count();
        assert_eq!(over, 1);
        let (hips, head, foot) = (get("B", "hips"), get("B", "head"), get("B", "leftFoot"));
        let hands = ["leftHand", "rightHand"].map(|n| get("C", n));
        // It stays below a low ceiling.
        for p in head.iter().chain(&foot).chain(&hips) {
            assert!(p.y + 0.14 < roof, "{p} is in the ceiling");
        }
        let last = (0..up.len()).rev().find(|i| up[*i].y < 0.0).unwrap();
        // In the hands of the other one before the feet are on the ground
        let held = (last..up.len()).find(|i| hands.iter().all(|h| h[*i].distance(hips[*i]) < 0.27));
        let held = held.expect("nobody catches it");
        assert!(
            foot[held].y > 0.4 && up[held].y > 0.85,
            "{} {}",
            foot[held],
            up[held]
        );
        for who in ["A", "C"] {
            let (low, high) = (get(who, "hips"), get(who, "head"));
            for i in (0..held).filter(|i| up[*i].y < 0.6) {
                for p in [head[i], foot[i]] {
                    let near = off_line(p, low[i], high[i] + Vec3::Y * 0.1);
                    assert!(near > 0.24, "{near} from {who}");
                }
            }
        }
        assert!((hips.last().unwrap().y - 0.87).abs() < 0.03);
        for name in ["head", "leftHand", "rightFoot"] {
            let speed = fastest(&film, "B", name);
            assert!(speed < 18.0, "{name} jumps: {speed}");
        }
    }
}

#[test]
fn three_people_build_a_tower() {
    for order in [[0, 1, 2], [2, 0, 1]] {
        let mut play = Play::new(set().0);
        let all: Vec<Role> = (0..3)
            .map(|i| {
                let at = vec3(-2.2 + 1.1 * i as f32, 0.0, 2.2);
                let who = play.cast(&format!("P{i}"), person(i == 1), at, vec3(5.0, 0.0, 2.2));
                who.unwrap()
            })
            .collect();
        let [a, b, c] = order.map(|i| all[i]);
        let end = play.tower(a, b, c, 0.2, &[vec3(1.0, 0.0, 2.4)]);
        let film = play.ready(end + 0.3);
        let get =
            |k: usize, name: &str| bone(&film, &format!("P{}", order[k]), name, 0.0, end + 0.2);
        let hips = [0, 1, 2].map(|k| get(k, "hips"));
        let top: Vec<usize> = (0..hips[2].len()).filter(|i| hips[2][*i].y > 3.3).collect();
        assert!(top.len() > 120, "up there for {}", top.len());
        for (low, high) in [(0, 1), (1, 2)] {
            for side in ["left", "right"] {
                let arm = get(low, &format!("{side}UpperArm"));
                let hand = get(low, &format!("{side}Hand"));
                let foot = get(high, &format!("{side}Foot"));
                for i in &top {
                    let near = foot[*i].distance(arm[*i]);
                    assert!(near < 0.22, "a foot is {near} from its shoulder");
                    let held = hand[*i].distance(foot[*i]);
                    assert!(held < 0.24, "a hand is {held} from the ankle");
                }
            }
        }
        for k in 0..3 {
            for name in ["hips", "head", "leftHand", "rightFoot"] {
                let speed = fastest(&film, &format!("P{}", order[k]), name);
                assert!(speed < 5.0, "{name} of {k} jumps: {speed}");
            }
            for w in hips[k].windows(3) {
                let jerk = (w[0] + w[2] - 2.0 * w[1]).length() * 3600.0;
                assert!(jerk < 40.0, "{k} jerks with {jerk} at {}", w[1]);
            }
            assert!((hips[k].last().unwrap().y - 0.87).abs() < 0.03, "{k}");
        }
        let flaws = kinds(&film);
        let is_bad = |k: &FlawKind| {
            matches!(
                k,
                FlawKind::Together { .. } | FlawKind::Through { .. } | FlawKind::Inside { .. }
            )
        };
        assert!(!flaws.iter().any(is_bad), "{flaws:?}");
    }
}
