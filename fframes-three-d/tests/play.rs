//! Actors keep their feet on the ground, reach what they take, and are in the picture.

use fframes_three_d::*;
use serde_json::{Value, json};

/// A character of bones and a few boxes, 1.6 m tall. It looks to -Z with `old`.
fn person(old: bool) -> Model {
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
    let floats: [f32; 9] = [-0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.62, 0.0];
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
        json!({ "VRMC_vrm": { "humanoid": { "humanBones": list } } })
    };
    let file = json!({
        "asset": { "version": "2.0" },
        "extensions": extension,
        "scene": 0,
        "scenes": [{ "nodes": [0, mesh] }],
        "buffers": [{ "byteLength": 36, "uri": format!("data:application/octet-stream;base64,{data}") }],
        "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [-0.1, 0.0, 0.0], "max": [0.1, 1.62, 0.0] }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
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
