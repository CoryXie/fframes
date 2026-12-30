#![allow(clippy::unreadable_literal)]

use base64::Engine;
use fframes_three_d::*;

/// A `.gltf` without scenes: a root with a node of one primitive and a node of two
/// primitives with a morph target, and an animation of the weights and of a translation.
fn small_gltf() -> Vec<u8> {
    let floats: Vec<f32> = [
        // 0: a triangle
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0][..],
        // 36: its morph target moves it along Z
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        // 72: the keyframe times
        &[0.0, 1.0],
        // 80: the weights
        &[0.0, 1.0],
        // 88: the translations
        &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
    ]
    .concat();
    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let uri = base64::engine::general_purpose::STANDARD.encode(&bytes);
    format!(
        r#"{{
        "asset": {{ "version": "2.0" }},
        "buffers": [{{ "byteLength": {len}, "uri": "data:application/octet-stream;base64,{uri}" }}],
        "bufferViews": [
            {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
            {{ "buffer": 0, "byteOffset": 36, "byteLength": 36 }},
            {{ "buffer": 0, "byteOffset": 72, "byteLength": 8 }},
            {{ "buffer": 0, "byteOffset": 80, "byteLength": 8 }},
            {{ "buffer": 0, "byteOffset": 88, "byteLength": 24 }}
        ],
        "accessors": [
            {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }},
            {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 1], "max": [0, 0, 1] }},
            {{ "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1] }},
            {{ "bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR" }},
            {{ "bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3" }}
        ],
        "materials": [{{ "pbrMetallicRoughness": {{ "baseColorFactor": [1, 0, 0, 0.5] }} }}],
        "meshes": [
            {{ "primitives": [{{ "attributes": {{ "POSITION": 0 }}, "material": 0 }}] }},
            {{
                "primitives": [
                    {{ "attributes": {{ "POSITION": 0 }}, "targets": [{{ "POSITION": 1 }}] }},
                    {{ "attributes": {{ "POSITION": 0 }}, "targets": [{{ "POSITION": 1 }}] }}
                ],
                "weights": [0],
                "extras": {{ "targetNames": ["jawOpen"] }}
            }}
        ],
        "nodes": [
            {{ "name": "Root", "children": [1, 2] }},
            {{ "name": "Single", "mesh": 0, "translation": [0, 1, 0] }},
            {{ "name": "Double", "mesh": 1 }}
        ],
        "animations": [{{
            "name": "Go",
            "channels": [
                {{ "sampler": 0, "target": {{ "node": 2, "path": "weights" }} }},
                {{ "sampler": 1, "target": {{ "node": 1, "path": "translation" }} }}
            ],
            "samplers": [{{ "input": 2, "output": 3 }}, {{ "input": 2, "output": 4 }}]
        }}]
    }}"#,
        len = bytes.len()
    )
    .into_bytes()
}

#[test]
fn loads_gltf_like_three_js() {
    let model = Model::from_gltf(&small_gltf()).unwrap();
    // without scenes the roots are the nodes that are nobody's child, so each node comes
    // once: Root, Single, Double and its two primitives
    assert_eq!(model.scene.len(), 5);

    let mut scene = Scene::new();
    let instance = model.add_to(&mut scene, None);
    let single = instance.find(&scene, "Single").unwrap();
    let double = instance.find(&scene, "Double").unwrap();

    // a node with one primitive is the mesh, as in three.js
    let mesh = scene[single].as_mesh().unwrap();
    // an OPAQUE material ignores the alpha of its color
    assert_eq!(mesh.material.opacity, 1.0);
    assert!(!mesh.material.transparent);
    // no normals in the file: flat shading
    assert!(mesh.material.flat_shading);
    // a node with two primitives is a group with a mesh for each
    assert!(scene[double].as_mesh().is_none());
    assert_eq!(scene[double].children().len(), 2);

    instance.play(&mut scene, model.animation("Go").unwrap(), 0.5);
    assert!((scene[single].position - vec3(1.0, 0.0, 0.0)).length() < 1e-6);
    for &child in scene[double].children() {
        let mesh = scene[child].as_mesh().unwrap();
        assert_eq!(mesh.geometry.morph_index("jawOpen"), Some(0));
        let weights = &mesh.morph_weights;
        assert_eq!(weights.len(), 1);
        assert!((weights[0] - 0.5).abs() < 1e-6, "{weights:?}");
    }
}

/// Renders three poses of `RobotExpressive.glb` from three.js (CC0, Tomás Laulhé), a model
/// with a skin, morph targets and 14 clips. It runs when `FFRAMES_3D_ROBOT` is the path of
/// a copy.
#[test]
fn renders_skinned_gltf() {
    let Ok(path) = std::env::var("FFRAMES_3D_ROBOT") else {
        return;
    };
    let model = Model::from_gltf(&std::fs::read(path).unwrap()).unwrap();
    let names: Vec<&str> = model.animations.iter().map(|a| a.name.as_str()).collect();
    eprintln!("clips: {names:?}, bounds {:?}", model.bounds());
    let dance = model.animation("Dance").unwrap();

    let mut stage = Scene::new()
        .environment(Environment::studio())
        .background(Background::Color(Rgb::hex(0x202020)));
    stage.add(
        Node::mesh(Geometry::floor(40.0, 40.0), Material::standard(0x404040)).shadows(false, true),
    );
    stage.add(Node::light(Light::hemisphere(0xffffff, 0x444444, 2.0)));
    stage.add(Node::light(Light::sun(
        Rgb::WHITE,
        2.5,
        vec3(0.0, 20.0, 10.0),
    )));
    let camera = Camera::perspective(45.0)
        .at(-5.0, 3.0, 10.0)
        .look_at(vec3(0.0, 2.0, 0.0));

    let dir = std::env::temp_dir().join("fframes_three_d");
    std::fs::create_dir_all(&dir).unwrap();
    for (i, t) in [0.0, 0.4, 0.8].into_iter().enumerate() {
        let mut scene = stage.clone();
        let robot = model.add_to(&mut scene, None);
        robot.play(&mut scene, dance, t);
        let pixels = Renderer::new(960, 540).render_pixels(&scene, &camera);
        image::save_buffer(
            dir.join(format!("robot_{i}.png")),
            &pixels.to_straight_rgba(),
            pixels.width,
            pixels.height,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
}

#[test]
fn material_extensions_load() {
    let mut png = Vec::new();
    let texel = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 51, 102, 153]));
    let format = image::ImageFormat::Png;
    (texel.write_to(&mut std::io::Cursor::new(&mut png), format)).unwrap();
    let image = base64::engine::general_purpose::STANDARD.encode(png);
    let file = String::from_utf8(small_gltf()).unwrap().replace(
        r#""materials": [{"#,
        &format!(
            r#""images": [{{ "uri": "data:image/png;base64,{image}" }}],
            "textures": [{{ "source": 0 }}],
            "materials": [{{
            "extensions": {{
                "KHR_materials_clearcoat": {{ "clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.2,
                    "clearcoatRoughnessTexture": {{ "index": 0, "extensions": {{
                        "KHR_texture_transform": {{ "scale": [3, 2], "offset": [0.5, 0] }} }} }} }},
                "KHR_materials_sheen": {{ "sheenColorFactor": [0.5, 0.25, 0], "sheenRoughnessFactor": 0.3 }},
                "KHR_materials_anisotropy": {{ "anisotropyStrength": 0.6, "anisotropyRotation": 0.7 }},
                "KHR_materials_iridescence": {{ "iridescenceFactor": 1, "iridescenceIor": 1.8,
                    "iridescenceThicknessMinimum": 200, "iridescenceThicknessMaximum": 500,
                    "iridescenceThicknessTexture": {{ "index": 0 }} }},
                "KHR_materials_transmission": {{ "transmissionFactor": 0.9,
                    "transmissionTexture": {{ "index": 0 }} }},
                "KHR_materials_dispersion": {{ "dispersion": 0.4 }}
            }},"#
        ),
    );
    let model = Model::from_gltf(file.as_bytes()).unwrap();
    let mesh = |(_, node)| Node::as_mesh(node);
    let m = &model.scene.nodes().find_map(mesh).unwrap().material;
    assert_eq!((m.clearcoat, m.clearcoat_roughness), (0.8, 0.2));
    assert_eq!((m.sheen, m.sheen_color.0), (0.5, vec3(1.0, 0.5, 0.0)));
    assert_eq!((m.anisotropy, m.anisotropy_rotation), (0.6, -0.7));
    assert_eq!(
        (m.film_thickness, m.film_ior, m.dispersion),
        (500.0, 1.8, 0.4)
    );
    let map = |value| m.value_maps.iter().find(|map| map.value == value).unwrap();
    let rough = map(MaterialValue::ClearcoatRoughness);
    assert_eq!(rough.channel, TextureChannel::Green);
    assert_eq!(
        (rough.texture.repeat, rough.texture.offset),
        (vec2(3.0, 2.0), vec2(0.5, 0.0))
    );
    let film = map(MaterialValue::FilmThickness);
    assert_eq!((film.channel, film.low), (TextureChannel::Green, 0.4));
    assert_eq!(
        map(MaterialValue::Transmission).channel,
        TextureChannel::Red
    );
}

#[test]
fn cameras_move_with_their_nodes() {
    let file = String::from_utf8(small_gltf()).unwrap();
    let file = file
        .replace(
            r#"{ "name": "Single", "mesh": 0,"#,
            r#"{ "name": "Single", "mesh": 0, "camera": 0, "rotation": [0, 0.70710678, 0, 0.70710678],"#,
        )
        .replace(
            r#""materials": [{"#,
            r#""cameras": [{ "type": "perspective", "perspective": { "yfov": 0.5, "znear": 0.1 } }],
            "materials": [{"#,
        );
    let model = Model::from_gltf(file.as_bytes()).unwrap();
    assert_eq!(model.cameras.len(), 1);
    let mut scene = Scene::new();
    let film = model.add_to(&mut scene, None);
    let camera = film.camera(&scene, &model.cameras[0]);
    assert!((camera.position - Vec3::Y).length() < 1e-6);
    assert!(
        (camera.forward() + Vec3::X).length() < 1e-5,
        "{}",
        camera.forward()
    );
    assert!((camera.fov - 0.5f32.to_degrees()).abs() < 1e-4 && camera.near == 0.1);
    film.play(&mut scene, model.animation("Go").unwrap(), 0.5);
    let camera = film.camera(&scene, &model.cameras[0]);
    assert!(
        (camera.position - Vec3::X).length() < 1e-6,
        "{}",
        camera.position
    );
}

/// A broken file whose node is its own descendant loads without recursing forever.
#[test]
fn a_node_cycle_loads() {
    let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"name":"a","children":[1]},{"name":"b","children":[0]}]}"#;
    if let Ok(model) = Model::from_gltf(json.as_bytes()) {
        let mut scene = Scene::new();
        model.add_to(&mut scene, None);
    }
}

/// The small file with a head of two shapes, their names in `extras` of the primitives as `UniVRM`
/// writes them, and `extension` at the top.
fn small_vrm(extension: &str) -> Model {
    let text = String::from_utf8(small_gltf()).unwrap();
    let target = r#""targets": [{ "POSITION": 1 }]"#;
    let two = r#""targets": [{ "POSITION": 1 }, { "POSITION": 0 }],
        "extras": { "targetNames": ["Face.Fcl_MTH_A", "Face.Fcl_EYE_Close"] }"#;
    let text = text
        .replace(target, two)
        .replace(
            r#""extras": { "targetNames": ["jawOpen"] }"#,
            r#""name": "Head""#,
        )
        .replacen('{', &format!("{{ {extension}"), 1);
    Model::from_gltf(text.as_bytes()).unwrap()
}

#[test]
fn shape_names_of_primitives_and_with_the_name_of_their_mesh_are_found() {
    let mut scene = small_vrm("").scene;
    let head = scene.find("Double").unwrap();
    assert!(scene.set_shape(head, "Fcl_EYE_Close", 0.4));
    assert!(!scene.set_shape(head, "EYE_Close", 0.4));
    let mouth = Mouth {
        open: 0.5,
        a: 1.0,
        ..Mouth::default()
    };
    assert!(mouth.apply(&mut scene, head));
    for &child in scene[head].children() {
        assert_eq!(scene[child].as_mesh().unwrap().morph_weights, [0.5, 0.4]);
    }
}

#[test]
fn vrm_expressions_become_shapes() {
    let new = r#""extensions": { "VRMC_vrm": { "expressions": {
        "preset": {
            "aa": { "morphTargetBinds": [{ "node": 2, "index": 0, "weight": 1 }] },
            "happy": { "morphTargetBinds": [
                { "node": 2, "index": 0, "weight": 0.5 }, { "node": 2, "index": 1, "weight": 0.25 },
                { "node": 2, "index": 9, "weight": 1 }, { "node": 77, "index": 0, "weight": 1 }
            ] },
            "lookUp": {}
        },
        "custom": { "wink": { "morphTargetBinds": [{ "node": 2, "index": 1, "weight": 1 }] } }
    } } },"#;
    // the older version counts meshes instead of nodes, and in percent
    let old = r#""extensions": { "VRM": { "blendShapeMaster": { "blendShapeGroups": [
        { "name": "A", "presetName": "a", "binds": [{ "mesh": 1, "index": 0, "weight": 100 }] },
        { "name": "Joy", "presetName": "joy", "binds": [
            { "mesh": 1, "index": 0, "weight": 50 }, { "mesh": 1, "index": 1, "weight": 25 }
        ] },
        { "name": "Wink", "presetName": "unknown", "binds": [{ "mesh": 1, "index": 1, "weight": 100 }] },
        { "name": "LookUp", "presetName": "lookup", "binds": [] }
    ] } } },"#;
    for extension in [new, old] {
        let mut scene = small_vrm(extension).scene;
        let head = scene.find("Double").unwrap();
        for name in ["aa", "happy", "wink"] {
            assert!(scene.set_shape(head, name, 1.0), "{name}");
        }
        assert!(!scene.set_shape(head, "lookUp", 1.0));
        for &child in scene[head].children() {
            let shapes = &scene[child].as_mesh().unwrap().geometry.morph_targets;
            assert_eq!(shapes.len(), 5);
            let happy = shapes.iter().find(|s| s.name.as_deref() == Some("happy"));
            let happy = &happy.unwrap().positions;
            for (k, p) in happy.iter().enumerate() {
                let want = shapes[0].positions[k] * 0.5 + shapes[1].positions[k] * 0.25;
                assert!((*p - want).length() < 1e-6);
            }
        }
    }
}

#[test]
fn bones_of_vrm_follow_others() {
    let follow = |name: &str, rest: &str, constraint: &str| {
        format!(
            r#"{{ "name": "{name}", {rest} "extensions": {{ "VRMC_node_constraint": {{
                "specVersion": "1.0", "constraint": {{ {constraint} }} }} }} }}"#
        )
    };
    // The sleeve aims at the elbow, and `Late` comes before the bone that it follows.
    let nodes = [
        r#"{ "name": "Arm", "children": [1], "translation": [0, 1, 0] }"#.to_owned(),
        r#"{ "name": "Elbow", "translation": [2, 0, 0] }"#.to_owned(),
        follow("Late", "", r#""rotation": { "source": 3 }"#),
        follow(
            "Twist",
            "",
            r#""roll": { "source": 0, "rollAxis": "X", "weight": 0.5 }"#,
        ),
        follow(
            "Sleeve",
            r#""translation": [0, 1, 0],"#,
            r#""aim": { "source": 1, "aimAxis": "PositiveX" }"#,
        ),
        follow("Lost", "", r#""rotation": { "source": 99 }"#),
    ];
    let file = format!(
        r#"{{ "asset": {{ "version": "2.0" }}, "nodes": [{}] }}"#,
        nodes.join(",")
    );
    let model = Model::from_gltf(file.as_bytes()).unwrap();
    let mut scene = Scene::new();
    scene.add(Node::group());
    let me = model.add_to(&mut scene, None);
    let find = |scene: &Scene, name: &str| me.find(scene, name).unwrap();
    let near = |a: Quat, b: Quat| a.dot(b).abs() > 1.0 - 1e-6;

    model.follow(&mut scene, &me);
    for name in ["Late", "Twist", "Sleeve"] {
        assert!(
            near(scene[find(&scene, name)].rotation, Quat::IDENTITY),
            "{name}"
        );
    }

    let arm = find(&scene, "Arm");
    scene[arm].rotation = Quat::from_rotation_z(-1.2) * Quat::from_rotation_x(0.8);
    // Twice is the same as once.
    for _ in 0..2 {
        model.follow(&mut scene, &me);
        let turned = |name| scene[find(&scene, name)].rotation;
        assert!(near(turned("Sleeve"), Quat::from_rotation_z(-1.2)));
        assert!(near(turned("Twist"), Quat::from_rotation_x(0.4)));
        assert!(near(turned("Late"), turned("Twist")));
        assert!(near(turned("Lost"), Quat::IDENTITY));
    }
}
