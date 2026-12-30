//! VRM characters of both versions: materials, bones, expressions, eyes and hair.

use std::f32::consts::PI;

use base64::Engine;
use fframes_three_d::*;
use serde_json::{Value, json};

/// A data URI.
fn uri(kind: &str, bytes: &[u8]) -> String {
    let text = base64::engine::general_purpose::STANDARD.encode(bytes);
    format!("data:{kind};base64,{text}")
}

/// An image of two by one texels.
fn image(left: [u8; 4], right: [u8; 4]) -> Value {
    let image = image::RgbaImage::from_raw(2, 1, [left, right].concat()).unwrap();
    let mut png = std::io::Cursor::new(Vec::new());
    image.write_to(&mut png, image::ImageFormat::Png).unwrap();
    json!({ "uri": uri("image/png", png.get_ref()) })
}

/// A character: hips, a head with two eyes, two arms, and a face with a triangle that has two
/// shapes. `x` is what its version adds at the top. It looks to -Z with `old`.
fn character(old: bool, x: &Value, material: &Value) -> Model {
    let floats = [
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    ];
    let mut bytes: Vec<u8> = floats
        .concat()
        .iter()
        .flat_map(|f: &f32| f.to_le_bytes())
        .collect();
    bytes.extend(
        [[0.5f32, 0.25], [0.5, 0.25], [0.5, 0.25]]
            .concat()
            .iter()
            .flat_map(|f| f.to_le_bytes()),
    );
    let side = if old { -1.0 } else { 1.0 };
    let file = json!({
        "asset": { "version": "2.0" },
        "extensions": x,
        "buffers": [{ "byteLength": bytes.len(), "uri": uri("application/octet-stream", &bytes) }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 72, "byteLength": 24 },
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
              "min": [0, 0, 0], "max": [1, 1, 0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
        ],
        "images": [
            image([255, 0, 0, 255], [0, 255, 0, 100]),
            image([255, 255, 255, 255], [0, 0, 0, 255]),
        ],
        "textures": [{ "source": 0 }, { "source": 1 }],
        "materials": [material],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "TEXCOORD_0": 2, "COLOR_0": 1 },
            "targets": [{ "POSITION": 1 }, { "POSITION": 0 }],
            "material": 0,
        }] }],
        "nodes": [
            { "name": "Hips", "children": [1, 5, 6, 7], "translation": [0, 1, 0] },
            { "name": "Head", "children": [2, 3, 4], "translation": [0, 0.5, 0] },
            { "name": "EyeL", "translation": [0.03 * side, 0.06, 0] },
            // Its axes are turned, as in files from Blender.
            { "name": "EyeR", "translation": [-0.03 * side, 0.06, 0],
              "rotation": [0.0, 0.6, 0.0, 0.8] },
            { "name": "Face", "mesh": 0 },
            { "name": "ArmL", "translation": [0.2 * side, 0.4, 0] },
            { "name": "ArmR", "translation": [-0.2 * side, 0.4, 0] },
            { "name": "Thumb" },
        ],
    });
    Model::from_gltf(file.to_string().as_bytes()).unwrap()
}

const BONES: [(&str, usize); 6] = [
    ("hips", 0),
    ("head", 1),
    ("leftEye", 2),
    ("rightEye", 3),
    ("leftUpperArm", 5),
    ("rightUpperArm", 6),
];

/// The top of a file of VRM 1.0 with more entries.
fn new(more: Value) -> Value {
    let mut bones: serde_json::Map<String, Value> = (BONES.iter())
        .map(|(name, node)| ((*name).to_owned(), json!({ "node": node })))
        .collect();
    bones.insert("leftThumbMetacarpal".to_owned(), json!({ "node": 7 }));
    let mut vrm = json!({ "humanoid": { "humanBones": bones } });
    merge(&mut vrm, more);
    json!({ "VRMC_vrm": vrm })
}

/// That of VRM 0.x.
fn old(more: Value) -> Value {
    let mut bones: Vec<Value> = (BONES.iter())
        .map(|(name, node)| json!({ "bone": name, "node": node }))
        .collect();
    bones.push(json!({ "bone": "leftThumbProximal", "node": 7 }));
    let mut vrm = json!({ "humanoid": { "humanBones": bones } });
    merge(&mut vrm, more);
    json!({ "VRM": vrm })
}

fn merge(to: &mut Value, more: Value) {
    if let Value::Object(more) = more {
        to.as_object_mut().unwrap().extend(more);
    }
}

fn skin() -> Value {
    json!({ "name": "Skin" })
}

fn near(a: Vec3, b: Vec3) -> bool {
    (a - b).length() < 2e-4
}

fn material(model: &Model) -> Material {
    let face = model.scene.find("Face").unwrap();
    model.scene[face].as_mesh().unwrap().material.clone()
}

#[test]
fn toon_materials_of_both_versions_load_alike() {
    let place = json!({ "KHR_texture_transform": { "offset": [0.1, 0.3], "scale": [0.5, 0.5] } });
    let texture = |index: u32| json!({ "index": index, "extensions": place });
    let linear = |v: f32| Rgb::srgb(v, v, v).0.x;
    let modern = json!({
        "pbrMetallicRoughness": {
            "baseColorFactor": [linear(0.8), linear(0.8), linear(0.8), 0.75],
            "baseColorTexture": texture(0),
        },
        "emissiveFactor": [1, 0, 0],
        "alphaMode": "BLEND",
        "doubleSided": true,
        "extensions": {
            "KHR_materials_unlit": {},
            "KHR_materials_emissive_strength": { "emissiveStrength": Rgb::srgb(2.0, 0.0, 0.0).0.x },
            "VRMC_materials_mtoon": {
                "transparentWithZWrite": true,
                "renderQueueOffsetNumber": 0,
                "shadeColorFactor": [linear(0.5), linear(0.4), linear(0.3)],
                "shadeMultiplyTexture": texture(0),
                "shadingShiftFactor": 0.2 - 0.04,
                "shadingToonyFactor": 0.96,
                "giEqualizationFactor": 0.7,
                "matcapTexture": { "index": 1 },
                "parametricRimColorFactor": [0, 0, 1],
                "parametricRimFresnelPowerFactor": 3,
                "parametricRimLiftFactor": 0.1,
                "rimMultiplyTexture": texture(1),
                "rimLightingMixFactor": 0.6,
                "outlineWidthMode": "screenCoordinates",
                "outlineWidthFactor": 0.004,
                "outlineWidthMultiplyTexture": texture(1),
                "outlineColorFactor": [linear(0.2), 0, 0],
                "outlineLightingMixFactor": 0.5,
                "uvAnimationMaskTexture": texture(1),
                "uvAnimationScrollXSpeedFactor": 0.1,
                "uvAnimationScrollYSpeedFactor": -0.2,
                "uvAnimationRotationSpeedFactor": 0.3,
            },
        },
    });
    let before = json!({ "materialProperties": [{
        "shader": "VRM/MToon",
        "renderQueue": 2501,
        "keywordMap": { "_ALPHABLEND_ON": true },
        "floatProperties": {
            "_ZWrite": 1, "_CullMode": 0, "_ShadeShift": -0.2, "_ShadeToony": 2.8 / 3.0,
            "_IndirectLightIntensity": 0.3, "_RimFresnelPower": 3, "_RimLift": 0.1,
            "_RimLightingMix": 0.6, "_OutlineWidthMode": 2, "_OutlineWidth": 0.4,
            "_OutlineColorMode": 1, "_OutlineLightingMix": 0.5, "_UvAnimScrollX": 0.1,
            "_UvAnimScrollY": 0.2, "_UvAnimRotation": 0.3,
        },
        "vectorProperties": {
            "_Color": [0.8, 0.8, 0.8, 0.75], "_ShadeColor": [0.5, 0.4, 0.3, 1],
            "_EmissionColor": [2, 0, 0, 1], "_RimColor": [0, 0, 1, 1],
            "_OutlineColor": [0.2, 0, 0, 1], "_MainTex": [0.1, 0.2, 0.5, 0.5],
        },
        "textureProperties": {
            "_MainTex": 0, "_ShadeTexture": 0, "_SphereAdd": 1, "_RimTexture": 1,
            "_OutlineWidthTexture": 1, "_UvAnimMaskTexture": 1,
        },
    }] });
    for model in [
        character(false, &new(Value::Null), &modern),
        character(true, &old(before), &skin()),
    ] {
        let m = material(&model);
        let toon = m.toon.as_ref().unwrap();
        let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} instead of {b}");
        assert_eq!(m.shading, Shading::Standard);
        assert!(near(m.color.0, Vec3::splat(linear(0.8))));
        close(m.opacity, 0.75);
        close(
            m.emissive.0.x * m.emissive_intensity,
            Rgb::srgb(2.0, 0.0, 0.0).0.x,
        );
        assert_eq!(m.side, Side::Double);
        assert!(m.transparent && m.depth_write);
        assert_eq!(m.order, -20);
        assert!(near(
            toon.shade.0,
            vec3(linear(0.5), linear(0.4), linear(0.3))
        ));
        close(toon.shift, 0.16);
        close(toon.hardness, 0.96);
        close(toon.evenness, 0.7);
        assert_eq!(toon.rim.0, Vec3::Z);
        assert_eq!(toon.matcap_color.0, Vec3::ONE);
        close(toon.rim_power, 3.0);
        close(toon.rim_lift, 0.1);
        close(toon.rim_lighting, 0.6);
        let outline = toon.outline.as_ref().unwrap();
        assert!(outline.on_screen);
        close(outline.width, 0.004);
        close(outline.lighting, 0.5);
        close(outline.color.0.x, linear(0.2));
        assert!((toon.scroll - vec2(0.1, -0.2)).length() < 1e-6);
        close(toon.spin, 0.3);
        assert!(toon.matcap.as_ref().unwrap().srgb);
        let color = [&m.map, &toon.shade_map, &toon.rim_map];
        let plain = [&outline.width_map, &toon.motion_map];
        for (map, srgb) in color
            .map(|t| (t, true))
            .into_iter()
            .chain(plain.map(|t| (t, false)))
        {
            let map = map.as_ref().unwrap();
            assert_eq!(map.srgb, srgb);
            assert!((map.offset - vec2(0.1, 0.3)).length() < 1e-6);
            assert_eq!(map.repeat, vec2(0.5, 0.5));
        }
        let face = model.scene.find("Face").unwrap();
        let geometry = &model.scene[face].as_mesh().unwrap().geometry;
        assert_eq!(geometry.colors, []);
    }
}

#[test]
fn old_materials_without_light_and_the_order_of_queues() {
    let unlit = json!({ "materialProperties": [
        { "shader": "VRM/UnlitTransparent", "renderQueue": 3000,
          "vectorProperties": { "_Color": [0.5, 0.5, 0.5, 1] } },
        { "shader": "VRM/MToon", "renderQueue": 3100, "keywordMap": { "_ALPHABLEND_ON": true } },
        { "shader": "VRM/MToon", "renderQueue": 2000 },
    ] });
    let m = material(&character(true, &old(unlit), &skin()));
    assert_eq!((m.order, m.depth_write), (-1, false));
    let toon = m.toon.unwrap();
    assert_eq!(toon.shade, m.color);
    // A file can keep some materials of glTF.
    let kept = json!({ "materialProperties": [{ "shader": "VRM_USE_GLTFSHADER" }] });
    let m = material(&character(true, &old(kept), &skin()));
    assert!(m.toon.is_none());
}

#[test]
fn masks_cut() {
    let mask = |cutoff: f32, factor: f32| {
        let mask = json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [1, 1, 1, factor], "baseColorTexture": { "index": 0 },
            },
            "alphaMode": "MASK", "alphaCutoff": cutoff,
        });
        material(&character(false, &new(Value::Null), &mask))
    };
    // The texels have an alpha of 1 and 100 / 255.
    let m = mask(0.5, 1.0);
    assert!(m.transparent && m.depth_write && m.opacity == 1.0);
    let map = m.map.unwrap();
    assert_eq!(map.sample(vec2(0.25, 0.5)).w, 1.0);
    assert_eq!(map.sample(vec2(0.75, 0.5)).w, 0.0);
    // Nothing to cut
    let m = mask(0.3, 1.0);
    assert!(!m.transparent && m.order == 0);
    assert!(mask(0.3, 0.5).transparent);
}

#[test]
fn bones_turn_alike_in_all_characters() {
    let meta = json!({ "meta": { "name": "Ko", "authors": ["A", "B"], "commercialUsage": "corporation" } });
    let modern = character(false, &new(meta), &skin());
    assert_eq!(modern.about("authors").as_deref(), Some("A, B"));
    assert_eq!(modern.about("nothing"), None);
    let before = character(true, &old(Value::Null), &skin());
    assert_eq!((modern.front(), before.front()), (Vec3::Z, Vec3::NEG_Z));
    for (model, side) in [(&modern, 1.0), (&before, -1.0)] {
        let mut scene = Scene::new();
        scene.add(Node::group());
        let me = model.add_to(&mut scene, None);
        assert_eq!(
            model.bone(&me, "leftThumbMetacarpal"),
            me.find(&scene, "Thumb")
        );
        assert_eq!(model.bone(&me, "tail"), None);
        assert!(!model.turn(&mut scene, &me, "tail", Quat::IDENTITY));
        // The left arm goes down, and the head to the left.
        assert!(model.turn(
            &mut scene,
            &me,
            "leftUpperArm",
            Quat::from_rotation_z(-PI / 2.0)
        ));
        let arm = model.bone(&me, "leftUpperArm").unwrap();
        let along = scene.world_matrix(arm).transform_vector3(Vec3::X * side);
        assert!(near(along, Vec3::NEG_Y), "{along}");
        // A bone with other axes turns in the same way.
        for eye in ["leftEye", "rightEye"] {
            let rest = scene.world_matrix(model.bone(&me, eye).unwrap()).inverse();
            assert!(model.turn(&mut scene, &me, eye, Quat::from_rotation_y(0.3)));
            let now = scene.world_matrix(model.bone(&me, eye).unwrap()) * rest;
            let front = now.transform_vector3(model.front());
            assert!(
                near(front, vec3(0.3f32.sin(), 0.0, 0.3f32.cos()) * side),
                "{front}"
            );
        }
    }
}

/// The weight of a shape of the face.
fn weight(scene: &Scene, me: &ModelInstance, name: &str) -> f32 {
    let mesh = scene[me.find(scene, "Face").unwrap()].as_mesh().unwrap();
    let mut shapes = mesh.geometry.morph_targets.iter();
    let i = shapes
        .position(|s| s.name.as_deref() == Some(name))
        .unwrap();
    mesh.morph_weights.get(i).copied().unwrap_or(0.0)
}

#[test]
fn expressions_mix_hold_back_and_change_materials() {
    let bind = |index: u32| json!([{ "node": 4, "index": index, "weight": 1 }]);
    let model = character(
        false,
        &new(json!({ "expressions": {
            "preset": {
                "aa": { "morphTargetBinds": bind(0) },
                "blink": { "morphTargetBinds": bind(1) },
                "happy": { "morphTargetBinds": bind(1), "overrideMouth": "blend",
                           "overrideBlink": "block" },
                "surprised": { "isBinary": true, "morphTargetBinds": bind(1) },
                "angry": {
                    "materialColorBinds": [
                        { "material": 0, "type": "color", "targetValue": [1, 0, 0, 1] },
                        { "material": 0, "type": "shadeColor", "targetValue": [0.5, 0, 0, 1] },
                        { "material": 0, "type": "emissionColor", "targetValue": [2, 0, 0, 1] },
                        { "material": 0, "type": "outlineColor", "targetValue": [0, 1, 0, 1] },
                    ],
                    "textureTransformBinds": [{ "material": 0, "scale": [1, 1], "offset": [0.5, 0] }],
                },
            },
        } })),
        &json!({
            "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } },
            "extensions": { "VRMC_materials_mtoon": {
                "outlineWidthMode": "worldCoordinates", "outlineWidthFactor": 0.01,
            } },
        }),
    );
    let look = |look: Expression| {
        let mut scene = Scene::new();
        let me = model.add_to(&mut scene, None);
        model.express(&mut scene, &me, &look);
        (scene, me)
    };
    let speaking = Mouth {
        open: 0.8,
        a: 1.0,
        ..Mouth::default()
    };
    let (scene, me) = look(Expression::new().mouth(&speaking).with("blink", 0.6));
    assert!((weight(&scene, &me, "aa") - 0.8).abs() < 1e-6);
    assert!((weight(&scene, &me, "blink") - 0.6).abs() < 1e-6);
    // The smile takes a part of the mouth, and all of the eyelids.
    let (scene, me) = look(
        Expression::new()
            .mouth(&speaking)
            .with("blink", 0.6)
            .with("happy", 0.25),
    );
    assert!((weight(&scene, &me, "aa") - 0.6).abs() < 1e-6);
    assert_eq!(weight(&scene, &me, "blink"), 0.0);
    for (much, want) in [(0.4, 0.0), (0.6, 1.0)] {
        let (scene, me) = look(Expression::new().with("surprised", much));
        assert_eq!(weight(&scene, &me, "surprised"), want);
    }
    let (scene, me) = look(Expression::new().with("angry", 0.5));
    let m = scene[me.find(&scene, "Face").unwrap()]
        .as_mesh()
        .unwrap()
        .material
        .clone();
    let toon = m.toon.as_ref().unwrap();
    assert!(near(m.color.0, vec3(1.0, 0.5, 0.5)));
    assert!(near(toon.shade.0, vec3(0.25, 0.0, 0.0)));
    assert!(near(m.emissive.0 * m.emissive_intensity, Vec3::X));
    assert!(near(toon.outline.as_ref().unwrap().color.0, Vec3::Y * 0.5));
    assert_eq!(m.map.as_ref().unwrap().offset, vec2(0.25, 0.0));
    // The model itself stays as it is.
    assert_eq!(material(&model).color.0, Vec3::ONE);
}

#[test]
fn old_expressions_change_materials() {
    let model = character(
        true,
        &old(json!({
            "materialProperties": [{ "shader": "VRM/MToon", "textureProperties": { "_MainTex": 0 } }],
            "blendShapeMaster": { "blendShapeGroups": [{
                "name": "Joy", "presetName": "joy", "binds": [],
                "materialValues": [
                    { "materialName": "Skin", "propertyName": "_ShadeColor",
                      "targetValue": [1, 0, 0, 1] },
                    { "materialName": "Skin", "propertyName": "_MainTex_ST",
                      "targetValue": [0.5, 0.5, 0.25, 0] },
                ],
            }] },
        })),
        &skin(),
    );
    let mut scene = Scene::new();
    let me = model.add_to(&mut scene, None);
    model.express(&mut scene, &me, &Expression::new().with("happy", 1.0));
    let m = scene[me.find(&scene, "Face").unwrap()]
        .as_mesh()
        .unwrap()
        .material
        .clone();
    assert!(near(m.toon.as_ref().unwrap().shade.0, Vec3::X));
    let map = m.map.as_ref().unwrap();
    assert_eq!((map.repeat, map.offset), (vec2(0.5, 0.5), vec2(0.25, 0.5)));
}

#[test]
fn eyes_look_at_things() {
    let reach = |most: f32, scale: f32| json!({ "inputMaxValue": most, "outputScale": scale });
    let modern = character(
        false,
        &new(json!({ "lookAt": {
            "type": "bone", "offsetFromHeadBone": [0, 0.06, 0],
            "rangeMapHorizontalInner": reach(90.0, 8.0), "rangeMapHorizontalOuter": reach(90.0, 12.0),
            "rangeMapVerticalDown": reach(90.0, 10.0), "rangeMapVerticalUp": reach(90.0, 6.0),
        } })),
        &skin(),
    );
    let curve = |x: f32, y: f32| json!({ "xRange": x, "yRange": y });
    let before = character(
        true,
        &old(json!({ "firstPerson": {
            "lookAtTypeName": "Bone", "firstPersonBoneOffset": { "x": 0, "y": 0.06, "z": 0 },
            "lookAtHorizontalInner": curve(90.0, 8.0), "lookAtHorizontalOuter": curve(90.0, 12.0),
            "lookAtVerticalDown": curve(90.0, 10.0), "lookAtVerticalUp": curve(90.0, 6.0),
        } })),
        &skin(),
    );
    for (model, side) in [(&modern, 1.0f32), (&before, -1.0)] {
        let mut scene = Scene::new();
        let me = model.add_to(&mut scene, None);
        // The head turns, and what the eyes look at turns with it.
        let place = Quat::from_rotation_y(0.7);
        scene[me.root].rotation = place;
        let eyes = vec3(0.0, 1.56, 0.0);
        let look = |to: Vec3| {
            let mut scene = scene.clone();
            let target = place * (eyes + vec3(to.x * side, to.y, to.z * side));
            model.express(&mut scene, &me, &Expression::new().look_at(target));
            ["leftEye", "rightEye"].map(|eye| {
                let eye = me.offset + model.bone(&me, eye).unwrap().index() as u32 - me.offset;
                let node = scene.nodes().nth(eye as usize).unwrap().0;
                let rest = model.scene.world_matrix(
                    model
                        .scene
                        .nodes()
                        .nth((eye - me.offset) as usize)
                        .unwrap()
                        .0,
                );
                let now = place.inverse()
                    * (scene.world_matrix(node) * rest.inverse()).transform_vector3(model.front());
                let now = now * vec3(side, 1.0, side);
                vec2(now.x.atan2(now.z).to_degrees(), -now.y.asin().to_degrees())
            })
        };
        let close = |a: [Vec2; 2], b: [Vec2; 2]| {
            assert!(
                (a[0] - b[0]).length() < 0.01 && (a[1] - b[1]).length() < 0.01,
                "{a:?} {b:?}"
            );
        };
        // 45 degrees to its left: that is out for the left eye and in for the right one.
        close(look(vec3(1.0, 0.0, 1.0)), [vec2(6.0, 0.0), vec2(4.0, 0.0)]);
        close(
            look(vec3(-1.0, 0.0, 1.0)),
            [vec2(-4.0, 0.0), vec2(-6.0, 0.0)],
        );
        close(look(vec3(0.0, 1.0, 1.0)), [vec2(0.0, -3.0); 2]);
        close(look(vec3(0.0, -1.0, 1.0)), [vec2(0.0, 5.0); 2]);
    }
    // Faces whose eyes are drawn have expressions for it.
    let bind = |index: u32| json!([{ "node": 4, "index": index, "weight": 1 }]);
    let drawn = character(
        false,
        &new(json!({
            "lookAt": { "type": "expression", "rangeMapHorizontalOuter": reach(45.0, 0.8) },
            "expressions": { "preset": {
                "lookLeft": { "morphTargetBinds": bind(0) },
                "lookRight": { "morphTargetBinds": bind(1) },
                "sad": { "morphTargetBinds": bind(1), "overrideLookAt": "blend" },
            } },
        })),
        &skin(),
    );
    let mut scene = Scene::new();
    let me = drawn.add_to(&mut scene, None);
    let look = Expression::new().look_at(vec3(5.0, 1.56, 0.0));
    drawn.express(&mut scene, &me, &look);
    assert!((weight(&scene, &me, "lookLeft") - 0.8).abs() < 1e-5);
    assert_eq!(weight(&scene, &me, "lookRight"), 0.0);
    drawn.express(&mut scene, &me, &look.with("sad", 0.5));
    assert!((weight(&scene, &me, "lookLeft") - 0.4).abs() < 1e-5);
}

/// A bone of 1 m to the side, `spring` for its joint, and more for the extension.
fn hair(joint: Value, more: Value) -> Model {
    let mut start = json!({ "node": 1 });
    merge(&mut start, joint);
    let mut spring = json!({ "specVersion": "1.0", "springs": [
        { "joints": [start, { "node": 2 }], "colliderGroups": [0] },
    ] });
    merge(&mut spring, more);
    let file = json!({
        "asset": { "version": "2.0" },
        "extensions": { "VRMC_springBone": spring },
        "nodes": [
            { "name": "Head", "children": [1] },
            { "name": "Hair", "children": [2] },
            { "name": "End", "translation": [1, 0, 0] },
        ],
    });
    Model::from_gltf(file.to_string().as_bytes()).unwrap()
}

/// Where the end of the hair is, from the head and in its size.
fn end(
    model: &Model,
    swing: &Swing,
    time: f32,
    pose: impl Fn(&mut Scene, &ModelInstance, f32),
) -> Vec3 {
    let mut scene = Scene::new();
    let me = model.add_to(&mut scene, None);
    pose(&mut scene, &me, time);
    swing.apply(&mut scene, &me, time);
    let end = scene.world_position(me.find(&scene, "End").unwrap());
    (end - scene[me.root].position) / scene[me.root].scale.x
}

const fn still(_: &mut Scene, _: &ModelInstance, _: f32) {}

#[test]
fn hair_hangs_between_its_stiffness_and_gravity() {
    let model = hair(
        json!({ "stiffness": 3, "gravityPower": 4, "dragForce": 0.5 }),
        Value::Null,
    );
    let swing = Swing::new(&model, 1.0, still);
    for time in [0.0, 0.33, 1.0, 9.0] {
        let at = end(&model, &swing, time, still);
        assert!(near(at, vec3(0.6, -0.8, 0.0)), "{at}");
    }
    // Wind adds to it.
    let swing = Swing::with_wind(&model, 0.0, |_, _| vec3(0.0, 4.0, 3.0), still);
    let at = end(&model, &swing, 0.0, still);
    assert!(near(at, vec3(1.0, 0.0, 1.0).normalize()), "{at}");
}

#[test]
fn hair_moves_as_the_standard_says() {
    let model = hair(
        json!({ "stiffness": 1, "gravityPower": 2, "dragForce": 0.1 }),
        Value::Null,
    );
    let place = |time: f32| vec3((time * 5.0).sin() * 0.5, 0.0, 0.0);
    let pose = |scene: &mut Scene, me: &ModelInstance, time: f32| {
        scene[me.root].position = place(time);
    };
    let swing = Swing::new(&model, 2.0, pose);
    // The steps written out for a bone whose parent does not turn.
    let (mut before, mut now) = (Vec3::X, Vec3::X);
    let mut most: f32 = 0.0;
    for i in -120..=120 {
        let time = i as f32 / 60.0;
        let head = place(time.max(0.0));
        let next = now + (now - before) * 0.9 + vec3(1.0, -2.0, 0.0) / 60.0;
        (before, now) = (now, head + (next - head).normalize());
        if i >= 0 {
            let got = end(&model, &swing, time, pose);
            assert!(
                (got - (now - head)).length() < 2e-3,
                "{time}: {got} {}",
                now - head
            );
            most = most.max((got - vec3(1.0, -2.0, 0.0).normalize()).length());
        }
    }
    assert!(most > 0.1, "it swings");
    // A frame between two steps is between them.
    let [a, b, c] =
        [0.5, 0.5 + 1.0 / 120.0, 0.5 + 1.0 / 60.0].map(|t| end(&model, &swing, t, pose));
    assert!(near(b, ((a + c) / 2.0).normalize()));
    // A doll of a tenth of the size swings in the same way when it moves a tenth as far.
    let small = |scene: &mut Scene, me: &ModelInstance, time: f32| {
        scene[me.root].position = place(time) * 0.1;
        scene[me.root].scale = Vec3::splat(0.1);
    };
    let doll = Swing::new(&model, 2.0, small);
    let (large, doll) = (
        end(&model, &swing, 1.3, pose),
        end(&model, &doll, 1.3, small),
    );
    assert!((large - doll).length() < 2e-3, "{large} {doll}");
}

#[test]
fn hair_with_a_center_does_not_feel_the_way_of_it() {
    let center = json!({ "springs": [{ "center": 0, "joints": [
        { "node": 1, "stiffness": 1, "dragForce": 0.1 }, { "node": 2 },
    ] }] });
    let ride = |scene: &mut Scene, me: &ModelInstance, time: f32| {
        scene[me.root].position.z = time * time * 9.0;
    };
    let model = hair(Value::Null, center);
    let swing = Swing::new(&model, 1.0, ride);
    assert!(near(end(&model, &swing, 1.0, ride), Vec3::X));
    let model = hair(json!({ "stiffness": 1, "dragForce": 0.1 }), Value::Null);
    let swing = Swing::new(&model, 1.0, ride);
    assert!(end(&model, &swing, 1.0, ride).z < -0.3);
}

#[test]
fn hair_stays_out_of_all_kinds_of_colliders() {
    let hang = |shape: Value, extended: Value, node: usize| {
        let mut collider = json!({ "node": node, "shape": shape });
        if !extended.is_null() {
            collider["extensions"] = json!({ "VRMC_springBone_extended_collider": {
                "specVersion": "1.0", "shape": extended,
            } });
        }
        let model = hair(
            json!({ "stiffness": 0.2, "gravityPower": 2, "dragForce": 0.5, "hitRadius": 0.1 }),
            json!({ "colliders": [collider], "colliderGroups": [{ "colliders": [0] }] }),
        );
        let swing = Swing::new(&model, 0.0, still);
        end(&model, &swing, 0.0, still)
    };
    let far = json!({ "sphere": { "offset": [0, -99, 0], "radius": 0 } });
    let free = hang(far.clone(), Value::Null, 0);
    assert!(
        free.distance(vec3(0.2, -2.0, 0.0).normalize()) < 2e-3,
        "{free}"
    );
    let middle = vec3(0.3, -0.8, 0.0);
    let ball = json!({ "sphere": { "offset": [0.3, -0.8, 0], "radius": 0.3 } });
    let at = hang(ball, Value::Null, 0);
    assert!(at.distance(middle) > 0.38 && at.x > 0.5, "{at}");
    // The middle of the capsule goes along Z.
    let capsule = json!({ "capsule": {
        "offset": [0.3, -0.8, -2], "tail": [0.3, -0.8, 2], "radius": 0.3,
    } });
    let at = hang(capsule, Value::Null, 0);
    assert!(at.distance(middle) > 0.38 && at.x > 0.5, "{at}");
    let inside = json!({ "sphere": { "offset": [1, 0, 0], "radius": 0.6, "inside": true } });
    let at = hang(far.clone(), inside, 0);
    assert!(
        at.distance(Vec3::X) < 0.505 && at.distance(Vec3::X) > 0.45,
        "{at}"
    );
    let inside = json!({ "capsule": {
        "offset": [1, 0, -1], "tail": [1, 0, 1], "radius": 0.6, "inside": true,
    } });
    let at = hang(far.clone(), inside, 0);
    assert!(
        at.distance(Vec3::X) < 0.505 && at.distance(Vec3::X) > 0.45,
        "{at}"
    );
    let plane = json!({ "plane": { "offset": [0, -0.5, 0], "normal": [0, 1, 0] } });
    let at = hang(far, plane, 0);
    assert!((at.y + 0.4).abs() < 0.01, "{at}");
}

#[test]
fn old_hair_swings_in_all_its_branches() {
    let file = json!({
        "asset": { "version": "2.0" },
        "extensions": { "VRM": { "secondaryAnimation": {
            "boneGroups": [{
                "stiffiness": 0, "gravityPower": 1, "gravityDir": { "x": 0, "y": -1, "z": 0 },
                "dragForce": 0.5, "center": -1, "hitRadius": 0.0, "bones": [1], "colliderGroups": [0],
            }],
            "colliderGroups": [{ "node": 0, "colliders": [
                { "offset": { "x": 0, "y": -1, "z": 0.5 }, "radius": 0.55 },
            ] }],
        } } },
        "nodes": [
            { "name": "Head", "children": [1] },
            { "name": "Root", "children": [2, 3] },
            { "name": "A", "translation": [1, 0, 0] },
            { "name": "B", "translation": [0, 0, 1] },
        ],
    });
    let model = Model::from_gltf(file.to_string().as_bytes()).unwrap();
    let swing = Swing::new(&model, 0.0, still);
    let mut scene = Scene::new();
    let me = model.add_to(&mut scene, None);
    swing.apply(&mut scene, &me, 0.0);
    let find = |name| me.find(&scene, name).unwrap();
    // The collider is at -Z, which was +Z there, and pushes the hair to the front.
    let a = scene.world_position(find("A"));
    assert!(
        a.y < -0.9 && a.distance(vec3(0.0, -1.0, -0.5)) > 0.545 && a.z > 0.0,
        "{a}"
    );
    // The end of a branch points along the way to it, and hangs down too.
    let down = scene.world_matrix(find("B")).transform_vector3(Vec3::Z);
    assert!(down.y < -0.9, "{down}");
}

#[test]
fn faces_of_other_models_express_too() {
    let mut model = character(false, &json!({}), &skin());
    let face = model.scene.find("Face").unwrap();
    let geometry = std::sync::Arc::make_mut(&mut model.scene[face].mesh_mut().unwrap().geometry);
    for (shape, name) in geometry.morph_targets.iter_mut().zip(["jawOpen", "smile"]) {
        shape.name = Some(name.to_owned());
    }
    let mut scene = Scene::new();
    let me = model.add_to(&mut scene, None);
    let mouth = Mouth {
        open: 0.5,
        a: 1.0,
        ..Mouth::default()
    };
    model.express(
        &mut scene,
        &me,
        &Expression::new().mouth(&mouth).with("smile", 0.3),
    );
    assert!(weight(&scene, &me, "jawOpen") > 0.0);
    assert!((weight(&scene, &me, "smile") - 0.3).abs() < 1e-6);
}

/// A `.vrma` file of 2 s. Its hips are 2 m high and its bones have other axes than those of the
/// characters. It walks to its front and left, turns the spine, lifts the left arm to the front,
/// smiles, and looks to the left and down.
fn walk() -> Vec<u8> {
    let turned = Quat::from_rotation_y(0.9) * Quat::from_rotation_x(0.4);
    // The arm turns by this from its rest.
    let arm = turned.inverse() * Quat::from_rotation_y(-PI / 2.0) * turned;
    let gaze = Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.25);
    let floats: Vec<f32> = [
        &[0.0, 2.0][..],
        &[0.0, 2.0, 0.0, 0.4, 2.0, 1.0],
        &Quat::IDENTITY.to_array(),
        &Quat::from_rotation_y(0.6).to_array(),
        &turned.to_array(),
        &(turned * arm).to_array(),
        &[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        &Quat::IDENTITY.to_array(),
        &gaze.to_array(),
    ]
    .concat();
    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let view = |from: usize, len: usize| json!({ "buffer": 0, "byteOffset": from * 4, "byteLength": len * 4 });
    let values = |view: usize, kind: &str| json!({ "bufferView": view, "componentType": 5126, "count": 2, "type": kind });
    let channel = |i: usize, node: usize, path: &str| json!({ "sampler": i, "target": { "node": node, "path": path } });
    let node = |n: usize| json!({ "node": n });
    let mut times = values(0, "SCALAR");
    merge(&mut times, json!({ "min": [0], "max": [2] }));
    json!({
        "asset": { "version": "2.0" },
        "extensions": { "VRMC_vrm_animation": {
            "specVersion": "1.0",
            "humanoid": { "humanBones": {
                "hips": node(0), "spine": node(1), "head": node(2), "leftUpperArm": node(3),
            } },
            "expressions": { "preset": { "happy": node(4) } },
            "lookAt": { "node": 5 },
        } },
        "buffers": [{ "byteLength": bytes.len(), "uri": uri("application/octet-stream", &bytes) }],
        "bufferViews": [view(0, 2), view(2, 6), view(8, 8), view(16, 8), view(24, 6), view(30, 8)],
        "accessors": [
            times, values(1, "VEC3"), values(2, "VEC4"), values(3, "VEC4"), values(4, "VEC3"),
            values(5, "VEC4"),
        ],
        "nodes": [
            { "name": "a", "children": [1], "translation": [0, 2, 0] },
            { "name": "b", "children": [2, 3], "translation": [0, 0.3, 0] },
            { "name": "c", "translation": [0, 1, 0] },
            { "name": "d", "translation": [0.5, 0.8, 0], "rotation": turned.to_array() },
            { "name": "e" },
            { "name": "f" },
        ],
        "animations": [{
            "name": "Walk",
            "channels": [
                channel(0, 0, "translation"), channel(1, 1, "rotation"), channel(2, 3, "rotation"),
                channel(3, 4, "translation"), channel(4, 5, "rotation"),
            ],
            "samplers": (1..6).map(|i| json!({ "input": 0, "output": i })).collect::<Vec<_>>(),
        }],
    })
    .to_string()
    .into_bytes()
}

#[test]
fn motions_fit_all_characters() {
    let motion = Motion::from_vrma(&walk()).unwrap();
    assert_eq!((motion.name.as_str(), motion.duration), ("Walk", 2.0));
    for (model, side) in [
        (character(false, &new(Value::Null), &skin()), 1.0f32),
        (character(true, &old(Value::Null), &skin()), -1.0),
    ] {
        let flip = vec3(side, 1.0, side);
        let posed = |time: f32, weight: f32| {
            let mut scene = Scene::new();
            let me = model.add_to(&mut scene, None);
            // It is where the film puts it.
            scene[me.root].position = vec3(5.0, 0.0, 0.0);
            model.turn(&mut scene, &me, "rightUpperArm", Quat::from_rotation_z(1.0));
            model.perform(&mut scene, &me, &motion, time, weight);
            (scene, me)
        };
        let (scene, me) = posed(9.0, 1.0);
        let world = |name| scene.world_matrix(model.bone(&me, name).unwrap());
        // Its legs are half as long, and so are its steps.
        let hips = world("hips").w_axis.truncate() - vec3(5.0, 0.0, 0.0);
        assert!(near(hips * flip, vec3(0.2, 1.0, 0.5)), "{hips}");
        // It has no spine, so the head and the arm turn with it.
        let head = world("head").transform_vector3(model.front()) * flip;
        assert!(near(head, vec3(0.6f32.sin(), 0.0, 0.6f32.cos())), "{head}");
        let arm = world("leftUpperArm").transform_vector3(Vec3::X * side) * flip;
        assert!(near(arm, Quat::from_rotation_y(0.6) * Vec3::Z), "{arm}");
        // What the motion does not have stays.
        let other = scene[model.bone(&me, "rightUpperArm").unwrap()].rotation;
        assert!(other.angle_between(Quat::IDENTITY) > 0.99);
        // Half of the time is half of the way, and so is half of the weight.
        for (time, weight) in [(1.0, 1.0), (2.0, 0.5)] {
            let (scene, me) = posed(time, weight);
            let hips = scene.world_position(model.bone(&me, "hips").unwrap()).z * side;
            assert!((hips - 0.25).abs() < 1e-4, "{hips}");
        }
        assert_eq!(
            posed(2.0, 0.0).0[me.node(model.scene.find("Head").unwrap())].rotation,
            Quat::IDENTITY
        );
    }
}

#[test]
fn motions_move_the_face() {
    let motion = Motion::from_vrma(&walk()).unwrap();
    let reach = json!({ "inputMaxValue": 90, "outputScale": 90 });
    let model = character(
        false,
        &new(json!({
            "lookAt": { "type": "bone", "rangeMapHorizontalInner": reach,
                "rangeMapHorizontalOuter": reach, "rangeMapVerticalDown": reach },
            "expressions": { "preset": {
                "happy": { "morphTargetBinds": [{ "node": 4, "index": 0, "weight": 1 }] },
            } },
        })),
        &skin(),
    );
    let mut scene = Scene::new();
    let me = model.add_to(&mut scene, None);
    // Weights go up to 1, whatever the file says.
    model.express(&mut scene, &me, &motion.face(2.0, 0.5));
    assert!((weight(&scene, &me, "happy") - 0.5).abs() < 1e-6);
    let eye = |scene: &Scene| {
        let eye = scene.world_matrix(model.bone(&me, "leftEye").unwrap());
        eye.transform_vector3(Vec3::Z)
    };
    let want = |part: f32| {
        Quat::from_rotation_y(0.5 * part) * Quat::from_rotation_x(0.25 * part) * Vec3::Z
    };
    assert!(near(eye(&scene), want(0.5)));
    model.express(&mut scene, &me, &motion.face(2.0, 1.0));
    assert!(near(eye(&scene), want(1.0)));
    // A target is more important.
    let look = motion.face(2.0, 1.0).look_at(vec3(0.0, 1.56, 9.0));
    model.express(&mut scene, &me, &look);
    assert!(near(eye(&scene), Vec3::Z));
}

#[test]
fn other_files_are_no_motions() {
    let file = br#"{ "asset": { "version": "2.0" }, "nodes": [{ "name": "A" }] }"#;
    assert!(matches!(Motion::from_vrma(file), Err(ModelError::NoMotion)));
}
