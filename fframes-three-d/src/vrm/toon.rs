//! The materials of VRM 0.x as those of VRM 1.0, so that the loader has one kind to read.

use gltf::json::{Value, deserialize};
use serde_json::json;

use super::number;
use crate::color::srgb_to_linear;

/// Rewrites the materials of a VRM 0.x file with `VRMC_materials_mtoon`. The numbers follow the
/// migration that `UniVRM` and `three-vrm` do.
pub(crate) fn modernize(gltf: &mut gltf::Gltf) {
    let Some(old) = gltf.extension_value("VRM") else {
        return;
    };
    let materials = old.get("materialProperties").and_then(Value::as_array);
    let Some(materials) = materials.cloned() else {
        return;
    };
    let queues = |depth: bool| {
        let same = materials
            .iter()
            .filter(|m| is_blended(m) && writes(m) == depth);
        let mut all: Vec<i64> = same.filter_map(queue).collect();
        all.sort_unstable();
        all.dedup();
        all
    };
    let queues = [queues(false), queues(true)];
    let mut root = gltf.document.clone().into_json();
    for (old, material) in materials.iter().zip(&mut root.materials) {
        let shader = old.get("shader").and_then(Value::as_str);
        let new = match shader {
            Some("VRM/MToon") => drawn(old, &queues),
            Some(s) if s.starts_with("VRM/Unlit") => unlit(old, s, &queues),
            _ => continue,
        };
        // It only holds what `drawn` and `unlit` write, so it always reads.
        if let Ok(mut new) = deserialize::from_value::<gltf::json::Material>(new) {
            new.name = material.name.take();
            *material = new;
        }
    }
    if let Ok(document) = gltf::Document::from_json(root) {
        gltf.document = document;
    }
}

fn queue(old: &Value) -> Option<i64> {
    old.get("renderQueue").and_then(Value::as_i64)
}

fn keyword(old: &Value, name: &str) -> bool {
    let all = old.get("keywordMap");
    all.and_then(|k| k.get(name)?.as_bool()).unwrap_or(false)
}

fn is_blended(old: &Value) -> bool {
    let shader = old
        .get("shader")
        .and_then(Value::as_str)
        .unwrap_or_default();
    keyword(old, "_ALPHABLEND_ON") || shader.starts_with("VRM/UnlitTransparent")
}

fn float(old: &Value, name: &str, or: f32) -> f32 {
    (old.get("floatProperties")).map_or(or, |all| number(all, name, or))
}

/// It hides what is behind it.
fn writes(old: &Value) -> bool {
    let shader = old.get("shader").and_then(Value::as_str);
    float(old, "_ZWrite", 0.0) == 1.0 || shader == Some("VRM/UnlitTransparentZWrite")
}

/// The place in the order of the blended materials: up to 0 without depth, and from 0 with it.
fn order(old: &Value, [plain, depth]: &[Vec<i64>; 2]) -> i64 {
    let Some(queue) = queue(old).filter(|_| is_blended(old)) else {
        return 0;
    };
    let place = |all: &[i64]| all.iter().position(|q| *q == queue).unwrap_or(0) as i64;
    if writes(old) {
        place(depth).min(9)
    } else {
        (place(plain) + 1 - plain.len() as i64).max(-9)
    }
}

/// Up to four numbers. The fourth is `alpha`.
fn four(old: &Value, name: &str, or: [f32; 4]) -> [f32; 4] {
    let list = old.get("vectorProperties").and_then(|all| all.get(name));
    std::array::from_fn(|i| {
        let number = list.and_then(|l| l.get(i)?.as_f64());
        number.map_or(or[i], |v| v as f32)
    })
}

/// A color, which is sRGB there.
fn color(old: &Value, name: &str, or: [f32; 3]) -> [f32; 3] {
    let [r, g, b, _] = four(old, name, [or[0], or[1], or[2], 1.0]);
    [r, g, b].map(srgb_to_linear)
}

fn has(old: &Value, name: &str) -> Option<u64> {
    old.get("textureProperties")?.get(name)?.as_u64()
}

/// A texture, all of which have the place of the main one.
fn texture(old: &Value, name: &str) -> Value {
    let Some(index) = has(old, name) else {
        return Value::Null;
    };
    let [x, y, u, v] = four(old, "_MainTex", [0.0, 0.0, 1.0, 1.0]);
    // V goes up there.
    let place = json!({ "offset": [x, 1.0 - v - y], "scale": [u, v] });
    json!({ "index": index, "extensions": { "KHR_texture_transform": place } })
}

fn base(old: &Value) -> Value {
    let [r, g, b] = color(old, "_Color", [1.0; 3]);
    let alpha = four(old, "_Color", [1.0; 4])[3];
    json!({
        "baseColorFactor": [r, g, b, alpha.clamp(0.0, 1.0)],
        "baseColorTexture": texture(old, "_MainTex"),
    })
}

fn drawn(old: &Value, queues: &[Vec<i64>; 2]) -> Value {
    let blended = keyword(old, "_ALPHABLEND_ON");
    let is_cut = keyword(old, "_ALPHATEST_ON") && !blended;
    let shift = float(old, "_ShadeShift", 0.0);
    let hardness = float(old, "_ShadeToony", 0.9);
    let hardness = hardness + (1.0 - hardness) * (0.5 + 0.5 * shift);
    let mode = ["none", "worldCoordinates", "screenCoordinates"];
    let mode = mode.get(float(old, "_OutlineWidthMode", 0.0) as usize);
    let mut normal = texture(old, "_BumpMap");
    if let Some(normal) = normal.as_object_mut() {
        normal.insert("scale".to_owned(), json!(float(old, "_BumpScale", 1.0)));
    }
    let matcap = has(old, "_SphereAdd").map(|index| json!({ "index": index }));
    // It can be brighter than glTF allows.
    let glow = color(old, "_EmissionColor", [0.0; 3]);
    let strength = glow.into_iter().fold(1.0, f32::max);
    json!({
        "pbrMetallicRoughness": base(old),
        "normalTexture": normal,
        "emissiveFactor": glow.map(|c| c / strength),
        "emissiveTexture": texture(old, "_EmissionMap"),
        "alphaMode": if blended { "BLEND" } else if is_cut { "MASK" } else { "OPAQUE" },
        "alphaCutoff": is_cut.then(|| float(old, "_Cutoff", 0.5)),
        "doubleSided": float(old, "_CullMode", 2.0) == 0.0,
        "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": strength },
        "VRMC_materials_mtoon": {
            "transparentWithZWrite": blended && writes(old),
            "renderQueueOffsetNumber": order(old, queues),
            "shadeColorFactor": color(old, "_ShadeColor", [0.97, 0.81, 0.86]),
            "shadeMultiplyTexture": texture(old, "_ShadeTexture"),
            "shadingShiftFactor": -shift - (1.0 - hardness),
            "shadingToonyFactor": hardness,
            "giEqualizationFactor": 1.0 - float(old, "_IndirectLightIntensity", 0.1),
            "matcapTexture": matcap,
            "rimLightingMixFactor": float(old, "_RimLightingMix", 0.0),
            "rimMultiplyTexture": texture(old, "_RimTexture"),
            "parametricRimColorFactor": color(old, "_RimColor", [0.0; 3]),
            "parametricRimFresnelPowerFactor": float(old, "_RimFresnelPower", 1.0),
            "parametricRimLiftFactor": float(old, "_RimLift", 0.0),
            "outlineWidthMode": mode,
            // It is in centimeters, or in percent of the picture.
            "outlineWidthFactor": float(old, "_OutlineWidth", 0.0) * 0.01,
            "outlineWidthMultiplyTexture": texture(old, "_OutlineWidthTexture"),
            "outlineColorFactor": color(old, "_OutlineColor", [0.0; 3]),
            "outlineLightingMixFactor": if float(old, "_OutlineColorMode", 0.0) == 1.0 {
                float(old, "_OutlineLightingMix", 1.0)
            } else {
                0.0
            },
            "uvAnimationMaskTexture": texture(old, "_UvAnimMaskTexture"),
            "uvAnimationScrollXSpeedFactor": float(old, "_UvAnimScrollX", 0.0),
            "uvAnimationScrollYSpeedFactor": -float(old, "_UvAnimScrollY", 0.0),
            "uvAnimationRotationSpeedFactor": float(old, "_UvAnimRotation", 0.0),
        } },
    })
}

/// The old materials without light. They have the same color on all sides.
fn unlit(old: &Value, shader: &str, queues: &[Vec<i64>; 2]) -> Value {
    let is_cut = shader == "VRM/UnlitCutout";
    json!({
        "pbrMetallicRoughness": base(old),
        "alphaMode": if is_blended(old) { "BLEND" } else if is_cut { "MASK" } else { "OPAQUE" },
        "alphaCutoff": is_cut.then(|| float(old, "_Cutoff", 0.5)),
        "extensions": { "VRMC_materials_mtoon": {
            "transparentWithZWrite": is_blended(old) && writes(old),
            "renderQueueOffsetNumber": order(old, queues),
            "shadeColorFactor": color(old, "_Color", [1.0; 3]),
            "shadeMultiplyTexture": texture(old, "_MainTex"),
        } },
    })
}
