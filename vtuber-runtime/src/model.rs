// Carga de VRM a un modelo en CPU, con medicion por etapa.
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nor: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
    pub tan: [f32; 4], // xyz + signo; w = 0 si el modelo no trae TANGENT
}

/// Delta de un morph target guardado solo para los vertices que cambian.
pub struct Sparse {
    pub idx: Vec<u32>, // vertice local a la primitiva
    pub d: Vec<[f32; 3]>,
}

pub struct Prim {
    pub first_index: u32,
    pub index_count: u32,
    pub material: usize,
    pub mesh: usize,
    pub base: u32, // primer vertice global
    pub vcount: u32,
    pub targets: Vec<Sparse>,
}

/// Que parte de un material mueve una expresion (VRM 1.0 materialColorBinds/textureTransformBinds, VRM 0.x materialValues).
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Color,
    Emission,
    Shade,
    Matcap,
    Rim,
    Outline,
    Uv, // target = [offset x, offset y, escala x, escala y]
    UvScale,  // target = [escala x, escala y]
    UvOffset, // target = [offset x, offset y]
}

pub struct MatBind {
    pub material: usize,
    pub kind: Kind,
    pub target: [f32; 4],
}

/// Como una expresion apaga otras de su familia (VRM 1.0 overrideBlink/overrideMouth/overrideLookAt).
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Override {
    #[default]
    None,
    Block,
    Blend,
}

#[derive(Default)]
pub struct Expression {
    pub name: String,
    pub preset: String,
    pub binds: Vec<(usize, usize, f32)>, // (malla, target, peso 0..1)
    pub mat_binds: Vec<MatBind>,
    pub binary: bool,
    pub override_blink: Override,
    pub override_look: Override,
    pub override_mouth: Override,
}

pub struct RigNode {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub t: glam::Vec3,
    pub r: glam::Quat,
    pub s: glam::Vec3,
}

pub struct Rig {
    pub nodes: Vec<RigNode>,
    order: Vec<usize>, // padres antes que hijos
    skins: Vec<(Vec<usize>, Vec<glam::Mat4>)>,
    rigid: Vec<usize>,
    pub human: std::collections::HashMap<String, usize>,
}

impl Rig {
    /// Matriz de mundo por nodo. `pose` es una rotacion extra por nodo, aplicada tras la rotacion de reposo.
    pub fn world(&self, pose: &[glam::Quat], world: &mut Vec<glam::Mat4>) {
        world.clear();
        world.resize(self.nodes.len(), glam::Mat4::IDENTITY);
        for &i in &self.order {
            let n = &self.nodes[i];
            let local = glam::Mat4::from_scale_rotation_translation(n.s, n.r * pose[i], n.t);
            world[i] = n.parent.map_or(local, |p| world[p] * local);
        }
    }

    pub fn joint_mats(&self, pose: &[glam::Quat], out: &mut Vec<glam::Mat4>) {
        let mut world = Vec::new();
        self.world(pose, &mut world);
        out.clear();
        for (joints, ibms) in &self.skins {
            out.extend(joints.iter().zip(ibms).map(|(&j, ibm)| world[j] * *ibm));
        }
        out.extend(self.rigid.iter().map(|&n| world[n]));
    }
}

pub struct Material {
    pub base: [f32; 4],
    pub shade: [f32; 3],
    pub image: Option<usize>,
    pub alpha_mode: u32, // 0 opaco, 1 mask, 2 blend
    pub cutoff: f32,
    pub double_sided: bool,
    // MToon (VRM 0.x)
    pub shade_image: Option<usize>,
    pub shift: f32,
    pub toony: f32,
    pub outline_width: f32, // cm; 0 = sin contorno
    pub outline_mode: u32,  // 0 ninguno, 1 mundo, 2 pantalla
    pub outline_color: [f32; 3],
    pub emission: [f32; 3],
    pub rim: [f32; 3],
    pub rim_power: f32,
    pub rim_lift: f32,
    pub normal_image: Option<usize>,
    pub normal_scale: f32,
    pub name: String,
    pub matcap_image: Option<usize>,
    pub matcap: [f32; 3], // factor; 0 = sin matcap
    pub rim_image: Option<usize>,
    pub uv: [f32; 4], // offset xy, escala xy (KHR_texture_transform / _MainTex)
    pub uv_rot: f32,
    pub uv_anim: [f32; 3], // velocidad de scroll x, y y de giro (vueltas/s)
    pub uv_mask_image: Option<usize>, // el canal B limita donde actua la animacion de UV
    pub rim_mix: f32, // 0 = rim y matcap sin afectar por la luz, 1 = multiplicados por ella
}

impl Material {
    pub fn new(base: [f32; 4]) -> Self {
        Self {
            base,
            shade: [0.0; 3],
            image: None,
            alpha_mode: 0,
            cutoff: 0.5,
            double_sided: false,
            shade_image: None,
            shift: 0.0,
            toony: 0.9,
            outline_width: 0.0,
            outline_mode: 0,
            outline_color: [0.0; 3],
            emission: [0.0; 3],
            rim: [0.0; 3],
            rim_power: 1.0,
            rim_lift: 0.0,
            normal_image: None,
            normal_scale: 1.0,
            name: String::new(),
            matcap_image: None,
            matcap: [0.0; 3],
            rim_image: None,
            uv: [0.0, 0.0, 1.0, 1.0],
            uv_rot: 0.0,
            uv_anim: [0.0; 3],
            uv_mask_image: None,
            rim_mix: 0.0,
        }
    }
}

/// Cambios de material que piden las expresiones activas, sumados sobre el valor base.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct MatDelta {
    pub color: [f32; 4],
    pub emission: [f32; 3],
    pub shade: [f32; 3],
    pub matcap: [f32; 3],
    pub rim: [f32; 3],
    pub outline: [f32; 3],
    pub uv: [f32; 4],
}

/// KHR_texture_transform de la textura base: (offset+escala, rotacion).
fn texture_transform(raw_mat: &serde_json::Value) -> Option<([f32; 4], f32)> {
    let t = &raw_mat["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"];
    if !t.is_object() {
        return None;
    }
    let two = |k: &str, d: [f32; 2]| t[k].as_array().filter(|a| a.len() >= 2).map_or(d, |a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32]);
    let (o, sc) = (two("offset", [0.0, 0.0]), two("scale", [1.0, 1.0]));
    Some(([o[0], o[1], sc[0], sc[1]], t["rotation"].as_f64().unwrap_or(0.0) as f32))
}

/// Imagen RGBA8 con su cadena de mipmaps (nivel 0 primero).
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub mips: Vec<Vec<u8>>,
    pub linear: bool, // datos (mapa de normales), no color: se sube sin sRGB
}

/// Como mira el avatar: con huesos de ojos o con expresiones lookUp/Down/Left/Right, y hasta cuantos grados.
#[derive(Clone, Copy)]
pub struct Look {
    pub expr: bool,
    pub h: f32,
    pub up: f32,
    pub down: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self { expr: false, h: 10.0, up: 10.0, down: 10.0 }
    }
}

pub struct Model {
    pub look: Look,
    pub verts: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub prims: Vec<Prim>,
    pub mats: Vec<Material>,
    pub images: Vec<Image>,
    pub rig: Rig,
    pub exprs: Vec<Expression>,
    pub springs: crate::spring::Springs,
    pub mesh_prims: Vec<Vec<usize>>,
    pub joint_mats: Vec<glam::Mat4>,
    pub bounds: (glam::Vec3, glam::Vec3),
    /// Giro para que el frente mire a la camara: VRM 0.x mira a -Z, VRM 1.0 a +Z.
    pub front_yaw: f32,
}

// shortcut: mip por caja 2x2 en espacio sRGB, no lineal; mejorar si se nota en texturas oscuras.
fn mip_chain(img: image::RgbaImage, linear: bool) -> Image {
    let (width, height) = img.dimensions();
    let mut mips = vec![img.into_raw()];
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let src = mips.last().unwrap();
        let mut dst = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                let (x0, x1) = (x * 2, (x * 2 + 1).min(w - 1));
                let (y0, y1) = (y * 2, (y * 2 + 1).min(h - 1));
                for c in 0..4 {
                    let s = |xx: usize, yy: usize| src[(yy * w + xx) * 4 + c] as u32;
                    dst[(y * nw + x) * 4 + c] = ((s(x0, y0) + s(x1, y0) + s(x0, y1) + s(x1, y1) + 2) / 4) as u8;
                }
            }
        }
        mips.push(dst);
        w = nw;
        h = nh;
    }
    Image { width, height, mips, linear }
}

/// Nombre preset de VRM 1.0 -> el equivalente de VRM 0.x que usan el tracking y las animaciones.
fn preset0(p: &str) -> &str {
    match p {
        "aa" => "a",
        "ih" => "i",
        "ou" => "u",
        "ee" => "e",
        "oh" => "o",
        "happy" => "joy",
        "sad" => "sorrow",
        "relaxed" => "fun",
        "blinkLeft" => "blink_l",
        "blinkRight" => "blink_r",
        o => o,
    }
}

fn ovr(v: &serde_json::Value) -> Override {
    match v.as_str() {
        Some("block") => Override::Block,
        Some("blend") => Override::Blend,
        _ => Override::None,
    }
}

fn f4(v: &serde_json::Value, d: [f32; 4]) -> [f32; 4] {
    v.as_array().map_or(d, |a| [0, 1, 2, 3].map(|i| a.get(i).and_then(|x| x.as_f64()).map_or(d[i], |x| x as f32)))
}

// shortcut: el offset/escala de textureTransformBinds se suma al de la textura base, sin mezclar por separado cada eje.
fn expressions1(e: &serde_json::Value, mesh_of: impl Fn(usize) -> Option<usize>) -> Vec<Expression> {
    let mut out = Vec::new();
    for (group, is_preset) in [("preset", true), ("custom", false)] {
        for (name, x) in e[group].as_object().into_iter().flatten() {
            let binds = x["morphTargetBinds"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|b| Some((mesh_of(b["node"].as_u64()? as usize)?, b["index"].as_u64()? as usize, b["weight"].as_f64()? as f32)))
                .collect();
            let mut mat_binds: Vec<MatBind> = x["materialColorBinds"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|b| {
                    let kind = match b["type"].as_str()? {
                        "color" => Kind::Color,
                        "emissionColor" => Kind::Emission,
                        "shadeColor" => Kind::Shade,
                        "matcapColor" => Kind::Matcap,
                        "rimColor" => Kind::Rim,
                        "outlineColor" => Kind::Outline,
                        _ => return None,
                    };
                    Some(MatBind { material: b["material"].as_u64()? as usize, kind, target: f4(&b["targetValue"], [0.0; 4]) })
                })
                .collect();
            for b in x["textureTransformBinds"].as_array().into_iter().flatten() {
                let (o, sc) = (f4(&b["offset"], [0.0; 4]), f4(&b["scale"], [1.0, 1.0, 0.0, 0.0]));
                if let Some(material) = b["material"].as_u64() {
                    mat_binds.push(MatBind { material: material as usize, kind: Kind::Uv, target: [o[0], o[1], sc[0], sc[1]] });
                }
            }
            out.push(Expression {
                name: name.clone(),
                preset: if is_preset { preset0(name).to_string() } else { String::new() },
                binds,
                mat_binds,
                binary: x["isBinary"].as_bool().unwrap_or(false),
                override_blink: ovr(&x["overrideBlink"]),
                override_look: ovr(&x["overrideLookAt"]),
                override_mouth: ovr(&x["overrideMouth"]),
            });
        }
    }
    out
}

/// Material VRMC_materials_mtoon (VRM 1.0). El contorno viene en metros; Material lo guarda en cm.
fn mtoon1(mt: &serde_json::Value, g: &gltf::Gltf, m: gltf::Material, raw: &serde_json::Value, base: [f32; 4], image: Option<usize>) -> Material {
    let f = |k: &str, d: f32| mt[k].as_f64().map_or(d, |x| x as f32);
    let v3 = |k: &str, d: [f32; 3]| mt[k].as_array().filter(|a| a.len() >= 3).map_or(d, |a| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32));
    let img = |k: &str| mt[k]["index"].as_u64().and_then(|t| g.document.textures().nth(t as usize)).map(|t| t.source().index());
    let normal = m.normal_texture();
    let mut mat = Material::new(base);
    mat.name = raw["name"].as_str().unwrap_or("").to_string();
    mat.shade = v3("shadeColorFactor", [1.0; 3]);
    mat.image = image;
    mat.alpha_mode = match m.alpha_mode() {
        gltf::material::AlphaMode::Opaque => 0,
        gltf::material::AlphaMode::Mask => 1,
        gltf::material::AlphaMode::Blend => 2,
    };
    mat.cutoff = m.alpha_cutoff().unwrap_or(0.5);
    mat.double_sided = m.double_sided();
    mat.shade_image = img("shadeMultiplyTexture");
    mat.shift = f("shadingShiftFactor", 0.0);
    mat.toony = f("shadingToonyFactor", 0.9);
    mat.outline_width = f("outlineWidthFactor", 0.0) * 100.0;
    mat.outline_mode = match mt["outlineWidthMode"].as_str() {
        Some("worldCoordinates") => 1,
        Some("screenCoordinates") => 2,
        _ => 0,
    };
    mat.outline_color = v3("outlineColorFactor", [0.0; 3]);
    mat.emission = m.emissive_factor();
    mat.rim = v3("parametricRimColorFactor", [0.0; 3]);
    mat.rim_power = f("parametricRimFresnelPowerFactor", 5.0);
    mat.rim_lift = f("parametricRimLiftFactor", 0.0);
    mat.rim_image = img("rimMultiplyTexture");
    mat.rim_mix = f("rimLightingMixFactor", 1.0);
    mat.uv_mask_image = img("uvAnimationMaskTexture");
    mat.matcap_image = img("matcapTexture");
    mat.matcap = if mat.matcap_image.is_some() { v3("matcapFactor", [1.0; 3]) } else { [0.0; 3] };
    mat.normal_image = normal.as_ref().and_then(|n| g.document.textures().nth(n.texture().index())).map(|t| t.source().index());
    mat.normal_scale = normal.map_or(1.0, |n| n.scale());
    if let Some((uv, rot)) = texture_transform(raw) {
        (mat.uv, mat.uv_rot) = (uv, rot);
    }
    mat.uv_anim = [f("uvAnimationScrollXSpeedFactor", 0.0), f("uvAnimationScrollYSpeedFactor", 0.0), f("uvAnimationRotationSpeedFactor", 0.0)];
    mat
}

/// `max_tex`: lado maximo de las texturas (0 = sin tope); reduce VRAM y tiempo de subida.
pub fn load(path: &str, max_tex: u32) -> Model {
    let t = Instant::now();
    let data = std::fs::read(path).expect("no se pudo leer el VRM");
    println!("  leer archivo ({} MB): {:?}", data.len() / 1_000_000, t.elapsed());

    let t = Instant::now();
    let g = gltf::Gltf::from_slice_without_validation(&data).expect("glb invalido");
    let blob = g.blob.as_deref().unwrap_or(&[]);
    let json_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let ext: serde_json::Value = serde_json::from_slice(&data[20..20 + json_len]).unwrap();
    println!("  parsear JSON: {:?}", t.elapsed());

    // imagenes que son mapas de normales (glTF normalTexture y _BumpMap de MToon 0.x): se tratan como datos lineales
    let img_of = |tex: usize| g.document.textures().nth(tex).map(|t| t.source().index());
    let mut normal_imgs = std::collections::HashSet::new();
    for m in g.document.materials() {
        normal_imgs.extend(m.normal_texture().and_then(|n| img_of(n.texture().index())));
    }
    for m in ext["extensions"]["VRM"]["materialProperties"].as_array().into_iter().flatten() {
        normal_imgs.extend(m["textureProperties"]["_BumpMap"].as_u64().and_then(|t| img_of(t as usize)));
    }

    // texturas: todas en paralelo, con mipmaps
    let t = Instant::now();
    let docs: Vec<_> = g.document.images().collect();
    let images: Vec<Image> = docs
        .par_iter()
        .map(|im| {
            let gltf::image::Source::View { view, .. } = im.source() else { panic!("imagen externa no soportada") };
            let bytes = &blob[view.offset()..view.offset() + view.length()];
            let mut img = image::load_from_memory(bytes).expect("textura invalida").to_rgba8();
            let side = img.width().max(img.height());
            if max_tex > 0 && side > max_tex {
                let k = max_tex as f32 / side as f32;
                img = image::imageops::resize(&img, ((img.width() as f32 * k) as u32).max(1), ((img.height() as f32 * k) as u32).max(1), image::imageops::FilterType::Triangle);
            }
            mip_chain(img, normal_imgs.contains(&im.index()))
        })
        .collect();
    println!("  decodificar {} texturas + mipmaps: {:?}", images.len(), t.elapsed());

    // materiales (color de sombra de MToon si existe)
    let vrm_mats = ext["extensions"]["VRM"]["materialProperties"].as_array();
    let mats: Vec<Material> = g
        .document
        .materials()
        .enumerate()
        .map(|(i, m)| {
            let pbr = m.pbr_metallic_roughness();
            let base = pbr.base_color_factor();
            let prop = |kind: &str, k: &str| vrm_mats.and_then(|v| v.get(i)).map(|v| &v[kind][k]);
            let fl = |k: &str, d: f32| prop("floatProperties", k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
            let vec3 = |k: &str, d: [f32; 3]| {
                prop("vectorProperties", k)
                    .and_then(|x| x.as_array())
                    .filter(|a| a.len() >= 3)
                    .map(|a| [0, 1, 2].map(|k| a[k].as_f64().unwrap_or(0.5) as f32))
                    .unwrap_or(d)
            };
            let tex = |k: &str| prop("textureProperties", k).and_then(|x| x.as_u64()).and_then(|t| img_of(t as usize));
            let mt = &ext["materials"][i]["extensions"]["VRMC_materials_mtoon"];
            if mt.is_object() {
                return mtoon1(mt, &g, m, &ext["materials"][i], base, pbr.base_color_texture().map(|t| t.texture().source().index()));
            }
            let mut mat = Material::new(base);
            mat.name = ext["materials"][i]["name"].as_str().unwrap_or("").to_string();
            mat.shade = vec3("_ShadeColor", [base[0] * 0.6, base[1] * 0.6, base[2] * 0.6]);
            mat.shade_image = tex("_ShadeTexture");
            mat.shift = fl("_ShadeShift", 0.0);
            mat.toony = fl("_ShadeToony", 0.9);
            mat.outline_width = fl("_OutlineWidth", 0.0);
            mat.outline_mode = fl("_OutlineWidthMode", 0.0) as u32;
            mat.outline_color = vec3("_OutlineColor", [0.0; 3]);
            mat.emission = vec3("_EmissionColor", [0.0; 3]);
            mat.rim = vec3("_RimColor", [0.0; 3]);
            mat.rim_power = fl("_RimFresnelPower", 1.0);
            mat.rim_lift = fl("_RimLift", 0.0);
            mat.rim_image = tex("_RimTexture");
            mat.rim_mix = fl("_RimLightingMix", 0.0);
            mat.uv_mask_image = tex("_UvAnimMaskTexture");
            mat.matcap_image = tex("_SphereAdd");
            mat.matcap = if mat.matcap_image.is_some() { [1.0; 3] } else { [0.0; 3] };
            mat.image = pbr.base_color_texture().map(|t| t.texture().source().index());
            mat.alpha_mode = match m.alpha_mode() {
                gltf::material::AlphaMode::Opaque => 0,
                gltf::material::AlphaMode::Mask => 1,
                gltf::material::AlphaMode::Blend => 2,
            };
            mat.cutoff = m.alpha_cutoff().unwrap_or(0.5);
            mat.double_sided = m.double_sided();
            mat.normal_image = m.normal_texture().and_then(|n| img_of(n.texture().index())).or_else(|| tex("_BumpMap"));
            mat.normal_scale = m.normal_texture().map_or_else(|| fl("_BumpScale", 1.0), |n| n.scale());
            // _MainTex trae [offset x, y, escala x, y]; KHR_texture_transform, si existe, manda
            if let Some(a) = prop("vectorProperties", "_MainTex").and_then(|x| x.as_array()).filter(|a| a.len() >= 4) {
                mat.uv = [0, 1, 2, 3].map(|k| a[k].as_f64().unwrap_or(0.0) as f32);
            }
            if let Some((uv, rot)) = texture_transform(&ext["materials"][i]) {
                (mat.uv, mat.uv_rot) = (uv, rot);
            }
            mat.uv_anim = [fl("_UvAnimScrollX", 0.0), fl("_UvAnimScrollY", 0.0), fl("_UvAnimRotation", 0.0)];
            mat
        })
        .collect();

    // esqueleto
    let t = Instant::now();
    let nodes: Vec<_> = g.document.nodes().collect();
    let mut parent = vec![None; nodes.len()];
    for n in &nodes {
        for c in n.children() {
            parent[c.index()] = Some(n.index());
        }
    }
    let rig_nodes: Vec<RigNode> = nodes
        .iter()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            RigNode { parent: parent[n.index()], children: n.children().map(|c| c.index()).collect(), t: t.into(), r: glam::Quat::from_array(r), s: s.into() }
        })
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack: Vec<usize> = g
        .document
        .default_scene()
        .or_else(|| g.document.scenes().next())
        .expect("sin escena")
        .nodes()
        .map(|n| n.index())
        .collect();
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.extend(nodes[i].children().map(|c| c.index()));
    }
    let skins: Vec<(Vec<usize>, Vec<glam::Mat4>)> = g
        .document
        .skins()
        .map(|skin| {
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let ibms: Vec<glam::Mat4> = skin
                .reader(|_| Some(blob))
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| glam::Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![glam::Mat4::IDENTITY; joints.len()]);
            (joints, ibms)
        })
        .collect();
    let mut skin_base = Vec::new();
    let mut total = 0u32;
    for (j, _) in &skins {
        skin_base.push(total);
        total += j.len() as u32;
    }

    // humanoide y expresiones: VRM 0.x (extension VRM) o 1.0 (VRMC_vrm)
    let vrm = &ext["extensions"]["VRM"];
    let vrm1 = &ext["extensions"]["VRMC_vrm"];
    let mut human = std::collections::HashMap::new();
    let exprs: Vec<Expression>;
    if vrm1.is_object() {
        for (name, b) in vrm1["humanoid"]["humanBones"].as_object().into_iter().flatten() {
            if let Some(node) = b["node"].as_u64() {
                human.insert(name.clone(), node as usize);
            }
        }
        exprs = expressions1(&vrm1["expressions"], |node| nodes.get(node).and_then(|n| n.mesh()).map(|m| m.index()));
    } else {
        if let Some(bones) = vrm["humanoid"]["humanBones"].as_array() {
            for b in bones {
                if let (Some(name), Some(node)) = (b["bone"].as_str(), b["node"].as_u64()) {
                    human.insert(name.to_string(), node as usize);
                }
            }
        }
        exprs = vrm["blendShapeMaster"]["blendShapeGroups"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| Expression {
                        binary: e["isBinary"].as_bool().unwrap_or(false),
                        mat_binds: e["materialValues"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .flat_map(|b| {
                                let material = b["materialName"].as_str().and_then(|n| mats.iter().position(|m| m.name == n));
                                let t = f4(&b["targetValue"], [0.0; 4]);
                                let binds: Vec<(Kind, [f32; 4])> = match b["propertyName"].as_str() {
                                    Some("_Color") => vec![(Kind::Color, t)],
                                    Some("_EmissionColor") => vec![(Kind::Emission, t)],
                                    Some("_ShadeColor") => vec![(Kind::Shade, t)],
                                    Some("_RimColor") => vec![(Kind::Rim, t)],
                                    Some("_OutlineColor") => vec![(Kind::Outline, t)],
                                    Some("_MainTex_ST") => vec![(Kind::UvScale, t), (Kind::UvOffset, [t[2], t[3], 0.0, 0.0])], // convencion ST de Unity: xy escala, zw offset
                                    Some("_MainTex_ST_S") => vec![(Kind::UvScale, t)],
                                    Some("_MainTex_ST_T") => vec![(Kind::UvOffset, t)],
                                    _ => vec![],
                                };
                                binds.into_iter().filter_map(move |(kind, target)| Some(MatBind { material: material?, kind, target })).collect::<Vec<_>>()
                            })
                            .collect(),
                        name: e["name"].as_str().unwrap_or("").to_string(),
                        preset: e["presetName"].as_str().unwrap_or("").to_string(),
                        binds: e["binds"]
                            .as_array()
                            .map(|b| {
                                b.iter()
                                    .filter_map(|b| Some((b["mesh"].as_u64()? as usize, b["index"].as_u64()? as usize, b["weight"].as_f64()? as f32 / 100.0)))
                                    .collect()
                            })
                            .unwrap_or_default(),
                        ..Default::default()
                    })
                    .collect()
            })
            .unwrap_or_default();
    }

    let (mut verts, mut indices, mut prims) = (Vec::new(), Vec::<u32>::new(), Vec::new());
    let mut rigid = Vec::new();
    let mut mesh_prims = vec![Vec::new(); g.document.meshes().len()];
    let mut handles = Vec::new();
    for node in &nodes {
        let Some(mesh) = node.mesh() else { continue };
        let (base_joint, is_rigid) = match node.skin() {
            Some(s) => (skin_base[s.index()], false),
            None => {
                rigid.push(node.index());
                (total + rigid.len() as u32 - 1, true)
            }
        };
        for p in mesh.primitives() {
            let r = p.reader(|_| Some(blob));
            let Some(pos) = r.read_positions() else { continue };
            let pos: Vec<[f32; 3]> = pos.collect();
            let n = pos.len();
            let nor: Vec<[f32; 3]> = r.read_normals().map(|i| i.collect()).unwrap_or(vec![[0.0, 0.0, 1.0]; n]);
            let uv: Vec<[f32; 2]> = r.read_tex_coords(0).map(|i| i.into_f32().collect()).unwrap_or(vec![[0.0; 2]; n]);
            let tan: Vec<[f32; 4]> = r.read_tangents().map(|i| i.collect()).unwrap_or_default();
            let jo: Vec<[u16; 4]> = r.read_joints(0).map(|i| i.into_u16().collect()).unwrap_or_default();
            let we: Vec<[f32; 4]> = r.read_weights(0).map(|i| i.into_f32().collect()).unwrap_or_default();
            let base = verts.len() as u32;
            for k in 0..n {
                let (joints, weights) = if is_rigid || jo.is_empty() {
                    ([base_joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                } else {
                    (jo[k].map(|j| j as u32 + base_joint), we[k])
                };
                verts.push(Vertex { pos: pos[k], nor: nor[k], uv: uv[k], joints, weights, tan: tan.get(k).copied().unwrap_or([0.0; 4]) });
            }
            let first_index = indices.len() as u32;
            match r.read_indices() {
                Some(i) => indices.extend(i.into_u32().map(|i| i + base)),
                None => indices.extend(base..base + n as u32),
            }
            mesh_prims[mesh.index()].push(prims.len());
            prims.push(Prim {
                first_index,
                index_count: indices.len() as u32 - first_index,
                material: p.material().index().unwrap_or(0),
                mesh: mesh.index(),
                base,
                vcount: n as u32,
                targets: Vec::new(),
            });
            handles.push(p);
        }
    }
    let rig = Rig { nodes: rig_nodes, order, skins, rigid, human };
    println!("  ensamblar mallas y esqueleto ({} verts, {} prims): {:?}", verts.len(), prims.len(), t.elapsed());

    // morph targets: solo los vertices con delta no nulo, en paralelo por primitiva
    let t = Instant::now();
    prims.par_iter_mut().zip(handles.par_iter()).for_each(|(prim, h)| {
        let r = h.reader(|_| Some(blob));
        prim.targets = r
            .read_morph_targets()
            .map(|(pos, _, _)| {
                let mut sp = Sparse { idx: Vec::new(), d: Vec::new() };
                for (i, d) in pos.into_iter().flatten().enumerate() {
                    if d.iter().any(|c| c.abs() > 1e-6) {
                        sp.idx.push(i as u32);
                        sp.d.push(d);
                    }
                }
                sp
            })
            .collect();
    });
    let (nt, nd): (usize, usize) = prims.iter().fold((0, 0), |a, p| (a.0 + p.targets.len(), a.1 + p.targets.iter().map(|t| t.idx.len()).sum::<usize>()));
    println!("  morph targets dispersos ({} targets, {} MB): {:?}", nt, nd * 16 / 1_000_000, t.elapsed());

    let mut joint_mats = Vec::new();
    rig.joint_mats(&vec![glam::Quat::IDENTITY; rig.nodes.len()], &mut joint_mats);

    // caja envolvente con skinning CPU del reposo
    let (mut lo, mut hi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
    for v in &verts {
        let mut p = glam::Vec3::ZERO;
        for k in 0..4 {
            p += v.weights[k] * joint_mats[v.joints[k] as usize].transform_point3(glam::Vec3::from(v.pos));
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    // VRM 0.x mira a -Z y VRM 1.0 a +Z
    let front_yaw = if vrm1.is_object() || !vrm.is_object() { 0.0 } else { std::f32::consts::PI };
    let look = if vrm1.is_object() {
        let r = |k: &str| vrm1["lookAt"][k]["outputScale"].as_f64().map(|x| x as f32);
        let d = Look::default();
        Look {
            expr: vrm1["lookAt"]["type"].as_str() == Some("expression"),
            h: (r("rangeMapHorizontalInner").unwrap_or(d.h) + r("rangeMapHorizontalOuter").unwrap_or(d.h)) / 2.0,
            up: r("rangeMapVerticalUp").unwrap_or(d.up),
            down: r("rangeMapVerticalDown").unwrap_or(d.down),
        }
    } else {
        let r = |k: &str| vrm["firstPerson"][k]["yRange"].as_f64().map(|x| x as f32);
        let d = Look::default();
        Look {
            expr: vrm["firstPerson"]["lookAtTypeName"].as_str() == Some("BlendShape"),
            h: (r("lookAtHorizontalInner").unwrap_or(d.h) + r("lookAtHorizontalOuter").unwrap_or(d.h)) / 2.0,
            up: r("lookAtVerticalUp").unwrap_or(d.up),
            down: r("lookAtVerticalDown").unwrap_or(d.down),
        }
    };
    let springs = if vrm1.is_object() { crate::spring::Springs::new_vrm1(&rig, &ext["extensions"]["VRMC_springBone"]) } else { crate::spring::Springs::new(&rig, vrm) };
    Model { look, verts, indices, prims, mats, images, rig, exprs, springs, mesh_prims, joint_mats, bounds: (lo, hi), front_yaw }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expresiones_vrm1_a_nombres_0x() {
        let j: serde_json::Value = serde_json::from_str(
            r#"{"preset":{"aa":{"morphTargetBinds":[{"node":3,"index":2,"weight":1.0}]},"blinkLeft":{"morphTargetBinds":[]}},
                "custom":{"jawOpen":{"morphTargetBinds":[{"node":9,"index":0,"weight":0.5}]}}}"#,
        )
        .unwrap();
        let e = expressions1(&j, |n| (n == 3).then_some(7)); // el nodo 9 no tiene malla: se descarta el bind
        let by = |n: &str| e.iter().find(|x| x.name == n).unwrap();
        assert_eq!(by("aa").preset, "a");
        assert_eq!(by("aa").binds, vec![(7, 2, 1.0)]);
        assert_eq!(by("blinkLeft").preset, "blink_l");
        assert_eq!(by("jawOpen").preset, "");
        assert!(by("jawOpen").binds.is_empty());
    }

    #[test]
    fn binds_de_material_y_overrides_vrm1() {
        let j: serde_json::Value = serde_json::from_str(
            r#"{"preset":{"happy":{"isBinary":true,"overrideBlink":"block","overrideMouth":"blend",
                "materialColorBinds":[{"material":2,"type":"shadeColor","targetValue":[1,0,0,1]},{"material":2,"type":"raro","targetValue":[0,0,0,0]}],
                "textureTransformBinds":[{"material":1,"scale":[2,2],"offset":[0.5,0]}]}}}"#,
        )
        .unwrap();
        let e = &expressions1(&j, |_| None)[0];
        assert!(e.binary && e.override_blink == Override::Block && e.override_mouth == Override::Blend && e.override_look == Override::None);
        assert_eq!(e.mat_binds.len(), 2); // el tipo desconocido se descarta
        assert!(e.mat_binds[0].kind == Kind::Shade && e.mat_binds[0].material == 2);
        assert_eq!(e.mat_binds[1].target, [0.5, 0.0, 2.0, 2.0]);
    }
}
