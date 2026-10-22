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

pub struct Expression {
    pub name: String,
    pub preset: String,
    pub binds: Vec<(usize, usize, f32)>, // (malla, target, peso 0..1)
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
}

/// Imagen RGBA8 con su cadena de mipmaps (nivel 0 primero).
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub mips: Vec<Vec<u8>>,
}

pub struct Model {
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
fn mip_chain(img: image::RgbaImage) -> Image {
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
    Image { width, height, mips }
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
            mip_chain(img)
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
            let tex = |k: &str| prop("textureProperties", k).and_then(|x| x.as_u64()).and_then(|t| g.document.textures().nth(t as usize)).map(|t| t.source().index());
            Material {
                base,
                shade: vec3("_ShadeColor", [base[0] * 0.6, base[1] * 0.6, base[2] * 0.6]),
                shade_image: tex("_ShadeTexture"),
                shift: fl("_ShadeShift", 0.0),
                toony: fl("_ShadeToony", 0.9),
                outline_width: fl("_OutlineWidth", 0.0),
                outline_mode: fl("_OutlineWidthMode", 0.0) as u32,
                outline_color: vec3("_OutlineColor", [0.0; 3]),
                emission: vec3("_EmissionColor", [0.0; 3]),
                rim: vec3("_RimColor", [0.0; 3]),
                rim_power: fl("_RimFresnelPower", 1.0),
                rim_lift: fl("_RimLift", 0.0),
                image: pbr.base_color_texture().map(|t| t.texture().source().index()),
                alpha_mode: match m.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => 0,
                    gltf::material::AlphaMode::Mask => 1,
                    gltf::material::AlphaMode::Blend => 2,
                },
                cutoff: m.alpha_cutoff().unwrap_or(0.5),
                double_sided: m.double_sided(),
            }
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

    // humanoide y expresiones (VRM 0.x)
    let vrm = &ext["extensions"]["VRM"];
    let mut human = std::collections::HashMap::new();
    if let Some(bones) = vrm["humanoid"]["humanBones"].as_array() {
        for b in bones {
            if let (Some(name), Some(node)) = (b["bone"].as_str(), b["node"].as_u64()) {
                human.insert(name.to_string(), node as usize);
            }
        }
    }
    let exprs: Vec<Expression> = vrm["blendShapeMaster"]["blendShapeGroups"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|e| Expression {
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
                })
                .collect()
        })
        .unwrap_or_default();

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
            let jo: Vec<[u16; 4]> = r.read_joints(0).map(|i| i.into_u16().collect()).unwrap_or_default();
            let we: Vec<[f32; 4]> = r.read_weights(0).map(|i| i.into_f32().collect()).unwrap_or_default();
            let base = verts.len() as u32;
            for k in 0..n {
                let (joints, weights) = if is_rigid || jo.is_empty() {
                    ([base_joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                } else {
                    (jo[k].map(|j| j as u32 + base_joint), we[k])
                };
                verts.push(Vertex { pos: pos[k], nor: nor[k], uv: uv[k], joints, weights });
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
    let front_yaw = if vrm.is_object() { std::f32::consts::PI } else { 0.0 };
    let springs = crate::spring::Springs::new(&rig, vrm);
    Model { verts, indices, prims, mats, images, rig, exprs, springs, mesh_prims, joint_mats, bounds: (lo, hi), front_yaw }
}
