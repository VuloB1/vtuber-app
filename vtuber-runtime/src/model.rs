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

pub struct Prim {
    pub first_index: u32,
    pub index_count: u32,
    pub material: usize,
}

pub struct Material {
    pub base: [f32; 4],
    pub shade: [f32; 3],
    pub image: Option<usize>,
    pub alpha_mode: u32, // 0 opaco, 1 mask, 2 blend
    pub cutoff: f32,
    pub double_sided: bool,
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

pub fn load(path: &str) -> Model {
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
            mip_chain(image::load_from_memory(bytes).expect("textura invalida").to_rgba8())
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
            let shade = vrm_mats
                .and_then(|v| v.get(i))
                .and_then(|v| v["vectorProperties"]["_ShadeColor"].as_array())
                .filter(|a| a.len() >= 3)
                .map(|a| [0, 1, 2].map(|k| a[k].as_f64().unwrap_or(0.5) as f32))
                .unwrap_or([base[0] * 0.6, base[1] * 0.6, base[2] * 0.6]);
            Material {
                base,
                shade,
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

    // matrices mundiales del reposo
    let t = Instant::now();
    let nodes: Vec<_> = g.document.nodes().collect();
    let mut world = vec![glam::Mat4::IDENTITY; nodes.len()];
    let mut stack: Vec<(usize, glam::Mat4)> = g
        .document
        .default_scene()
        .or_else(|| g.document.scenes().next())
        .expect("sin escena")
        .nodes()
        .map(|n| (n.index(), glam::Mat4::IDENTITY))
        .collect();
    while let Some((i, parent)) = stack.pop() {
        world[i] = parent * glam::Mat4::from_cols_array_2d(&nodes[i].transform().matrix());
        stack.extend(nodes[i].children().map(|c| (c.index(), world[i])));
    }

    // un unico arreglo de matrices de articulacion: skins primero, luego un slot por nodo sin skin
    let mut joint_mats = Vec::new();
    let mut skin_base = Vec::new();
    for skin in g.document.skins() {
        skin_base.push(joint_mats.len() as u32);
        let ibms: Vec<glam::Mat4> = skin
            .reader(|_| Some(blob))
            .read_inverse_bind_matrices()
            .map(|it| it.map(|m| glam::Mat4::from_cols_array_2d(&m)).collect())
            .unwrap_or_default();
        for (k, j) in skin.joints().enumerate() {
            joint_mats.push(world[j.index()] * ibms.get(k).copied().unwrap_or(glam::Mat4::IDENTITY));
        }
    }

    let (mut verts, mut indices, mut prims) = (Vec::new(), Vec::<u32>::new(), Vec::new());
    for node in &nodes {
        let Some(mesh) = node.mesh() else { continue };
        let (base_joint, rigid) = match node.skin() {
            Some(s) => (skin_base[s.index()], false),
            None => {
                joint_mats.push(world[node.index()]);
                (joint_mats.len() as u32 - 1, true)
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
                let (joints, weights) = if rigid || jo.is_empty() {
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
            prims.push(Prim {
                first_index,
                index_count: indices.len() as u32 - first_index,
                material: p.material().index().unwrap_or(0),
            });
        }
    }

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
    println!("  ensamblar mallas y esqueleto ({} verts, {} prims): {:?}", verts.len(), prims.len(), t.elapsed());
    let front_yaw = if ext["extensions"]["VRM"].is_object() { std::f32::consts::PI } else { 0.0 };
    Model { verts, indices, prims, mats, images, joint_mats, bounds: (lo, hi), front_yaw }
}
