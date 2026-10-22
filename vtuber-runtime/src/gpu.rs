// Renderizador: sube el Model a la GPU y lo dibuja con skinning y sombreado toon simple.
use crate::model::{MatDelta, Material, Model, Vertex};
use std::time::Instant;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct Globals { view_proj: mat4x4<f32>, light: vec4<f32>, eye: vec4<f32> };
// params: cutoff, modo alfa, tiene_textura, tiene_textura_sombra; toon: shift, toony, ancho contorno, modo contorno; rim: rgb, potencia; misc: rim_lift, tiene_normal, escala_normal
// uv0/uv1: transformacion afin de UV (uv1.w: tiene_mascara_anim); mc: factor matcap, tiene_matcap; anim: scroll x, y, giro, tiene_textura_rim; misc.w: rim_mix
struct Mat { base: vec4<f32>, shade: vec4<f32>, params: vec4<f32>, toon: vec4<f32>, ocol: vec4<f32>, emi: vec4<f32>, rim: vec4<f32>, misc: vec4<f32>, uv0: vec4<f32>, uv1: vec4<f32>, mc: vec4<f32>, anim: vec4<f32> };
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> joints: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> morph: array<vec4<f32>>; // delta de posicion por vertice global
@group(1) @binding(0) var<uniform> m: Mat;
@group(1) @binding(1) var tex: texture_2d<f32>;
@group(1) @binding(2) var samp: sampler;
@group(1) @binding(3) var shade_tex: texture_2d<f32>;
@group(1) @binding(4) var norm_tex: texture_2d<f32>;
@group(1) @binding(5) var matcap_tex: texture_2d<f32>;
@group(1) @binding(6) var rim_tex: texture_2d<f32>;
@group(1) @binding(7) var mask_tex: texture_2d<f32>;

struct VIn {
    @location(0) pos: vec3<f32>, @location(1) nor: vec3<f32>, @location(2) uv: vec2<f32>,
    @location(3) j: vec4<u32>, @location(4) w: vec4<f32>, @location(5) tan: vec4<f32>,
    @builtin(vertex_index) vi: u32,
};
struct VOut { @builtin(position) clip: vec4<f32>, @location(0) nor: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) wpos: vec3<f32>, @location(3) tan: vec4<f32> };

fn skinned(v: VIn, outline: bool) -> VOut {
    let skin = joints[v.j.x] * v.w.x + joints[v.j.y] * v.w.y + joints[v.j.z] * v.w.z + joints[v.j.w] * v.w.w;
    let n = normalize((skin * vec4<f32>(v.nor, 0.0)).xyz);
    var wp = (skin * vec4<f32>(v.pos + morph[v.vi].xyz, 1.0)).xyz;
    if (outline) {
        // shortcut: modo pantalla aproximado (ancho proporcional a la distancia), sin normales suavizadas en aristas duras.
        var k = m.toon.z * 0.01;
        if (m.toon.w > 1.5) { k = k * distance(wp, g.eye.xyz) * 0.3; }
        wp = wp + n * k;
    }
    var o: VOut;
    o.clip = g.view_proj * vec4<f32>(wp, 1.0);
    o.nor = n;
    o.uv = v.uv;
    o.wpos = wp;
    o.tan = vec4<f32>(normalize((skin * vec4<f32>(v.tan.xyz, 0.0)).xyz), v.tan.w);
    return o;
}
@vertex fn vs(v: VIn) -> VOut { return skinned(v, false); }
@vertex fn vs_outline(v: VIn) -> VOut { return skinned(v, true); }

// UV del material: transformacion de textura y luego animacion (scroll y giro)
fn tuv(uv: vec2<f32>) -> vec2<f32> {
    var p = vec2<f32>(dot(m.uv0.xy, uv) + m.uv0.z, dot(m.uv1.xy, uv) + m.uv1.z);
    var k = 1.0;
    if (m.uv1.w > 0.5) { k = textureSample(mask_tex, samp, p).b; }
    let t = g.light.w * k;
    p = p + m.anim.xy * t;
    if (m.anim.z != 0.0) {
        let a = m.anim.z * t * 6.2831853;
        let d = p - vec2<f32>(0.5);
        p = vec2<f32>(cos(a) * d.x - sin(a) * d.y, sin(a) * d.x + cos(a) * d.y) + vec2<f32>(0.5);
    }
    return p;
}

@fragment fn fs(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let uv = tuv(i.uv);
    var t = vec4<f32>(1.0);
    if (m.params.z > 0.5) { t = textureSample(tex, samp, uv); }
    var nm = vec3<f32>(0.5, 0.5, 1.0);
    if (m.misc.y > 0.5) { nm = textureSample(norm_tex, samp, uv).xyz; }
    var rim_c = m.rim.rgb;
    if (m.anim.w > 0.5) { rim_c = rim_c * textureSample(rim_tex, samp, uv).rgb; }
    let dpx = dpdx(i.wpos);
    let dpy = dpdy(i.wpos);
    let duvx = dpdx(uv);
    let duvy = dpdy(uv);
    let a = m.base.a * t.a;
    if (m.params.y > 0.5 && m.params.y < 1.5 && a < m.params.x) { discard; }
    let ng = normalize(i.nor);
    var n = ng;
    if (!front) { n = -n; }
    if (m.misc.y > 0.5) {
        // tangente del modelo si la trae; si no, por derivadas de pantalla (como el visor de referencia de glTF)
        var tg = vec3<f32>(0.0);
        var bt = vec3<f32>(0.0);
        var ok = false;
        if (i.tan.w != 0.0) {
            tg = normalize(i.tan.xyz - ng * dot(ng, i.tan.xyz));
            bt = cross(ng, tg) * i.tan.w;
            ok = true;
        } else {
            let det = duvx.x * duvy.y - duvy.x * duvx.y;
            if (abs(det) > 1e-20) {
                let t0 = (duvy.y * dpx - duvx.y * dpy) / det;
                tg = normalize(t0 - ng * dot(ng, t0));
                bt = cross(ng, tg);
                ok = true;
            }
        }
        if (ok) {
            if (!front) { tg = -tg; bt = -bt; }
            let tn = nm * 2.0 - 1.0;
            n = normalize(tg * (tn.x * m.misc.z) + bt * (tn.y * m.misc.z) + n * tn.z);
        }
    }
    // shortcut: terminador estilo MToon 1.0 (linearstep(-w, w, dot + shift)) aplicado a los parametros 0.x; el signo de shift y el ancho no estan contrastados con UniVRM.
    let w = max(1.0 - m.toon.y, 0.001);
    let lit = smoothstep(-w, w, dot(n, g.light.xyz) + m.toon.x);
    var shade = m.shade.rgb * t.rgb;
    if (m.params.w > 0.5) { shade = m.shade.rgb * textureSample(shade_tex, samp, uv).rgb; }
    var rgb = mix(shade, m.base.rgb * t.rgb, lit);
    let v = normalize(g.eye.xyz - i.wpos);
    let rmix = mix(1.0, lit, m.misc.w);
    rgb = rgb + pow(clamp(1.0 - dot(n, v) + m.misc.x, 0.0, 1.0), m.rim.w) * rim_c * rmix + m.emi.rgb;
    if (m.mc.w > 0.5) {
        // matcap como MToon: ejes horizontal y vertical respecto a la vista; v invertida porque la textura va de arriba abajo
        let wx = normalize(vec3<f32>(v.z, 0.0, -v.x));
        let wy = cross(v, wx);
        let muv = vec2<f32>(0.5) + 0.5 * vec2<f32>(dot(wx, n), -dot(wy, n));
        rgb = rgb + textureSample(matcap_tex, samp, muv).rgb * m.mc.rgb * rmix;
    }
    return vec4<f32>(rgb, select(1.0, a, m.params.y > 1.5));
}

@fragment fn fs_outline(i: VOut) -> @location(0) vec4<f32> {
    if (m.params.y > 0.5 && m.params.y < 1.5) {
        var t = vec4<f32>(1.0);
        if (m.params.z > 0.5) { t = textureSample(tex, samp, tuv(i.uv)); }
        if (m.base.a * t.a < m.params.x) { discard; }
    }
    return vec4<f32>(m.ocol.rgb, 1.0);
}
"#;

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub struct Renderer {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    globals: wgpu::Buffer,
    jbuf: wgpu::Buffer,
    morph: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    mat_bgs: Vec<wgpu::BindGroup>,
    mat_ubs: Vec<wgpu::Buffer>,
    // [opaco con cull, opaco sin cull, blend sin cull]
    pipes: [wgpu::RenderPipeline; 3],
    outline_pipe: wgpu::RenderPipeline,
    outlines: Vec<(u32, u32, usize)>, // first_index, count, material
    draws: Vec<(u32, u32, usize, usize)>, // first_index, count, material, pipeline
    center: glam::Vec3,
    height: f32,
    pub yaw: f32,
    pub time: f32, // segundos; anima las UV de los materiales
    pub zoom: f32,
    pub lift: f32, // desplazamiento vertical de la camara, en alturas del avatar
    pub pan: f32, // desplazamiento horizontal en pantalla, en mitades del ancho del lienzo
    pub rect: Option<[f32; 4]>, // zona de la ventana (x, y, ancho, alto en px) donde se dibuja la vista previa; None = toda
    pub bg: wgpu::Color, // fondo; alfa 0 = transparente
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, m: &Model) -> Self {
        let t = Instant::now();
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&m.verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&m.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let jbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&m.joint_mats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let morph = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (m.verts.len() as u64 * 16).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true, // arranca en ceros
        });
        morph.unmap();
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        println!("  buffers a GPU: {:?}", t.elapsed());

        let t = Instant::now();
        let white = upload_image(device, queue, 1, 1, &[vec![255; 4]], true);
        let textures: Vec<_> = m.images.iter().map(|i| upload_image(device, queue, i.width, i.height, &i.mips, !i.linear)).collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        println!("  texturas a GPU ({}): {:?}", textures.len(), t.elapsed());

        let t = Instant::now();
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                bgl(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl(1, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX),
                bgl(2, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX),
            ],
        });
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                bgl(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl(1, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
                bgl(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), wgpu::ShaderStages::FRAGMENT),
                bgl(3, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
                bgl(4, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
                bgl(5, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
                bgl(6, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
                bgl(7, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: morph.as_entire_binding() },
            ],
        });
        let mat_ubs: Vec<wgpu::Buffer> = m
            .mats
            .iter()
            .map(|mat| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&mat_uniform(mat, &MatDelta::default())),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
            })
            .collect();
        let mat_bgs = m
            .mats
            .iter()
            .zip(&mat_ubs)
            .map(|(mat, ub)| {
                let view = mat.image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                let shade_view = mat.shade_image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                let normal_view = mat.normal_image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                let matcap_view = mat.matcap_image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                let rim_view = mat.rim_image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                let mask_view = mat.uv_mask_image.map(|i| &textures[i]).unwrap_or(&white).create_view(&Default::default());
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &mat_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shade_view) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&normal_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&matcap_view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&rim_view) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&mask_view) },
                    ],
                })
            })
            .collect();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&frame_layout), Some(&mat_layout)],
            immediate_size: 0,
        });
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Uint32x4, 4 => Float32x4, 5 => Float32x4];
        let pipe = |cull: Option<wgpu::Face>, blend: bool, vs: &str, fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(!blend),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipes = [pipe(Some(wgpu::Face::Back), false, "vs", "fs"), pipe(None, false, "vs", "fs"), pipe(None, true, "vs", "fs")];
        let outline_pipe = pipe(Some(wgpu::Face::Front), false, "vs_outline", "fs_outline");
        println!("  shaders y pipelines: {:?}", t.elapsed());

        // opacos primero, luego blend (sin ordenar por profundidad)
        let mut draws: Vec<_> = m
            .prims
            .iter()
            .map(|p| {
                let mat = &m.mats[p.material];
                let pipe = if mat.alpha_mode == 2 { 2 } else if mat.double_sided { 1 } else { 0 };
                (p.first_index, p.index_count, p.material, pipe)
            })
            .collect();
        draws.sort_by_key(|d| d.3 == 2);
        let outlines = m
            .prims
            .iter()
            .filter(|p| {
                let mat = &m.mats[p.material];
                mat.outline_mode != 0 && mat.outline_width > 0.0 && mat.alpha_mode != 2
            })
            .map(|p| (p.first_index, p.index_count, p.material))
            .collect();

        let (lo, hi) = m.bounds;
        Self { vbuf, ibuf, globals, jbuf, morph, frame_bg, mat_bgs, mat_ubs, pipes, outline_pipe, outlines, draws, center: (lo + hi) / 2.0, height: hi.y - lo.y, yaw: 0.0, time: 0.0, zoom: 1.0, lift: 0.0, pan: 0.0, rect: None, bg: wgpu::Color { r: 0.1, g: 0.12, b: 0.15, a: 1.0 } }
    }

    /// Reescribe el uniforme de un material con los cambios que piden las expresiones.
    pub fn set_material(&self, queue: &wgpu::Queue, i: usize, mat: &Material, d: &MatDelta) {
        queue.write_buffer(&self.mat_ubs[i], 0, bytemuck::cast_slice(&mat_uniform(mat, d)));
    }

    pub fn set_joints(&self, queue: &wgpu::Queue, mats: &[glam::Mat4]) {
        queue.write_buffer(&self.jbuf, 0, bytemuck::cast_slice(mats));
    }

    /// Escribe los deltas de posicion de un rango de vertices globales.
    pub fn set_morph(&self, queue: &wgpu::Queue, first_vertex: u32, deltas: &[[f32; 4]]) {
        queue.write_buffer(&self.morph, first_vertex as u64 * 16, bytemuck::cast_slice(deltas));
    }

    pub fn render(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, depth: &wgpu::TextureView, aspect: f32) {
        self.render_with(queue, enc, color, depth, aspect, self.bg, self.rect);
    }

    // Los globals se escriben con queue.write_buffer: dos renders con distinto aspecto deben ir en submits separados.
    pub fn render_with(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, depth: &wgpu::TextureView, aspect: f32, bg: wgpu::Color, rect: Option<[f32; 4]>) {
        let fov = 30f32.to_radians();
        let dist = self.height * 0.55 / (fov / 2.0).tan() / self.zoom;
        let center = self.center + glam::Vec3::Y * self.lift * self.height;
        let eye = center + glam::Mat3::from_rotation_y(self.yaw) * glam::Vec3::new(0.0, 0.0, dist);
        let vp = glam::Mat4::from_translation(glam::Vec3::new(self.pan, 0.0, 0.0)) * glam::camera::rh::proj::directx::perspective(fov, aspect, 0.05, 50.0) * glam::camera::rh::view::look_at_mat4(eye, center, glam::Vec3::Y);
        let light = (glam::Mat3::from_rotation_y(self.yaw) * glam::Vec3::new(-0.4, 0.6, 0.7)).normalize();
        let mut u = [0f32; 24];
        u[..16].copy_from_slice(&vp.to_cols_array());
        u[16..19].copy_from_slice(&light.to_array());
        u[19] = self.time;
        u[20..23].copy_from_slice(&eye.to_array());
        queue.write_buffer(&self.globals, 0, bytemuck::cast_slice(&u));

        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(bg), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if let Some([x, y, w, h]) = rect {
            pass.set_viewport(x, y, w, h, 0.0, 1.0);
        }
        pass.set_bind_group(0, &self.frame_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        pass.set_pipeline(&self.outline_pipe);
        for &(first, count, mat) in &self.outlines {
            pass.set_bind_group(1, &self.mat_bgs[mat], &[]);
            pass.draw_indexed(first..first + count, 0, 0..1);
        }
        let mut cur = usize::MAX;
        for &(first, count, mat, p) in &self.draws {
            if p != cur {
                pass.set_pipeline(&self.pipes[p]);
                cur = p;
            }
            pass.set_bind_group(1, &self.mat_bgs[mat], &[]);
            pass.draw_indexed(first..first + count, 0, 0..1);
        }
    }
}

pub fn depth_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Uniforme de un material (12 vec4, mismo orden que `struct Mat` del shader) con los deltas de expresion sumados.
fn mat_uniform(mat: &Material, d: &MatDelta) -> [f32; 48] {
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let base = [0, 1, 2, 3].map(|k| mat.base[k] + d.color[k]);
    let (s, o, e, rm, mc) = (add(mat.shade, d.shade), add(mat.outline_color, d.outline), add(mat.emission, d.emission), add(mat.rim, d.rim), add(mat.matcap, d.matcap));
    let uv = [0, 1, 2, 3].map(|k| mat.uv[k] + d.uv[k]);
    let (c, sn) = (mat.uv_rot.cos(), mat.uv_rot.sin());
    let mut u = [0f32; 48];
    for (k, v) in [
        base,
        [s[0], s[1], s[2], 1.0],
        [mat.cutoff, mat.alpha_mode as f32, mat.image.is_some() as u32 as f32, mat.shade_image.is_some() as u32 as f32],
        [mat.shift, mat.toony, mat.outline_width, mat.outline_mode as f32],
        [o[0], o[1], o[2], 1.0],
        [e[0], e[1], e[2], 0.0],
        [rm[0], rm[1], rm[2], mat.rim_power],
        [mat.rim_lift, mat.normal_image.is_some() as u32 as f32, mat.normal_scale, mat.rim_mix],
        [c * uv[2], sn * uv[3], uv[0], 0.0], // u' = cos*sx*u + sin*sy*v + ox
        [-sn * uv[2], c * uv[3], uv[1], mat.uv_mask_image.is_some() as u32 as f32], // v' = -sin*sx*u + cos*sy*v + oy
        [mc[0], mc[1], mc[2], mat.matcap_image.is_some() as u32 as f32],
        [mat.uv_anim[0], mat.uv_anim[1], mat.uv_anim[2], mat.rim_image.is_some() as u32 as f32],
    ]
    .iter()
    .enumerate()
    {
        u[k * 4..k * 4 + 4].copy_from_slice(v);
    }
    u
}

fn bgl(binding: u32, ty: wgpu::BindingType, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn upload_image(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32, mips: &[Vec<u8>], srgb: bool) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in mips.iter().enumerate() {
        let (lw, lh) = ((w >> level).max(1), (h >> level).max(1));
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
            wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
        );
    }
    tex
}

/// Fondo para OBS: "transparent", "green"/"magenta"/"blue" (croma) o "#rrggbb" (sRGB; la superficie es sRGB, el clear va en lineal).
pub fn parse_bg(s: &str) -> Option<wgpu::Color> {
    let (r, g, b, a) = match s {
        "transparent" => (0, 0, 0, 0.0),
        "green" => (0, 255, 0, 1.0),
        "magenta" => (255, 0, 255, 1.0),
        "blue" => (0, 0, 255, 1.0),
        h => {
            let v = u32::from_str_radix(h.strip_prefix('#')?, 16).ok().filter(|_| h.len() == 7)?;
            ((v >> 16) as u8, (v >> 8) as u8, v as u8, 1.0)
        }
    };
    let lin = |c: u8| (c as f64 / 255.0).powf(2.2);
    Some(wgpu::Color { r: lin(r), g: lin(g), b: lin(b), a })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniforme_de_material_con_uv_y_delta() {
        let mut m = Material::new([1.0, 1.0, 1.0, 1.0]);
        m.uv = [0.5, 0.25, 2.0, 3.0]; // offset, escala
        m.rim = [0.1, 0.0, 0.0];
        let d = MatDelta { rim: [0.2, 0.0, 0.0], uv: [0.5, 0.0, 0.0, 0.0], ..Default::default() };
        let u = mat_uniform(&m, &d);
        assert_eq!(&u[32..35], &[2.0, 0.0, 1.0]); // u' = 2u + 1.0 (offset 0.5 + delta 0.5)
        assert_eq!(&u[36..39], &[0.0, 3.0, 0.25]); // v' = 3v + 0.25
        assert!((u[24] - 0.3).abs() < 1e-6); // rim base + delta
        m.rim_mix = 0.5;
        m.uv_mask_image = Some(0);
        let u = mat_uniform(&m, &d);
        assert_eq!((u[31], u[39]), (0.5, 1.0)); // rim_mix y flag de mascara
    }

    #[test]
    fn fondo() {
        assert_eq!(parse_bg("green").unwrap().g, 1.0);
        assert_eq!(parse_bg("transparent").unwrap().a, 0.0);
        assert!(parse_bg("#102030").is_some() && parse_bg("#12").is_none() && parse_bg("rojo").is_none());
    }
}
