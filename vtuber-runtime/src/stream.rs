// Fuente de navegador para OBS: sirve el avatar por HTTP local (solo 127.0.0.1) como JPEG con el color
// arriba y el alfa abajo; stream.html los recompone con transparencia real. Sin clientes no se renderiza ni codifica nada.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::gpu::Renderer;

const PAGE: &str = include_str!("stream.html");

struct Hub {
    latest: Mutex<(u64, Option<Arc<Vec<u8>>>)>,
    cv: Condvar,
    clients: AtomicUsize,
}

struct Guard<'a>(&'a Hub);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.clients.fetch_sub(1, Ordering::Relaxed);
    }
}

fn handle(mut s: TcpStream, hub: &Hub) -> std::io::Result<()> {
    let mut req = [0u8; 1024];
    let n = s.read(&mut req)?;
    let line = String::from_utf8_lossy(&req[..n]);
    let path = line.split_whitespace().nth(1).unwrap_or("/");
    if path != "/frames" {
        let (code, body) = if path == "/" { ("200 OK", PAGE) } else { ("404 Not Found", "") };
        return write!(s, "HTTP/1.1 {code}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    }
    hub.clients.fetch_add(1, Ordering::Relaxed);
    let _g = Guard(hub);
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=f\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
    let mut seen = 0;
    loop {
        let jpg = {
            let mut l = hub.latest.lock().unwrap();
            while l.0 == seen {
                l = hub.cv.wait(l).unwrap();
            }
            seen = l.0;
            l.1.clone().unwrap()
        };
        write!(s, "--f\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpg.len())?;
        s.write_all(&jpg)?;
        s.write_all(b"\r\n")?;
    }
}

/// Lado GPU: render fuera de pantalla con fondo transparente, lectura a CPU y envio al hilo que codifica.
pub struct Out {
    hub: Arc<Hub>,
    format: wgpu::TextureFormat,
    tex: wgpu::Texture, // donde se dibuja, a w x h
    depth: wgpu::TextureView,
    up: Upscaler,
    up_out: Option<(wgpu::Texture, wgpu::BindGroup)>, // salida a tamaño base cuando se reescala; el bind group lee `tex`
    upscale: bool,
    dirty: bool, // hay que reasignar texturas (cambio de escala o de reescalado)
    buf: wgpu::Buffer,
    base: (u32, u32),
    w: u32,
    h: u32,
    ow: u32, // tamaño de lo que se lee y se envia
    oh: u32,
    pitch: u32,
    every: Duration,
    last: Instant,
    tx: mpsc::SyncSender<(Vec<u8>, u32, u32)>,
    spout: Option<crate::spout::Sender>,
    // resolucion dinamica: `scale` sobre `base`, guiada por lo que tarda la GPU en devolver cada captura
    scale: f32,
    budget_ms: f32,
    ema_ms: f32,
    adjusted: Instant,
}

/// Siguiente escala segun el tiempo medio de captura: baja rapido si se pasa del presupuesto y sube despacio si sobra holgura.
fn next_scale(scale: f32, ema_ms: f32, budget_ms: f32) -> f32 {
    if budget_ms <= 0.0 {
        scale
    } else if ema_ms > budget_ms {
        (scale * 0.85).max(MIN_SCALE)
    } else if ema_ms < budget_ms * 0.4 {
        (scale * 1.1).min(1.0)
    } else {
        scale
    }
}

const MIN_SCALE: f32 = 0.5;

fn target(device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Reescalado bicubico (Catmull-Rom de 9 muestras) de la imagen dibujada a menor resolucion hasta el tamaño base.
const UPSCALE: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: VOut;
    o.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src));
    let pos = i.uv * dims;
    let c = floor(pos - 0.5) + 0.5;
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (c - 1.0) / dims;
    let t3 = (c + 2.0) / dims;
    let t12 = (c + w2 / w12) / dims;
    var r = textureSampleLevel(src, samp, vec2<f32>(t0.x, t0.y), 0.0) * (w0.x * w0.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t12.x, t0.y), 0.0) * (w12.x * w0.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t3.x, t0.y), 0.0) * (w3.x * w0.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t0.x, t12.y), 0.0) * (w0.x * w12.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t12.x, t12.y), 0.0) * (w12.x * w12.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t3.x, t12.y), 0.0) * (w3.x * w12.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t0.x, t3.y), 0.0) * (w0.x * w3.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t12.x, t3.y), 0.0) * (w12.x * w3.y);
    r += textureSampleLevel(src, samp, vec2<f32>(t3.x, t3.y), 0.0) * (w3.x * w3.y);
    let a = clamp(r.a, 0.0, 1.0);
    return vec4<f32>(clamp(r.rgb, vec3<f32>(0.0), vec3<f32>(a)), a); // color premultiplicado: nunca por encima del alfa
}
"#;

struct Upscaler {
    pipe: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl Upscaler {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(UPSCALE.into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Self { pipe, layout, sampler }
    }

    fn bind(&self, device: &wgpu::Device, src: &wgpu::Texture) -> wgpu::BindGroup {
        let view = src.create_view(&Default::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) }],
        })
    }
}

impl Out {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, (w, h): (u32, u32), fps: f64, budget_ms: f32, port: Option<u16>, spout: Option<&str>) -> std::io::Result<Self> {
        let listener = port.map(|p| TcpListener::bind(("127.0.0.1", p))).transpose()?;
        let hub = Arc::new(Hub { latest: Mutex::new((0, None)), cv: Condvar::new(), clients: AtomicUsize::new(0) });
        let h2 = hub.clone();
        if let Some(listener) = listener {
            std::thread::spawn(move || {
                for conn in listener.incoming().flatten() {
                    let hub = h2.clone();
                    std::thread::spawn(move || {
                        let _ = handle(conn, &hub);
                    });
                }
            });
        }
        let bgra = matches!(format, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm);
        let spout = spout.and_then(|n| {
            let s = crate::spout::Sender::new(n, !bgra);
            println!("{}", if s.is_some() { format!("emisor Spout '{n}' activo") } else { "no se pudo abrir el emisor Spout".into() });
            s
        });
        let (tx, rx) = mpsc::sync_channel::<(Vec<u8>, u32, u32)>(1);
        let h3 = hub.clone();
        std::thread::spawn(move || {
            for (raw, w, h) in rx {
                let jpg = Arc::new(encode(&raw, w, h, bgra));
                let mut l = h3.latest.lock().unwrap();
                *l = (l.0 + 1, Some(jpg));
                drop(l);
                h3.cv.notify_all();
            }
        });
        let mut o = Self {
            hub,
            format,
            tex: target(device, format, w, h),
            depth: crate::gpu::depth_view(device, w, h),
            up: Upscaler::new(device, format),
            up_out: None,
            upscale: false,
            dirty: false,
            buf: device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false }),
            base: (w, h),
            w,
            h,
            ow: w,
            oh: h,
            pitch: 0,
            every: Duration::from_secs_f64(1.0 / fps),
            last: Instant::now(),
            tx,
            spout,
            scale: 1.0,
            budget_ms,
            ema_ms: 0.0,
            adjusted: Instant::now(),
        };
        o.realloc(device);
        Ok(o)
    }

    /// Reasigna texturas y buffer de lectura para la escala y el modo de reescalado actuales.
    fn realloc(&mut self, device: &wgpu::Device) {
        self.dirty = false;
        self.w = ((self.base.0 as f32 * self.scale) as u32).max(64) & !1;
        self.h = ((self.base.1 as f32 * self.scale) as u32).max(64) & !1;
        self.tex = target(device, self.format, self.w, self.h);
        self.depth = crate::gpu::depth_view(device, self.w, self.h);
        // con reescalado el tamaño enviado es siempre el base; sin el, el de la imagen dibujada
        self.up_out = (self.upscale && (self.w, self.h) != self.base).then(|| {
            let t = target(device, self.format, self.base.0, self.base.1);
            let bg = self.up.bind(device, &self.tex);
            (t, bg)
        });
        (self.ow, self.oh) = if self.up_out.is_some() { self.base } else { (self.w, self.h) };
        self.pitch = (self.ow * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        self.buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (self.pitch * self.oh) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    }

    /// Cambia el tamaño base del lienzo (OBS recibe el nuevo tamaño en el siguiente frame).
    pub fn set_base(&mut self, size: (u32, u32)) {
        if size != self.base {
            self.base = size;
            self.dirty = true;
        }
    }

    pub fn set_upscale(&mut self, on: bool) {
        if on != self.upscale {
            self.upscale = on;
            self.dirty = true;
        }
    }

    /// Hay alguien mirando y toca un frame nuevo.
    pub fn wanted(&self) -> bool {
        self.active() && self.last.elapsed() >= self.every
    }

    // shortcut: espera a la GPU en cada captura (poll bloqueante); si molesta con un juego, pasar a doble buffer y leer el frame anterior.
    pub fn capture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, r: &Renderer) {
        if self.dirty {
            self.realloc(device);
        }
        let t0 = Instant::now();
        self.last = t0;
        let mut enc = device.create_command_encoder(&Default::default());
        let clear = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
        r.render_with(queue, &mut enc, &self.tex.create_view(&Default::default()), &self.depth, self.w as f32 / self.h as f32, clear, None);
        let out_tex = match &self.up_out {
            Some((t, bg)) => {
                let view = t.create_view(&Default::default());
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store } })],
                    ..Default::default()
                });
                pass.set_pipeline(&self.up.pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
                drop(pass);
                t
            }
            None => &self.tex,
        };
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &self.buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.pitch), rows_per_image: Some(self.oh) } },
            wgpu::Extent3d { width: self.ow, height: self.oh, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        self.buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mut raw = Vec::with_capacity((self.ow * self.oh * 4) as usize);
        {
            let data = self.buf.slice(..).get_mapped_range().unwrap();
            for row in data.chunks(self.pitch as usize) {
                raw.extend_from_slice(&row[..(self.ow * 4) as usize]);
            }
        }
        self.buf.unmap();
        if let Some(sp) = self.spout.as_mut() {
            sp.send(&raw, self.ow, self.oh);
        }
        if self.hub.clients.load(Ordering::Relaxed) > 0 {
            let _ = self.tx.try_send((raw, self.ow, self.oh)); // si el codificador va atrasado se descarta el frame
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.ema_ms = if self.ema_ms == 0.0 { ms } else { 0.8 * self.ema_ms + 0.2 * ms };
        if self.adjusted.elapsed() >= Duration::from_secs(2) {
            self.adjusted = Instant::now();
            let s = next_scale(self.scale, self.ema_ms, self.budget_ms);
            if s != self.scale {
                self.scale = s;
                self.realloc(device);
                println!("resolucion de dibujo: {}x{}, salida {}x{} (escala {:.2}, captura {:.1} ms)", self.w, self.h, self.ow, self.oh, s, self.ema_ms);
            }
        }
    }

    pub fn set_budget(&mut self, ms: f32) {
        self.budget_ms = ms;
    }

    /// Resumen para el panel de ajustes.
    pub fn status(&self) -> String {
        let mut v = Vec::new();
        if self.spout.is_some() {
            v.push("Spout".to_string());
        }
        let c = self.hub.clients.load(Ordering::Relaxed);
        if c > 0 {
            v.push(format!("navegador x{c}"));
        }
        format!("{} {}x{} (dibujo {}x{}, escala {:.2}, captura {:.1} ms)", if v.is_empty() { "en espera".into() } else { v.join(" + ") }, self.ow, self.oh, self.w, self.h, self.scale, self.ema_ms)
    }

    pub fn active(&self) -> bool {
        self.spout.is_some() || self.hub.clients.load(Ordering::Relaxed) > 0
    }
}

/// RGBA(o BGRA) -> JPEG de w x 2h: color arriba, alfa en gris abajo.
fn encode(raw: &[u8], w: u32, h: u32, bgra: bool) -> Vec<u8> {
    let n = (w * h) as usize;
    let mut rgb = vec![0u8; n * 6];
    for (i, p) in raw.chunks_exact(4).enumerate() {
        let (r, b) = if bgra { (p[2], p[0]) } else { (p[0], p[2]) };
        rgb[i * 3..i * 3 + 3].copy_from_slice(&[r, p[1], b]);
        rgb[(n + i) * 3..(n + i) * 3 + 3].copy_from_slice(&[p[3]; 3]);
    }
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 88).encode(&rgb, w as u16, (h * 2) as u16, jpeg_encoder::ColorType::Rgb).unwrap();
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn escala_dinamica() {
        use super::next_scale as n;
        assert_eq!(n(1.0, 9.0, 6.0), 0.85); // pasado de presupuesto: baja
        assert_eq!(n(0.5, 50.0, 6.0), 0.5); // nunca por debajo del minimo
        assert!(n(0.5, 1.0, 6.0) > 0.5 && n(1.0, 1.0, 6.0) == 1.0); // holgura: sube hasta 1
        assert_eq!(n(0.8, 4.0, 6.0), 0.8); // zona intermedia: estable
        assert_eq!(n(1.0, 99.0, 0.0), 1.0); // 0 desactiva
    }

    #[test]
    fn apila_color_y_alfa() {
        let raw = [10, 20, 30, 255, 10, 20, 30, 0]; // 2x1: opaco y transparente, RGBA
        let jpg = super::encode(&raw, 2, 1, false);
        let im = image::load_from_memory(&jpg).unwrap().to_rgb8();
        assert_eq!(im.dimensions(), (2, 2));
        assert!(im.get_pixel(0, 1)[0] > 200 && im.get_pixel(1, 1)[0] < 60, "alfa abajo");
    }
}

#[cfg(test)]
mod bench {
    #[test]
    #[ignore]
    fn tiempo_de_codificar() {
        let raw: Vec<u8> = (0..720 * 960 * 4).map(|i| (i * 7 % 251) as u8).collect();
        let t = std::time::Instant::now();
        for _ in 0..10 {
            super::encode(&raw, 720, 960, true);
        }
        println!("encode: {:?} por frame", t.elapsed() / 10);
    }
}
