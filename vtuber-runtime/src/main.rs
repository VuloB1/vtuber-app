// Uso: vtuber-runtime [--list] [--gpu <texto>] [--fps N] [--vrm ruta] [--shot out.png] [--yaw grados] [--bench-load ruta] [--bg transparent|green|magenta|blue|#rrggbb] [--stream puerto] [--spout nombre] [--stream-size WxH] [--stream-fps N] [--budget ms] [--max-tex px] [--normal-priority] [--upscale] [--webcam]
mod anim;
mod gpu;
mod model;
mod spout;
mod spring;
mod stream;
mod tracking;
mod ui;
mod vrm;
mod webcam;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::{
    application::ApplicationHandler,
    event::{ElementState, KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth: wgpu::TextureView,
    renderer: gpu::Renderer,
    anim: anim::Animator,
    stream: Option<stream::Out>,
    ui: ui::Ui,
    ui_format: wgpu::TextureFormat,
    hidden: bool, // ocluida o minimizada: no se dibuja la ventana, pero las salidas Spout/stream siguen
}

struct App {
    stream_cfg: Option<(Option<u16>, Option<String>, (u32, u32), f64)>,
    budget_ms: f32,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    model: model::Model,
    yaw: f32,
    bg: Option<wgpu::Color>,
    start: Instant,
    track: Option<tracking::Shared>,
    connected: bool,
    frame_time: Duration,
    settings: ui::Settings,
    saved: ui::Settings, // ultimo estado escrito a disco
    last_save: Instant,
    webcam: webcam::Webcam,
    webcam_note: Option<String>,
    webcam_launched: bool,
    udp_port: u16,
    gpu_name: String,
    avatar: String, // nombre del archivo, clave de los ajustes de material
    orig_mats: Vec<ui::MatInfo>,
    applied: std::collections::BTreeMap<usize, ui::MatOv>,
    fps_now: f32,
    gfx: Option<Gfx>,
    next_frame: Instant,
    stat_start: Instant,
    frames: u32,
    busy: Duration,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        let window = Arc::new(el.create_window(Window::default_attributes().with_title("vtuber-runtime").with_inner_size(winit::dpi::LogicalSize::new(1280, 720)).with_transparent(self.bg.is_some_and(|c| c.a == 0.0))).unwrap());
        let surface = self.instance.create_surface(window.clone()).unwrap();
        let (device, queue) = pollster::block_on(self.adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let size = window.inner_size();
        let mut config = surface.get_default_config(&self.adapter, size.width.max(1), size.height.max(1)).unwrap();
        config.present_mode = wgpu::PresentMode::Fifo;
        let mut renderer_bg = self.bg;
        if self.bg.is_some_and(|c| c.a == 0.0) {
            let modes = surface.get_capabilities(&self.adapter).alpha_modes;
            println!("modos de alfa de la ventana: {modes:?}");
            if modes.contains(&wgpu::CompositeAlphaMode::PreMultiplied) {
                config.alpha_mode = wgpu::CompositeAlphaMode::PreMultiplied;
            } else {
                println!("la ventana no admite transparencia en este driver: uso fondo verde para croma en OBS");
                renderer_bg = gpu::parse_bg("green");
            }
        }
        let ui_format = config.format.remove_srgb_suffix();
        if ui_format != config.format {
            config.view_formats.push(ui_format);
        }
        surface.configure(&device, &config);
        println!("subida a GPU:");
        let t = Instant::now();
        let mut renderer = gpu::Renderer::new(&device, &queue, config.format, &self.model);
        renderer.yaw = self.yaw;
        if let Some(c) = renderer_bg {
            renderer.bg = c;
        }
        let depth = gpu::depth_view(&device, config.width, config.height);
        println!("  total subida: {:?}", t.elapsed());
        let anim = anim::Animator::new(&self.model);
        let stream = self.stream_cfg.as_ref().and_then(|(port, spout, size, fps)| match stream::Out::new(&device, config.format, *size, *fps, self.budget_ms, *port, spout.as_deref()) {
            Ok(o) => {
                if let Some(p) = port {
                    println!("fuente de navegador para OBS: http://127.0.0.1:{p}/ ({}x{} a {fps} fps, solo trabaja con alguien conectado)", size.0, size.1);
                }
                Some(o)
            }
            Err(e) => {
                println!("no se pudo abrir el puerto del stream: {e}");
                None
            }
        });
        let ui = ui::Ui::new(&window, &device, ui_format);
        self.gfx = Some(Gfx { window, surface, device, queue, config, depth, renderer, anim, stream, ui, ui_format, hidden: false });
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        let Some(g) = self.gfx.as_mut() else { return };
        if g.ui.event(&g.window, &ev) {
            return;
        }
        match ev {
            WindowEvent::CloseRequested => {
                self.settings.save();
                el.exit()
            }
            WindowEvent::KeyboardInput { event: KeyEvent { physical_key: PhysicalKey::Code(k), state: ElementState::Pressed, .. }, .. } => match k {
                KeyCode::ArrowLeft => self.settings.yaw_deg -= 5.0,
                KeyCode::ArrowRight => self.settings.yaw_deg += 5.0,
                KeyCode::F1 => g.ui.visible = !g.ui.visible,
                _ => {}
            },
            WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
                g.config.width = s.width;
                g.config.height = s.height;
                g.surface.configure(&g.device, &g.config);
                g.depth = gpu::depth_view(&g.device, s.width, s.height);
            }
            WindowEvent::Occluded(o) => g.hidden = o,
            WindowEvent::RedrawRequested => {
                let t0 = Instant::now();
                let frame = match g.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    _ => {
                        g.surface.configure(&g.device, &g.config);
                        return;
                    }
                };
                let view = frame.texture.create_view(&Default::default());
                let mut enc = g.device.create_command_encoder(&Default::default());
                let status = ui::Status { tracking: self.connected, fps: self.fps_now, output: g.stream.as_ref().map(|o| o.status()), gpu: self.gpu_name.clone(), note: self.webcam_note.clone(), avatar: self.avatar.clone(), mats: std::mem::take(&mut self.orig_mats) };
                let canvas = g.ui.layout(&g.window, &mut self.settings, &status, [g.config.width, g.config.height]);
                g.renderer.rect = Some(canvas);
                g.renderer.render(&g.queue, &mut enc, &view, &g.depth, canvas[2] / canvas[3]);
                let ui_view = frame.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(g.ui_format), ..Default::default() });
                g.ui.paint(&g.device, &g.queue, &mut enc, &ui_view, [g.config.width, g.config.height]);
                self.orig_mats = status.mats;
                g.queue.submit([enc.finish()]);
                g.window.pre_present_notify();
                g.queue.present(frame);
                self.busy += t0.elapsed();
            }
            _ => {}
        }
    }

    // Limitador: duerme hasta el siguiente frame en vez de girar en bucle.
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        if now >= self.next_frame {
            let idle = self.tick();
            // sin ventana visible ni nadie leyendo las salidas basta con mantener vivo el tracking
            self.next_frame = (self.next_frame + if idle { Duration::from_millis(100) } else { self.frame_time }).max(now);
        }
        el.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

impl App {
    /// Anima y reparte el frame: ventana (si se ve) y salidas Spout/stream. Devuelve true si nadie lo necesita.
    fn tick(&mut self) -> bool {
        let Some(g) = self.gfx.as_mut() else { return false };
        let t0 = Instant::now();
        // rastreador de webcam: se lanza o detiene segun la casilla, y la casilla se apaga si no pudo arrancar o se cerro solo
        let alive = self.webcam.running();
        if self.settings.webcam && !alive {
            if self.webcam_launched {
                self.webcam_note = Some("el rastreador se cerró (¿la cámara está en uso?)".into());
                self.settings.webcam = false;
                self.webcam_launched = false;
            } else {
                match self.webcam.start(self.udp_port) {
                    Ok(()) => {
                        self.webcam_launched = true;
                        self.webcam_note = None;
                    }
                    Err(e) => {
                        self.webcam_note = Some(e);
                        self.settings.webcam = false;
                    }
                }
            }
        } else if !self.settings.webcam && alive {
            self.webcam.stop();
            self.webcam_launched = false;
        }
        if self.last_save.elapsed() > Duration::from_secs(2) {
            self.last_save = Instant::now();
            if self.settings != self.saved {
                self.settings.save();
                self.saved = self.settings.clone();
            }
        }
        // ajustes de material editados en el panel: se aplican al modelo y se reescribe su uniforme
        let want = self.settings.overrides.get(&self.avatar).cloned().unwrap_or_default();
        if want != self.applied {
            let touched: Vec<usize> = want.keys().chain(self.applied.keys()).copied().collect();
            for i in touched {
                let (m, o) = (&mut self.model.mats[i], want.get(&i).copied().unwrap_or(self.orig_mats[i].ov));
                (m.shade, m.shift, m.toony) = (o.shade, o.shift, o.toony);
                g.anim.invalidate_material(i);
            }
            self.applied = want;
        }
        let st = &self.settings;
        self.frame_time = Duration::from_secs_f32(1.0 / st.fps.max(1.0));
        g.renderer.yaw = self.yaw + st.yaw_deg.to_radians();
        g.renderer.time = self.start.elapsed().as_secs_f32();
        (g.renderer.zoom, g.renderer.lift, g.renderer.pan) = (st.zoom, st.lift, st.pan);
        if let Some(o) = g.stream.as_mut() {
            o.set_budget(st.budget_ms);
            o.set_upscale(st.upscale);
            o.set_base((st.out_w & !1, st.out_h & !1));
        }
        let time = self.start.elapsed().as_secs_f32();
        g.anim.idle(&self.model, time);
        let fresh = self
            .track
            .as_ref()
            .and_then(|s| s.lock().unwrap().clone())
            .filter(|(at, _)| at.elapsed() < Duration::from_millis(500))
            .map(|(_, f)| f);
        if fresh.is_some() != self.connected {
            self.connected = fresh.is_some();
            println!("{}", if self.connected { "tracking conectado" } else { "tracking perdido, animacion de prueba" });
        }
        match fresh {
            Some(f) => g.anim.apply_tracking(&self.model, &f),
            None => g.anim.demo_face(&self.model, time),
        }
        g.anim.apply(&self.model, &g.renderer, &g.queue);
        let visible = !g.hidden && !g.window.is_minimized().unwrap_or(false);
        if visible {
            g.window.request_redraw();
        }
        let sinks = g.stream.as_ref().is_some_and(|o| o.active());
        if let Some(o) = g.stream.as_mut().filter(|o| o.wanted()) {
            o.capture(&g.device, &g.queue, &g.renderer);
        }
        self.busy += t0.elapsed();
        self.frames += 1;
        if self.stat_start.elapsed() >= Duration::from_secs(2) {
            let s = self.stat_start.elapsed().as_secs_f64();
            self.fps_now = (self.frames as f64 / s) as f32;
            println!("{:.1} fps | {:.2} ms/frame en CPU+present{}", self.frames as f64 / s, self.busy.as_secs_f64() * 1000.0 / self.frames as f64, if visible { "" } else { " (ventana oculta)" });
            self.stat_start = Instant::now();
            self.frames = 0;
            self.busy = Duration::ZERO;
        }
        !visible && !sinks
    }
}

/// Dibuja un frame fuera de pantalla y lo guarda como PNG (verificacion visual y futuras pruebas de imagen).
fn shot(adapter: &wgpu::Adapter, model: &model::Model, yaw: f32, bg: Option<wgpu::Color>, time: f32, packet: Option<String>, out: &str) {
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let (w, h) = (768u32, 1024u32);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    println!("subida a GPU:");
    let t = Instant::now();
    let mut renderer = gpu::Renderer::new(&device, &queue, format, model);
    renderer.yaw = yaw;
    renderer.time = time;
    if let Some(c) = bg {
        renderer.bg = c;
    }
    println!("  total subida: {:?}", t.elapsed());

    let mut anim = anim::Animator::new(model);
    anim.idle(model, time);
    match packet {
        Some(p) => {
            let f = tracking::parse(&p);
            for _ in 0..20 {
                anim.apply_tracking(model, &f); // converge el suavizado
            }
        }
        None => anim.demo_face(model, time),
    }
    // deja que el pelo y la cola reaccionen a un par de segundos de balanceo de cabeza
    for k in 0..120 {
        anim.idle(model, time + k as f32 / 60.0);
        anim.demo_face(model, time + k as f32 / 60.0);
        anim.simulate(model, 1.0 / 60.0);
    }
    let t1 = Instant::now();
    anim.apply(model, &renderer, &queue);
    println!("  aplicar pose y expresiones: {:?}", t1.elapsed());
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = gpu::depth_view(&device, w, h);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (w * h * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let t = Instant::now();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render(&queue, &mut enc, &color.create_view(&Default::default()), &depth, w as f32 / h as f32);
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    println!("  primer frame (incluye compilar en el driver): {:?}", t.elapsed());
    let data = buf.slice(..).get_mapped_range().unwrap();
    image::save_buffer(out, &data, w, h, image::ColorType::Rgba8).unwrap();
    println!("guardado {out}");
}

// Baja la prioridad de CPU y de planificacion de GPU del proceso para ceder ante el juego.
fn lower_priority() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetPriorityClass(h: isize, class: u32) -> i32;
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn D3DKMTSetProcessSchedulingPriorityClass(h: isize, class: i32) -> i32;
    }
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
    const D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL: i32 = 1;
    unsafe {
        let me = GetCurrentProcess();
        let cpu = SetPriorityClass(me, BELOW_NORMAL_PRIORITY_CLASS) != 0;
        let gpu = D3DKMTSetProcessSchedulingPriorityClass(me, D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL);
        println!("prioridad baja: CPU {}, GPU {}", if cpu { "ok" } else { "fallo" }, if gpu == 0 { "ok".into() } else { format!("fallo (NTSTATUS {gpu:#x})") });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    if let Some(p) = arg("--bench-load") {
        return vrm::bench(&p);
    }
    if !args.iter().any(|a| a == "--normal-priority") {
        lower_priority();
    }
    let mut settings = ui::Settings::load();
    if let Some(v) = arg("--fps").and_then(|v| v.parse().ok()) {
        settings.fps = v;
    }
    let fps = settings.fps as f64;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12));
    for (n, a) in adapters.iter().enumerate() {
        let i = a.get_info();
        println!("[{n}] {} | {:?} | vendor {:#x} device {:#x}", i.name, i.device_type, i.vendor, i.device);
    }
    if args.iter().any(|a| a == "--list") {
        return;
    }
    let want = arg("--gpu").map(|s| s.to_lowercase());
    let adapter = adapters
        .into_iter()
        .find(|a| want.as_ref().is_none_or(|w| a.get_info().name.to_lowercase().contains(w)))
        .expect("no hay GPU que coincida con --gpu");
    println!("Usando: {}", adapter.get_info().name);
    let gpu_name = adapter.get_info().name;

    let path = arg("--vrm").expect("falta --vrm <ruta>");
    println!("cargar VRM:");
    let t = Instant::now();
    let mut model = model::load(&path, arg("--max-tex").and_then(|v| v.parse().ok()).unwrap_or(0));
    println!("  total carga CPU: {:?}", t.elapsed());
    let avatar_key = std::path::Path::new(&path).file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned());
    let orig_mats: Vec<ui::MatInfo> = model.mats.iter().map(|m| ui::MatInfo { name: m.name.clone(), ov: ui::MatOv { shade: m.shade, shift: m.shift, toony: m.toony } }).collect();
    let applied = settings.overrides.get(&avatar_key).cloned().unwrap_or_default();
    for (&i, o) in &applied {
        if let Some(m) = model.mats.get_mut(i) {
            (m.shade, m.shift, m.toony) = (o.shade, o.shift, o.toony);
        }
    }
    let bg = arg("--bg").map(|v| gpu::parse_bg(&v).expect("--bg: transparent, green, magenta, blue o #rrggbb"));
    let yaw_cli = arg("--yaw").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    if arg("--yaw").is_some() {
        settings.yaw_deg = yaw_cli;
    }
    settings.upscale |= args.iter().any(|a| a == "--upscale");
    settings.webcam |= args.iter().any(|a| a == "--webcam");
    let model_front = model.front_yaw;
    if let Some(v) = arg("--budget").and_then(|v| v.parse().ok()) {
        settings.budget_ms = v;
    }
    let budget_ms = settings.budget_ms;
    let yaw = model_front + yaw_cli.to_radians();

    if let Some(out) = arg("--shot") {
        let t = arg("--t").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        return shot(&adapter, &model, yaw, bg, t, arg("--packet"), &out);
    }
    let udp_port: u16 = arg("--port").and_then(|v| v.parse().ok()).unwrap_or(49983);
    let port = udp_port;
    let track = match tracking::spawn(port, arg("--phone")) {
        Ok(s) => {
            println!("escuchando tracking (iFacialMocap) en UDP {port}; IP del PC para el iPhone: {}", tracking::local_ip().unwrap_or("?".into()));
            Some(s)
        }
        Err(e) => {
            println!("no se pudo abrir el puerto {port}: {e}");
            None
        }
    };
    if args.iter().any(|a| a == "--fake-ifm") {
        tracking::fake_sender(port);
        println!("emisor de prueba activo");
    }
    let now = Instant::now();
    if let Some((w, h)) = arg("--stream-size").and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))) {
        (settings.out_w, settings.out_h) = (w, h);
    }
    let (port, spout) = (arg("--stream").and_then(|v| v.parse().ok()), arg("--spout"));
    let stream_cfg = (port.is_some() || spout.is_some()).then(|| {
        (port, spout, (settings.out_w & !1, settings.out_h & !1), arg("--stream-fps").and_then(|v| v.parse().ok()).unwrap_or(30.0))
    });
    let avatar = std::path::Path::new(&path).file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned());
    let mut app = App {
        stream_cfg,
        budget_ms,
        instance,
        adapter,
        model,
        yaw: model_front,
        saved: settings.clone(),
        settings,
        last_save: now,
        webcam: webcam::Webcam::default(),
        webcam_note: None,
        webcam_launched: false,
        udp_port,
        gpu_name,
        avatar,
        orig_mats,
        applied,
        fps_now: 0.0,
        bg,
        start: now,
        track,
        connected: false,
        frame_time: Duration::from_secs_f64(1.0 / fps),
        gfx: None,
        next_frame: now,
        stat_start: now,
        frames: 0,
        busy: Duration::ZERO,
    };
    EventLoop::new().unwrap().run_app(&mut app).unwrap();
}
