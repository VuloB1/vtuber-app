// Paso 0: elegir GPU, abrir ventana, limitar FPS y medir tiempos.
// Uso: vtuber-runtime [--list] [--gpu <texto>] [--fps N]
mod vrm;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
}

struct App {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    frame_time: Duration,
    gfx: Option<Gfx>,
    next_frame: Instant,
    start: Instant,
    stat_start: Instant,
    frames: u32,
    busy: Duration,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        let window = Arc::new(el.create_window(Window::default_attributes().with_title("vtuber-runtime paso 0")).unwrap());
        let surface = self.instance.create_surface(window.clone()).unwrap();
        let (device, queue) = pollster::block_on(self.adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let size = window.inner_size();
        let mut config = surface.get_default_config(&self.adapter, size.width.max(1), size.height.max(1)).unwrap();
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);
        self.gfx = Some(Gfx { window, surface, device, queue, config });
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        let Some(g) = self.gfx.as_mut() else { return };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
                g.config.width = s.width;
                g.config.height = s.height;
                g.surface.configure(&g.device, &g.config);
            }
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
                let c = (self.start.elapsed().as_secs_f64() * 0.5).sin() * 0.5 + 0.5;
                enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.1, g: 0.2 + 0.3 * c, b: 0.4, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                g.queue.submit([enc.finish()]);
                g.window.pre_present_notify();
                g.queue.present(frame);
                self.busy += t0.elapsed();
                self.frames += 1;
                if self.stat_start.elapsed() >= Duration::from_secs(2) {
                    let s = self.stat_start.elapsed().as_secs_f64();
                    println!(
                        "{:.1} fps | {:.2} ms/frame en CPU+present",
                        self.frames as f64 / s,
                        self.busy.as_secs_f64() * 1000.0 / self.frames as f64
                    );
                    self.stat_start = Instant::now();
                    self.frames = 0;
                    self.busy = Duration::ZERO;
                }
            }
            _ => {}
        }
    }

    // Limitador: duerme hasta el siguiente frame en vez de girar en bucle.
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        if now >= self.next_frame {
            self.next_frame = (self.next_frame + self.frame_time).max(now);
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
        el.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    if let Some(p) = arg("--bench-load") {
        return vrm::bench(&p);
    }
    let fps: f64 = arg("--fps").and_then(|v| v.parse().ok()).unwrap_or(60.0);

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

    let now = Instant::now();
    let mut app = App {
        instance,
        adapter,
        frame_time: Duration::from_secs_f64(1.0 / fps),
        gfx: None,
        next_frame: now,
        start: now,
        stat_start: now,
        frames: 0,
        busy: Duration::ZERO,
    };
    EventLoop::new().unwrap().run_app(&mut app).unwrap();
}
