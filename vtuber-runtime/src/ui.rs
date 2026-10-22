// Panel de ajustes con egui, encima de la ventana (F1 lo muestra u oculta). No aparece en las salidas Spout/stream.
use winit::{event::WindowEvent, window::Window};

#[derive(Clone, PartialEq)]
pub struct Settings {
    pub fps: f32,
    pub budget_ms: f32,
    pub yaw_deg: f32,
    pub zoom: f32,
    pub lift: f32,
}

/// Lo que el panel muestra pero no edita.
pub struct Status {
    pub tracking: bool,
    pub fps: f32,
    pub output: Option<String>,
}

pub struct Ui {
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    pub visible: bool,
}

impl Ui {
    /// `format`: formato de la vista donde se pinta (egui prefiere el de la superficie sin sRGB).
    pub fn new(window: &Window, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, window, Some(window.scale_factor() as f32), window.theme(), None);
        let renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        Self { ctx, state, renderer, visible: true }
    }

    /// true si egui se quedo con el evento (raton o teclado sobre el panel).
    pub fn event(&mut self, window: &Window, ev: &WindowEvent) -> bool {
        self.visible && self.state.on_window_event(window, ev).consumed
    }

    /// Dibuja el panel sobre `view` (carga lo que haya debajo).
    pub fn draw(&mut self, window: &Window, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, size: [u32; 2], s: &mut Settings, st: &Status) {
        if !self.visible {
            return;
        }
        let raw = self.state.take_egui_input(window);
        let out = self.ctx.run_ui(raw, |ui| panel(ui, s, st));
        self.state.handle_platform_output(window, out.platform_output);
        let jobs = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        for (id, deltas) in &out.textures_delta.set {
            for d in deltas {
                self.renderer.update_texture(device, queue, *id, d);
            }
        }
        let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: size, pixels_per_point: out.pixels_per_point };
        let extra = self.renderer.update_buffers(device, queue, enc, &jobs, &sd);
        {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                    ..Default::default()
                })
                .forget_lifetime();
            self.renderer.render(&mut pass, &jobs, &sd);
        }
        queue.submit(extra);
        for id in &out.textures_delta.free {
            self.renderer.free_texture(id);
        }
    }
}

fn panel(ui: &mut egui::Ui, s: &mut Settings, st: &Status) {
    egui::Window::new("Ajustes (F1)").default_pos([8.0, 8.0]).resizable(false).show(ui.ctx(), |ui| {
        ui.label(format!("Tracking: {}   |   {:.0} fps", if st.tracking { "conectado" } else { "sin señal (animación de prueba)" }, st.fps));
        match &st.output {
            Some(o) => ui.label(format!("Salida: {o}")),
            None => ui.label("Salida: ninguna (usa --spout o --stream)"),
        };
        ui.separator();
        ui.add(egui::Slider::new(&mut s.yaw_deg, -180.0..=180.0).text("giro (°)"));
        ui.add(egui::Slider::new(&mut s.zoom, 0.5..=3.0).text("zoom"));
        ui.add(egui::Slider::new(&mut s.lift, -0.5..=0.5).text("altura"));
        ui.separator();
        ui.add(egui::Slider::new(&mut s.fps, 10.0..=144.0).text("límite de fps"));
        ui.add(egui::Slider::new(&mut s.budget_ms, 0.0..=20.0).text("presupuesto GPU (ms, 0 = sin resolución dinámica)"));
    });
}
