// Panel de ajustes con egui, encima de la ventana (F1 lo muestra u oculta). No aparece en las salidas Spout/stream.
use winit::{event::WindowEvent, window::Window};

#[derive(Clone, PartialEq)]
pub struct Settings {
    pub fps: f32,
    pub budget_ms: f32,
    pub yaw_deg: f32,
    pub zoom: f32,
    pub lift: f32,
    pub upscale: bool, // reescala la salida al tamaño base en vez de dejar que OBS la estire
    pub webcam: bool,  // lanza el rastreador de webcam
}

impl Default for Settings {
    fn default() -> Self {
        Self { fps: 60.0, budget_ms: 6.0, yaw_deg: 0.0, zoom: 1.0, lift: 0.0, upscale: false, webcam: false }
    }
}

impl Settings {
    /// Lee valores de un JSON; lo que falte o este fuera de rango vuelve a un valor valido.
    pub fn from_json(v: &serde_json::Value) -> Self {
        let d = Self::default();
        let f = |k: &str, d: f32, lo: f32, hi: f32| v[k].as_f64().map_or(d, |x| (x as f32).clamp(lo, hi));
        Self {
            fps: f("fps", d.fps, 10.0, 144.0),
            budget_ms: f("budget_ms", d.budget_ms, 0.0, 20.0),
            yaw_deg: f("yaw_deg", d.yaw_deg, -180.0, 180.0),
            zoom: f("zoom", d.zoom, 0.5, 3.0),
            lift: f("lift", d.lift, -0.5, 0.5),
            upscale: v["upscale"].as_bool().unwrap_or(d.upscale),
            webcam: v["webcam"].as_bool().unwrap_or(d.webcam),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({ "fps": self.fps, "budget_ms": self.budget_ms, "yaw_deg": self.yaw_deg, "zoom": self.zoom, "lift": self.lift, "upscale": self.upscale, "webcam": self.webcam })
    }

    fn path() -> Option<std::path::PathBuf> {
        std::env::var_os("APPDATA").map(|a| std::path::PathBuf::from(a).join("vtuber-runtime").join("settings.json"))
    }

    pub fn load() -> Self {
        Self::path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).map(|v| Self::from_json(&v)).unwrap_or_default()
    }

    pub fn save(&self) {
        let Some(p) = Self::path() else { return };
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        if let Err(e) = std::fs::write(&p, self.to_json().to_string()) {
            println!("no se pudieron guardar los ajustes en {}: {e}", p.display());
        }
    }
}

/// Lo que el panel muestra pero no edita.
pub struct Status {
    pub tracking: bool,
    pub fps: f32,
    pub output: Option<String>,
    pub gpu: String,
    pub note: Option<String>, // aviso del rastreador de webcam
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
        ui.label(format!("GPU: {}", st.gpu));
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
        ui.checkbox(&mut s.upscale, "reescalar la salida al tamaño base (OBS no ve cambios de tamaño)");
        ui.checkbox(&mut s.webcam, "rastreo con webcam (MediaPipe)");
        if let Some(n) = &st.note {
            ui.label(n);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ajustes_ida_y_vuelta_y_valores_fuera_de_rango() {
        let s = Settings { fps: 30.0, budget_ms: 9.5, yaw_deg: -40.0, zoom: 1.5, lift: 0.1, upscale: true, webcam: true };
        assert!(Settings::from_json(&s.to_json()) == s);
        let raro = serde_json::json!({ "fps": 9999, "zoom": -3, "upscale": "si", "yaw_deg": null });
        let r = Settings::from_json(&raro);
        assert_eq!((r.fps, r.zoom, r.upscale, r.yaw_deg), (144.0, 0.5, false, 0.0)); // se acota o vuelve al valor por defecto
        assert!(Settings::from_json(&serde_json::json!(42)) == Settings::default());
    }
}
