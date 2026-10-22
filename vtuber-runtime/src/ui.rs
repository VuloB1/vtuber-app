// Panel de ajustes con egui, encima de la ventana (F1 lo muestra u oculta). No aparece en las salidas Spout/stream.
use std::collections::BTreeMap;
use winit::{event::WindowEvent, window::Window};

/// Ajuste de sombreado de un material, guardado por avatar.
#[derive(Clone, Copy, PartialEq)]
pub struct MatOv {
    pub shade: [f32; 3],
    pub shift: f32,
    pub toony: f32,
}

/// Valores originales de un material, para el editor.
pub struct MatInfo {
    pub name: String,
    pub ov: MatOv,
}

#[derive(Clone, PartialEq)]
pub struct Settings {
    pub fps: f32,
    pub budget_ms: f32,
    pub yaw_deg: f32,
    pub zoom: f32,
    pub lift: f32,
    pub upscale: bool, // reescala la salida al tamaño base en vez de dejar que OBS la estire
    pub webcam: bool,  // lanza el rastreador de webcam
    pub overrides: BTreeMap<String, BTreeMap<usize, MatOv>>, // archivo del avatar -> material -> ajuste
}

impl Default for Settings {
    fn default() -> Self {
        Self { fps: 60.0, budget_ms: 6.0, yaw_deg: 0.0, zoom: 1.0, lift: 0.0, upscale: false, webcam: false, overrides: BTreeMap::new() }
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
            overrides: v["materials"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(avatar, mats)| {
                    let m = mats.as_object().into_iter().flatten().filter_map(|(i, o)| {
                        let c = o["shade"].as_array().filter(|a| a.len() >= 3).map(|a| [0, 1, 2].map(|k| (a[k].as_f64().unwrap_or(0.0) as f32).clamp(0.0, 1.0)))?;
                        let (shift, toony) = (o["shift"].as_f64().unwrap_or(0.0) as f32, o["toony"].as_f64().unwrap_or(0.9) as f32);
                        Some((i.parse().ok()?, MatOv { shade: c, shift: shift.clamp(-1.0, 1.0), toony: toony.clamp(0.0, 1.0) }))
                    });
                    (avatar.clone(), m.collect())
                })
                .collect(),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mats: serde_json::Map<String, serde_json::Value> = self
            .overrides
            .iter()
            .map(|(a, m)| (a.clone(), m.iter().map(|(i, o)| (i.to_string(), serde_json::json!({ "shade": o.shade, "shift": o.shift, "toony": o.toony }))).collect::<serde_json::Map<_, _>>().into()))
            .collect();
        serde_json::json!({ "fps": self.fps, "budget_ms": self.budget_ms, "yaw_deg": self.yaw_deg, "zoom": self.zoom, "lift": self.lift, "upscale": self.upscale, "webcam": self.webcam, "materials": mats })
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
    pub avatar: String,
    pub mats: Vec<MatInfo>,
}

pub struct Ui {
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    pub visible: bool,
    sel: usize, // material elegido en el editor
}

impl Ui {
    /// `format`: formato de la vista donde se pinta (egui prefiere el de la superficie sin sRGB).
    pub fn new(window: &Window, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, window, Some(window.scale_factor() as f32), window.theme(), None);
        let renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        Self { ctx, state, renderer, visible: true, sel: 0 }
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
        let sel = &mut self.sel;
        let out = self.ctx.run_ui(raw, |ui| panel(ui, s, st, sel));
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

fn panel(ui: &mut egui::Ui, s: &mut Settings, st: &Status, sel: &mut usize) {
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
        ui.collapsing("Materiales (sombra)", |ui| materials(ui, s, st, sel));
    });
}

/// Editor del sombreado de un material: color de la sombra, desplazamiento y dureza. Se guarda por avatar.
fn materials(ui: &mut egui::Ui, s: &mut Settings, st: &Status, sel: &mut usize) {
    if st.mats.is_empty() {
        return;
    }
    *sel = (*sel).min(st.mats.len() - 1);
    egui::ComboBox::from_id_salt("material").selected_text(format!("{}: {}", *sel, st.mats[*sel].name)).show_ui(ui, |ui| {
        for (i, m) in st.mats.iter().enumerate() {
            let edited = s.overrides.get(&st.avatar).is_some_and(|o| o.contains_key(&i));
            ui.selectable_value(sel, i, format!("{i}: {}{}", m.name, if edited { " *" } else { "" }));
        }
    });
    let orig = st.mats[*sel].ov;
    let mut cur = s.overrides.get(&st.avatar).and_then(|o| o.get(sel)).copied().unwrap_or(orig);
    let before = cur;
    ui.horizontal(|ui| {
        ui.label("color de la sombra");
        egui::color_picker::color_edit_button_rgb(ui, &mut cur.shade);
        if ui.button("negra").clicked() {
            cur.shade = [0.0; 3];
        }
    });
    ui.add(egui::Slider::new(&mut cur.shift, -1.0..=1.0).text("desplazamiento"));
    ui.add(egui::Slider::new(&mut cur.toony, 0.0..=1.0).text("dureza"));
    if cur != before {
        s.overrides.entry(st.avatar.clone()).or_default().insert(*sel, cur);
    }
    if ui.button("restaurar este material").clicked() {
        if let Some(o) = s.overrides.get_mut(&st.avatar) {
            o.remove(sel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ajustes_ida_y_vuelta_y_valores_fuera_de_rango() {
        let s = Settings { fps: 30.0, budget_ms: 9.5, yaw_deg: -40.0, zoom: 1.5, lift: 0.1, upscale: true, webcam: true, overrides: Default::default() };
        assert!(Settings::from_json(&s.to_json()) == s);
        let raro = serde_json::json!({ "fps": 9999, "zoom": -3, "upscale": "si", "yaw_deg": null });
        let r = Settings::from_json(&raro);
        assert_eq!((r.fps, r.zoom, r.upscale, r.yaw_deg), (144.0, 0.5, false, 0.0)); // se acota o vuelve al valor por defecto
        assert!(Settings::from_json(&serde_json::json!(42)) == Settings::default());
        // ajustes de material por avatar: ida y vuelta, y entradas invalidas descartadas o acotadas
        let mut s = Settings::default();
        s.overrides.entry("a.vrm".into()).or_default().insert(3, MatOv { shade: [0.0, 0.0, 0.0], shift: 0.2, toony: 0.5 });
        assert!(Settings::from_json(&s.to_json()) == s);
        let j = serde_json::json!({ "materials": { "a.vrm": { "2": { "shade": [2, -1, 0.5], "toony": 9 }, "x": { "shade": [0, 0, 0] }, "4": { "shade": "negro" } } } });
        let o = &Settings::from_json(&j).overrides["a.vrm"];
        assert_eq!(o.len(), 1); // "x" no es un indice y "4" no tiene color valido
        assert_eq!((o[&2].shade, o[&2].toony), ([1.0, 0.0, 0.5], 1.0));
    }
}
