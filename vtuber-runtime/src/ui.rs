// Panel de ajustes con egui, encima de la ventana (F1 lo muestra u oculta). No aparece en las salidas Spout/stream.
use egui::{Color32, CornerRadius, Frame, RichText, Stroke};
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
    pub pan: f32,   // desplazamiento horizontal del avatar en el lienzo
    pub out_w: u32, // tamaño del lienzo que reciben Spout y el navegador
    pub out_h: u32,
    pub upscale: bool, // reescala la salida al tamaño base en vez de dejar que OBS la estire
    pub webcam: bool,  // lanza el rastreador de webcam
    pub overrides: BTreeMap<String, BTreeMap<usize, MatOv>>, // archivo del avatar -> material -> ajuste
}

impl Default for Settings {
    fn default() -> Self {
        Self { fps: 60.0, budget_ms: 6.0, yaw_deg: 0.0, zoom: 1.0, lift: 0.0, pan: 0.0, out_w: 1280, out_h: 720, upscale: false, webcam: false, overrides: BTreeMap::new() }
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
            pan: f("pan", d.pan, -1.0, 1.0),
            out_w: v["out_w"].as_u64().map_or(d.out_w, |x| x.clamp(160, 7680) as u32),
            out_h: v["out_h"].as_u64().map_or(d.out_h, |x| x.clamp(160, 7680) as u32),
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
        serde_json::json!({ "fps": self.fps, "budget_ms": self.budget_ms, "yaw_deg": self.yaw_deg, "zoom": self.zoom, "lift": self.lift, "pan": self.pan, "out_w": self.out_w, "out_h": self.out_h, "upscale": self.upscale, "webcam": self.webcam, "materials": mats })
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

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Escena,
    Salida,
    Rastreo,
    Avatar,
}

pub struct Ui {
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    pub visible: bool,
    sel: usize, // material elegido en el editor
    tab: Tab,
    out: Option<egui::FullOutput>, // resultado de layout(), pendiente de pintar
}

const BG: Color32 = Color32::from_rgb(16, 17, 21);
const PANEL: Color32 = Color32::from_rgb(27, 28, 35);
const CARD: Color32 = Color32::from_rgb(36, 38, 48);
const ACCENT: Color32 = Color32::from_rgb(138, 116, 255);
const DIM: Color32 = Color32::from_rgb(140, 144, 160);
const GOOD: Color32 = Color32::from_rgb(88, 200, 130);
const WARN: Color32 = Color32::from_rgb(230, 170, 70);

fn theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG;
    v.faint_bg_color = CARD;
    v.selection.bg_fill = ACCENT;
    v.hyperlink_color = ACCENT;
    let r = CornerRadius::same(6);
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = r;
    }
    v.widgets.inactive.bg_fill = Color32::from_rgb(52, 55, 70);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(52, 55, 70);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(68, 72, 92);
    v.widgets.hovered.bg_fill = Color32::from_rgb(68, 72, 92);
    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.bg_fill = ACCENT;
    ctx.set_visuals(v);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(10.0, 5.0);
        s.spacing.slider_width = 150.0;
        s.spacing.interact_size.y = 26.0;
    });
}

impl Ui {
    /// `format`: formato de la vista donde se pinta (egui prefiere el de la superficie sin sRGB).
    pub fn new(window: &Window, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        theme(&ctx);
        let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, window, Some(window.scale_factor() as f32), window.theme(), None);
        let renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        Self { ctx, state, renderer, visible: true, sel: 0, tab: Tab::Escena, out: None }
    }

    /// true si egui se quedo con el evento (raton o teclado sobre el panel).
    pub fn event(&mut self, window: &Window, ev: &WindowEvent) -> bool {
        self.visible && self.state.on_window_event(window, ev).consumed
    }

    /// Calcula la interfaz del frame y devuelve el lienzo donde va el avatar (x, y, ancho, alto en px).
    pub fn layout(&mut self, window: &Window, s: &mut Settings, st: &Status, size: [u32; 2]) -> [f32; 4] {
        let raw = self.state.take_egui_input(window);
        let (sel, tab, visible) = (&mut self.sel, &mut self.tab, self.visible);
        let mut canvas = egui::Rect::NOTHING;
        let out = self.ctx.run_ui(raw, |ui| canvas = panel(ui, s, st, sel, tab, visible));
        self.state.handle_platform_output(window, out.platform_output.clone());
        let k = out.pixels_per_point;
        self.out = Some(out);
        let c = canvas.intersect(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size[0] as f32 / k, size[1] as f32 / k)));
        let r = [c.min.x * k, c.min.y * k, (c.width() * k).max(1.0), (c.height() * k).max(1.0)];
        r.map(f32::round)
    }

    /// Pinta la interfaz calculada por `layout` sobre `view` (carga lo que haya debajo).
    pub fn paint(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, size: [u32; 2]) {
        let Some(out) = self.out.take() else { return };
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

/// Tamaños de lienzo habituales de OBS.
const PRESETS: [(&str, u32, u32); 5] = [("1920 x 1080 (16:9)", 1920, 1080), ("1280 x 720 (16:9)", 1280, 720), ("1080 x 1080 (1:1)", 1080, 1080), ("1080 x 1920 (9:16)", 1080, 1920), ("720 x 960 (3:4)", 720, 960)];

/// Dibuja el panel lateral, la barra de estado y los bordes de la vista previa. Devuelve el rectangulo del lienzo (en puntos).
fn panel(ui: &mut egui::Ui, s: &mut Settings, st: &Status, sel: &mut usize, tab: &mut Tab, visible: bool) -> egui::Rect {
    if visible {
        egui::Panel::bottom("estado").exact_size(28.0).resizable(false).frame(Frame::new().fill(PANEL).inner_margin(egui::Margin::symmetric(12, 4))).show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                let (color, text) = if st.tracking { (GOOD, "tracking conectado") } else { (WARN, "sin señal (animación de prueba)") };
                let (r, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(r.center(), 4.0, color);
                ui.label(text);
                ui.colored_label(DIM, format!("|  {:.0} fps  |  {}", st.fps, st.gpu));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.colored_label(DIM, "F1 oculta el panel"));
            });
        });
        egui::Panel::left("lateral").exact_size(344.0).resizable(false).frame(Frame::new().fill(PANEL).inner_margin(egui::Margin::same(14))).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(RichText::new("vtuber-runtime").color(Color32::WHITE));
                ui.colored_label(DIM, "VRM");
            });
            ui.horizontal(|ui| {
                for (t, name) in [(Tab::Escena, "Escena"), (Tab::Salida, "Salida"), (Tab::Rastreo, "Rastreo"), (Tab::Avatar, "Avatar")] {
                    ui.selectable_value(tab, t, name);
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match *tab {
                Tab::Escena => escena(ui, s),
                Tab::Salida => salida(ui, s, st),
                Tab::Rastreo => rastreo(ui, s, st),
                Tab::Avatar => avatar(ui, s, st, sel),
            });
        });
    }
    // el resto es la vista previa: el lienzo con la proporcion de la salida, centrado, y barras oscuras alrededor
    let mut canvas = egui::Rect::NOTHING;
    egui::CentralPanel::default().frame(Frame::NONE).show(ui, |ui| {
        let area = ui.max_rect();
        let inner = if visible { area.shrink(14.0) } else { area };
        let aspect = s.out_w as f32 / s.out_h as f32;
        let (w, h) = if inner.width() / inner.height() > aspect { (inner.height() * aspect, inner.height()) } else { (inner.width(), inner.width() / aspect) };
        canvas = egui::Rect::from_center_size(inner.center(), egui::vec2(w.floor(), h.floor()));
        let p = ui.painter();
        p.rect_filled(egui::Rect::from_min_max(area.min, egui::pos2(area.max.x, canvas.min.y)), 0.0, BG);
        p.rect_filled(egui::Rect::from_min_max(egui::pos2(area.min.x, canvas.max.y), area.max), 0.0, BG);
        p.rect_filled(egui::Rect::from_min_max(egui::pos2(area.min.x, canvas.min.y), egui::pos2(canvas.min.x, canvas.max.y)), 0.0, BG);
        p.rect_filled(egui::Rect::from_min_max(egui::pos2(canvas.max.x, canvas.min.y), egui::pos2(area.max.x, canvas.max.y)), 0.0, BG);
        if visible {
            p.rect_stroke(canvas.expand(1.0), 0.0, Stroke::new(1.0, Color32::from_rgb(70, 74, 92)), egui::StrokeKind::Outside);
            p.text(canvas.left_top() - egui::vec2(0.0, 4.0), egui::Align2::LEFT_BOTTOM, format!("lienzo {} x {}", s.out_w, s.out_h), egui::FontId::proportional(12.0), DIM);
        }
    });
    canvas
}

/// Tarjeta con titulo: agrupa los controles de una funcion.
fn card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new().fill(CARD).corner_radius(10).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(title).strong().color(ACCENT));
        ui.add_space(2.0);
        add(ui);
    });
}

/// Hueco reservado para una funcion que aun no existe.
fn soon(ui: &mut egui::Ui, title: &str, text: &str) {
    Frame::new().stroke(Stroke::new(1.0, Color32::from_rgb(52, 55, 70))).corner_radius(10).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(format!("{title}  ·  próximamente")).color(DIM));
        ui.label(RichText::new(text).small().color(DIM));
    });
}

fn slider(ui: &mut egui::Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>) {
    ui.label(label);
    ui.add(egui::Slider::new(v, range));
    ui.end_row();
}

fn escena(ui: &mut egui::Ui, s: &mut Settings) {
    card(ui, "Lienzo de OBS", |ui| {
        let now = PRESETS.iter().find(|p| (p.1, p.2) == (s.out_w, s.out_h)).map_or("Personalizado".to_string(), |p| p.0.to_string());
        egui::ComboBox::from_id_salt("preset").selected_text(now).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
            for (name, w, h) in PRESETS {
                if ui.selectable_label((s.out_w, s.out_h) == (w, h), name).clicked() {
                    (s.out_w, s.out_h) = (w, h);
                }
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.out_w).range(160..=7680).speed(4));
            ui.label("x");
            ui.add(egui::DragValue::new(&mut s.out_h).range(160..=7680).speed(4));
            ui.colored_label(DIM, "px");
        });
        ui.label(RichText::new("Es el tamaño que reciben Spout y la fuente de navegador. La vista previa muestra exactamente ese encuadre.").small().color(DIM));
    });
    card(ui, "Encuadre del avatar", |ui| {
        egui::Grid::new("encuadre").num_columns(2).show(ui, |ui| {
            slider(ui, "giro (°)", &mut s.yaw_deg, -180.0..=180.0);
            slider(ui, "zoom", &mut s.zoom, 0.5..=3.0);
            slider(ui, "altura", &mut s.lift, -0.5..=0.5);
            slider(ui, "horizontal", &mut s.pan, -1.0..=1.0);
        });
        if ui.button("restablecer encuadre").clicked() {
            (s.yaw_deg, s.zoom, s.lift, s.pan) = (0.0, 1.0, 0.0, 0.0);
        }
    });
    soon(ui, "Fondo y escena", "Color o imagen de fondo para la vista previa y la salida.");
}

fn salida(ui: &mut egui::Ui, s: &mut Settings, st: &Status) {
    card(ui, "Estado", |ui| {
        match &st.output {
            Some(o) => ui.label(o),
            None => ui.label(RichText::new("Sin salida activa. Abre el programa con --spout nombre o --stream puerto.").color(WARN)),
        };
    });
    card(ui, "Rendimiento", |ui| {
        egui::Grid::new("rend").num_columns(2).show(ui, |ui| {
            slider(ui, "límite de fps", &mut s.fps, 10.0..=144.0);
            slider(ui, "presupuesto GPU (ms)", &mut s.budget_ms, 0.0..=20.0);
        });
        ui.label(RichText::new("El presupuesto baja la resolución de dibujo si la captura tarda más (0 = desactivado).").small().color(DIM));
        ui.checkbox(&mut s.upscale, "reescalar la salida al tamaño del lienzo");
    });
    soon(ui, "Croma y transparencia", "Elegir el fondo de la salida sin reiniciar.");
}

fn rastreo(ui: &mut egui::Ui, s: &mut Settings, st: &Status) {
    card(ui, "Webcam", |ui| {
        ui.checkbox(&mut s.webcam, "rastreo con webcam (MediaPipe)");
        if let Some(n) = &st.note {
            ui.colored_label(WARN, n);
        }
    });
    soon(ui, "iPhone (iFacialMocap)", "Elegir la fuente de rastreo desde el panel.");
    soon(ui, "Calibración y suavizado", "Ajustar sensibilidad de cada expresión y de la cabeza.");
}

fn avatar(ui: &mut egui::Ui, s: &mut Settings, st: &Status, sel: &mut usize) {
    card(ui, "Modelo", |ui| {
        ui.label(&st.avatar);
        ui.colored_label(DIM, format!("{} materiales", st.mats.len()));
    });
    card(ui, "Materiales (sombra)", |ui| materials(ui, s, st, sel));
    soon(ui, "Expresiones y poses", "Probar y asignar expresiones o atajos de teclado.");
}

/// Editor del sombreado de un material: color de la sombra, desplazamiento y dureza. Se guarda por avatar.
fn materials(ui: &mut egui::Ui, s: &mut Settings, st: &Status, sel: &mut usize) {
    if st.mats.is_empty() {
        return;
    }
    *sel = (*sel).min(st.mats.len() - 1);
    egui::ComboBox::from_id_salt("material").selected_text(format!("{}: {}", *sel, st.mats[*sel].name)).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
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
    egui::Grid::new("mat").num_columns(2).show(ui, |ui| {
        slider(ui, "desplazamiento", &mut cur.shift, -1.0..=1.0);
        slider(ui, "dureza", &mut cur.toony, 0.0..=1.0);
    });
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
        let s = Settings { fps: 30.0, budget_ms: 9.5, yaw_deg: -40.0, zoom: 1.5, lift: 0.1, pan: -0.25, out_w: 1920, out_h: 1080, upscale: true, webcam: true, overrides: Default::default() };
        assert!(Settings::from_json(&s.to_json()) == s);
        let raro = serde_json::json!({ "fps": 9999, "zoom": -3, "upscale": "si", "yaw_deg": null });
        let r = Settings::from_json(&raro);
        assert_eq!((r.fps, r.zoom, r.upscale, r.yaw_deg), (144.0, 0.5, false, 0.0)); // se acota o vuelve al valor por defecto
        assert!(Settings::from_json(&serde_json::json!(42)) == Settings::default());
        let t = Settings::from_json(&serde_json::json!({ "out_w": 5, "out_h": 99999 }));
        assert_eq!((t.out_w, t.out_h), (160, 7680));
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
