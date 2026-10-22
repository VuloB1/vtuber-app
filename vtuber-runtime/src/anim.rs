// Pose y expresiones: traduce pesos de expresion y rotaciones de hueso a buffers de GPU.
use crate::{
    gpu::Renderer,
    model::{Expression, Kind, Look, MatDelta, Model, Override},
    tracking,
};
use glam::{EulerRot, Quat};
use std::collections::HashMap;

/// Suavizado del tracking: 1.0 = sin suavizar (minima latencia), menos = mas estable.
const SMOOTH: f32 = 0.6;

pub struct Animator {
    weights: Vec<f32>,   // por expresion
    pose: Vec<Quat>,     // rotacion extra por nodo
    last: Vec<Vec<f32>>, // pesos de target aplicados por malla, para subir solo lo que cambia
    mats: Vec<glam::Mat4>,
    by_name: HashMap<String, Vec<usize>>, // nombre o preset en minusculas -> expresiones
    perfect_sync: bool,
    springs: crate::spring::Springs,
    last_t: std::time::Instant,
    last_delta: Vec<MatDelta>, // ultimo cambio de material subido a la GPU
    look: Look,
    flip: bool, // modelo que mira a +Z (VRM 1.0): las poses calibradas para VRM 0.x se reflejan
}

impl Animator {
    pub fn new(m: &Model) -> Self {
        let ntargets = |mesh: usize| m.mesh_prims[mesh].first().map_or(0, |&p| m.prims[p].targets.len());
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, e) in m.exprs.iter().enumerate() {
            for n in [&e.name, &e.preset] {
                if !n.is_empty() {
                    by_name.entry(n.to_lowercase()).or_default().push(i);
                }
            }
        }
        Self {
            weights: vec![0.0; m.exprs.len()],
            pose: vec![Quat::IDENTITY; m.rig.nodes.len()],
            last: (0..m.mesh_prims.len()).map(|i| vec![0.0; ntargets(i)]).collect(),
            mats: Vec::new(),
            perfect_sync: by_name.contains_key("jawopen"),
            springs: m.springs.clone(),
            last_t: std::time::Instant::now(),
            last_delta: vec![MatDelta::default(); m.mats.len()],
            look: m.look,
            flip: m.front_yaw == 0.0,
            by_name,
        }
    }

    /// Acepta el nombre preset (blink, a, joy...) o el nombre propio de la expresion. `alpha` = suavizado.
    pub fn set_expression(&mut self, name: &str, w: f32, alpha: f32) {
        if let Some(ids) = self.by_name.get(&name.to_lowercase()) {
            for &i in ids {
                self.weights[i] += (w.clamp(0.0, 1.0) - self.weights[i]) * alpha;
            }
        }
    }

    /// Rotacion extra sobre el reposo para un hueso humanoide (nombres VRM: "head", "leftUpperArm"...).
    pub fn set_bone(&mut self, m: &Model, bone: &str, q: Quat, alpha: f32) {
        if let Some(&n) = m.rig.human.get(bone) {
            // girar el modelo 180 grados en Y equivale a conjugar la rotacion: (x, y, z, w) -> (-x, y, -z, w)
            let q = if self.flip { Quat::from_xyzw(-q.x, q.y, -q.z, q.w) } else { q };
            self.pose[n] = self.pose[n].slerp(q, alpha);
        }
    }

    /// Fuerza a reescribir el uniforme de un material en el proximo frame (cuando cambia su valor base).
    pub fn invalidate_material(&mut self, i: usize) {
        if let Some(d) = self.last_delta.get_mut(i) {
            d.color = [f32::NAN; 4]; // NaN nunca es igual a nada, asi que la comparacion siempre detecta cambio
        }
    }

    /// Sube a la GPU solo lo que cambio desde el ultimo frame.
    pub fn apply(&mut self, m: &Model, r: &Renderer, queue: &wgpu::Queue) {
        let eff = effective(&m.exprs, &self.weights);
        let mut delta = vec![MatDelta::default(); m.mats.len()];
        for (e, &w) in m.exprs.iter().zip(&eff) {
            if w <= 0.0 {
                continue;
            }
            for b in &e.mat_binds {
                let (Some(d), Some(mat)) = (delta.get_mut(b.material), m.mats.get(b.material)) else { continue };
                let t = b.target;
                let (slot, from): (&mut [f32], &[f32]) = match b.kind {
                    Kind::Color => (&mut d.color, &mat.base),
                    Kind::Emission => (&mut d.emission, &mat.emission),
                    Kind::Shade => (&mut d.shade, &mat.shade),
                    Kind::Matcap => (&mut d.matcap, &mat.matcap),
                    Kind::Rim => (&mut d.rim, &mat.rim),
                    Kind::Outline => (&mut d.outline, &mat.outline_color),
                    Kind::Uv => (&mut d.uv, &mat.uv),
                    Kind::UvScale => (&mut d.uv[2..], &mat.uv[2..]),
                    Kind::UvOffset => (&mut d.uv[..2], &mat.uv[..2]),
                };
                for k in 0..slot.len() {
                    slot[k] += w * (t[k] - from[k]);
                }
            }
        }
        for (i, d) in delta.iter().enumerate() {
            if *d != self.last_delta[i] {
                r.set_material(queue, i, &m.mats[i], d);
                self.last_delta[i] = *d;
            }
        }
        for (mesh, last) in self.last.iter_mut().enumerate() {
            let mut tw = vec![0.0f32; last.len()];
            for (e, &w) in m.exprs.iter().zip(&eff) {
                if w <= 0.0 {
                    continue;
                }
                for &(bm, bt, f) in &e.binds {
                    if bm == mesh && bt < tw.len() {
                        tw[bt] += w * f;
                    }
                }
            }
            if tw == *last {
                continue;
            }
            for &pi in &m.mesh_prims[mesh] {
                let p = &m.prims[pi];
                let mut d = vec![[0.0f32; 4]; p.vcount as usize];
                for (t, &w) in p.targets.iter().zip(&tw) {
                    if w > 1e-4 {
                        for (&i, v) in t.idx.iter().zip(&t.d) {
                            let o = &mut d[i as usize];
                            o[0] += w * v[0];
                            o[1] += w * v[1];
                            o[2] += w * v[2];
                        }
                    }
                }
                r.set_morph(queue, p.base, &d);
            }
            *last = tw;
        }
        let dt = self.last_t.elapsed().as_secs_f32();
        self.last_t = std::time::Instant::now();
        self.simulate(m, dt);
        m.rig.joint_mats(&self.pose, &mut self.mats);
        r.set_joints(queue, &self.mats);
    }

    /// Avanza SpringBone `dt` segundos (apply lo llama solo; publico para las capturas).
    pub fn simulate(&mut self, m: &Model, dt: f32) {
        self.springs.update(&m.rig, &mut self.pose, dt);
    }

    /// Pose base: brazos abajo y respiracion. Va siempre, haya tracking o no.
    pub fn idle(&mut self, m: &Model, t: f32) {
        self.set_bone(m, "leftUpperArm", Quat::from_rotation_z(1.2), 1.0);
        self.set_bone(m, "rightUpperArm", Quat::from_rotation_z(-1.2), 1.0);
        self.set_bone(m, "spine", Quat::from_rotation_x((t * 1.5).sin() * 0.02), 1.0);
        // balanceo lento de caderas: sin el no hay impulso para la cola ni el pelo largo
        self.set_bone(m, "hips", Quat::from_rotation_y((t * 1.2).sin() * 0.12) * Quat::from_rotation_z((t * 0.9).sin() * 0.05), 1.0);
    }

    /// Cara de prueba cuando no llega tracking.
    pub fn demo_face(&mut self, m: &Model, t: f32) {
        self.set_bone(m, "head", Quat::from_rotation_y((t * 0.6).sin() * 0.25) * Quat::from_rotation_x((t * 0.8).sin() * 0.08), 1.0);
        let ph = t % 3.5;
        self.set_expression("blink", if ph < 0.2 { 1.0 - (ph - 0.1).abs() * 10.0 } else { 0.0 }, 1.0);
        self.set_expression("a", if t % 8.0 < 3.0 { (t * 7.0).sin() * 0.5 + 0.5 } else { 0.0 }, 1.0);
        self.set_expression("joy", if t % 8.0 >= 5.0 { 1.0 } else { 0.0 }, 1.0);
    }

    pub fn demo(&mut self, m: &Model, t: f32) {
        self.idle(m, t);
        self.demo_face(m, t);
    }

    /// Aplica un frame de tracking (ARKit) al avatar.
    pub fn apply_tracking(&mut self, m: &Model, f: &tracking::Frame) {
        let get = |k: &str| f.blend.iter().find(|(n, _)| n == k).map_or(0.0, |b| b.1);
        // Perfect Sync: un blendshape por cada nombre ARKit
        for (k, v) in &f.blend {
            self.set_expression(&tracking::arkit_to_vrm(k), *v, SMOOTH);
        }
        // Avatares normales: derivar las vocales y el parpadeo de los presets
        if !self.perfect_sync {
            let (smile, stretch) = ((get("mouthSmile_L") + get("mouthSmile_R")) / 2.0, (get("mouthStretch_L") + get("mouthStretch_R")) / 2.0);
            let jaw = get("jawOpen");
            for (n, w) in [
                ("blink_l", get("eyeBlink_L")),
                ("blink_r", get("eyeBlink_R")),
                ("a", jaw * (1.0 - get("mouthFunnel"))),
                ("o", get("mouthFunnel")),
                ("u", get("mouthPucker")),
                ("i", smile * 0.6),
                ("e", stretch),
            ] {
                self.set_expression(n, w, SMOOTH);
            }
        }
        // Avatares sin Perfect Sync: la mirada sale de los blendshapes eyeLook* (los de Perfect Sync ya mueven los ojos por si mismos)
        if !self.perfect_sync {
            let (h, v) = gaze(get);
            if self.look.expr {
                for (n, w) in [("lookleft", h.max(0.0)), ("lookright", (-h).max(0.0)), ("lookup", v.max(0.0)), ("lookdown", (-v).max(0.0))] {
                    self.set_expression(n, w, SMOOTH);
                }
            } else {
                let pitch = if v > 0.0 { v * self.look.up } else { v * self.look.down };
                let q = Quat::from_euler(EulerRot::YXZ, (h * self.look.h).to_radians(), pitch.to_radians(), 0.0);
                for eye in ["leftEye", "rightEye"] {
                    self.set_bone(m, eye, q, SMOOTH);
                }
            }
        }
        // shortcut: signos y ejes de la cabeza sin probar con un iPhone real; invertir yaw/roll aqui si va al reves.
        if let Some([pitch, yaw, roll, ..]) = f.head {
            let q = Quat::from_euler(EulerRot::YXZ, (-yaw).to_radians(), (-pitch).to_radians(), roll.to_radians());
            self.set_bone(m, "neck", Quat::IDENTITY.slerp(q, 0.4), SMOOTH);
            self.set_bone(m, "head", Quat::IDENTITY.slerp(q, 0.6), SMOOTH);
        }
    }
}

/// Mirada en -1..1 a partir de los blendshapes ARKit: (horizontal, positivo = hacia la izquierda del personaje; vertical, positivo = arriba).
fn gaze(get: impl Fn(&str) -> f32) -> (f32, f32) {
    let left = (get("eyeLookOut_L") + get("eyeLookIn_R")) / 2.0;
    let right = (get("eyeLookOut_R") + get("eyeLookIn_L")) / 2.0;
    let up = (get("eyeLookUp_L") + get("eyeLookUp_R")) / 2.0;
    let down = (get("eyeLookDown_L") + get("eyeLookDown_R")) / 2.0;
    (left - right, up - down)
}

/// Pesos que se aplican de verdad: expresiones binarias redondeadas y familias (parpadeo, boca, mirada) atenuadas por los overrides de VRM 1.0.
fn effective(exprs: &[Expression], weights: &[f32]) -> Vec<f32> {
    let mut w: Vec<f32> = exprs.iter().zip(weights).map(|(e, &w)| if e.binary { (w > 0.5) as u32 as f32 } else { w }).collect();
    let (mut blink, mut look, mut mouth) = (1.0f32, 1.0f32, 1.0f32);
    for (e, &x) in exprs.iter().zip(&w) {
        if x > 0.0 {
            for (o, k) in [(e.override_blink, &mut blink), (e.override_look, &mut look), (e.override_mouth, &mut mouth)] {
                match o {
                    Override::Block => *k = 0.0,
                    Override::Blend => *k *= 1.0 - x,
                    Override::None => {}
                }
            }
        }
    }
    for (e, x) in exprs.iter().zip(w.iter_mut()) {
        *x *= match e.preset.as_str() {
            "blink" | "blink_l" | "blink_r" => blink,
            "lookup" | "lookdown" | "lookleft" | "lookright" => look,
            "a" | "i" | "u" | "e" | "o" => mouth,
            _ => 1.0,
        };
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(preset: &str, binary: bool, blink: Override) -> Expression {
        Expression { preset: preset.into(), binary, override_blink: blink, ..Default::default() }
    }

    #[test]
    fn mirada_a_partir_de_blendshapes() {
        let b = |k: &str| match k {
            "eyeLookOut_L" | "eyeLookIn_R" => 0.8, // los dos ojos miran hacia la izquierda del personaje
            "eyeLookDown_L" | "eyeLookDown_R" => 0.4,
            _ => 0.0,
        };
        let (h, v) = gaze(b);
        assert!((h - 0.8).abs() < 1e-6 && (v + 0.4).abs() < 1e-6);
        assert_eq!(gaze(|_| 0.0), (0.0, 0.0));
    }

    #[test]
    fn overrides_y_binarias() {
        let e = [ex("joy", false, Override::Block), ex("blink", false, Override::None), ex("a", true, Override::None)];
        assert_eq!(effective(&e, &[0.4, 1.0, 0.6]), vec![0.4, 0.0, 1.0]); // joy bloquea el parpadeo; "a" binaria pasa a 1
        let e = [ex("joy", false, Override::Blend), ex("blink", false, Override::None)];
        assert_eq!(effective(&e, &[0.25, 0.8]), vec![0.25, 0.6]); // blend: parpadeo * (1 - 0.25)
        assert_eq!(effective(&e, &[0.0, 0.8]), vec![0.0, 0.8]); // sin peso no atenua
    }
}
