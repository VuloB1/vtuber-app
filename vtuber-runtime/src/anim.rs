// Pose y expresiones: traduce pesos de expresion y rotaciones de hueso a buffers de GPU.
use crate::{gpu::Renderer, model::Model, tracking};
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

    /// Sube a la GPU solo lo que cambio desde el ultimo frame.
    pub fn apply(&mut self, m: &Model, r: &Renderer, queue: &wgpu::Queue) {
        for (mesh, last) in self.last.iter_mut().enumerate() {
            let mut tw = vec![0.0f32; last.len()];
            for (e, &w) in m.exprs.iter().zip(&self.weights) {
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
        // shortcut: signos y ejes de la cabeza sin probar con un iPhone real; invertir yaw/roll aqui si va al reves.
        if let Some([pitch, yaw, roll, ..]) = f.head {
            let q = Quat::from_euler(EulerRot::YXZ, (-yaw).to_radians(), (-pitch).to_radians(), roll.to_radians());
            self.set_bone(m, "neck", Quat::IDENTITY.slerp(q, 0.4), SMOOTH);
            self.set_bone(m, "head", Quat::IDENTITY.slerp(q, 0.6), SMOOTH);
        }
    }
}
