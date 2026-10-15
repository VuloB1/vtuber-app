// Pose y expresiones: traduce pesos de expresion y rotaciones de hueso a buffers de GPU.
use crate::{gpu::Renderer, model::Model};
use glam::Quat;

pub struct Animator {
    weights: Vec<f32>,   // por expresion
    pose: Vec<Quat>,     // rotacion extra por nodo
    last: Vec<Vec<f32>>, // pesos de target aplicados por malla, para subir solo lo que cambia
    mats: Vec<glam::Mat4>,
}

impl Animator {
    pub fn new(m: &Model) -> Self {
        let ntargets = |mesh: usize| m.mesh_prims[mesh].first().map_or(0, |&p| m.prims[p].targets.len());
        Self {
            weights: vec![0.0; m.exprs.len()],
            pose: vec![Quat::IDENTITY; m.rig.nodes.len()],
            last: (0..m.mesh_prims.len()).map(|i| vec![0.0; ntargets(i)]).collect(),
            mats: Vec::new(),
        }
    }

    /// Acepta el nombre preset (blink, a, joy...) o el nombre propio de la expresion.
    pub fn set_expression(&mut self, m: &Model, name: &str, w: f32) {
        for (i, e) in m.exprs.iter().enumerate() {
            if e.preset.eq_ignore_ascii_case(name) || e.name.eq_ignore_ascii_case(name) {
                self.weights[i] = w.clamp(0.0, 1.0);
            }
        }
    }

    /// Rotacion extra sobre el reposo para un hueso humanoide (nombres VRM: "head", "leftUpperArm"...).
    pub fn set_bone(&mut self, m: &Model, bone: &str, q: Quat) {
        if let Some(&n) = m.rig.human.get(bone) {
            self.pose[n] = q;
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
        m.rig.joint_mats(&self.pose, &mut self.mats);
        r.set_joints(queue, &self.mats);
    }

    /// Animacion de prueba: brazos abajo, respiracion, cabeza, parpadeo y boca.
    pub fn demo(&mut self, m: &Model, t: f32) {
        self.set_bone(m, "leftUpperArm", Quat::from_rotation_z(1.2));
        self.set_bone(m, "rightUpperArm", Quat::from_rotation_z(-1.2));
        self.set_bone(m, "spine", Quat::from_rotation_x((t * 1.5).sin() * 0.02));
        self.set_bone(m, "head", Quat::from_rotation_y((t * 0.6).sin() * 0.25) * Quat::from_rotation_x((t * 0.8).sin() * 0.08));
        let ph = t % 3.5;
        self.set_expression(m, "blink", if ph < 0.2 { 1.0 - (ph - 0.1).abs() * 10.0 } else { 0.0 });
        self.set_expression(m, "a", if t % 8.0 < 3.0 { (t * 7.0).sin() * 0.5 + 0.5 } else { 0.0 });
        self.set_expression(m, "joy", if t % 8.0 >= 5.0 { 1.0 } else { 0.0 });
    }
}
