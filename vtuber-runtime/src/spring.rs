// SpringBone de VRM 0.x (pelo, cola, ropa): verlet por hueso, al estilo de UniVRM.
use crate::model::Rig;
use glam::{Mat4, Quat, Vec3};

/// Collider esferico, o capsula si hay `tail` (VRM 1.0); ambos en el espacio local de `node`.
#[derive(Clone)]
struct Col {
    node: usize,
    off: Vec3,
    r: f32,
    tail: Option<Vec3>,
}

fn closest_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let t = if ab.length_squared() > 1e-12 { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
    a + ab * t
}

#[derive(Clone)]
struct Group {
    stiffness: f32,
    gravity: Vec3, // direccion * potencia
    drag: f32,
    hit: f32,
    colliders: Vec<Col>,
    center: Option<usize>, // nodo cuyo movimiento no cuenta como inercia (campo `center`)
}

#[derive(Clone)]
struct Bone {
    node: usize,
    group: usize,
    axis: Vec3, // posicion de la punta en el espacio local del hueso
    len: f32,
    cur: Vec3,
    prev: Vec3,
}

#[derive(Clone)]
pub struct Springs {
    groups: Vec<Group>,
    bones: Vec<Bone>, // padres antes que hijos
    centers: Vec<Option<Mat4>>, // matriz de mundo del `center` de cada grupo en el frame anterior
    ready: bool,
}

/// Un paso de verlet: devuelve la nueva punta, a longitud `len` de la cabeza.
fn step(head: Vec3, cur: Vec3, prev: Vec3, rest_dir: Vec3, len: f32, g: &Group, dt: f32) -> Vec3 {
    let next = cur + (cur - prev) * (1.0 - g.drag) + rest_dir * g.stiffness * dt + g.gravity * dt;
    head + (next - head).normalize_or(rest_dir) * len
}

impl Springs {
    /// Lee `secondaryAnimation` (VRM 0.x). Sin esa seccion queda vacio y no hace nada.
    pub fn new(rig: &Rig, vrm: &serde_json::Value) -> Self {
        let sec = &vrm["secondaryAnimation"];
        let v3 = |v: &serde_json::Value| Vec3::new(v["x"].as_f64().unwrap_or(0.0) as f32, v["y"].as_f64().unwrap_or(0.0) as f32, v["z"].as_f64().unwrap_or(0.0) as f32);
        let cgroups: Vec<Vec<Col>> = sec["colliderGroups"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|g| {
                        let node = g["node"].as_u64().unwrap_or(0) as usize;
                        g["colliders"].as_array().map_or(vec![], |c| c.iter().map(|c| Col { node, off: v3(&c["offset"]), r: c["radius"].as_f64().unwrap_or(0.0) as f32, tail: None }).collect())
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (mut groups, mut bones) = (Vec::new(), Vec::new());
        for g in sec["boneGroups"].as_array().into_iter().flatten() {
            let colliders = g["colliderGroups"].as_array().into_iter().flatten().filter_map(|i| cgroups.get(i.as_u64()? as usize)).flatten().cloned().collect();
            groups.push(Group {
                stiffness: g["stiffiness"].as_f64().or(g["stiffness"].as_f64()).unwrap_or(1.0) as f32, // "stiffiness" es la ortografia real de VRM 0.x
                gravity: v3(&g["gravityDir"]).normalize_or_zero() * g["gravityPower"].as_f64().unwrap_or(0.0) as f32,
                drag: g["dragForce"].as_f64().unwrap_or(0.4) as f32,
                hit: g["hitRadius"].as_f64().unwrap_or(0.0) as f32,
                colliders,
                center: g["center"].as_i64().filter(|&c| c >= 0 && (c as usize) < rig.nodes.len()).map(|c| c as usize),
            });
            let gi = groups.len() - 1;
            let mut stack: Vec<usize> = g["bones"].as_array().into_iter().flatten().filter_map(|b| b.as_u64()).map(|b| b as usize).rev().collect();
            while let Some(n) = stack.pop() {
                if n >= rig.nodes.len() {
                    continue;
                }
                let kids = &rig.nodes[n].children;
                // sin hijos: punta virtual a 7 cm en la direccion del hueso (como UniVRM)
                let axis = kids.first().map_or_else(|| rig.nodes[n].t.normalize_or(Vec3::NEG_Y) * 0.07, |&c| rig.nodes[c].t * rig.nodes[c].s);
                bones.push(Bone { node: n, group: gi, axis, len: 0.0, cur: Vec3::ZERO, prev: Vec3::ZERO });
                stack.extend(kids.iter().rev());
            }
        }
        Self { centers: vec![None; groups.len()], groups, bones, ready: false }
    }

    /// VRMC_springBone (VRM 1.0): cadenas de joints; cada joint se mueve hacia el siguiente de la lista.
    pub fn new_vrm1(rig: &Rig, sb: &serde_json::Value) -> Self {
        let f = |v: &serde_json::Value, d: f32| v.as_f64().map_or(d, |x| x as f32);
        let v3 = |v: &serde_json::Value, d: Vec3| v.as_array().filter(|a| a.len() >= 3).map_or(d, |a| Vec3::new(f(&a[0], 0.0), f(&a[1], 0.0), f(&a[2], 0.0)));
        let cols: Vec<Col> = sb["colliders"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| {
                let cap = &c["shape"]["capsule"];
                let (sh, tail) = if cap.is_object() { (cap, Some(v3(&cap["tail"], Vec3::ZERO))) } else { (&c["shape"]["sphere"], None) };
                Col { node: c["node"].as_u64().unwrap_or(0) as usize, off: v3(&sh["offset"], Vec3::ZERO), r: f(&sh["radius"], 0.0), tail }
            })
            .collect();
        let cgroups: Vec<Vec<Col>> = sb["colliderGroups"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|g| g["colliders"].as_array().into_iter().flatten().filter_map(|i| cols.get(i.as_u64()? as usize)).cloned().collect())
            .collect();
        let mut rest = Vec::new();
        rig.world(&vec![Quat::IDENTITY; rig.nodes.len()], &mut rest);
        let (mut groups, mut bones) = (Vec::new(), Vec::new());
        for spring in sb["springs"].as_array().into_iter().flatten() {
            let colliders: Vec<Col> = spring["colliderGroups"].as_array().into_iter().flatten().filter_map(|i| cgroups.get(i.as_u64()? as usize)).flatten().cloned().collect();
            let joints: Vec<&serde_json::Value> = spring["joints"].as_array().into_iter().flatten().collect();
            for (k, &j) in joints.iter().enumerate() {
                let Some(a) = j["node"].as_u64().map(|n| n as usize).filter(|&a| a < rig.nodes.len()) else { continue };
                // la punta es el siguiente joint; el ultimo usa una punta virtual de 7 cm (como el resto de implementaciones)
                let next = joints.get(k + 1).and_then(|n| n["node"].as_u64()).map(|n| n as usize).filter(|&b| b < rig.nodes.len());
                groups.push(Group {
                    stiffness: f(&j["stiffness"], 1.0),
                    gravity: v3(&j["gravityDir"], Vec3::NEG_Y).normalize_or_zero() * f(&j["gravityPower"], 0.0),
                    drag: f(&j["dragForce"], 0.5),
                    hit: f(&j["hitRadius"], 0.0),
                    colliders: colliders.clone(),
                    center: spring["center"].as_u64().filter(|&c| (c as usize) < rig.nodes.len()).map(|c| c as usize),
                });
                let axis = next.map_or_else(|| rig.nodes[a].t.normalize_or(Vec3::NEG_Y) * 0.07, |b| rest[a].inverse().transform_point3(rest[b].w_axis.truncate()));
                bones.push(Bone { node: a, group: groups.len() - 1, axis, len: 0.0, cur: Vec3::ZERO, prev: Vec3::ZERO });
            }
        }
        let depth = |mut n: usize| {
            let mut d = 0;
            while let Some(p) = rig.nodes[n].parent {
                n = p;
                d += 1;
            }
            d
        };
        bones.sort_by_key(|b| depth(b.node)); // padres antes que hijos aunque los springs vengan desordenados
        Self { centers: vec![None; groups.len()], groups, bones, ready: false }
    }

    /// Simula un frame y deja la rotacion resultante de cada hueso en `pose`.
    // shortcut: escala no uniforme en los padres de un hueso spring (la rotacion se extrae de la matriz); los hijos no-spring de un hueso spring se ajustan al recalcular las matrices.
    pub fn update(&mut self, rig: &Rig, pose: &mut [Quat], dt: f32) {
        if self.bones.is_empty() {
            return;
        }
        let dt = dt.clamp(0.0, 1.0 / 30.0);
        let mut world = Vec::new();
        rig.world(pose, &mut world);
        // el movimiento del `center` arrastra las posiciones sin generar inercia
        for (gi, g) in self.groups.iter().enumerate() {
            let Some(c) = g.center else { continue };
            let now = world[c];
            if let (true, Some(prev)) = (self.ready, self.centers[gi]) {
                let d = now * prev.inverse();
                for b in self.bones.iter_mut().filter(|b| b.group == gi) {
                    b.cur = d.transform_point3(b.cur);
                    b.prev = d.transform_point3(b.prev);
                }
            }
            self.centers[gi] = Some(now);
        }
        for b in &mut self.bones {
            let n = &rig.nodes[b.node];
            let parent = n.parent.map_or(Mat4::IDENTITY, |p| world[p]);
            let head_m = parent * Mat4::from_scale_rotation_translation(n.s, n.r * pose[b.node], n.t);
            let head = head_m.w_axis.truncate();
            let (_, prot, _) = parent.to_scale_rotation_translation();
            let rest_rot = prot * n.r; // UniVRM usa la rotacion de reposo, no la animada
            let rest_m = parent * Mat4::from_scale_rotation_translation(n.s, n.r, n.t);
            let rest_dir = rest_m.transform_vector3(b.axis).normalize_or(Vec3::NEG_Y);
            if !self.ready {
                b.len = head_m.transform_vector3(b.axis).length();
                b.cur = head + head_m.transform_vector3(b.axis);
                b.prev = b.cur;
            }
            let g = &self.groups[b.group];
            let mut next = step(head, b.cur, b.prev, rest_dir, b.len, g, dt);
            for col in &g.colliders {
                let m = &world[col.node];
                let a = m.transform_point3(col.off);
                let c = col.tail.map_or(a, |t| closest_on_segment(a, m.transform_point3(t), next));
                let (d, r) = (next - c, col.r);
                if d.length() < r + g.hit {
                    next = c + d.normalize_or(Vec3::Y) * (r + g.hit);
                    next = head + (next - head).normalize_or(rest_dir) * b.len;
                }
            }
            b.prev = b.cur;
            b.cur = next;
            let new_world = Quat::from_rotation_arc(rest_dir, (next - head).normalize_or(rest_dir)) * rest_rot;
            pose[b.node] = n.r.inverse() * (prot.inverse() * new_world);
            world[b.node] = parent * Mat4::from_scale_rotation_translation(n.s, n.r * pose[b.node], n.t);
        }
        self.ready = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsula_punto_mas_cercano() {
        let (a, b) = (Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0));
        assert_eq!(closest_on_segment(a, b, Vec3::new(1.0, 1.0, 0.0)), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(closest_on_segment(a, b, Vec3::new(1.0, 5.0, 0.0)), b); // se queda en el extremo
        assert_eq!(closest_on_segment(a, a, Vec3::ONE), a); // segmento degenerado
    }

    #[test]
    fn la_punta_cae_y_conserva_la_longitud() {
        let g = Group { stiffness: 0.0, gravity: Vec3::NEG_Y * 5.0, drag: 0.2, hit: 0.0, colliders: vec![], center: None };
        let (head, len) = (Vec3::ZERO, 0.3);
        let (mut cur, mut prev) = (Vec3::X * len, Vec3::X * len); // horizontal al inicio
        for _ in 0..200 {
            let next = step(head, cur, prev, Vec3::X, len, &g, 1.0 / 60.0);
            assert!((next.length() - len).abs() < 1e-4);
            prev = cur;
            cur = next;
        }
        assert!(cur.y < -0.25, "deberia colgar hacia abajo: {cur}");
    }
}
