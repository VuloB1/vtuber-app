// Entrada de tracking por UDP con el formato de iFacialMocap.
// Paquete de texto: campos separados por '|': "jawOpen-12|eyeBlink_L-3|...|=head#rx,ry,rz,px,py,pz|rightEye#x,y,z|leftEye#x,y,z"
// Los valores de blendshape van de 0 a 100. Formato tomado de un parser de terceros, no de la documentacion oficial.
use std::net::UdpSocket;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Frame {
    pub blend: Vec<(String, f32)>, // 0..1
    pub head: Option<[f32; 6]>,    // rotacion en grados (x,y,z) y posicion
    pub right_eye: Option<[f32; 3]>,
    pub left_eye: Option<[f32; 3]>,
}

pub type Shared = Arc<Mutex<Option<(Instant, Frame)>>>;

fn floats<const N: usize>(s: &str) -> Option<[f32; N]> {
    let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    v.get(..N)?.try_into().ok()
}

/// Entrada no confiable (viene de la red): los campos mal formados se ignoran, nunca hay panic.
pub fn parse(s: &str) -> Frame {
    let mut f = Frame::default();
    for field in s.split('|') {
        if let Some(v) = field.strip_prefix("=head#") {
            f.head = floats(v);
        } else if let Some(v) = field.strip_prefix("rightEye#") {
            f.right_eye = floats(v);
        } else if let Some(v) = field.strip_prefix("leftEye#") {
            f.left_eye = floats(v);
        } else if let Some((k, v)) = field.split_once(['-', '&']) {
            if let Ok(v) = v.trim().parse::<f32>() {
                if !k.is_empty() && k.len() < 64 {
                    f.blend.push((k.to_string(), (v / 100.0).clamp(0.0, 1.0)));
                }
            }
        }
    }
    f
}

/// "eyeBlink_L" -> "EyeBlinkLeft" (nombre de expresion Perfect Sync). La comparacion luego no distingue mayusculas.
pub fn arkit_to_vrm(k: &str) -> String {
    let k = match k.strip_suffix("_L") {
        Some(b) => format!("{b}Left"),
        None => match k.strip_suffix("_R") {
            Some(b) => format!("{b}Right"),
            None => k.to_string(),
        },
    };
    k
}

/// Escucha en segundo plano y deja siempre el ultimo frame recibido.
pub fn spawn(port: u16, phone: Option<String>) -> std::io::Result<Shared> {
    let sock = UdpSocket::bind(("0.0.0.0", port))?;
    let shared: Shared = Arc::default();
    let out = shared.clone();
    // Modo "el PC inicia": envia el saludo al iPhone hasta que lleguen datos. Cadena tomada de memoria, sin verificar.
    if let Some(ip) = phone {
        let tx = sock.try_clone()?;
        let seen = shared.clone();
        std::thread::spawn(move || loop {
            if seen.lock().unwrap().as_ref().is_none_or(|(t, _)| t.elapsed() > Duration::from_secs(2)) {
                let _ = tx.send_to(b"iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719", (ip.as_str(), 49983));
            }
            std::thread::sleep(Duration::from_secs(1));
        });
    }
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        let mut first = true;
        loop {
            if let Ok((n, from)) = sock.recv_from(&mut buf) {
                if first {
                    first = false;
                    println!("primer paquete UDP desde {from}: {n} bytes: {:?}", String::from_utf8_lossy(&buf[..n.min(120)]));
                }
                match std::str::from_utf8(&buf[..n]) {
                    Ok(s) => *out.lock().unwrap() = Some((Instant::now(), parse(s))),
                    Err(_) => println!("paquete no es texto UTF-8 ({n} bytes) desde {from}"),
                }
            }
        }
    });
    Ok(shared)
}

/// IP local por la que sale el trafico (para ponerla en la app del iPhone). No envia nada.
pub fn local_ip() -> Option<String> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("8.8.8.8:80").ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

/// Emisor de prueba: simula al iPhone (parpadeo, boca y giro de cabeza) a ~60 paquetes por segundo.
pub fn fake_sender(port: u16) {
    std::thread::spawn(move || {
        let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
        let start = Instant::now();
        loop {
            let t = start.elapsed().as_secs_f32();
            let blink = if t % 3.0 < 0.2 { 100 } else { 0 };
            let jaw = ((t * 6.0).sin() * 40.0 + 40.0) as i32;
            let smile = ((t * 0.7).sin() * 40.0 + 40.0) as i32;
            let yaw = (t * 0.8).sin() * 25.0;
            let msg = format!(
                "eyeBlink_L-{blink}|eyeBlink_R-{blink}|jawOpen-{jaw}|mouthSmile_L-{smile}|mouthSmile_R-{smile}|=head#0.0,{yaw},0.0,0.0,0.0,0.0|rightEye#0,0,0|leftEye#0,0,0|"
            );
            let _ = sock.send_to(msg.as_bytes(), ("127.0.0.1", port));
            std::thread::sleep(Duration::from_millis(16));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsea_paquete_normal() {
        let f = parse("jawOpen-12|eyeBlink_L&100|=head#1.5,-2.0,3.0,0.1,0.2,0.3|rightEye#1,2,3|leftEye#4,5,6|");
        assert_eq!(f.blend, vec![("jawOpen".into(), 0.12), ("eyeBlink_L".into(), 1.0)]);
        assert_eq!(f.head, Some([1.5, -2.0, 3.0, 0.1, 0.2, 0.3]));
        assert_eq!(f.right_eye, Some([1.0, 2.0, 3.0]));
        assert_eq!(f.left_eye, Some([4.0, 5.0, 6.0]));
    }

    #[test]
    fn basura_no_hace_panic() {
        let f = parse("|||=head#abc|x-|-5|a-b|=head#1,2|\u{0}\u{1}");
        assert!(f.blend.is_empty() && f.head.is_none());
    }

    #[test]
    fn nombres_arkit() {
        assert_eq!(arkit_to_vrm("eyeBlink_L"), "eyeBlinkLeft");
        assert_eq!(arkit_to_vrm("jawOpen"), "jawOpen");
    }
}
