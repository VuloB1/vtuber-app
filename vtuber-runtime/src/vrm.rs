// Carga de VRM con medicion por etapa (paso 1). Aun sin dibujar.
use rayon::prelude::*;
use std::time::Instant;

pub fn bench(path: &str) {
    let t = Instant::now();
    let data = std::fs::read(path).expect("no se pudo leer el VRM");
    println!("leer archivo ({} MB): {:?}", data.len() / 1_000_000, t.elapsed());

    let t = Instant::now();
    let g = gltf::Gltf::from_slice_without_validation(&data).expect("glb invalido");
    let blob = g.blob.as_deref().unwrap_or(&[]);
    println!("parsear JSON: {:?}", t.elapsed());

    let t = Instant::now();
    let imgs: Vec<_> = g.document.images().collect();
    let px: usize = imgs
        .par_iter()
        .map(|im| {
            let gltf::image::Source::View { view, .. } = im.source() else { return 0 };
            let bytes = &blob[view.offset()..view.offset() + view.length()];
            let d = image::load_from_memory(bytes).expect("textura invalida");
            (d.width() * d.height()) as usize
        })
        .sum();
    println!("decodificar {} texturas en paralelo ({} Mpx): {:?}", imgs.len(), px / 1_000_000, t.elapsed());

    let t = Instant::now();
    let (mut verts, mut targets, mut floats, mut nonzero, mut total) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for mesh in g.document.meshes() {
        for p in mesh.primitives() {
            let r = p.reader(|_| Some(blob));
            verts += r.read_positions().map_or(0, |i| i.count());
            for (pos, nor, _) in r.read_morph_targets() {
                targets += 1;
                let pos: Vec<[f32; 3]> = pos.map_or(vec![], |i| i.collect());
                let nor: Vec<[f32; 3]> = nor.map_or(vec![], |i| i.collect());
                floats += (pos.len() + nor.len()) * 3;
                total += pos.len();
                nonzero += pos.iter().filter(|d| d.iter().any(|c| c.abs() > 1e-6)).count();
            }
        }
    }
    println!(
        "leer mallas: {} vertices, {} morph targets, {} MB de deltas: {:?}",
        verts, targets, floats * 4 / 1_000_000, t.elapsed()
    );
    println!("deltas de posicion no nulos: {:.2}% ({} de {})", nonzero as f64 * 100.0 / total as f64, nonzero, total);
}
