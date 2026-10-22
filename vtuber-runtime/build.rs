// Compila el SDK de Spout2 (vendorizado en spout/) junto con el puente C.
fn main() {
    let g = "spout/SpoutGL/";
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("spout")
        .include("spout/SpoutGL")
        .include("spout/SpoutDirectX/SpoutDX")
        .files(["SpoutDirectX", "SpoutSenderNames", "SpoutFrameCount", "SpoutSharedMemory", "SpoutCopy", "SpoutUtils"].map(|f| format!("{g}{f}.cpp")))
        .file("spout/SpoutDirectX/SpoutDX/SpoutDX.cpp")
        .file("spout/shim.cpp")
        .warnings(false)
        .compile("spout");
    // SpoutUtils pide comctl32 v6 por manifiesto; rustc enlaza con /MANIFEST:NO y el exe no arrancaba (TaskDialogIndirect).
    println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
    println!("cargo:rerun-if-changed=spout");
}
