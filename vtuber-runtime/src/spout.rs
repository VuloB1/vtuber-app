// Emisor Spout (textura compartida DX11 que OBS lee con el plugin Spout2). El SDK va compilado en build.rs.
use std::ffi::{CString, c_char, c_void};

unsafe extern "C" {
    fn vt_spout_new(name: *const c_char, rgba: i32) -> *mut c_void;
    fn vt_spout_send(p: *mut c_void, px: *const u8, w: u32, h: u32) -> i32;
    fn vt_spout_free(p: *mut c_void);
}

pub struct Sender(*mut c_void);

impl Sender {
    /// `rgba`: orden de bytes de los pixeles que se enviaran (false = BGRA).
    pub fn new(name: &str, rgba: bool) -> Option<Self> {
        let name = CString::new(name).ok()?;
        let p = unsafe { vt_spout_new(name.as_ptr(), rgba as i32) };
        (!p.is_null()).then_some(Self(p))
    }

    /// `px` son w*h*4 bytes sin relleno por fila.
    pub fn send(&mut self, px: &[u8], w: u32, h: u32) -> bool {
        assert!(px.len() >= (w * h * 4) as usize);
        unsafe { vt_spout_send(self.0, px.as_ptr(), w, h) != 0 }
    }
}

impl Drop for Sender {
    fn drop(&mut self) {
        unsafe { vt_spout_free(self.0) }
    }
}
