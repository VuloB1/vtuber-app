// Lanza y detiene el rastreador de webcam (tracker/webcam_tracker.py, MediaPipe en Python) como proceso hijo.
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

unsafe extern "system" {
    fn CreateJobObjectW(attrs: *const std::ffi::c_void, name: *const u16) -> isize;
    fn SetInformationJobObject(job: isize, class: i32, info: *const std::ffi::c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: isize, process: isize) -> i32;
}

#[derive(Default)]
pub struct Webcam {
    child: Option<Child>,
    job: isize,
}

/// Busca `tracker/` con su entorno de Python desde el directorio actual y el del ejecutable, subiendo niveles.
fn find_tracker() -> Option<(PathBuf, PathBuf)> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for start in [std::env::current_dir().ok(), std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()))].into_iter().flatten() {
        dirs.extend(start.ancestors().take(7).map(|p| p.to_path_buf()));
    }
    dirs.into_iter().map(|d| d.join("tracker")).find_map(|t| {
        let (py, script) = (t.join(".venv/Scripts/python.exe"), t.join("webcam_tracker.py"));
        (py.exists() && script.exists()).then_some((py, script))
    })
}

impl Webcam {
    /// Arranca el rastreador enviando a `port`. Error legible si falta el script o el entorno de Python.
    pub fn start(&mut self, port: u16) -> Result<(), String> {
        let (py, script) = find_tracker().ok_or("no encuentro tracker/webcam_tracker.py con su entorno .venv")?;
        let child = Command::new(py)
            .arg(&script)
            .args(["--port", &port.to_string()])
            .current_dir(script.parent().unwrap())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .spawn()
            .map_err(|e| format!("no se pudo lanzar el rastreador: {e}"))?;
        // un Job con KILL_ON_JOB_CLOSE hace que Windows cierre el rastreador aunque el runtime se caiga
        unsafe {
            if self.job == 0 {
                self.job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                let mut info = [0u8; 144]; // JOBOBJECT_EXTENDED_LIMIT_INFORMATION (x64); LimitFlags en el byte 16
                info[16..20].copy_from_slice(&0x2000u32.to_le_bytes());
                SetInformationJobObject(self.job, 9, info.as_ptr().cast(), 144);
            }
            AssignProcessToJobObject(self.job, child.as_raw_handle() as isize);
        }
        self.child = Some(child);
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    /// false si no se lanzo o el proceso ya termino (por ejemplo camara en uso).
    pub fn running(&mut self) -> bool {
        match self.child.as_mut().map(|c| c.try_wait()) {
            Some(Ok(None)) => true,
            Some(_) => {
                self.child = None;
                false
            }
            None => false,
        }
    }
}

impl Drop for Webcam {
    fn drop(&mut self) {
        self.stop();
    }
}
