//! Optional XDNA0 encoder for the live 2.00 s Parakeet window.
//!
//! The C ABI lives in libxdna-parakeet.so. This module dlopens that library
//! and keeps the resident INT8 encoder open for the life of the model.
//! A missing device, a missing library, or `XDNA_PARAKEET=0` leaves the
//! caller on the existing ONNX encoder.

use crate::error::{Error, Result};
use ndarray::Array2;
use std::env;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::ptr;

const MEL_FRAMES: usize = 200;
const FEATURES: usize = 128;
const ENC_DIM: usize = 1024;
const ENC_FRAMES: usize = 25;
const OUT_LEN: usize = ENC_DIM * ENC_FRAMES;

#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use libc::{c_void, dlclose, dlerror, dlopen, dlsym, size_t, RTLD_NOW};

    type OpenFn = unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *mut *mut c_void,
        *mut c_char,
        size_t,
    ) -> c_int;
    type RunFn = unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        c_int,
        *mut f32,
        *mut c_char,
        size_t,
    ) -> c_int;
    type CloseFn = unsafe extern "C" fn(*mut c_void);

    pub struct XdnaEncoder {
        lib: *mut c_void,
        handle: *mut c_void,
        run: RunFn,
        close: CloseFn,
    }

    unsafe impl Send for XdnaEncoder {}

    impl XdnaEncoder {
        pub fn try_open(model_dir: &Path) -> Option<Self> {
            if disabled() {
                eprintln!("xdna: device=cpu reason=NO_DEVICE id=parakeet-unified-en-0.6b-encoder detail=XDNA_PARAKEET disabled");
                return None;
            }

            let lib_name = env::var("XDNA_PARAKEET_LIB")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "libxdna-parakeet.so".to_string());
            let lib_c = CString::new(lib_name.clone()).ok()?;
            let lib = unsafe { dlopen(lib_c.as_ptr(), RTLD_NOW) };
            if lib.is_null() {
                eprintln!(
                    "xdna: device=cpu reason=NO_ARTIFACT id=parakeet-unified-en-0.6b-encoder detail=cannot load {}: {}",
                    lib_name,
                    dl_error()
                );
                return None;
            }

            let open = match load_sym::<OpenFn>(lib, "xdna_parakeet_encoder_open") {
                Some(f) => f,
                None => {
                    unsafe { dlclose(lib) };
                    return None;
                }
            };
            let run = match load_sym::<RunFn>(lib, "xdna_parakeet_encoder_run") {
                Some(f) => f,
                None => {
                    unsafe { dlclose(lib) };
                    return None;
                }
            };
            let close = match load_sym::<CloseFn>(lib, "xdna_parakeet_encoder_close") {
                Some(f) => f,
                None => {
                    unsafe { dlclose(lib) };
                    return None;
                }
            };

            let model_c = match CString::new(model_dir.to_string_lossy().as_bytes()) {
                Ok(s) => s,
                Err(_) => {
                    unsafe { dlclose(lib) };
                    return None;
                }
            };
            let registry = env::var("XDNA_REGISTRY").ok().filter(|s| !s.is_empty());
            let registry_c = registry.as_ref().and_then(|s| CString::new(s.as_bytes()).ok());
            let registry_ptr = registry_c
                .as_ref()
                .map(|s| s.as_ptr())
                .unwrap_or(ptr::null());

            let mut handle: *mut c_void = ptr::null_mut();
            let mut err = vec![0 as c_char; 256];
            let code = unsafe {
                open(
                    model_c.as_ptr(),
                    registry_ptr,
                    &mut handle,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if code != 0 || handle.is_null() {
                let detail = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                eprintln!(
                    "xdna: device=cpu reason=open_failed id=parakeet-unified-en-0.6b-encoder detail=code {code} {detail}"
                );
                unsafe { dlclose(lib) };
                return None;
            }

            Some(Self {
                lib,
                handle,
                run,
                close,
            })
        }

        pub fn encode_200(&self, features: &Array2<f32>) -> Result<(Vec<f32>, i64)> {
            let time_steps = features.shape()[0];
            let feature_size = features.shape()[1];
            if feature_size != FEATURES || (time_steps != MEL_FRAMES && time_steps != MEL_FRAMES + 1)
            {
                return Err(Error::Model(format!(
                    "XDNA encoder expected 200 or 201 mel frames of width 128, got [{time_steps}, {feature_size}]"
                )));
            }

            // The live 2.00 s window is 32000 samples. Centered STFT emits 201
            // frames; the resident encoder keeps the first 200, matching Step 1.
            let mut mel = vec![0.0f32; FEATURES * MEL_FRAMES];
            for t in 0..MEL_FRAMES {
                for f in 0..FEATURES {
                    mel[f * MEL_FRAMES + t] = features[[t, f]];
                }
            }

            let mut out = vec![0.0f32; OUT_LEN];
            let mut err = vec![0 as c_char; 256];
            let code = unsafe {
                (self.run)(
                    self.handle,
                    mel.as_ptr(),
                    MEL_FRAMES as c_int,
                    out.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if code != 0 {
                let detail = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(Error::Model(format!(
                    "XDNA encoder run failed with code {code}: {detail}"
                )));
            }
            Ok((out, ENC_FRAMES as i64))
        }
    }

    impl Drop for XdnaEncoder {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { (self.close)(self.handle) };
                self.handle = ptr::null_mut();
            }
            if !self.lib.is_null() {
                unsafe { dlclose(self.lib) };
                self.lib = ptr::null_mut();
            }
        }
    }

    fn load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
        let c_name = CString::new(name).ok()?;
        let sym = unsafe { dlsym(lib, c_name.as_ptr()) };
        if sym.is_null() {
            eprintln!(
                "xdna: device=cpu reason=NO_ARTIFACT id=parakeet-unified-en-0.6b-encoder detail=missing symbol {name}: {}",
                dl_error()
            );
            return None;
        }
        Some(unsafe { std::mem::transmute_copy(&sym) })
    }

    fn dl_error() -> String {
        let err = unsafe { dlerror() };
        if err.is_null() {
            "unknown dlopen error".to_string()
        } else {
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned()
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod sys {
    use super::*;

    pub struct XdnaEncoder;

    impl XdnaEncoder {
        pub fn try_open(_model_dir: &Path) -> Option<Self> {
            None
        }

        pub fn encode_200(&self, _features: &Array2<f32>) -> Result<(Vec<f32>, i64)> {
            Err(Error::Model("XDNA encoder is Linux-only".to_string()))
        }
    }
}

pub use sys::XdnaEncoder;

pub fn disabled() -> bool {
    matches!(
        env::var("XDNA_PARAKEET").ok().as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

pub fn accepts_live_window(time_steps: usize, feature_size: usize) -> bool {
    feature_size == FEATURES && (time_steps == MEL_FRAMES || time_steps == MEL_FRAMES + 1)
}
