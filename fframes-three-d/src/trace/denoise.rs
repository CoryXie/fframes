//! Removes the grain with Intel Open Image Denoise, a library that is loaded when it is there.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, PoisonError};

use super::Traced;

type Handle = *mut c_void;

/// The functions of `oidn.h` that this file uses.
struct Api {
    new_device: unsafe extern "C" fn(c_int) -> Handle,
    commit_device: unsafe extern "C" fn(Handle),
    release_device: unsafe extern "C" fn(Handle),
    device_error: unsafe extern "C" fn(Handle, *mut *const c_char) -> c_int,
    new_buffer: unsafe extern "C" fn(Handle, usize) -> Handle,
    write_buffer: unsafe extern "C" fn(Handle, usize, usize, *const c_void),
    read_buffer: unsafe extern "C" fn(Handle, usize, usize, *mut c_void),
    release_buffer: unsafe extern "C" fn(Handle),
    new_filter: unsafe extern "C" fn(Handle, *const c_char) -> Handle,
    #[allow(clippy::type_complexity)]
    set_image: unsafe extern "C" fn(
        Handle,
        *const c_char,
        Handle,
        c_int,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    set_bool: unsafe extern "C" fn(Handle, *const c_char, bool),
    commit_filter: unsafe extern "C" fn(Handle),
    execute_filter: unsafe extern "C" fn(Handle),
    release_filter: unsafe extern "C" fn(Handle),
    /// Keeps the functions in memory.
    _library: libloading::Library,
}

struct Denoiser {
    api: Api,
    device: Handle,
    /// The setup of the last frame. It takes longer than the work, so the next frame of the
    /// same size uses it again.
    setup: Option<Setup>,
}

/// Buffers and filters for one size of pictures.
struct Setup {
    size: (usize, usize),
    /// Color, albedo, normal and output.
    buffers: [Handle; 4],
    /// They clean the albedo and the normal in place, and then the color.
    filters: [Handle; 3],
}

// SAFETY: the handles are only used behind the lock of `denoiser`, and the library may be
// called from any thread.
unsafe impl Send for Denoiser {}

const LIBRARY: &str = if cfg!(target_os = "windows") {
    "OpenImageDenoise.dll"
} else if cfg!(target_os = "macos") {
    "libOpenImageDenoise.2.dylib"
} else {
    "libOpenImageDenoise.so.2"
};

/// Where to look: `$FFRAMES_OIDN` (the `lib` directory), what `scripts/install-oidn.sh`
/// installs, and the directories of the system.
fn candidates() -> Vec<PathBuf> {
    if let Some(dir) = std::env::var_os("FFRAMES_OIDN") {
        return vec![PathBuf::from(dir).join(LIBRARY)];
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    let installed = home.map(|home| {
        let lib = if cfg!(target_os = "windows") {
            "bin"
        } else {
            "lib"
        };
        PathBuf::from(home).join(".fframes/oidn").join(lib)
    });
    installed
        .map(|dir| dir.join(LIBRARY))
        .into_iter()
        .chain([PathBuf::from(LIBRARY)])
        .collect()
}

impl Denoiser {
    fn load() -> Result<Self, String> {
        let mut error = String::new();
        for path in candidates() {
            // SAFETY: loading runs the start code of the library. It is the one that the user
            // installed under this name.
            match unsafe { libloading::Library::new(&path) } {
                Ok(library) => return Self::with(library),
                Err(e) => error = e.to_string(),
            }
        }
        Err(error)
    }

    fn with(library: libloading::Library) -> Result<Self, String> {
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: the signatures are those of `oidn.h` of version 2.
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }
                    .map_err(|e| e.to_string())?
            };
        }
        let api = Api {
            new_device: symbol!("oidnNewDevice"),
            commit_device: symbol!("oidnCommitDevice"),
            release_device: symbol!("oidnReleaseDevice"),
            device_error: symbol!("oidnGetDeviceError"),
            new_buffer: symbol!("oidnNewBuffer"),
            write_buffer: symbol!("oidnWriteBuffer"),
            read_buffer: symbol!("oidnReadBuffer"),
            release_buffer: symbol!("oidnReleaseBuffer"),
            new_filter: symbol!("oidnNewFilter"),
            set_image: symbol!("oidnSetFilterImage"),
            set_bool: symbol!("oidnSetFilterBool"),
            commit_filter: symbol!("oidnCommitFilter"),
            execute_filter: symbol!("oidnExecuteFilter"),
            release_filter: symbol!("oidnReleaseFilter"),
            _library: library,
        };
        // SAFETY: 0 is the default device, a null device is checked, and `error` accepts it.
        let device = unsafe { (api.new_device)(0) };
        let denoiser = Self {
            api,
            device,
            setup: None,
        };
        if !device.is_null() {
            // SAFETY: the device exists.
            unsafe { (denoiser.api.commit_device)(device) };
        }
        denoiser.error()?;
        if device.is_null() {
            return Err("no device".into());
        }
        Ok(denoiser)
    }

    fn error(&self) -> Result<(), String> {
        let mut message = std::ptr::null();
        // SAFETY: a null device asks for the error of the thread. The message is valid until
        // the next call.
        unsafe {
            if (self.api.device_error)(self.device, &raw mut message) == 0 {
                return Ok(());
            }
            if message.is_null() {
                return Err("unknown error".into());
            }
            Err(CStr::from_ptr(message).to_string_lossy().into_owned())
        }
    }

    /// A filter over `inputs` into the buffer `output`. All images have four numbers for each
    /// pixel, and the filter uses the first three.
    fn filter(
        &self,
        inputs: &[(&CStr, Handle)],
        output: Handle,
        flags: &[&CStr],
        (width, height): (usize, usize),
    ) -> Handle {
        const FLOAT3: c_int = 3;
        let api = &self.api;
        // SAFETY: the buffers hold `width * height` pixels of 16 bytes and live as long as the
        // filter, in the same `Setup`.
        unsafe {
            let filter = (api.new_filter)(self.device, c"RT".as_ptr());
            if filter.is_null() {
                return filter;
            }
            let images = inputs.iter().copied().chain([(c"output", output)]);
            for (name, buffer) in images {
                let name = name.as_ptr();
                (api.set_image)(filter, name, buffer, FLOAT3, width, height, 0, 16, 0);
            }
            for flag in flags {
                (api.set_bool)(filter, flag.as_ptr(), true);
            }
            (api.commit_filter)(filter);
            filter
        }
    }

    /// Makes the setup for pictures of `size`, unless it is there.
    fn prepare(&mut self, size: (usize, usize)) -> Result<(), String> {
        if self.setup.as_ref().is_none_or(|setup| setup.size != size) {
            self.release();
            // SAFETY: the device exists.
            let buffers = [(); 4]
                .map(|()| unsafe { (self.api.new_buffer)(self.device, size.0 * size.1 * 16) });
            let mut filters = [std::ptr::null_mut(); 3];
            if buffers.iter().all(|b| !b.is_null()) {
                let [color, albedo, normal, output] = buffers;
                let inputs = [(c"color", color), (c"albedo", albedo), (c"normal", normal)];
                filters = [
                    self.filter(&inputs[1..2], albedo, &[], size),
                    self.filter(&inputs[2..], normal, &[], size),
                    self.filter(&inputs, output, &[c"hdr", c"cleanAux"], size),
                ];
            }
            self.setup = Some(Setup {
                size,
                buffers,
                filters,
            });
            let ready = self.error().and_then(|()| {
                let missing = filters.iter().any(|f| f.is_null());
                if missing {
                    Err("out of memory".into())
                } else {
                    Ok(())
                }
            });
            if let Err(error) = ready {
                self.release();
                return Err(error);
            }
        }
        Ok(())
    }

    fn release(&mut self) {
        let Some(setup) = self.setup.take() else {
            return;
        };
        // SAFETY: nothing uses the handles after this. The filters go before their buffers.
        unsafe {
            for filter in setup.filters.into_iter().filter(|f| !f.is_null()) {
                (self.api.release_filter)(filter);
            }
            for buffer in setup.buffers.into_iter().filter(|b| !b.is_null()) {
                (self.api.release_buffer)(buffer);
            }
        }
    }

    fn denoise(&mut self, traced: &mut Traced, size: (usize, usize)) -> Result<(), String> {
        let count = size.0 * size.1;
        let bytes = count * 16;
        self.prepare(size)?;
        let Some(setup) = &self.setup else {
            return Err("no setup".into());
        };
        let api = &self.api;
        for (buffer, data) in
            setup
                .buffers
                .iter()
                .zip([&traced.light, &traced.albedo, &traced.normal])
        {
            assert_eq!(data.len(), count);
            // SAFETY: the buffer and the slice hold `bytes` bytes.
            unsafe { (api.write_buffer)(*buffer, 0, bytes, data.as_ptr().cast()) };
        }
        // Edges and textures out of focus have grain too. Without it they are a better guide,
        // so the filters of the albedo and the normal go first.
        for filter in setup.filters {
            // SAFETY: the filter is complete.
            unsafe { (api.execute_filter)(filter) };
        }
        let mut clean = vec![glam::Vec4::ZERO; count];
        // SAFETY: as above, and any bytes are valid numbers.
        unsafe { (api.read_buffer)(setup.buffers[3], 0, bytes, clean.as_mut_ptr().cast()) };
        self.error()?;
        for (light, clean) in traced.light.iter_mut().zip(clean) {
            *light = clean.truncate().max(glam::Vec3::ZERO).extend(light.w);
        }
        // SAFETY: as above.
        unsafe {
            (api.read_buffer)(
                setup.buffers[1],
                0,
                bytes,
                traced.albedo.as_mut_ptr().cast(),
            );
        }
        self.error()?;
        Ok(())
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        self.release();
        if !self.device.is_null() {
            // SAFETY: nothing uses the device after this.
            unsafe { (self.api.release_device)(self.device) };
        }
    }
}

fn denoiser() -> Result<&'static Mutex<Denoiser>, &'static str> {
    static DENOISER: OnceLock<Result<Mutex<Denoiser>, String>> = OnceLock::new();
    DENOISER
        .get_or_init(|| Denoiser::load().map(Mutex::new))
        .as_ref()
        .map_err(String::as_str)
}

pub(crate) fn is_available() -> bool {
    denoiser().is_ok()
}

/// Removes the grain of the shadows on the shadow catchers. They are a picture of their own,
/// because the opacity of the image has them too.
fn denoise_shadows(
    denoiser: &mut Denoiser,
    traced: &mut Traced,
    size: (usize, usize),
) -> Result<(), String> {
    if traced.caught.is_empty() {
        return Ok(());
    }
    let gray = |v: f32| glam::Vec3::splat(v).extend(1.0);
    let mut shadows = Traced {
        light: (0..traced.caught.len())
            .map(|i| gray(traced.lit(i)))
            .collect(),
        // Where a catcher is, to keep the edges of what stands on it.
        albedo: (traced.caught.iter())
            .map(|c| gray(if c.y > 0.0 { 1.0 } else { 0.5 }))
            .collect(),
        normal: vec![glam::Vec4::Y; traced.caught.len()],
        ..Traced::default()
    };
    denoiser.denoise(&mut shadows, size)?;
    for (caught, lit) in traced.caught.iter_mut().zip(shadows.light) {
        if caught.y > 0.0 {
            caught.x = lit.x.clamp(0.0, 1.0) * caught.y;
        }
    }
    Ok(())
}

/// Removes the grain of the light and of the albedo. It stays when the library is missing.
pub(crate) fn denoise(traced: &mut Traced, width: usize, height: usize) {
    static WARNING: std::sync::Once = std::sync::Once::new();
    let result = match denoiser() {
        Ok(denoiser) => {
            let mut denoiser = denoiser.lock().unwrap_or_else(PoisonError::into_inner);
            let shadows = denoise_shadows(&mut denoiser, traced, (width, height));
            shadows.and_then(|()| {
                let grainy = traced.light.clone();
                denoiser.denoise(traced, (width, height))?;
                // What a shadow takes away follows the clean light.
                for (i, shade) in traced.shade.iter_mut().enumerate() {
                    let part = -*shade / grainy[i].max(glam::Vec4::splat(1e-6));
                    let part = part.truncate().clamp(glam::Vec3::ZERO, glam::Vec3::ONE);
                    *shade = (-part * traced.light[i].truncate()).extend(shade.w);
                }
                Ok(())
            })
        }
        Err(error) => Err(error.to_owned()),
    };
    if let Err(error) = result {
        WARNING.call_once(|| {
            eprintln!(
                "path traced frames keep their grain, Open Image Denoise does not work: {error}\n\
                 Install it with scripts/install-oidn.sh of fframes, or set `denoise: false`."
            );
        });
    }
}
