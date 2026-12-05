//! The clock. Natively this is the standard library's; a WebAssembly module has
//! no clock of its own, so there the host supplies one (see src/wasm.rs).

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

/// A number that differs from run to run, for seeding random choices.
pub fn seed() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64) | 1
    }
    #[cfg(target_arch = "wasm32")]
    {
        (crate::wasm::now_ms() * 1000.0) as u64 ^ 0x9E37_79B9_7F4A_7C15 | 1
    }
}

/// The part of `std::time::Instant` the engine uses, on the host's clock.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct Instant(f64);

#[cfg(target_arch = "wasm32")]
impl Instant {
    pub fn now() -> Instant {
        Instant(crate::wasm::now_ms())
    }

    pub fn elapsed(&self) -> std::time::Duration {
        Instant::now().duration_since(*self)
    }

    pub fn duration_since(&self, earlier: Instant) -> std::time::Duration {
        std::time::Duration::from_secs_f64((self.0 - earlier.0).max(0.0) / 1000.0)
    }
}
