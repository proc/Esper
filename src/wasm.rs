//! The engine as a WebAssembly module, for embedding in a web page or any other
//! WebAssembly host:
//!
//!     cargo build --release --target wasm32-unknown-unknown --no-default-features
//!
//! The host talks UCI to it: it passes command lines to `esper_command` and
//! receives the engine's output through a function it supplies. `web/esper.mjs`
//! wraps all of this for JavaScript.
//!
//! The host supplies two functions, in the import module `esper`:
//!
//!     write(ptr, len)   UTF-8 output text: whole lines, each ending in '\n'
//!     now() -> f64      a clock in milliseconds (`performance.now()`)
//!
//! and calls these exports:
//!
//!     esper_alloc(len) -> ptr      memory for the host to write bytes into
//!     esper_free(ptr, len)         give such memory back
//!     esper_network(ptr, len)      evaluate with this network file (a small
//!                                  network from tools/train.py, or Stockfish's);
//!                                  takes over the memory; 1 if it loaded
//!     esper_command(ptr, len)      run UCI command lines; 0 after `quit`
//!
//! Built without the `embed` feature the module holds no network, and
//! `esper_network` must come first. The module has one thread and no files:
//!
//! * a search runs inside `esper_command` and returns when it is over, so `stop`
//!   cannot interrupt it: every `go` needs a limit (`movetime`, `depth`, `nodes`
//!   or clock times). `go infinite` and `go ponder` are searched to the limit
//!   given, or for one second;
//! * `Threads` stays at 1, and there are no tablebases, experience file or
//!   book file (a book built in with the `book` feature works).
//!
//! A web page should run the module in a worker, so that a search does not hold
//! up the page.

use crate::nnue::Network;
use crate::uci::Engine;
use std::cell::RefCell;

#[link(wasm_import_module = "esper")]
extern "C" {
    #[link_name = "write"]
    fn host_write(ptr: *const u8, len: usize);
    #[link_name = "now"]
    fn host_now() -> f64;
}

/// Send output text to the host.
pub fn write(text: &str) {
    // SAFETY: the host reads `len` bytes at `ptr` during the call.
    unsafe { host_write(text.as_ptr(), text.len()) }
}

/// The host's clock, in milliseconds.
pub fn now_ms() -> f64 {
    // SAFETY: a call into the host with no arguments.
    unsafe { host_now() }
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // A panic ends the module; say why first.
        std::panic::set_hook(Box::new(|info| write(&format!("info string engine failure: {info}\n"))));
        crate::bitboard::init();
        crate::cuckoo::init();
    });
}

#[no_mangle]
pub extern "C" fn esper_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr` and `len` are from one `esper_alloc` call, not yet freed or handed over.
#[no_mangle]
pub unsafe extern "C" fn esper_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

/// # Safety
/// `ptr` is from `esper_alloc(len)` and holds `len` bytes of a network file. The
/// memory belongs to the engine from here on.
#[no_mangle]
pub unsafe extern "C" fn esper_network(ptr: *mut u8, len: usize) -> u32 {
    init();
    // The network is used for as long as the module lives.
    let data: &'static [u8] = std::slice::from_raw_parts(ptr, len);
    match Network::from_bytes(data) {
        Ok(net) => {
            println!("info string loaded network: {}", net.description);
            ENGINE.with(|e| {
                let mut e = e.borrow_mut();
                match e.as_mut() {
                    Some(engine) => engine.set_network(net),
                    None => *e = Some(Engine::new(net)),
                }
            });
            1
        }
        Err(err) => {
            println!("info string could not load network: {err}");
            esper_free(ptr, len);
            0
        }
    }
}

/// # Safety
/// `ptr` points at `len` bytes of UTF-8 text, which stay the host's.
#[no_mangle]
pub unsafe extern "C" fn esper_command(ptr: *const u8, len: usize) -> u32 {
    init();
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len));
    ENGINE.with(|e| {
        let mut e = e.borrow_mut();
        if e.is_none() {
            match Network::embedded() {
                Some(Ok(net)) => *e = Some(Engine::new(net)),
                Some(Err(err)) => println!("info string could not load the built-in network: {err}"),
                None => {}
            }
        }
        let Some(engine) = e.as_mut() else {
            println!("info string no network yet: pass a network file to esper_network first");
            return 1;
        };
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            if !engine.command(line) {
                *e = None;
                return 0;
            }
        }
        1
    })
}
