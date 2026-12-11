// Compiles the vendored Fathom Syzygy probing library (third_party/fathom, MIT)
// and gives the Windows executable its icon. (The SIMD code path is chosen at
// run time: see src/simd.rs.)
fn main() {
    println!("cargo:rerun-if-changed=third_party/fathom");
    println!("cargo:rerun-if-changed=build.rs");
    // The networks are stored in Git LFS. Without git-lfs the checkout holds a
    // small pointer file instead, which src/nnue.rs would embed and then reject
    // at run time with a confusing "unsupported network file version".
    println!("cargo:rerun-if-changed=next.esprnet");
    if let Ok(head) = std::fs::read("next.esprnet").map(|d| d[..d.len().min(64)].to_vec()) {
        if head.starts_with(b"version https://git-lfs") {
            panic!(
                "next.esprnet is a Git LFS pointer, not the network. Install git-lfs, then run \
                 `git lfs install && git lfs pull` in the repository and build again."
            );
        }
    }
    // The WebAssembly build has no tablebases (see src/tb.rs), and no C compiler
    // for that target is assumed.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
    let mut fathom = cc::Build::new();
    fathom.file("third_party/fathom/tbprobe.c").include("third_party/fathom").opt_level(3).warnings(false);
    // cc would otherwise copy rustc flags such as -Cprofile-generate onto the C
    // compiler. Apple's clang then instruments Fathom with its own (older) profile
    // format, which breaks PGO builds: the profiling runtime and instrumentation
    // disagree and the recorded profile is useless or the binary crashes.
    fathom.inherit_rustflags(false);
    if fathom.get_compiler().is_like_msvc() {
        // Fathom uses <stdatomic.h>, which MSVC only provides in C11 mode with
        // its (still "experimental") C11 atomics enabled.
        fathom.flag("/std:c11").flag("/experimental:c11atomics");
    } else {
        fathom.flag_if_supported("-std=gnu11");
    }
    fathom.compile("fathom");

    // Give esper.exe the Esper logo (esper.ico, rendered from esper.svg) as its icon.
    println!("cargo:rerun-if-changed=esper.rc");
    println!("cargo:rerun-if-changed=esper.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("esper.rc", embed_resource::NONE).manifest_optional().unwrap();
    }
}
