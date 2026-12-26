//! Embeds `assets/loki.ico` as the Windows executable icon when a resource
//! compiler is available (`windres` for the GNU toolchain, `rc.exe` for MSVC).
//! Other targets and hosts without a resource compiler build normally.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../assets/loki.rc");
    println!("cargo:rerun-if-changed=../../assets/loki.ico");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let assets = manifest.join("..").join("..").join("assets");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let rc = assets.join("loki.rc");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let out = if target_env == "msvc" {
        out_dir.join("loki-icon.res")
    } else {
        out_dir.join("loki-icon.o")
    };
    let status = if target_env == "msvc" {
        Command::new("rc.exe")
            .arg("/nologo")
            .arg("/I")
            .arg(&assets)
            .arg("/fo")
            .arg(&out)
            .arg(&rc)
            .status()
    } else {
        Command::new("windres")
            .arg("--input")
            .arg(&rc)
            .arg("--include-dir")
            .arg(&assets)
            .arg("--output-format")
            .arg("coff")
            .arg("--output")
            .arg(&out)
            .status()
    };
    match status {
        Ok(code) if code.success() && out.is_file() => {
            println!("cargo:rustc-link-arg-bins={}", out.display());
        }
        Ok(code) => {
            println!("cargo:warning=resource compiler failed for loki.ico (status {code}); building without an executable icon");
        }
        Err(error) => {
            println!("cargo:warning=could not run the Windows resource compiler ({error}); building without an executable icon");
        }
    }
}
