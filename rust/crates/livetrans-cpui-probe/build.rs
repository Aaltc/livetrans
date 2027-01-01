use std::{env, path::PathBuf, process::Command};

fn main() {
    let version = env!("CARGO_PKG_VERSION");
    let label = format!("v{version}");
    println!("cargo:rustc-env=LIVETRANS_DESKTOP_VERSION={label}");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=desktop.rc");
    println!("cargo:rerun-if-changed=../../../windows/runner/resources/app_icon.ico");
    println!("cargo:rerun-if-env-changed=RC");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("desktop.res");
    let sdk = PathBuf::from(env::var_os("ProgramFiles(x86)").unwrap_or_default())
        .join("Windows Kits/10/bin");
    let rc = env::var_os("RC")
        .map(PathBuf::from)
        .or_else(|| {
            std::fs::read_dir(sdk)
                .ok()?
                .flatten()
                .map(|d| d.path().join("x64/rc.exe"))
                .filter(|p| p.is_file())
                .max()
        })
        .unwrap_or_else(|| "rc.exe".into());
    let resource = out.with_file_name("desktop.rc");
    let template = include_str!("desktop.rc")
        .replace("@VERSION_LABEL@", &label)
        .replace(
            "@VERSION_TUPLE@",
            &format!("{},0", version.replace('.', ",")),
        );
    std::fs::write(&resource, template).expect("write versioned Windows resources");
    let status = Command::new(rc)
        .arg("/nologo")
        .arg("/fo")
        .arg(&out)
        .arg(resource)
        .status()
        .expect("Windows SDK resource compiler");
    assert!(
        status.success(),
        "Failed to build LiveTrans Windows resources"
    );
    println!(
        "cargo:rustc-link-arg-bin=livetrans-desktop={}",
        out.display()
    );
}
