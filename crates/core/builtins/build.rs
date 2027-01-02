//! Enables `cfg(mln_opt_speed)` under `opt-level = "s" | "z"` on `rustc` 1.101+,
//! where `#[optimize(speed)]` is stable.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(mln_opt_speed)");
    println!("cargo::rerun-if-env-changed=OPT_LEVEL");
    if !matches!(std::env::var("OPT_LEVEL").as_deref(), Ok("s" | "z")) {
        return;
    }
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let Ok(out) = std::process::Command::new(rustc).arg("--version").output() else {
        return;
    };
    let ver = String::from_utf8_lossy(&out.stdout);
    let mut nums = ver.split_whitespace().nth(1).unwrap_or_default().split('.').filter_map(|p| p.parse::<u32>().ok());
    if let (Some(major), Some(minor)) = (nums.next(), nums.next())
        && (major, minor) >= (1, 101)
    {
        println!("cargo::rustc-cfg=mln_opt_speed");
    }
}
