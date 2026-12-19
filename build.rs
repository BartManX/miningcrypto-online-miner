fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/sph");
    // sphlib (MIT, Projet RNRT SAPHIR): the 15 core hashes and SHA-512 for MinotaurX
    // (native/sph/minotaurx.c, MIT, from AvianNetwork/minotaurx_hash).
    let sph_sources = [
        "minotaurx.c", "aes_helper.c", "blake.c", "bmw.c", "cubehash.c", "echo.c", "fugue.c", "groestl.c",
        "hamsi.c", "hamsi_helper.c", "jh.c", "keccak.c", "luffa.c", "shabal.c", "shavite.c", "simd.c",
        "skein.c", "whirlpool.c", "sha2big.c",
    ];
    cc::Build::new()
        .files(sph_sources.map(|f| format!("native/sph/{f}")))
        .include("native/sph")
        .opt_level(3)
        .warnings(false)
        .compile("mhsph");
    build_yespower();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ver = std::env::var("CARGO_PKG_VERSION").unwrap();
    let nums = ver.replace('.', ",") + ",0";
    let rc = format!(r#"1 ICON "{icon}"
1 VERSIONINFO
FILEVERSION {nums}
PRODUCTVERSION {nums}
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "MiningCrypto Online"
      VALUE "FileDescription", "MiningCrypto Online Miner"
      VALUE "FileVersion", "{ver}"
      VALUE "ProductName", "MiningCrypto Online Miner"
      VALUE "ProductVersion", "{ver}"
      VALUE "LegalCopyright", "miningcrypto.online"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#, icon = std::env::current_dir().unwrap().join("assets/icon.ico").display());
    let rc_path = out.join("app.rc");
    std::fs::write(&rc_path, rc).unwrap();
    let obj = out.join("app-res.o");
    let windres = std::env::var("WINDRES").unwrap_or_else(|_| "x86_64-w64-mingw32-windres".into());
    let ok = std::process::Command::new(&windres).arg(&rc_path).arg("-O").arg("coff").arg("-o").arg(&obj).status()
        .map(|s| s.success()).unwrap_or(false);
    if ok {
        println!("cargo:rustc-link-arg-bins={}", obj.display());
    } else {
        println!("cargo:warning=windres failed; building without an icon");
    }
}

/// Yespower 1.0 (Openwall, BSD-2): Korsh (N=256, r=8), MinotaurX leaf (N=2048, r=8) and the
/// MinotaurX wrapper (native/yespower/mh_yespower.c).
fn build_yespower() {
    println!("cargo:rerun-if-changed=native/yespower");
    cc::Build::new()
        .files(["yespower-opt.c", "sha256.c", "mh_yespower.c"].map(|f| format!("native/yespower/{f}")))
        .include("native/yespower")
        .opt_level(3)
        .flag_if_supported("-msse2")
        .flag_if_supported("-fomit-frame-pointer")
        .warnings(false)
        .compile("mhyespower");
}
