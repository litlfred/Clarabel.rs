use std::error::Error;

#[cfg(feature = "buildinfo")]
use vergen::*;

macro_rules! printinfo {
    ($($tokens: tt)*) => {
        println!("cargo:warning=\r\x1b[36;1m   {}", format!($($tokens)*))
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    config_python_blas();
    config_system_blas();

    #[cfg(feature = "buildinfo")]
    config_build_info()?;
    Ok(())
}

#[cfg(feature = "buildinfo")]
fn config_build_info() -> Result<(), Box<dyn Error>> {
    // NOTE: This will output everything, and requires all features enabled.
    // NOTE: See the specific builder documentation for configuration options.
    let build = BuildBuilder::all_build()?;
    let cargo = CargoBuilder::all_cargo()?;
    let rustc = RustcBuilder::all_rustc()?;
    let si = SysinfoBuilder::all_sysinfo()?;

    Emitter::default()
        .add_instructions(&build)?
        .add_instructions(&cargo)?
        .add_instructions(&rustc)?
        .add_instructions(&si)?
        .emit()?;

    Ok(())
}

fn config_python_blas() {
    // cfg(sdp_pyblas) is used to indicate that BLAS/LAPACK functions
    // should be taken from Python's scipy.  It will only be defined
    // for python builds that do not link to one of the blas/lapack
    // libraries provided by blas-src and lapack-src.
    println!("cargo:rustc-check-cfg=cfg(sdp_pyblas)");

    if cfg!(not(feature = "python")) {
        return;
    }

    if !cfg!(any(
        feature = "sdp-accelerate",
        feature = "sdp-netlib",
        feature = "sdp-openblas",
        feature = "sdp-mkl",
        feature = "sdp-r",
        feature = "sdp-system"
    )) {
        println!("cargo:rustc-cfg=sdp_pyblas");
        printinfo!("Python: compiling with python blas from scipy");
    } else {
        printinfo!("Python: compiling with local blas/lapack libraries");
    }
}

fn config_system_blas() {
    // feature "sdp-system": link the system libblas / liblapack directly,
    // instead of building one through blas-src / lapack-src.
    println!("cargo:rerun-if-env-changed=CLARABEL_BLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CLARABEL_BLAS_LIBS");
    println!("cargo:rerun-if-env-changed=CLARABEL_LAPACK_LIBS");
    if std::env::var_os("CARGO_FEATURE_SDP_SYSTEM").is_none() {
        return;
    }
    if let Ok(dir) = std::env::var("CLARABEL_BLAS_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
    }
    let lapack = std::env::var("CLARABEL_LAPACK_LIBS").unwrap_or_else(|_| "lapack".into());
    let blas = std::env::var("CLARABEL_BLAS_LIBS").unwrap_or_else(|_| "blas".into());
    // lapack first: it depends on blas
    for lib in lapack.split(',').chain(blas.split(',')) {
        let lib = lib.trim();
        if !lib.is_empty() {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
    }
}
