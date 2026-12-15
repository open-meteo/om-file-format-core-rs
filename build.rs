fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(export_c_abi)");
    // Cargo unifies features across dependencies. Comparisons link another
    // provider of the same symbols, even when a consumer enables defaults.
    if cfg!(all(feature = "c-abi", not(feature = "benchmark-no-export"))) {
        println!("cargo::rustc-cfg=export_c_abi");
    }
}
