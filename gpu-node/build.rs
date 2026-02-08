use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/kernels/similarity.cu");

    // 1. Get the Output Directory (Provided by Cargo)
    let out_dir = env::var("OUT_DIR").unwrap();
    let ptx_path = PathBuf::from(&out_dir).join("similarity.ptx");

    // 2. Compile CUDA Kernel to PTX
    let status = Command::new("nvcc")
        .args(&[
            "-ptx",
            "-o",
            ptx_path.to_str().unwrap(),
            "src/kernels/similarity.cu",
            // was
            "-arch=sm_89", // RTX 4060 (Ada Lovelace)
                           //"-arch=sm_75",
        ])
        .status()
        .expect("Failed to execute nvcc");

    if !status.success() {
        panic!("NVCC compilation failed!");
    }

    // 3. EXPORT THE PATH (The Magic Step)
    // This tells rustc to create a compile-time variable named FINAL_PTX_PATH
    println!("cargo:rustc-env=FINAL_PTX_PATH={}", ptx_path.display());
}
