mod gpu;
mod handler;

use axum::{routing::post, Router};
use std::fs::File;
use std::io::Read;
use std::sync::Arc;
use tokio::net::TcpListener;

// Point this to wherever Node A saved vectors.bin
const VECTORS_PATH: &str = "../search-node/vectors.bin"; 

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {

    // make pretty, remove long timestamps, and set log level to INFO
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    println!("--- 🚀 Neural Search Node B (GPU Service) ---");

    // 1. Load Vectors
    println!("📂 Loading vectors from '{}'...", VECTORS_PATH);
    let mut file = File::open(VECTORS_PATH).map_err(|_| {
        format!("Could not find '{}'! Run Node A first to generate it.", VECTORS_PATH)
    })?;

    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    // 2. Validate Data Integrity
    let num_bytes = buffer.len();
    let num_floats = num_bytes / 4;
    
    if num_bytes % 4 != 0 {
        panic!("❌ File corrupted: Byte count {} is not divisible by 4.", num_bytes);
    }
    // We use the constant from handler.rs to ensure they agree
    if num_floats % handler::DIMS != 0 {
        panic!("❌ File corrupted: Float count {} is not divisible by {}.", num_floats, handler::DIMS);
    }

    let num_vectors = num_floats / handler::DIMS;
    println!("✅ Loaded {} vectors ({:.2} MB)", num_vectors, num_bytes as f64 / 1024.0 / 1024.0);

    // 3. Prepare Data for GPU
    let host_vectors: Vec<f32> = buffer
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();

    // 4. Upload to VRAM
    println!("⚡ Uploading to GPU VRAM...");
    let gpu_service = gpu::GpuService::new(&host_vectors, handler::DIMS)?;
    let shared_state = Arc::new(gpu_service);

    // 5. Start Server
    let app = Router::new()
        .route("/search", post(handler::search))
        .with_state(shared_state);

    let listener = TcpListener::bind("0.0.0.0:3000").await?;
    println!("✅ System Ready! Listening on 0.0.0.0:3000");
    
    axum::serve(listener, app).await?;

    Ok(())
}