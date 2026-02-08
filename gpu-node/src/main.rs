mod gpu; // Register the module

use axum::{body::Bytes, extract::State, http::StatusCode, routing::post, Router};
use rand::RngExt;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::info;

use gpu::GpuService;


// Constants for this specific index
const DIMS: usize = 384;
const NUM_VECTORS: usize = 10_000;
const EXPECTED_BYTES: usize = DIMS * 4;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {

    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .without_time()
        .with_target(false)
        .init();

    info!("--- Starting Neural Search GPU Node ---");

    info!("Generating random index data...");
    let mut rng = rand::rng();
    let host_vectors: Vec<f32> = (0..NUM_VECTORS * DIMS).map(|_| rng.random()).collect();

    // 2. Initialize GPU Service
    // This blocks until the GPU is ready and data is uploaded.
    let gpu_service = GpuService::new(&host_vectors, DIMS)?;
    let shared_state = Arc::new(gpu_service);

    // 3. Start Server
    let app = Router::new()
        .route("/search", post(search_handler))
        .with_state(shared_state);

    let listener = TcpListener::bind("0.0.0.0:3000").await?;
    info!("✅ Ready! Listening on 0.0.0.0:3000");
    axum::serve(listener, app).await?;

    Ok(())
}

async fn search_handler(
    State(gpu): State<Arc<GpuService>>,
    body: Bytes,
) -> Result<String, StatusCode> {

    //info!("Received search request with {} bytes", body.len());

    // 1. Validation
    if body.len() != EXPECTED_BYTES {
        return Err(StatusCode::BAD_REQUEST);
    }

    // HYBRID ALIGNMENT CHECK
    // 1. Get the raw pointer
    let ptr = body.as_ptr();
    
    // 2. Check alignment: Is the address divisible by 4?
    // (align_of::<f32>() is 4)
    let is_aligned = (ptr as usize) % std::mem::align_of::<f32>() == 0;

    let result = if is_aligned {
        // --- FAST PATH (Zero Copy) ---
        // The pointer is aligned, so we can safely cast it.
        let query_slice = unsafe {
            std::slice::from_raw_parts(ptr as *const f32, DIMS)
        };
        gpu.search(query_slice)
    } else {
        // --- SAFE PATH (Copy) ---
        // The pointer is misaligned (rare). We must copy to a new Vec.
        let query_vec: Vec<f32> = body
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        gpu.search(&query_vec)
    };


    // 3. Execute Search
    match result {
        Ok((idx, score)) => Ok(format!("{{\"id\": {}, \"score\": {:.4}}}", idx, score)),
        Err(_) => Err(StatusCode::INTERNAL_SERVER_ERROR)
    }
}
