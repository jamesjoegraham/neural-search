use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
};
use std::sync::Arc;
use crate::gpu::GpuService;

// Public so main.rs can use it for file validation too
pub const DIMS: usize = 384; 
const EXPECTED_BYTES: usize = DIMS * 4;

pub async fn search(
    State(gpu): State<Arc<GpuService>>,
    body: Bytes,
) -> Result<String, StatusCode> {

    tracing::info!("Received search request with {} bytes", body.len());

    // 1. Validation
    if body.len() != EXPECTED_BYTES {
        return Err(StatusCode::BAD_REQUEST);
    }

    // 2. Hybrid Alignment Check (The "Safe-Fast" Pattern)
    // We check if the incoming byte buffer is already aligned to 4 bytes.
    let ptr = body.as_ptr();
    let is_aligned = (ptr as usize) % std::mem::align_of::<f32>() == 0;

    let result = if is_aligned {
        // --- FAST PATH (Zero Copy) ---
        // The network buffer happened to be aligned. We cast it directly.
        let query_slice = unsafe {
            std::slice::from_raw_parts(ptr as *const f32, DIMS)
        };
        gpu.search(query_slice)
    } else {
        // --- SAFE PATH (Copy) ---
        // The buffer was unaligned. We copy it to a new vector (which guarantees alignment).
        let query_vec: Vec<f32> = body
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        gpu.search(&query_vec)
    };

    // 3. Response
    match result {
        Ok((idx, score)) => Ok(format!("{{\"id\": {}, \"score\": {:.4}}}", idx, score)),
        Err(_) => Err(StatusCode::INTERNAL_SERVER_ERROR)
    }
}