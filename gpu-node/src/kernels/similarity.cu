extern "C" __global__ void cosine_similarity(
    const float* __restrict__ query,    // Use __restrict__ to tell compiler pointers don't overlap
    const float* __restrict__ vectors,
    float* __restrict__ scores,
    int dims,
    int num_vectors
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors) return;

    float dot_product = 0.0f;
    
    // 1. Reinterpret pointers as float4 (Vector of 4 floats)
    // This trick forces the GPU to use 128-bit load instructions (ld.global.v4.f32)
    const float4* query_v4 = reinterpret_cast<const float4*>(query);
    const float4* vectors_v4 = reinterpret_cast<const float4*>(vectors + (idx * dims));

    // 2. Loop 4x faster (stride is now dims / 4)
    int vec_loops = dims / 4; 

    for (int i = 0; i < vec_loops; i++) {
        float4 q = query_v4[i];       // ONE instruction loads 4 floats
        float4 v = vectors_v4[i];     // ONE instruction loads 4 floats
        
        // Manually unrolled math
        dot_product += q.x * v.x;
        dot_product += q.y * v.y;
        dot_product += q.z * v.z;
        dot_product += q.w * v.w;
    }

    // 3. Handle Clean up (if dims is not divisible by 4)
    // (Skipped for this demo assuming 384 is divisible by 4)

    scores[idx] = dot_product;
}