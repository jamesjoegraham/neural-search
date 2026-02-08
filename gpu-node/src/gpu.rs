use cudarc::driver::{CudaContext, CudaSlice, DriverError, LaunchConfig, PushKernelArg, CudaFunction};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;
use std::time::Instant;
use tracing::info;

pub struct GpuService {
    // Keep context alive
    ctx: Arc<CudaContext>,
    // The massive VRAM index
    vectors_dev: CudaSlice<f32>,
    // Stored kernel
    kernel: CudaFunction,
    dims: usize,
    num_vectors: usize,
}

impl GpuService {
    pub fn new(host_vectors: &[f32], dims: usize) -> Result<Self, DriverError> {
        // Initialize CUDA Context
        let ctx = CudaContext::new(0)?;

        let ptx_path = env!("FINAL_PTX_PATH");
        let ptx = Ptx::from_file(ptx_path);

        let module = ctx.load_module(ptx)?;
        let kernel = module.load_function("cosine_similarity")?;

        // Allocate and copy vectors to GPU
        let stream = ctx.default_stream();
        println!("Uploading {} vectors to VRAM...", host_vectors.len() / dims);
        let vectors_dev = stream.clone_htod(host_vectors)?;

        stream.synchronize()?;

        Ok(GpuService {
            ctx,
            vectors_dev,
            kernel,
            dims,
            num_vectors: host_vectors.len() / dims,
        })
    }

    /// The Hot Path: Takes a query vector, runs CUDA, returns (index, score)
    pub fn search(&self, query: &[f32]) -> Result<(usize, f32), DriverError> {

        let start = Instant::now();

        let stream = self.ctx.default_stream();

        // 2. Allocate Query & Results on GPU (Per Request)
        // Optimization: In the future, use a "Memory Pool" to avoid this malloc per request.
        let query_dev = stream.clone_htod(query)?;
        let mut scores_dev = stream.alloc_zeros::<f32>(self.num_vectors)?;

        // 3. Launch Kernel
        let cfg = LaunchConfig::for_num_elems(self.num_vectors as u32);

        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&query_dev)
                .arg(&self.vectors_dev) // Read from persistent index
                .arg(&mut scores_dev) // Write to temp scores
                .arg(&(self.dims as i32))
                .arg(&(self.num_vectors as i32))
                .launch(cfg)
        }?;

        // 4. Download Results
        let scores_host = stream.clone_dtoh(&scores_dev)?;

        // 5. CPU Reduction (Find Max)
        // For 10k items, CPU sort is instant. For 10M, we would do this on GPU (cub::DeviceReduce).
        let (max_idx, max_score) = scores_host
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap();

        let duration = start.elapsed();
        //info!("Search completed in {:.2?} (GPU + CPU)", duration);

        Ok((max_idx, *max_score))
    }
}
