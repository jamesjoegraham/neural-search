use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use reqwest::blocking::Client;

const DIMS: usize = 384;
const CONCURRENCY: usize = 50; // 50 simultaneous clients
const DURATION_SECS: u64 = 10; // Run for 10 seconds

fn main() {
    println!("--- 🚀 Starting GPU Benchmark ---");
    println!("Targets: http://localhost:3000/search");
    println!("Clients: {}", CONCURRENCY);
    
    // 1. Pre-generate a 'deck' of random requests
    // We do this upfront so we test the NETWORK and GPU, not our ability to run rand()
    println!("Pre-generating test vectors...");
    let client = Client::new();
    
    // Create a shared payload to reuse (just raw bytes)
    // In a real test, we might rotate these, but for throughput, one is fine.
    let payload: Vec<u8> = (0..DIMS)
        .flat_map(|_| rand::random::<f32>().to_le_bytes().to_vec())
        .collect();

    // 2. Synchronization
    let counter = Arc::new(AtomicUsize::new(0));
    let start_signal = Arc::new(std::sync::Barrier::new(CONCURRENCY + 1));
    let mut handles = vec![];

    // 3. Spawn Threads
    for _ in 0..CONCURRENCY {
        let client = client.clone();
        let payload = payload.clone();
        let counter = counter.clone();
        let start_signal = start_signal.clone();

        handles.push(thread::spawn(move || {
            // Wait for the starting gun
            start_signal.wait();
            
            let start = Instant::now();
            while start.elapsed().as_secs() < DURATION_SECS {
                // Send the RAW BYTES
                let res = client.post("http://localhost:3000/search")
                    .body(payload.clone()) // minimal copy
                    .send();

                if let Ok(resp) = res {
                    if resp.status().is_success() {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    // 4. Start the Test
    println!("Load generated. Starting benchmark for {}s...", DURATION_SECS);
    start_signal.wait(); // Fire the starting gun
    let start_time = Instant::now();

    // 5. Wait for threads (we just sleep here, threads will stop themselves)
    thread::sleep(Duration::from_secs(DURATION_SECS));

    // 6. Report
    let total_reqs = counter.load(Ordering::Relaxed);
    let elapsed = start_time.elapsed().as_secs_f64();
    let qps = total_reqs as f64 / elapsed;

    println!("---------------------------------");
    println!("Total Requests: {}", total_reqs);
    println!("Elapsed Time:   {:.2}s", elapsed);
    println!("Throughput:     {:.2} req/sec", qps);
    println!("---------------------------------");
}