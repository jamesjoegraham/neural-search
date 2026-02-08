mod embedder;
mod indexer;
mod parser;

use std::io::{self, Write};
use std::time::Instant;

use anyhow::Result;
use byteorder::{LittleEndian, WriteBytesExt};
use reqwest::blocking::Client;
use tantivy::{ReloadPolicy, schema::{TantivyDocument, Value}};

use crate::embedder::Embedder;
use crate::indexer::Indexer;

const DATA_PATH: &str = "data/arxiv.jsonl";
const IDX_DIR: &str = "idx";
const VECTORS_FILE: &str = "vectors.bin";
const GPU_URL: &str = "http://localhost:3000/search";

fn main() -> Result<()> {
    println!("--- 🧠 Neural Search Node A (Refactored) ---");

    // 1. Initialize Components
    let embedder = Embedder::new()?;
    let index = Indexer::build_or_open(DATA_PATH, IDX_DIR, VECTORS_FILE, &embedder)?;

    // 2. Setup Searcher
    let reader = index.reader_builder().reload_policy(ReloadPolicy::Manual).try_into()?;
    let searcher = reader.searcher();
    let schema = index.schema();
    let title_field = schema.get_field("title").unwrap();
    
    let http_client = Client::new();

    // 3. Search Loop
    loop {
        print!("\nQuery> ");
        io::stdout().flush()?;
        let mut query = String::new();
        io::stdin().read_line(&mut query)?;
        let query = query.trim();
        if query.is_empty() { continue; }

        let start = Instant::now();
        
        // A. Embed
        println!("🔍 Embedding...");
        let vector = embedder.embed(query)?;

        // B. Send to GPU
        let mut bytes = Vec::with_capacity(384 * 4);
        for val in vector {
            bytes.write_f32::<LittleEndian>(val)?;
        }

        match http_client.post(GPU_URL).body(bytes).send() {
            Ok(resp) => {
                if let Ok(json) = resp.json::<serde_json::Value>() {
                    let doc_id = json["id"].as_u64().unwrap_or(0) as u32;
                    let score = json["score"].as_f64().unwrap_or(0.0);

                    println!("✨ Match: DocID {} (Score: {:.4})", doc_id, score);
                    
                    // C. Retrieve Text
                    let addr = tantivy::DocAddress::new(0, doc_id);
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                        let title = doc.get_first(title_field)
                            .and_then(|v| v.as_str())
                            .unwrap_or("???");
                        println!("📖 Title: {}", title);
                    }
                }
            },
            Err(_) => println!("❌ GPU Node Offline"),
        }
        
        println!("⏱️  Time: {:.2?}", start.elapsed());
    }
}