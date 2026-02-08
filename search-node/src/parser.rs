use std::{fs::File, io::{self, BufRead, BufReader, Write}, time::Instant};

use serde::Deserialize;
use tantivy::{IndexWriter, doc, schema::Field};



// Matches the JSONL structure from the Python script
#[derive(Deserialize)]
struct WikiArticle {
    title: String,
    body: String,
}


pub fn parse_documents(filename: &str, index_writer: &mut IndexWriter, title_field: Field, body_field: Field) -> Result<(), String> {

    println!("Starting Indexing...");
    let start = Instant::now();
    let file = File::open(filename).expect("Could not open arxiv.jsonl");
    let reader = BufReader::new(file);

    let mut count = 0;
    
    // STREAMING: Read line by line, don't load whole file into RAM
    for line in reader.lines() {
        let line_content = line.map_err(|e| e.to_string())?;
        if let Ok(article) = serde_json::from_str::<WikiArticle>(&line_content) {
            
            index_writer.add_document(doc!(
                title_field => article.title,
                body_field => article.body
            )).map_err(|e| e.to_string())?;

            count += 1;
            if count % 10_000 == 0 {
                print!("\rIndexed {} documents...", count);
                io::stdout().flush().unwrap();
            }
        }
    }

    let duration = start.elapsed();
    println!("Done! Indexed {} docs in {:.2?}", count, duration);

    Ok(())

}