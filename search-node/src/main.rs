use std::io::{self, Write};

use memory_stats::memory_stats;
use tantivy::collector::TopDocs;
use tantivy::query::{QueryParser};
use tantivy::schema::{IndexRecordOption, Schema, TextFieldIndexing, TextOptions, Value};
use tantivy::tokenizer::{Language, LowerCaser, SimpleTokenizer, Stemmer, StopWordFilter, TextAnalyzer};
use tantivy::{Index, IndexWriter};

use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

use crate::parser::parse_documents;




mod parser;
mod embedder;


fn print_memory(stage: &str) {
    if let Some(usage) = memory_stats() {
        println!(
            "[{}] Physical Memory: {:.2} MB",
            stage,
            usage.physical_mem as f64 / 1024.0 / 1024.0
        );
    } else {
        println!("[{}] Couldn't get memory stats", stage);
    }
}

fn save_results(title: &str, body: &str) {
    // ensure ./results directory exists, if not create
     std::fs::create_dir_all("./results").expect("Could not create results directory");

     let filename = format!("./results/{}.md", title.replace("/", "_"));
     std::fs::write(&filename, body).expect("Could not write file");
    // save file to .{title}.md

}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    print_memory("Start");


    println!("Loading Embedding Model...");
    let mut options = InitOptions::default();
    options.model_name = EmbeddingModel::AllMiniLML6V2; // Standard, fast model
    options.show_download_progress = true;

    let mut schema_builder = Schema::builder();
    
    // 2. Define "Smart" Indexing Options
    // This tells Tantivy: "Don't just store the text. Store the positions of words 
    // (for phrase queries) and store term frequencies (for BM25)."
    let text_indexing = TextFieldIndexing::default()
        .set_tokenizer("en_stem") // <--- THE MAGIC SAUCE
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);

    let text_options = TextOptions::default()
        .set_indexing_options(text_indexing)
        .set_stored(); // We still want to retrieve the original text to display

    let title_field = schema_builder.add_text_field("title", text_options.clone());
    let body_field = schema_builder.add_text_field("body", text_options);

    let schema = schema_builder.build();

    // 2. Create the Index (In Memory for this example)
    let index = Index::create_in_ram(schema.clone());
    print_memory("Index Created");

    let tokenizer_manager = index.tokenizers();
    let en_stem = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .filter(StopWordFilter::new(Language::English).unwrap()) // Removes "the", "is", "a"
        .filter(Stemmer::new(Language::English))
        .build();
    
    tokenizer_manager.register("en_stem", en_stem);

    // 3. Indexing Documents
    let mut index_writer: IndexWriter = index.writer(100_000_000)?; // 50MB buffer
    
    parse_documents("data/arxiv.jsonl", &mut index_writer, title_field, body_field).unwrap();

    // Commit to make documents visible
    index_writer.commit()?;
    print_memory("After Indexing");
    

    // 4. Searching (The Retrieval)
    let reader = index.reader()?;
    let searcher = reader.searcher();
    print_memory("Searcher Ready");

    let query_parser = QueryParser::for_index(&index, vec![title_field, body_field]);

    loop {
        let mut query = String::with_capacity(15);
        print!("Query: ");
        let _ = io::stdout().flush().unwrap();
        io::stdin().read_line(&mut query).expect("Could not read line!");
        let trimmed_query = query.trim();

        if trimmed_query.is_empty() { continue; }

        let query = query_parser.parse_query(trimmed_query);

        match query {
            Ok(q) => {
                let top_docs = searcher.search(&q, &TopDocs::with_limit(10))?;
                
                println!("--- Search Results ({} docs found) ---", top_docs.len());
                for (_score, doc_address) in top_docs {
                    let retrieved_doc: tantivy::TantivyDocument = searcher.doc(doc_address)?;
                    // Helper to print first value of title
                    let title_val = retrieved_doc.get_first(title_field)
                        .and_then(|v| v.as_str())
                        .unwrap_or("<no title>");
                    let body_val = retrieved_doc.get_first(body_field).unwrap().as_str().unwrap();
                    println!("Found: {}", title_val);
                    save_results(title_val, body_val);
                }
            },
            Err(e) => println!("Query Syntax Error: {}", e),
        }

    }

}