use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use anyhow::Result;
use byteorder::{LittleEndian, WriteBytesExt};
use tantivy::schema::{IndexRecordOption, Schema, TextFieldIndexing, TextOptions};
use tantivy::{doc, Index};

use crate::embedder::Embedder;
use crate::parser;

const BATCH_SIZE: usize = 100;

pub struct Indexer;

impl Indexer {
    pub fn build_or_open(
        data_path: &str, 
        idx_dir: &str, 
        vectors_file: &str, 
        embedder: &Embedder
    ) -> Result<Index> {
        
        let (schema, title_field, body_field) = Self::create_schema();

        if Path::new(idx_dir).exists() {
            println!("📂 Found existing index in '{}'. Loading...", idx_dir);
            let index = Index::open_in_dir(idx_dir)?;
            Self::register_tokenizer(&index);
            return Ok(index);
        }

        println!("⚠️ Index not found. Starting Build Phase (Batched)...");
        fs::create_dir_all(idx_dir)?;
        
        let index = Index::create_in_dir(idx_dir, schema.clone())?;
        Self::register_tokenizer(&index);

        let mut index_writer = index.writer(50_000_000)?;
        let mut vector_writer = BufWriter::new(File::create(vectors_file)?);

        if !Path::new(data_path).exists() {
            anyhow::bail!("Data file '{}' missing!", data_path);
        }

        // --- BATCHING PIPELINE ---
        let mut current_batch_bodies = Vec::with_capacity(BATCH_SIZE);
        let mut current_batch_titles = Vec::with_capacity(BATCH_SIZE);
        let mut total_processed = 0;

        // Note: parser::parse_jsonl must accept the closure signature used here
        parser::parse_jsonl(data_path, |article| {
            current_batch_bodies.push(article.body.clone());
            current_batch_titles.push(article.title.clone());

            if current_batch_bodies.len() >= BATCH_SIZE {
                Self::process_batch(
                    &mut index_writer, 
                    &mut vector_writer, 
                    embedder, 
                    &current_batch_bodies, 
                    &current_batch_titles,
                    title_field, 
                    body_field
                )?;
                total_processed += current_batch_bodies.len();
                print!("\r⚡ Processed {} docs...", total_processed);
                std::io::stdout().flush()?;
                
                current_batch_bodies.clear();
                current_batch_titles.clear();
            }
            Ok(())
        })?;

        // Flush remaining
        if !current_batch_bodies.is_empty() {
            Self::process_batch(
                &mut index_writer, 
                &mut vector_writer, 
                embedder, 
                &current_batch_bodies, 
                &current_batch_titles,
                title_field, 
                body_field
            )?;
            println!("\r⚡ Processed {} docs... Done.", total_processed + current_batch_bodies.len());
        }

        index_writer.commit()?;
        vector_writer.flush()?;
        
        println!("✅ Indexing Complete.");
        Ok(index)
    }

    fn process_batch(
        index_writer: &mut tantivy::IndexWriter,
        vector_writer: &mut BufWriter<File>,
        embedder: &Embedder,
        bodies: &[String],
        titles: &[String],
        title_field: tantivy::schema::Field,
        body_field: tantivy::schema::Field,
    ) -> Result<()> {
        
        let batch_embeddings = embedder.embed_batch(bodies)?;

        for (i, embedding) in batch_embeddings.iter().enumerate() {
            // FIX: Explicitly clone to variables so doc! macro knows the type
            let t = titles[i].clone();
            let b = bodies[i].clone();

            index_writer.add_document(doc!(
                title_field => t,
                body_field => b
            ))?;

            for val in embedding {
                vector_writer.write_f32::<LittleEndian>(*val)?;
            }
        }

        Ok(())
    }

    fn create_schema() -> (Schema, tantivy::schema::Field, tantivy::schema::Field) {
        let mut builder = Schema::builder();
        let text_indexing = TextFieldIndexing::default()
            .set_tokenizer("en_stem")
            .set_index_option(IndexRecordOption::WithFreqsAndPositions);
        let text_options = TextOptions::default()
            .set_indexing_options(text_indexing)
            .set_stored();
        let title = builder.add_text_field("title", text_options.clone());
        let body = builder.add_text_field("body", text_options);
        (builder.build(), title, body)
    }

    fn register_tokenizer(index: &Index) {
        let manager = index.tokenizers();
        if manager.get("en_stem").is_none() {
            let en_stem = tantivy::tokenizer::TextAnalyzer::builder(tantivy::tokenizer::SimpleTokenizer::default())
                .filter(tantivy::tokenizer::LowerCaser)
                .filter(tantivy::tokenizer::StopWordFilter::new(tantivy::tokenizer::Language::English).unwrap())
                .filter(tantivy::tokenizer::Stemmer::new(tantivy::tokenizer::Language::English))
                .build();
            manager.register("en_stem", en_stem);
        }
    }
}