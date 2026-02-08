use std::{fs::File, io::{BufRead, BufReader}};
use serde::Deserialize;
use anyhow::Result;

#[derive(Deserialize)]
pub struct WikiArticle {
    pub title: String,
    pub body: String,
}

// Now accepts a generic callback function (closure)
// This lets main.rs say: "Here is what to do with each article"
pub fn parse_jsonl<F>(filename: &str, mut callback: F) -> Result<usize> 
where 
    F: FnMut(WikiArticle) -> Result<()>
{
    let file = File::open(filename).map_err(|_| anyhow::anyhow!("Could not open {}", filename))?;
    let reader = BufReader::new(file);
    let mut count = 0;

    for line in reader.lines() {
        let line_content = line?;
        if let Ok(article) = serde_json::from_str::<WikiArticle>(&line_content) {
            callback(article)?;
            count += 1;
            if count % 100 == 0 {
                print!("\rParsed {} docs...", count);
                use std::io::Write;
                std::io::stdout().flush()?;
            }
        }
    }
    println!("\nDone. Total parsed: {}", count);
    Ok(count)
}