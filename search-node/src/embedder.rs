use anyhow::Result;
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

pub struct Embedder {
    model: TextEmbedding,
}

impl Embedder {
    pub fn new() -> Result<Self> {
        println!("⏳ Loading Embedding Model (MiniLM-L6-v2)...");
        
        let mut options = InitOptions::default();
        options.model_name = EmbeddingModel::AllMiniLML6V2;
        options.show_download_progress = true;

        let model = TextEmbedding::try_new(options)?;
        
        println!("✅ Model Loaded.");
        Ok(Self { model })
    }

    // Change single embed to reuse batch logic (optional but clean)
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let embeddings = self.model.embed(vec![text], None)?;
        Ok(embeddings[0].clone())
    }

    // NEW: Expose batch embedding
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let embeddings = self.model.embed(texts.to_vec(), None)?;
        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embed() {
        let embedder = Embedder::new().unwrap();
        let vector = embedder.embed("Hello, world!").unwrap();
        assert!(!vector.is_empty());
    }
    
    #[test]
    fn test_embed_batch() {
        let embedder = Embedder::new().unwrap();
        let texts = vec!["Hello, world!".to_string(), "Goodbye, world!".to_string()];
        let vectors = embedder.embed_batch(&texts).unwrap();
        assert_eq!(vectors.len(), texts.len());
        assert!(!vectors[0].is_empty());
        assert!(!vectors[1].is_empty());
    }
}