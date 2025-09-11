import { createClient } from '@supabase/supabase-js';
import { pipeline } from '@xenova/transformers';
import express from 'express';
import dotenv from 'dotenv';
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const app = express();
app.use(express.json());

const supabaseUrl = process.env.SUPABASE_URL;
const supabaseKey = process.env.SUPABASE_ANON_KEY;
const supabase = createClient(supabaseUrl, supabaseKey);
const ai = new GoogleGenAI({apiKey:process.env.GEMINI_API_KEY});

// Load the model once when server starts
let generateEmbedding;

async function initializeModel() {
    console.log('Loading embedding model...');
    generateEmbedding = await pipeline('feature-extraction', 'Supabase/gte-small');
    console.log('Model loaded successfully!');
}

async function useEmbeddingfunc(body) {
    if (!generateEmbedding) {
        throw new Error('Embedding model not initialized');
    }
    
    const output = await generateEmbedding(body, {
        pooling: 'mean',
        normalize: true,
    });
    
    const embedding = Array.from(output.data);
    return embedding;
}

async function generateAnswer(question, context) {
  const prompt = `You are a helpful assistant. Answer the user's question based on the provided context documents. 

    Context Documents:
    ${context}

    User Question: ${question}

    Instructions:
    - Use ONLY the information from the context documents above
    - If the context doesn't contain enough information to answer the question, say so
    - Be specific and cite which document(s) you're referencing
    - Keep your answer concise but complete
    - If multiple documents are relevant, synthesize the information

    Answer:`;
  const response = await ai.models.generateContent({
    model: "gemini-2.5-flash",
    contents: `${prompt}`,
  });
  console.log(response.text);
  return response.text;
}

app.post('/embed', async (req, res) => {
    const { title, body } = req.body;
    
    // Validate input
    if (!title || !body) {
        return res.status(400).json({ 
            error: 'Both title and body are required' 
        });
    }
    
    try {
        const embedding = await useEmbeddingfunc(body);
        
        const { data, error } = await supabase
            .from('vector_test')
            .insert({
                title,
                body,
                embedding,
            });
            
        if (error) {
            throw error;
        }
        
        res.json({ data });
    } catch (error) {
        console.error('Error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.get('/match', async (req,res) => {
    const query = req.body;
    console.log(query.query)
    try {
        const embedding = await useEmbeddingfunc(query.query);
        const embeddingString = `[${embedding.join(',')}]`;
        const { data, error } = await supabase.rpc('match_documents', {
        query_embedding: embeddingString, 
        match_threshold: 0.78, 
        match_count: 2, 
        })
            
        if (error) {
            throw error;
        }
        
        res.json({ data });
    } catch (error) {
        console.error('Error:', error);
        res.status(500).json({ error: error.message });
    }
})

app.get('/', (req, res) => {
    res.status(200).send("Server is running!");
});

app.post('/ask', async (req, res) => {
  const { question } = req.body;
  
  if (!question) {
    return res.status(400).json({ error: 'Question is required' });
  }
  
  try {
    const queryEmbedding = await useEmbeddingfunc(question);
    const embeddingString = `[${queryEmbedding.join(',')}]`;
    
    const { data, error } = await supabase.rpc('match_documents', {
      query_embedding: embeddingString,
      match_threshold: 0.5,
      match_count: 3
    });
    
    if (error) throw error;
    
    if (!data || data.length === 0) {
      return res.json({ 
        answer: "I don't have information about that topic.",
        sources: []
      });
    }
    
    const context = data.map(doc => 
      `Title: ${doc.title}\nContent: ${doc.body}`
    ).join('\n\n');
    
    const answer = await generateAnswer(question, context);
    
    res.json({
      answer: answer,
      sources: data.map(doc => ({
        title: doc.title,
        similarity: doc.similarity
      }))
    });
    
  } catch (error) {
    console.error('Ask error:', error);
    res.status(500).json({ error: error.message });
  }
});


// Initialize model before starting server
initializeModel()
    .then(() => {
        app.listen(3000, () => {
            console.log('Server running on port 3000');
        });
    })
    .catch((error) => {
        console.error('Failed to initialize model:', error);
        process.exit(1);
    });