import { createClient } from '@supabase/supabase-js';
import { pipeline } from '@xenova/transformers';
import express from 'express';
import dotenv from 'dotenv';

dotenv.config();

const app = express();
app.use(express.json());

const supabaseUrl = process.env.SUPABASE_URL;
const supabaseKey = process.env.SUPABASE_ANON_KEY;
const supabase = createClient(supabaseUrl, supabaseKey);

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