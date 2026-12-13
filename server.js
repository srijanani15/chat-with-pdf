import crypto from 'node:crypto';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { getDocumentProxy, extractText } from 'unpdf';
import { pipeline } from '@huggingface/transformers';
import Groq from 'groq-sdk';

// ---------- Settings: the key comes from .env (or Render's Environment settings) ----------
const GROQ_API_KEY = process.env.GROQ_API_KEY;
const PORT = process.env.PORT || 3000;

// The embedding model loads once, the first time it is needed
let embedder = null;
async function toNumbers(texts) {
  if (!embedder) embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  const numbers = [];
  for (let i = 0; i < texts.length; i += 32) {
    // 32 chunks at a time, so big PDFs don't use too much memory
    const output = await embedder(texts.slice(i, i + 32), { pooling: 'mean', normalize: true });
    numbers.push(...output.tolist());
  }
  return numbers;
}

function distance(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return 1 - dot; // 0 = same meaning, 2 = opposite meaning
}

// Every PDF gets its own store, so chunks from different PDFs never mix.
// Each PDF is read, cut and stored only once, then kept here.
const prepared = new Map();

// ---------- Steps 4, 5, 6: read, cut, store (done once per PDF) ----------
async function prepare(pdfBytes) {
  // STEP 4: READ the PDF
  const pdf = await getDocumentProxy(new Uint8Array(pdfBytes));
  const { totalPages, text } = await extractText(pdf, { mergePages: true });

  // STEP 5: CUT into chunks
  // Short text (like story.pdf): 100 characters, 20 overlap. Real PDFs: 1000 characters, 200 overlap.
  const [size, step] = text.length < 3000 ? [100, 80] : [1000, 800];
  const chunks = [];
  for (let i = 0; i < text.length; i += step) {
    chunks.push(text.slice(i, i + size));
  }

  // STEP 6: STORE (turn each chunk into embeddings and keep them)
  const vectors = chunks.length ? await toNumbers(chunks) : [];
  const store = chunks.map((chunk, i) => ({ id: i, text: chunk, numbers: vectors[i] }));

  return { pages: totalPages, characters: text.length, chunks, store };
}

// ---------- Steps 7 and 8: search, then ask ----------
async function ask(question, store) {
  // STEP 7: SEARCH (find the closest chunks, no AI yet)
  const [questionNumbers] = await toNumbers([question]);
  const found = store
    .map((item) => ({ text: item.text, distance: distance(questionNumbers, item.numbers) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3);
  const picked = found.slice(0, 2).map((f) => f.text);

  // STEP 8: ASK (send only the picked chunks + question to the LLM)
  const notes = picked.join('\n\n');
  const prompt = `Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
${notes}

Question: ${question}`;

  try {
    const ai = new Groq({ apiKey: GROQ_API_KEY });
    const response = await ai.chat.completions.create({
      model: 'openai/gpt-oss-20b',
      messages: [{ role: 'user', content: prompt }],
    });
    return { question, answer: response.choices[0].message.content, error: false, found };
  } catch {
    return {
      question,
      answer: "Couldn't reach the AI. Check that GROQ_API_KEY is set correctly in your .env file.",
      error: true,
      found,
    };
  }
}

// ---------- The web server ----------
const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 20 * 1024 * 1024 } });
app.use(express.json());
// Serve the page from the public folder next to this file (works from any terminal folder)
app.use(express.static(path.join(import.meta.dirname, 'public')));

app.post('/api/upload', upload.single('pdf'), async (req, res) => {
  if (!req.file) return res.status(400).json({ message: 'Please choose a PDF file.' });
  try {
    const fileId = crypto.createHash('md5').update(req.file.buffer).digest('hex').slice(0, 16);
    if (!prepared.has(fileId)) {
      prepared.set(fileId, await prepare(req.file.buffer));
      if (prepared.size > 20) prepared.delete(prepared.keys().next().value); // keep memory small
    }
    const p = prepared.get(fileId);
    res.json({
      fileId,
      pages: p.pages,
      characters: p.characters,
      totalChunks: p.chunks.length,
      stored: p.store.length,
      chunks: p.chunks.slice(0, 50),
    });
  } catch {
    res.status(400).json({ message: "Couldn't read this file. Make sure it is a real PDF." });
  }
});

app.post('/api/ask', async (req, res) => {
  const p = prepared.get(req.body.fileId);
  if (!p) return res.status(400).json({ message: 'Please upload the PDF again.' });
  res.json(await ask(req.body.question, p.store));
});

app.listen(PORT, (error) => {
  if (error) {
    console.error(`Port ${PORT} is busy: the app is probably already running. Press Ctrl+C in that terminal, or just open the Ports tab.`);
    process.exit(1);
  }
  console.log(`Open http://localhost:${PORT}`);
});