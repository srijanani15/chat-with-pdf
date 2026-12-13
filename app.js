import { readFile } from 'node:fs/promises';
import { getDocumentProxy, extractText } from 'unpdf';
import { pipeline } from '@huggingface/transformers';
import Groq from 'groq-sdk';


// STEP 4: READ the PDF
const buffer = await readFile('story.pdf');
const pdf = await getDocumentProxy(new Uint8Array(buffer));
const { totalPages, text } = await extractText(pdf, { mergePages: true });

console.log('Pages:', totalPages);
console.log('Characters:', text.length);
// STEP 5: CUT into chunks (100 characters each, 20 overlap)
const chunks = [];
for (let i = 0; i < text.length; i += 80) {
  chunks.push(text.slice(i, i + 100));
}

console.log('Chunks:', chunks.length);
chunks.forEach((c, n) => console.log(`Chunk ${n}:`, c));
// STEP 6: STORE (turn each chunk into numbers and keep them)
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');

async function toNumbers(texts) {
  const output = await embedder(texts, { pooling: 'mean', normalize: true });
  return output.tolist();
}

const vectors = await toNumbers(chunks);
const store = chunks.map((chunk, i) => ({ id: i, text: chunk, numbers: vectors[i] }));

console.log('Stored:', store.length);
console.log('Numbers per chunk:', store[0].numbers.length);
// STEP 7: SEARCH (find the closest chunks, no AI yet)
function distance(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return 1 - dot; // 0 = same meaning, 2 = opposite meaning
}

const question = 'What did Meena found?';
const [questionNumbers] = await toNumbers([question]);

const results = store
  .map((item) => ({ text: item.text, distance: distance(questionNumbers, item.numbers) }))
  .sort((a, b) => a.distance - b.distance);

console.log('\nQuestion:', question);
console.log('\nAll chunks and their distance (smaller = closer):');
for (const r of results) {
  console.log('Distance:', r.distance.toFixed(3), '|', r.text);
}

const picked = results.slice(0, 2).map((r) => r.text);
console.log('\nWe picked the closest 2:');
for (const doc of picked) console.log('->', doc);
// STEP 8: ASK (send only the 2 picked chunks + question to the AI)
const ai = new Groq({ apiKey: process.env.GROQ_API_KEY });

const notes = picked.join('\n\n');
const prompt = `Answer ONLY using these notes.
If the answer is not in the notes, say "Not in your notes."

Notes:
${notes}

Question: ${question}`;

const response = await ai.chat.completions.create({
  model: 'openai/gpt-oss-20b',
  messages: [{ role: 'user', content: prompt }],
});

console.log('\nAnswer:', response.choices[0].message.content);