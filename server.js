require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
const { GoogleGenAI } = require('@google/genai');

const app = express();
app.use(cors());
app.use(express.json({ limit: '2mb' }));
app.use(express.static(path.join(__dirname, 'public')));

const DATA_DIR = path.join(__dirname, 'data');
const MEMORY_FILE = path.join(DATA_DIR, 'memory.json');
const PROFILE_FILE = path.join(DATA_DIR, 'profile.json');
const QA_BANK_FILE = path.join(DATA_DIR, 'qa_bank.json');

if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
if (!fs.existsSync(MEMORY_FILE)) fs.writeFileSync(MEMORY_FILE, JSON.stringify([], null, 2));
if (!fs.existsSync(PROFILE_FILE)) fs.writeFileSync(PROFILE_FILE, JSON.stringify({ userName: '' }, null, 2));

const ALLOWED_MOODS = ['PLAYFUL', 'LAUGH', 'SHOCKED', 'WINK', 'LOVE', 'SLEEPY', 'TEASE', 'ANGRY', 'SAD', 'IDLE'];

const apiKey = (process.env.GEMINI_API_KEY || '').trim();
const ai = apiKey ? new GoogleGenAI({ apiKey }) : null;
const GEMINI_MODEL = (process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite').trim();
const API_TIMEOUT_MS = Number(process.env.GEMINI_TIMEOUT_MS || 12000);

// Load Q&A Bank into memory with fast lookup index
let QA_BANK = [];
const EXACT_QA_MAP = new Map();
const TOKEN_INDEX = new Map();
const KEYWORD_INDEX = new Map();

const STOP_WORDS = new Set([
  'ka', 'ki', 'ke', 'ko', 'se', 'me', 'mein', 'par', 'pe', 'hai', 'hain', 'ho',
  'h', 'tha', 'thi', 'the', 'to', 'aur', 'ya', 'ek', 'ye', 'yeh', 'wo', 'woh',
  'is', 'us', 'unka', 'unki', 'unke', 'mera', 'meri', 'mere', 'tumhara', 'tumhari',
  'tumhare', 'apna', 'apni', 'apne', 'do', 'de', 'di', 'lo', 'le', 'li', 'kar',
  'karke', 'karna', 'karne', 'kya', 'kyu', 'kyun', 'kab', 'kahan', 'kaun', 'yrr', 'yaar', 'n'
]);

const HINGLISH_REPLACEMENTS = [
  [/\btmu\b/g, 'tum'],
  [/\bky\b/g, 'kya'],
  [/\bkyaa+\b/g, 'kya'],
  [/\bksoch\b/g, 'kya soch'],
  [/\bbnwa\b|\bbnwao\b|\bbnwana\b/g, 'banwa'],
  [/\bkonsa\b|\bkonsi\b|\bkaunsa\b/g, 'kaun si'],
  [/\bnhi\b|\bnah\b|\bnaii\b/g, 'nahi'],
  [/\bpta\b|\bptaa\b/g, 'pata'],
  [/\bchl\b|\bchlta\b|\bchlti\b/g, 'chal'],
  [/\bsochti\b|\bsochta\b/g, 'soch'],
  [/\bkr\b|\bkro\b|\bkri\b|\bskti\b|\bskta\b/g, 'kar sakti']
];

function normalizeText(str) {
  let out = String(str || '')
    .toLowerCase()
    .replace(/[?!.,;:'"()\-]/g, ' ');

  for (const [pattern, replacement] of HINGLISH_REPLACEMENTS) {
    out = out.replace(pattern, replacement);
  }

  return out
    .replace(/\s+/g, ' ')
    .trim();
}

function getMeaningfulTokens(normStr) {
  return normStr
    .split(' ')
    .map((w) => w.trim())
    .filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
}

function addToIndex(indexMap, key, idx) {
  if (!key) return;
  if (!indexMap.has(key)) indexMap.set(key, []);
  const bucket = indexMap.get(key);
  if (bucket.length < 800 && !bucket.includes(idx)) {
    bucket.push(idx);
  }
}

function loadQaBank() {
  try {
    QA_BANK = [];
    EXACT_QA_MAP.clear();
    TOKEN_INDEX.clear();
    KEYWORD_INDEX.clear();

    if (fs.existsSync(QA_BANK_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(QA_BANK_FILE, 'utf8'));
      QA_BANK = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.data)
        ? parsed.data
        : Array.isArray(parsed?.qa)
        ? parsed.qa
        : [];

      QA_BANK.forEach((entry, idx) => {
        if (!entry || !Array.isArray(entry.replies) || entry.replies.length === 0) return;

        const normQ = normalizeText(entry.q);
        if (normQ && !EXACT_QA_MAP.has(normQ)) {
          EXACT_QA_MAP.set(normQ, entry);
        }

        const qTokens = getMeaningfulTokens(normQ);
        qTokens.forEach((tok) => addToIndex(TOKEN_INDEX, tok, idx));

        if (Array.isArray(entry.keywords)) {
          entry.keywords.forEach((kw) => {
            const normKw = normalizeText(kw);
            if (!normKw) return;
            if (!EXACT_QA_MAP.has(normKw)) {
              EXACT_QA_MAP.set(normKw, entry);
            }
            addToIndex(KEYWORD_INDEX, normKw, idx);
            getMeaningfulTokens(normKw).forEach((tok) => addToIndex(TOKEN_INDEX, tok, idx));
          });
        }
      });

      console.log(`📚 Loaded ${QA_BANK.length} Q&A entries into Smart Brain.`);
    } else {
      console.warn(`⚠️ QA bank file not found at: ${QA_BANK_FILE}`);
    }
  } catch (e) {
    console.error('❌ Failed to load qa_bank.json:', e.message);
  }
}
loadQaBank();

function getProfile() {
  try {
    return JSON.parse(fs.readFileSync(PROFILE_FILE, 'utf8'));
  } catch (e) {
    return { userName: '' };
  }
}

function saveProfile(data) {
  try {
    const current = getProfile();
    fs.writeFileSync(PROFILE_FILE, JSON.stringify({ ...current, ...data }, null, 2));
  } catch (e) {}
}

function pickRandom(list) {
  return list[Math.floor(Math.random() * list.length)];
}

function formatForHumanVoice(text) {
  return String(text || '')
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, '')
    .replace(/\s+/g, ' ')
    .replace(/\s+([,!?।.])/g, '$1')
    .trim();
}

function extractUserName(msg) {
  const patterns = [
    /mera naam ([a-zA-Z\u0900-\u097F]+)\s*(hai|h)?/i,
    /my name is ([a-zA-Z]+)/i,
    /i am ([a-zA-Z]+)/i,
    /call me ([a-zA-Z]+)/i,
    /mujhe ([a-zA-Z\u0900-\u097F]+) bulao/i
  ];
  for (const regex of patterns) {
    const match = msg.match(regex);
    if (match && match[1]) {
      const candidate = match[1].trim();
      const ignore = ['mini', 'cute', 'sad', 'angry', 'happy', 'hungry', 'tired', 'good', 'fine', 'kya', 'kaun'];
      if (!ignore.includes(candidate.toLowerCase())) {
        return candidate.charAt(0).toUpperCase() + candidate.slice(1);
      }
    }
  }
  return null;
}

function tryMathEval(msg) {
  const cleaned = msg
    .toLowerCase()
    .replace(/kitna hota hai|kya hoga|calculate|solve|equals|equal to|=|\?/g, '')
    .replace(/x/g, '*')
    .replace(/×/g, '*')
    .replace(/÷/g, '/')
    .trim();

  if (/^[0-9+\-*/().\s]+$/.test(cleaned) && /[+\-*/]/.test(cleaned) && /\d/.test(cleaned)) {
    try {
      const result = Function('"use strict";return (' + cleaned + ')')();
      if (typeof result === 'number' && isFinite(result)) {
        return Number.isInteger(result) ? result : Number(result.toFixed(4));
      }
    } catch (e) {}
  }
  return null;
}

function searchQaBank(msg, threshold = 0.35) {
  const norm = normalizeText(msg);
  if (!norm || QA_BANK.length === 0) return null;

  // 1. Exact match
  if (EXACT_QA_MAP.has(norm)) {
    const hit = EXACT_QA_MAP.get(norm);
    console.log(`✅ Exact Matched: "${msg}" -> "${hit.q}" (Score: 1.00)`);
    return { reply: pickRandom(hit.replies), mood: hit.mood || 'PLAYFUL' };
  }

  const tokens = getMeaningfulTokens(norm);
  if (tokens.length === 0) {
    console.log(`❌ No meaningful tokens for: "${msg}"`);
    return null;
  }

  const candidateIndices = new Set();
  tokens.forEach((tok) => {
    const matches = TOKEN_INDEX.get(tok);
    if (matches) matches.forEach((idx) => candidateIndices.add(idx));
  });

  if (KEYWORD_INDEX.has(norm)) {
    KEYWORD_INDEX.get(norm).forEach((idx) => candidateIndices.add(idx));
  }

  let bestIdx = -1;
  let bestScore = 0;

  for (const idx of candidateIndices) {
    const entry = QA_BANK[idx];
    if (!entry || !Array.isArray(entry.replies) || entry.replies.length === 0) continue;

    const normQ = normalizeText(entry.q);
    const qTokens = getMeaningfulTokens(normQ);
    const kwList = Array.isArray(entry.keywords)
      ? entry.keywords.map((k) => normalizeText(k)).filter(Boolean)
      : [];

    let score = 0;

    if (normQ && (normQ.includes(norm) || norm.includes(normQ))) {
      score = Math.max(score, 0.78);
    }

    if (qTokens.length > 0) {
      const qTokenSet = new Set(qTokens);
      let overlap = 0;
      for (const t of tokens) {
        if (qTokenSet.has(t) || qTokens.some((qt) => qt.startsWith(t) || t.startsWith(qt))) {
          overlap++;
        }
      }
      if (overlap > 0) {
        const userCoverage = overlap / tokens.length;
        const jaccard = overlap / new Set([...tokens, ...qTokens]).size;
        score = Math.max(score, userCoverage * 0.65 + jaccard * 0.35);
      }
    }

    if (kwList.length > 0) {
      for (const kw of kwList) {
        if (norm === kw || norm.includes(kw)) {
          score = Math.max(score, 0.75);
        }
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestIdx = idx;
    }
  }

  if (bestIdx !== -1 && bestScore >= threshold) {
    const hit = QA_BANK[bestIdx];
    console.log(`✅ Matched: "${msg}" -> "${hit.q}" (Score: ${bestScore.toFixed(2)})`);
    return { reply: pickRandom(hit.replies), mood: hit.mood || 'PLAYFUL' };
  }

  console.log(`❌ No match for: "${msg}" (Best score: ${bestScore.toFixed(2)})`);
  return null;
}

// Data-first Smart Brain: qa_bank.json + utility checks, otherwise "Mujhe nhi pta"
function offlineSmartBrain(msg) {
  const q = msg.toLowerCase().trim();
  const profile = getProfile();

  // 1. Name Memory
  const detectedName = extractUserName(msg);
  if (detectedName) {
    saveProfile({ userName: detectedName });
    return {
      reply: `Ooh ${detectedName}... ab to yeh naam seedha mere dil mein save ho gaya!`,
      mood: 'LOVE',
      userName: detectedName
    };
  }

  if (q.includes('mera naam kya') || q.includes('my name') || q.includes('mujhe janti ho') || q.includes('pehchanti ho')) {
    if (profile.userName) {
      return {
        reply: `Haanji bilkul ${profile.userName}!`,
        mood: 'WINK'
      };
    }
    return {
      reply: `Mujhe nhi pta`,
      mood: 'IDLE'
    };
  }

  // 2. Creator Identity
  if (q.includes('kisne banaya') || q.includes('creator') || q.includes('owner') || q.includes('kiski ai') || q.includes('banaya hai') || q.includes('rohit')) {
    return {
      reply: `Mujhe Rohit Kumar Kushwaha ne banaya hai.`,
      mood: 'LOVE'
    };
  }

  // 3. Live Time & Date (IST)
  if (q.includes('time') || q.includes('samay') || q.includes('baje')) {
    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-IN', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: true,
      timeZone: 'Asia/Kolkata'
    });
    return {
      reply: `Abhi ${timeStr} ho rahe hain.`,
      mood: 'WINK'
    };
  }

  if (q.includes('date') || q.includes('tarikh') || q.includes('din') || q.includes('day') || q.includes('aaj kya')) {
    const now = new Date();
    const dateStr = now.toLocaleDateString('en-IN', {
      weekday: 'long',
      day: 'numeric',
      month: 'long',
      year: 'numeric',
      timeZone: 'Asia/Kolkata'
    });
    return {
      reply: `Aaj ${dateStr} hai.`,
      mood: 'PLAYFUL'
    };
  }

  // 4. Math Calculation
  const mathAns = tryMathEval(msg);
  if (mathAns !== null) {
    return {
      reply: `Iska jawab ${mathAns} hoga.`,
      mood: 'WINK'
    };
  }

  // 5. Search Q&A Dataset (similar/fuzzy match)
  const bankHit = searchQaBank(msg, 0.35);
  if (bankHit) {
    return {
      reply: formatForHumanVoice(bankHit.reply),
      mood: bankHit.mood
    };
  }

  // 6. Not found in dataset -> "Mujhe nhi pta"
  return {
    reply: 'Mujhe nhi pta',
    mood: 'IDLE'
  };
}

function saveMemory(userMsg, botReply, mood) {
  try {
    const existing = JSON.parse(fs.readFileSync(MEMORY_FILE, 'utf8'));
    existing.push({ timestamp: new Date().toISOString(), user: userMsg, mini: botReply, mood });
    fs.writeFileSync(MEMORY_FILE, JSON.stringify(existing.slice(-100), null, 2));
  } catch (e) {}
}

app.get('/health', (req, res) => {
  res.status(200).json({
    status: 'ok',
    llmConfigured: Boolean(ai),
    qaBankCount: QA_BANK.length,
    model: GEMINI_MODEL,
    timestamp: new Date().toISOString()
  });
});

app.get('/api/memory', (req, res) => {
  try {
    const existing = JSON.parse(fs.readFileSync(MEMORY_FILE, 'utf8'));
    res.json({
      history: existing,
      profile: getProfile(),
      qaCount: QA_BANK.length,
      mode: 'QA_BANK_FIRST'
    });
  } catch (e) {
    res.json({ history: [], profile: getProfile(), qaCount: QA_BANK.length, mode: 'QA_BANK_FIRST' });
  }
});

app.delete('/api/memory', (req, res) => {
  fs.writeFileSync(MEMORY_FILE, JSON.stringify([], null, 2));
  saveProfile({ userName: '' });
  res.json({ cleared: true });
});

// Data-first chat endpoint: uses qa_bank.json first, otherwise returns "Mujhe nhi pta"
app.post('/api/chat', async (req, res) => {
  const { message } = req.body || {};
  if (!message || typeof message !== 'string' || !message.trim()) {
    return res.status(400).json({ error: 'Message is required' });
  }

  const cleanMessage = message.trim();
  const profile = getProfile();
  const result = offlineSmartBrain(cleanMessage);

  saveMemory(cleanMessage, result.reply, result.mood);
  return res.json({
    ...result,
    userName: profile.userName,
    source: result.reply === 'Mujhe nhi pta' ? 'NOT_IN_QA_BANK' : 'QA_BANK'
  });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🚀 MINI AI Server chal raha hai: http://localhost:${PORT}`);
  console.log(`📚 Dataset entries loaded: ${QA_BANK.length} (Mode: QA_BANK_FIRST)`);
});
