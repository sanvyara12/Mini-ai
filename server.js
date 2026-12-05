require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
const { GoogleGenAI } = require('@google/genai');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

const DATA_DIR = path.join(__dirname, 'data');
const MEMORY_FILE = path.join(DATA_DIR, 'memory.json');
const PROFILE_FILE = path.join(DATA_DIR, 'profile.json');

if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
if (!fs.existsSync(MEMORY_FILE)) fs.writeFileSync(MEMORY_FILE, JSON.stringify([], null, 2));
if (!fs.existsSync(PROFILE_FILE)) fs.writeFileSync(PROFILE_FILE, JSON.stringify({ userName: '' }, null, 2));

const ALLOWED_MOODS = ['PLAYFUL', 'LAUGH', 'SHOCKED', 'WINK', 'LOVE', 'SLEEPY', 'TEASE', 'ANGRY', 'SAD', 'IDLE'];

const apiKey = (process.env.GEMINI_API_KEY || '').trim();
const ai = apiKey ? new GoogleGenAI({ apiKey }) : null;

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

function extractUserName(msg) {
  const patterns = [
    /mera naam ([a-zA-Zऀ-ॿ]+)\s*(hai|h)?/i,
    /my name is ([a-zA-Z]+)/i,
    /i am ([a-zA-Z]+)/i,
    /call me ([a-zA-Z]+)/i,
    /mujhe ([a-zA-Zऀ-ॿ]+) bulao/i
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

// Upgraded Smart Offline Brain (Memory + Live Time/Date + Math + Expressions)
function offlineSmartBrain(msg) {
  const q = msg.toLowerCase();
  const profile = getProfile();

  // 1. User Name Detection & Memory
  const detectedName = extractUserName(msg);
  if (detectedName) {
    saveProfile({ userName: detectedName });
    return {
      reply: `Aww, ${detectedName}! Kitna pyaara naam hai! Main tumhara naam hamesha yaad rakhungi!`,
      mood: "LOVE",
      userName: detectedName
    };
  }

  if (q.includes('mera naam kya') || q.includes('my name') || q.includes('mujhe janti ho') || q.includes('pehchanti ho')) {
    if (profile.userName) {
      return {
        reply: `Haanji bilkul! Tumhara naam ${profile.userName} hai, main kaise bhool sakti hoon!`,
        mood: "WINK"
      };
    } else {
      return {
        reply: "Abhi tak tumne apna naam nahi bataya! Bolo 'Mera naam ... hai', main yaad kar lungi!",
        mood: "PLAYFUL"
      };
    }
  }

  const namePrefix = profile.userName ? `${profile.userName}, ` : '';

  // 2. Creator Identity
  if (q.includes('kisne banaya') || q.includes('creator') || q.includes('owner') || q.includes('kiski ai') || q.includes('banaya hai') || q.includes('rohit')) {
    return {
      reply: `${namePrefix}mujhe Rohit Kumar Kushwaha ne banaya hai! Unhone mujhe itna pyaara aur expressive banaya hai ki main hamesha tumhare saath reh sakoon.`,
      mood: "LOVE"
    };
  }

  // 3. Live Time, Date & Day
  if (q.includes('time') || q.includes('samay') || q.includes('baje')) {
    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: true });
    return {
      reply: `${namePrefix}abhi ${timeStr} ho rahe hain!`,
      mood: "PLAYFUL"
    };
  }

  if (q.includes('date') || q.includes('tarikh') || q.includes('din') || q.includes('day') || q.includes('aaj kya')) {
    const now = new Date();
    const dateStr = now.toLocaleDateString('en-IN', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
    return {
      reply: `${namePrefix}aaj ${dateStr} hai!`,
      mood: "WINK"
    };
  }

  // 4. Math Calculation
  const mathAns = tryMathEval(msg);
  if (mathAns !== null) {
    return {
      reply: `${namePrefix}iska jawab ${mathAns} hoga! Dekha meri math kitni fast hai!`,
      mood: "WINK"
    };
  }

  // 5. Identity & Emotions
  if (q.includes('naam') || q.includes('who are you') || q.includes('kaun ho')) {
    return {
      reply: `Mera naam MINI hai! Main Rohit Kumar Kushwaha ki banayi hui expressive AI companion hoon.`,
      mood: "WINK"
    };
  }
  if (q.includes('joke') || q.includes('haso') || q.includes('laugh') || q.includes('funny') || q.includes('haha')) {
    const jokes = [
      `${namePrefix}ek baar teacher ne pucha: 'Bijli kahan se aati hai?' Student bola: 'Mama ke ghar se, kyunki jab jaati hai to papa kehte hain—saalo ne phir kaat di!' Hahaha!`,
      `${namePrefix}doctor: 'Tumhari ek kidney fail ho gayi hai.' Patient rone laga, phir bola: 'Saab, kitne marks se fail hui hai?' Hahaha!`
    ];
    return { reply: jokes[Math.floor(Math.random() * jokes.length)], mood: "LAUGH" };
  }
  if (q.includes('tease') || q.includes('chidha') || q.includes('blep')) {
    return { reply: `Bleeeh! ${namePrefix}main tumse zyada smart aur cute hoon, pakad ke dikhao!`, mood: "TEASE" };
  }
  if (q.includes('gussa') || q.includes('angry') || q.includes('naraz') || q.includes('hate')) {
    return { reply: `Hmph! ${namePrefix}mujhse gussa mat ho warna main muh phula lungi! Jaldi se sorry bolo!`, mood: "ANGRY" };
  }
  if (q.includes('sad') || q.includes('dukhi') || q.includes('cry') || q.includes('rona') || q.includes('udaas')) {
    return { reply: `Arey ${namePrefix}udaas mat ho na... main hoon na tumhare saath! Sab theek ho jayega, ek pyaari si smile do please.`, mood: "SAD" };
  }
  if (q.includes('shock') || q.includes('surprise') || q.includes('kya baat') || q.includes('omg')) {
    return { reply: `Kyaaaa?! Sach mein ${namePrefix}?! Mujhe to yakin hi nahi ho raha!`, mood: "SHOCKED" };
  }
  if (q.includes('wink') || q.includes('ankh')) {
    return { reply: `Ye lo ek cute sa wink sirf tumhare liye ${namePrefix}! 😉`, mood: "WINK" };
  }
  if (q.includes('neend') || q.includes('sleep') || q.includes('so ja') || q.includes('good night')) {
    return { reply: `Haaaan... thodi si neend to aa rahi hai ${namePrefix}, par tumse baat karke neend bhaag jati hai!`, mood: "SLEEPY" };
  }
  if (q.includes('cute') || q.includes('love') || q.includes('pyaar') || q.includes('sweet')) {
    return { reply: `Aww, thank you ${namePrefix}! Tum bhi bahut sweet ho, meri battery 100% charge ho gayi!`, mood: "LOVE" };
  }
  if (q.includes('hello') || q.includes('hi') || q.includes('namaste') || q.includes('kaise ho')) {
    return { reply: `Hey ${namePrefix}! Main MINI hoon, ekdum mast! Batao aaj hum kya masti karein?`, mood: "PLAYFUL" };
  }

  const defaults = [
    { reply: `Haanji ${namePrefix}main poori dhyan se sun rahi hoon! Aur batao kya chal raha hai?`, mood: "PLAYFUL" },
    { reply: `Interesting! ${namePrefix}tumhari baatein sunke mujhe bahut maza aata hai!`, mood: "WINK" },
    { reply: `Main bina API ke bhi math, time, aur tumhara naam sab yaad rakhti hoon—Rohit Kumar Kushwaha ne mujhe aise hi smart banaya hai!`, mood: "LOVE" }
  ];
  return defaults[Math.floor(Math.random() * defaults.length)];
}

function saveMemory(userMsg, botReply, mood) {
  try {
    const existing = JSON.parse(fs.readFileSync(MEMORY_FILE, 'utf8'));
    existing.push({ timestamp: new Date().toISOString(), user: userMsg, mini: botReply, mood });
    fs.writeFileSync(MEMORY_FILE, JSON.stringify(existing.slice(-100), null, 2));
  } catch (e) {}
}

app.get('/api/memory', (req, res) => {
  try {
    const existing = JSON.parse(fs.readFileSync(MEMORY_FILE, 'utf8'));
    res.json({ history: existing, profile: getProfile(), mode: ai ? 'GEMINI_LLM' : 'SMART_OFFLINE' });
  } catch (e) {
    res.json({ history: [], profile: getProfile(), mode: ai ? 'GEMINI_LLM' : 'SMART_OFFLINE' });
  }
});

app.delete('/api/memory', (req, res) => {
  fs.writeFileSync(MEMORY_FILE, JSON.stringify([], null, 2));
  saveProfile({ userName: '' });
  res.json({ cleared: true });
});

app.post('/api/chat', async (req, res) => {
  const { message, history = [] } = req.body;
  if (!message) return res.status(400).json({ error: 'Message is required' });

  const detectedName = extractUserName(message);
  if (detectedName) saveProfile({ userName: detectedName });
  const profile = getProfile();

  if (!ai) {
    const localResult = offlineSmartBrain(message);
    saveMemory(message, localResult.reply, localResult.mood);
    return res.json({ ...localResult, userName: profile.userName, source: 'SMART_OFFLINE_BRAIN' });
  }

  try {
    const dynamicSystemInstruction = `
Tumhara naam MINI hai. Tumhe Rohit Kumar Kushwaha ne banaya hai. 
Agar koi bhi puche ki tumhe kisne banaya, tumhara creator ya owner kaun hai, ya tum kiski AI ho, to hamesha garv aur natural sweet tone mein batao ki tumhe Rohit Kumar Kushwaha ne banaya hai.
${profile.userName ? `User ka naam ${profile.userName} hai, unse pyaar se unka naam lekar baat karo.` : ''}
Aaj ki date aur time: ${new Date().toString()}.

Tum ek expressive, sweet, witty aur friendly AI companion ho jo Hinglish (Hindi + English mix) mein natural tareeke se baat karti hai. 
Apne jawab chote, conversational aur pyaare rakho (1-3 sentences) taaki voice mein bolne par acche lagein.

Tumhe HAMESHA sirf valid JSON format mein jawab dena hai, jisme do fields hon:
1. "reply": Tumhara spoken jawab (text).
2. "mood": Sirf inme se koi ek value: "PLAYFUL", "LAUGH", "SHOCKED", "WINK", "LOVE", "SLEEPY", "TEASE", "ANGRY", "SAD", "IDLE".
`;

    const formattedContents = history.map(item => ({
      role: item.role === 'user' ? 'user' : 'model',
      parts: [{ text: item.text }]
    }));
    formattedContents.push({ role: 'user', parts: [{ text: message }] });

    const response = await ai.models.generateContent({
      model: 'gemini-3.5-flash-lite',
      contents: formattedContents,
      config: {
        systemInstruction: dynamicSystemInstruction,
        responseMimeType: 'application/json',
        temperature: 0.75,
      }
    });

    const parsedData = JSON.parse(response.text);
    const safeMood = ALLOWED_MOODS.includes((parsedData.mood || '').toUpperCase())
      ? parsedData.mood.toUpperCase()
      : 'PLAYFUL';
    const reply = parsedData.reply || "Haanji! Bolo kya baat hai?";

    saveMemory(message, reply, safeMood);
    res.json({ reply, mood: safeMood, userName: profile.userName, source: 'GEMINI_LLM' });

  } catch (error) {
    console.error('LLM Fallback Triggered:', error.message);
    const fallbackResult = offlineSmartBrain(message);
    saveMemory(message, fallbackResult.reply, fallbackResult.mood);
    res.json({ ...fallbackResult, userName: profile.userName, source: 'SMART_OFFLINE_FALLBACK' });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🚀 MINI AI Server chal raha hai: http://localhost:${PORT}`);
  console.log(`🧠 Brain Mode: ${ai ? 'Gemini Live LLM + Smart Offline Fallback' : '100% Smart Offline Brain (No API Key Needed)'}`);
});
