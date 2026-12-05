// Natural Human-like Indian Female Voice Helper for MINI
window.MiniVoice = {
  speak(text, mood = 'PLAYFUL') {
    if (!('speechSynthesis' in window) || !text) return;
    window.speechSynthesis.cancel();

    const clean = text.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, '').trim();
    const utter = new SpeechSynthesisUtterance(clean);
    const voices = window.speechSynthesis.getVoices();

    // Prefer natural Indian English / Hindi female neural voices (Neerja, Swara, Lekha, Heera, Google Hindi)
    const preferred =
      voices.find((v) => /neerja|swara|lekha|heera|aditi|raveena/i.test(v.name)) ||
      voices.find((v) => /hi-IN|en-IN/i.test(v.lang) && /female|woman|google|microsoft/i.test(v.name)) ||
      voices.find((v) => /hi-IN|en-IN/i.test(v.lang)) ||
      voices[0];

    if (preferred) utter.voice = preferred;
    utter.lang = preferred?.lang || 'en-IN';

    // Mood-based human pitch & pacing
    const moodTuning = {
      LOVE: { pitch: 1.12, rate: 0.96 },
      WINK: { pitch: 1.15, rate: 1.02 },
      PLAYFUL: { pitch: 1.14, rate: 1.03 },
      LAUGH: { pitch: 1.2, rate: 1.08 },
      TEASE: { pitch: 1.16, rate: 1.04 },
      SAD: { pitch: 0.96, rate: 0.9 },
      SLEEPY: { pitch: 0.94, rate: 0.86 },
      ANGRY: { pitch: 1.08, rate: 1.06 },
      SHOCKED: { pitch: 1.22, rate: 1.08 },
      IDLE: { pitch: 1.08, rate: 0.98 }
    };

    const tune = moodTuning[mood] || moodTuning.PLAYFUL;
    utter.pitch = tune.pitch;
    utter.rate = tune.rate;

    window.speechSynthesis.speak(utter);
  }
};

if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
}
