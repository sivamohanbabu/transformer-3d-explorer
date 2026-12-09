/**
 * sequences.js — Example Sentences, Custom Tokenizer, Sinusoidal Positional Encoding,
 * and Multi-Head Self-Attention + Causal Cross-Attention Simulator
 * Reference: "Attention Is All You Need" (Vaswani et al., arXiv:1706.03762)
 */

window.TransformerSeq = (function () {
  const STOPWORDS = new Set(['the', 'a', 'an', 'to', 'of', 'in', 'on', 'for', 'and', 'or', 'is', 'was', 'be', 'will', 'too', 'that', 'this']);
  const PRONOUNS = new Set(['it', 'its', 'they', 'them', 'their', 'he', 'she', 'which', 'who']);
  const VERBS = new Set(['cross', 'love', 'need', 'making', 'never', 'tired', 'wide', 'learns', 'attends', 'translate', 'generate', 'build', 'predict']);
  const NOUNS = new Set(['animal', 'street', 'law', 'application', 'attention', 'transformer', 'deep', 'learning', 'architectures', 'words', 'tokens', 'model', 'cat', 'robot', 'sentence', 'context']);

  const PRESETS = [
    {
      id: 'tired',
      label: 'Winograd: "too tired"',
      srcText: "The animal didn't cross the street because it was too tired",
      tgtTokens: ['<bos>', "L'animal", "n'a", 'pas', 'traversé', 'la', 'rue'],
      nextProbs: [
        { token: 'parce', prob: 0.892 },
        { token: 'car', prob: 0.068 },
        { token: 'quand', prob: 0.025 },
        { token: 'mais', prob: 0.015 }
      ],
      focusQuery: 'it',
      focusTarget: 'animal',
      insight: 'Because the sentence ends with "tired", Head 1 resolves the pronoun "it" directly back to "animal" across 6 tokens in O(1) sequential steps.'
    },
    {
      id: 'wide',
      label: 'Winograd: "too wide"',
      srcText: "The animal didn't cross the street because it was too wide",
      tgtTokens: ['<bos>', "L'animal", "n'a", 'pas', 'traversé', 'la', 'rue'],
      nextProbs: [
        { token: 'parce', prob: 0.884 },
        { token: 'trop', prob: 0.074 },
        { token: 'large', prob: 0.029 },
        { token: 'car', prob: 0.013 }
      ],
      focusQuery: 'it',
      focusTarget: 'street',
      insight: 'Changing a single word ("tired" → "wide") flips the attention weights: "it" now attends strongly to "street" rather than "animal"!'
    },
    {
      id: 'paper',
      label: 'Paper Title (EN → FR)',
      srcText: 'Attention is all you need for sequence modeling',
      tgtTokens: ['<bos>', "L'attention", 'est', 'tout', 'ce', 'dont', 'vous'],
      nextProbs: [
        { token: 'avez', prob: 0.931 },
        { token: 'auriez', prob: 0.041 },
        { token: 'pouvez', prob: 0.018 },
        { token: 'devez', prob: 0.010 }
      ],
      focusQuery: 'need',
      focusTarget: 'Attention',
      insight: 'Head 2 binds the verb "need" directly with the head noun "Attention" and target object "sequence modeling", ignoring intermediate filler words.'
    },
    {
      id: 'law',
      label: 'Paper Fig. 4: "The Law"',
      srcText: 'The Law will never be perfect but its application should be just',
      tgtTokens: ['<bos>', 'La', 'loi', 'ne', 'sera', 'jamais', 'parfaite'],
      nextProbs: [
        { token: 'mais', prob: 0.914 },
        { token: 'et', prob: 0.052 },
        { token: 'pourtant', prob: 0.024 },
        { token: 'car', prob: 0.010 }
      ],
      focusQuery: 'its',
      focusTarget: 'Law',
      insight: 'Inspired by Figure 4 of arXiv:1706.03762: long-range anaphora resolution links "its" and "application" back to "Law" without any RNN hidden state bottleneck.'
    },
    {
      id: 'robot',
      label: 'Semantic Context',
      srcText: 'The quick robot learns context from distant words simultaneously',
      tgtTokens: ['<bos>', 'Le', 'robot', 'rapide', 'apprend', 'le', 'contexte'],
      nextProbs: [
        { token: 'à', prob: 0.785 },
        { token: 'des', prob: 0.142 },
        { token: 'par', prob: 0.049 },
        { token: 'avec', prob: 0.024 }
      ],
      focusQuery: 'simultaneously',
      focusTarget: 'learns',
      insight: 'Unlike RNNs (O(n) sequential steps), every word connects directly to every other word with maximum path length O(1).'
    }
  ];

  function tokenize(text) {
    return text
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 14);
  }

  function createCustomEntry(text) {
    const tokens = tokenize(text);
    const safeTokens = tokens.length ? tokens : ['Attention', 'is', 'all', 'you', 'need'];
    return {
      id: 'custom_' + Date.now(),
      label: 'Custom: "' + safeTokens.slice(0, 3).join(' ') + (safeTokens.length > 3 ? '…' : '') + '"',
      srcText: safeTokens.join(' '),
      tgtTokens: ['<bos>', ...safeTokens.slice(0, Math.min(5, safeTokens.length)).map((t) => t.toLowerCase())],
      nextProbs: [
        { token: safeTokens[safeTokens.length - 1].toLowerCase(), prob: 0.764 },
        { token: 'context', prob: 0.132 },
        { token: 'token', prob: 0.068 },
        { token: '<eos>', prob: 0.036 }
      ],
      focusQuery: safeTokens[Math.floor(safeTokens.length / 2)],
      focusTarget: safeTokens[0],
      insight: 'Live computation on your custom sentence! Each token receives sinusoidal positional encodings and computes Q·Kᵀ/√d_k attention across all other tokens.'
    };
  }

  /**
   * Computes Sinusoidal Positional Encoding (Section 3.5 of arXiv:1706.03762)
   * PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
   * PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
   */
  function positionalEncoding(pos, dModel = 16) {
    const pe = new Float32Array(dModel);
    for (let i = 0; i < dModel; i++) {
      const divTerm = Math.pow(10000, (2 * Math.floor(i / 2)) / dModel);
      pe[i] = i % 2 === 0 ? Math.sin(pos / divTerm) : Math.cos(pos / divTerm);
    }
    return pe;
  }

  function tokenRole(word) {
    const w = word.toLowerCase().replace(/[^a-z']/g, '');
    if (PRONOUNS.has(w)) return 'pronoun';
    if (VERBS.has(w)) return 'verb';
    if (NOUNS.has(w)) return 'noun';
    if (STOPWORDS.has(w)) return 'stop';
    return 'content';
  }

  function hashWordVec(word, d = 16) {
    const clean = word.toLowerCase();
    const vec = new Float32Array(d);
    let h = 2166136261;
    for (let i = 0; i < clean.length; i++) {
      h ^= clean.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    for (let i = 0; i < d; i++) {
      const s = Math.sin((h >>> 0) * 0.0001 + i * 1.73);
      vec[i] = s * 0.7;
    }
    // Role bias in first 4 dims for interpretable semantic structure
    const role = tokenRole(word);
    if (role === 'noun') vec[0] += 0.8;
    if (role === 'verb') vec[1] += 0.8;
    if (role === 'pronoun') vec[2] += 0.8;
    if (role === 'content') vec[3] += 0.6;
    return vec;
  }

  function softmax(arr) {
    let max = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
    const out = new Float32Array(arr.length);
    let sum = 0;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] === -Infinity) {
        out[i] = 0;
      } else {
        out[i] = Math.exp(arr[i] - max);
        sum += out[i];
      }
    }
    for (let i = 0; i < arr.length; i++) out[i] = sum > 0 ? out[i] / sum : 0;
    return out;
  }

  function analyzeSentence(entry, headMode = 1, layerDepth = 6) {
    const words = tokenize(entry.srcText);
    const n = words.length;
    const dModel = 16;
    const scale = Math.sqrt(64); // d_k = 64 in Transformer Base

    const tokens = words.map((w, pos) => {
      const pe = positionalEncoding(pos, dModel);
      const emb = hashWordVec(w, dModel);
      const combined = new Float32Array(dModel);
      for (let i = 0; i < dModel; i++) combined[i] = emb[i] + pe[i] * 0.65;
      return {
        index: pos,
        word: w,
        role: tokenRole(w),
        pe,
        emb,
        combined
      };
    });

    const hasTired = words.some((w) => w.toLowerCase() === 'tired');
    const hasWide = words.some((w) => w.toLowerCase() === 'wide');

    // Encoder Self-Attention Matrix (n x n)
    const encAttn = Array.from({ length: n }, () => new Float32Array(n));
    const depthBoost = layerDepth === 1 ? 0.8 : layerDepth === 3 ? 1.25 : 1.75;

    for (let i = 0; i < n; i++) {
      const ti = tokens[i];
      const wi = ti.word.toLowerCase();
      const logits = new Float32Array(n);

      for (let j = 0; j < n; j++) {
        const tj = tokens[j];
        const wj = tj.word.toLowerCase();

        // Dot product Q_i . K_j / sqrt(d_k)
        let dot = 0;
        for (let k = 0; k < dModel; k++) dot += ti.combined[k] * tj.combined[k];
        let score = (dot / (scale * 0.25)) * 0.7;

        const dist = Math.abs(i - j);

        if (headMode === 1) {
          // Head 1: Long-Range Anaphora / Pronoun Resolution
          if (wi === 'it' || wi === 'its') {
            if (hasTired && wj === 'animal') score += 4.2 * depthBoost;
            else if (hasWide && wj === 'street') score += 4.2 * depthBoost;
            else if (wj === 'law') score += 4.0 * depthBoost;
            else if (tj.role === 'noun' && j < i) score += 2.2 * depthBoost;
          }
          if (tj.role === 'noun' || tj.role === 'content') score += 0.65;
          if (i === j) score += 0.4;
        } else if (headMode === 2) {
          // Head 2: Verb <-> Subject/Object Semantic Binding
          if (ti.role === 'verb' && (tj.role === 'noun' || tj.role === 'content')) score += 2.6 * depthBoost;
          if ((ti.role === 'noun' || ti.role === 'content') && tj.role === 'verb') score += 2.3 * depthBoost;
          if (wj === 'attention' && wi === 'need') score += 2.5;
        } else if (headMode === 3) {
          // Head 3: Local Syntactic Neighbors (Adjacent Phrase Window)
          score += Math.exp(-dist * 0.75) * 3.8;
          if (j === i - 1 || j === i + 1) score += 1.4;
        } else {
          // Head 4: Global Summary / Salient Tokens
          if (tj.role !== 'stop') score += 1.8 * depthBoost;
          if (j === 0 || j === n - 1) score += 0.9;
        }

        // Penalize stopword sinks slightly except in local syntax head
        if (headMode !== 3 && tj.role === 'stop' && i !== j) score -= 0.9;

        logits[j] = score;
      }
      encAttn[i] = softmax(logits);
    }

    // Decoder Masked Self-Attention (m x m) with upper-triangular -Infinity causal mask!
    const tgt = entry.tgtTokens;
    const m = tgt.length;
    const decMaskedAttn = Array.from({ length: m }, () => new Float32Array(m));
    for (let i = 0; i < m; i++) {
      const logits = new Float32Array(m);
      for (let j = 0; j < m; j++) {
        if (j > i) {
          logits[j] = -Infinity; // Look-ahead causal mask!
        } else {
          logits[j] = (j === i ? 1.8 : 0.7) + Math.exp(-(i - j) * 0.45) * 1.4;
        }
      }
      decMaskedAttn[i] = softmax(logits);
    }

    // Encoder-Decoder Cross-Attention (m x n)
    const crossAttn = Array.from({ length: m }, () => new Float32Array(n));
    for (let i = 0; i < m; i++) {
      const logits = new Float32Array(n);
      const frac = m > 1 ? i / (m - 1) : 0;
      for (let j = 0; j < n; j++) {
        const srcFrac = n > 1 ? j / (n - 1) : 0;
        const align = Math.exp(-Math.pow((frac - srcFrac) * 2.8, 2)) * 2.8;
        const salience = tokens[j].role !== 'stop' ? 1.2 : 0.0;
        logits[j] = align + salience;
      }
      crossAttn[i] = softmax(logits);
    }

    return {
      words,
      tokens,
      encAttn,
      tgtTokens: tgt,
      decMaskedAttn,
      crossAttn
    };
  }

  return {
    PRESETS,
    createCustomEntry,
    positionalEncoding,
    analyzeSentence
  };
})();
