/**
 * app.js — Interactive UI Controller for Transformer 3D Explorer (arXiv:1706.03762)
 */

(function () {
  const { PRESETS, createCustomEntry, analyzeSentence } = window.TransformerSeq;

  const STAGES = [
    {
      id: 0,
      short: '0. Input Tokens',
      title: 'Step 0 · Token Embeddings (d_model = 512)',
      desc: 'Unlike an RNN that must read words strictly one-by-one from left to right, the Transformer ingests all source tokens simultaneously in parallel as learned embedding vectors of size d_model = 512.',
      eq: 'X_embed ∈ ℝ^(n × d_model)   |   Scaled by √d_model'
    },
    {
      id: 1,
      short: '1. Sin/Cos PE',
      title: 'Step 1 · Sinusoidal Positional Encoding',
      desc: 'Because pure self-attention has no built-in recurrence or convolution, sine and cosine waves of different frequencies are added to every token embedding so the model knows exact and relative word positions.',
      eq: 'PE(pos, 2i) = sin(pos / 10000^(2i/d_model))   |   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))'
    },
    {
      id: 2,
      short: '2. Q·Kᵀ / √d_k',
      title: 'Step 2 · Scaled Dot-Product Attention',
      desc: 'Every token creates Query (Q), Key (K), and Value (V) projections. Dot products Q·Kᵀ measure pairwise token relevance, scaled by 1/√d_k (√64 = 8) so softmax gradients stay sharp and stable.',
      eq: 'Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V'
    },
    {
      id: 3,
      short: '3. Multi-Head Encoder',
      title: 'Step 3 · Multi-Head Self-Attention (h = 8 Heads, N = 6 Layers)',
      desc: 'Eight parallel attention heads inspect different linguistic relationships simultaneously—pronoun resolution, verb-object binding, or local phrase syntax—followed by Residual Add & LayerNorm and a position-wise FFN.',
      eq: 'MultiHead(Q,K,V) = Concat(head₁,…,head₈)W^O   |   LayerNorm(x + Sublayer(x))'
    },
    {
      id: 4,
      short: '4. Decoder + Mask',
      title: 'Step 4 · Masked Decoder Self-Attention & Cross-Attention',
      desc: 'In the 6-layer Decoder, a causal -∞ mask blocks future target tokens so predictions stay autoregressive. Then Cross-Attention uses Decoder Queries (Q) to attend over Encoder Keys and Values (K, V) across 3D space.',
      eq: 'Mask[i, j] = -∞ for j > i   |   CrossAttn(Q_dec, K_enc, V_enc)'
    },
    {
      id: 5,
      short: '5. Linear + Softmax',
      title: 'Step 5 · Next-Token Linear Projection & Softmax',
      desc: 'The top Decoder representation passes through a Linear layer (tied with embedding weights) and Softmax to compute probabilities over the output vocabulary for the next token.',
      eq: 'P(y_t | y_<t, x) = softmax(h_t · W_vocab + b)'
    }
  ];

  const QUIZ = [
    {
      q: '1. Why does Scaled Dot-Product Attention divide Q·Kᵀ by √d_k?',
      opts: [
        'To prevent large dot products from pushing softmax into tiny-gradient saturation zones',
        'To convert embeddings into sinusoidal waves',
        'To double the number of attention heads',
        'To remove the need for residual connections'
      ],
      ans: 0,
      exp: 'For large d_k, dot products grow large in magnitude, pushing softmax into regions with extremely small gradients.'
    },
    {
      q: '2. What is the sequential operations complexity of a Self-Attention layer vs. a Recurrent (RNN) layer?',
      opts: ['O(n) vs. O(1)', 'O(1) vs. O(n)', 'O(n²) vs. O(n)', 'O(log n) vs. O(n²)'],
      ans: 1,
      exp: 'Table 1 of arXiv:1706.03762 shows Self-Attention requires O(1) sequential operations, enabling full parallelization across sequence tokens.'
    },
    {
      q: '3. Why does the Decoder apply a -∞ mask inside its self-attention sub-layer?',
      opts: [
        'To speed up Sinusoidal Positional Encoding',
        'To prevent positions from attending to subsequent (future) positions during training',
        'To reduce d_ff from 2048 to 512',
        'To disable Encoder-Decoder cross-attention'
      ],
      ans: 1,
      exp: 'Masking future positions with -∞ before softmax preserves the auto-regressive property.'
    },
    {
      q: '4. In the Transformer Base model, what are N (layers), d_model, d_ff, and h (heads)?',
      opts: [
        'N=12, d_model=768, d_ff=3072, h=12',
        'N=6, d_model=512, d_ff=2048, h=8',
        'N=6, d_model=1024, d_ff=4096, h=16',
        'N=4, d_model=256, d_ff=1024, h=4'
      ],
      ans: 1,
      exp: 'Transformer (base) uses N=6 encoder/decoder layers, d_model=512, d_ff=2048, and h=8 heads (65M parameters).'
    },
    {
      q: '5. In the Winograd sentence pair ("too tired" vs. "too wide"), what changes inside the Transformer?',
      opts: [
        'Sinusoidal PE changes completely',
        'LayerNorm is skipped for pronouns',
        'Q·Kᵀ attention weights dynamically shift so "it" attends to "animal" vs. "street"',
        'The Decoder switches from 6 layers to 12 layers'
      ],
      ans: 2,
      exp: 'With identical model weights, changing one word alters K and Q interactions, rerouting attention from "animal" to "street".'
    }
  ];

  const state = {
    entries: [...PRESETS],
    activeId: 'tired',
    headMode: 1,
    layerDepth: 6,
    freqPair: 0,
    showWaves: true,
    stage: 3,
    selectedToken: 6, // 'it' in first preset
    tourTimer: null,
    sim: null,
    compareA: 'tired',
    compareB: 'wide',
    quizAnswers: {}
  };

  const canvas3d = document.getElementById('transformer-3d-canvas');
  const engine = new window.Transformer3DEngine(canvas3d, {
    onSelectToken: (idx) => {
      state.selectedToken = idx;
      updateInspector();
      updateBadge();
    },
    onAutoRotateChange: (val) => {
      const btn = document.getElementById('btn-autorotate');
      btn.textContent = `Auto-Orbit: ${val ? 'On' : 'Off'}`;
      btn.classList.toggle('active', val);
    }
  });

  function getEntry(id) {
    return state.entries.find((e) => e.id === id) || state.entries[0];
  }

  function recompute(autoPickFocus = false) {
    const entry = getEntry(state.activeId);
    state.sim = analyzeSentence(entry, state.headMode, state.layerDepth);
    if (autoPickFocus && entry.focusQuery) {
      const idx = state.sim.words.findIndex((w) => w.toLowerCase() === entry.focusQuery.toLowerCase());
      state.selectedToken = idx >= 0 ? idx : 0;
    } else if (state.selectedToken >= state.sim.tokens.length) {
      state.selectedToken = 0;
    }

    engine.setData({
      entry,
      sim: state.sim,
      headMode: state.headMode,
      layerDepth: state.layerDepth
    });
    engine.setSelectedToken(state.selectedToken);

    updateBadge();
    updateInspector();
    updatePredictions();
  }

  function renderSentenceBar() {
    const bar = document.getElementById('sentence-bar');
    bar.innerHTML = '';
    state.entries.forEach((entry) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sentence-chip' + (entry.id === state.activeId ? ' active' : '');
      btn.innerHTML = `<span class="sentence-chip-title">${entry.label}</span><span class="sentence-chip-sub">${entry.srcText}</span>`;
      btn.addEventListener('click', () => {
        state.activeId = entry.id;
        renderSentenceBar();
        recompute(true);
      });
      bar.appendChild(btn);
    });
  }

  function renderStepPills() {
    const wrap = document.getElementById('step-pills');
    wrap.innerHTML = '';
    STAGES.forEach((s) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'step-pill' + (s.id === state.stage ? ' active' : '');
      btn.textContent = s.short;
      btn.addEventListener('click', () => {
        stopTour();
        setStage(s.id);
      });
      wrap.appendChild(btn);
    });
  }

  function setStage(stageId) {
    state.stage = stageId;
    engine.setStage(stageId);
    renderStepPills();
    const s = STAGES[stageId];
    document.getElementById('stage-detail-box').innerHTML = `
      <h3>${s.title}</h3>
      <p>${s.desc}</p>
      <div class="eq-inline">${s.eq}</div>
    `;
  }

  function stopTour() {
    if (state.tourTimer) {
      clearInterval(state.tourTimer);
      state.tourTimer = null;
      document.getElementById('btn-play-tour').textContent = '▶ Auto Tour';
    }
  }

  function toggleTour() {
    if (state.tourTimer) { stopTour(); return; }
    document.getElementById('btn-play-tour').textContent = '⏸ Pause Tour';
    state.tourTimer = setInterval(() => setStage((state.stage + 1) % STAGES.length), 3600);
  }

  function updateBadge() {
    const entry = getEntry(state.activeId);
    const tok = state.sim.tokens[state.selectedToken];
    document.getElementById('badge-sentence-label').textContent = entry.label;
    document.getElementById('badge-token').textContent = tok ? `"${tok.word}"` : 'Token 0';
  }

  function drawPEWave(canvas, tokens, selectedPos, freqPair) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const n = Math.max(2, tokens.length);
    const dModel = 16;
    const divTerm = Math.pow(10000, (2 * freqPair) / dModel);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#040711';
    ctx.fillRect(0, 0, w, h);

    // --- TOP PANEL (0..82px): Continuous Sin & Cos Curves across positions ---
    const padX = 14;
    const plotW = w - padX * 2;
    const midY = 44;
    const ampY = 25;

    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, midY);
    ctx.lineTo(padX + plotW, midY);
    ctx.stroke();

    // Smooth Sin curve (cyan) & Cos curve (gold)
    [
      { fn: Math.sin, col: '#38bdf8' },
      { fn: Math.cos, col: '#facc15' }
    ].forEach((c) => {
      ctx.beginPath();
      const samples = 96;
      for (let s = 0; s <= samples; s++) {
        const frac = s / samples;
        const pos = frac * (n - 1);
        const x = padX + frac * plotW;
        const y = midY - c.fn(pos / divTerm) * ampY;
        if (s === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = c.col;
      ctx.lineWidth = 2;
      ctx.stroke();
    });

    // Discrete token markers + highlight cursor at selectedPos
    const selFrac = n > 1 ? selectedPos / (n - 1) : 0;
    const selX = padX + selFrac * plotW;
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(selX, 14);
    ctx.lineTo(selX, 78);
    ctx.stroke();
    ctx.setLineDash([]);

    const sinVal = Math.sin(selectedPos / divTerm);
    const cosVal = Math.cos(selectedPos / divTerm);
    const sy = midY - sinVal * ampY;
    const cy = midY - cosVal * ampY;

    ctx.fillStyle = '#38bdf8';
    ctx.beginPath(); ctx.arc(selX, sy, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#facc15';
    ctx.beginPath(); ctx.arc(selX, cy, 4, 0, Math.PI * 2); ctx.fill();

    // Legend + live values
    ctx.font = '600 10px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText(`sin = ${sinVal.toFixed(2)}`, padX, 12);
    ctx.fillStyle = '#facc15';
    ctx.fillText(`cos = ${cosVal.toFixed(2)}`, padX + 74, 12);
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'right';
    ctx.fillText(`pos=${selectedPos} (2i=${freqPair * 2})`, w - padX, 12);

    // --- BOTTOM PANEL (88..136px): Positional Encoding Matrix (pos x dim) ---
    const matY = 88;
    const matH = h - matY - 6;
    const cellW = plotW / dModel;
    const cellH = matH / tokens.length;

    for (let r = 0; r < tokens.length; r++) {
      const pe = tokens[r].pe;
      for (let c = 0; c < dModel; c++) {
        const v = pe[c]; // [-1, 1]
        if (v >= 0) {
          ctx.fillStyle = `rgba(56, 189, 248, ${0.15 + v * 0.85})`;
        } else {
          ctx.fillStyle = `rgba(250, 204, 21, ${0.15 + Math.abs(v) * 0.85})`;
        }
        ctx.fillRect(padX + c * cellW, matY + r * cellH, Math.max(1, cellW - 0.8), Math.max(1, cellH - 0.6));
      }
    }

    // Highlight selected pos row & active freqPair columns
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.4;
    ctx.strokeRect(padX, matY + selectedPos * cellH, plotW, Math.max(2, cellH));
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
    ctx.strokeRect(padX + freqPair * 2 * cellW, matY, cellW * 2, matH);
  }

  function drawAttentionMatrix(canvas, words, matrix, highlightRow) {
    const ctx = canvas.getContext('2d');
    const size = canvas.width;
    const n = words.length;
    const pad = 26;
    const cell = (size - pad) / Math.max(1, n);
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#040711';
    ctx.fillRect(0, 0, size, size);

    for (let r = 0; r < n; r++) {
      const row = matrix[r];
      let maxW = 0.001;
      for (let c = 0; c < n; c++) if (row[c] > maxW) maxW = row[c];
      for (let c = 0; c < n; c++) {
        const w = row[c];
        const norm = Math.min(1, w / maxW);
        ctx.fillStyle = r === highlightRow
          ? `rgba(250, 204, 21, ${0.12 + norm * 0.88})`
          : `rgba(56, 189, 248, ${0.08 + norm * 0.85})`;
        ctx.fillRect(pad + c * cell, pad + r * cell, cell - 1, cell - 1);
      }

      // Row / Col mini labels
      ctx.fillStyle = r === highlightRow ? '#facc15' : '#94a3b8';
      ctx.font = '9px Inter, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(words[r].slice(0, 4), pad - 3, pad + r * cell + cell * 0.65);

      ctx.save();
      ctx.translate(pad + r * cell + cell * 0.55, pad - 4);
      ctx.rotate(-0.6);
      ctx.textAlign = 'left';
      ctx.fillText(words[r].slice(0, 4), 0, 0);
      ctx.restore();
    }
  }

  function updateInspector() {
    const tok = state.sim.tokens[state.selectedToken];
    const attnRow = state.sim.encAttn[state.selectedToken] || [];
    document.getElementById('insp-title').textContent = `Token: "${tok.word}" (pos = ${tok.index})`;
    document.getElementById('insp-role-badge').textContent = tok.role;
    document.getElementById('insp-sub').textContent = `Head ${state.headMode} · Layer ${state.layerDepth}/6 · Total ${state.sim.tokens.length} tokens`;

    drawPEWave(document.getElementById('pe-wave-canvas'), state.sim.tokens, state.selectedToken, state.freqPair);
    drawAttentionMatrix(document.getElementById('attn-matrix-canvas'), state.sim.words, state.sim.encAttn, state.selectedToken);

    const pairs = Array.from(attnRow).map((w, i) => ({ word: state.sim.words[i], weight: w }))
      .sort((a, b) => b.weight - a.weight);
    document.getElementById('top-attn-list').innerHTML = pairs.slice(0, 4).map((p) => `
      <div class="attn-item">
        <span>"${p.word}"</span>
        <strong>${(p.weight * 100).toFixed(1)}%</strong>
      </div>
    `).join('');
  }

  function updatePredictions() {
    const entry = getEntry(state.activeId);
    document.getElementById('seq-insight').textContent = entry.insight;
    document.getElementById('pred-bars').innerHTML = entry.nextProbs.map((c) => `
      <div class="pred-row">
        <div class="pred-row-head">
          <span>"${c.token}"</span>
          <strong>${(c.prob * 100).toFixed(1)}%</strong>
        </div>
        <div class="pred-track">
          <div class="pred-fill" style="width:${(c.prob * 100).toFixed(1)}%"></div>
        </div>
      </div>
    `).join('');
  }

  function populateCompareSelects() {
    const selA = document.getElementById('compare-a');
    const selB = document.getElementById('compare-b');
    [selA, selB].forEach((sel, idx) => {
      const cur = idx === 0 ? state.compareA : state.compareB;
      sel.innerHTML = state.entries.map((e) => `<option value="${e.id}" ${e.id === cur ? 'selected' : ''}>${e.label}</option>`).join('');
    });
  }

  function renderCompareCard(containerId, entryId) {
    const entry = getEntry(entryId);
    const sim = analyzeSentence(entry, state.headMode, state.layerDepth);
    let qIdx = sim.words.findIndex((w) => w.toLowerCase() === (entry.focusQuery || '').toLowerCase());
    if (qIdx < 0) qIdx = 0;

    const row = sim.encAttn[qIdx];
    const ranked = sim.words.map((w, i) => ({ word: w, prob: row[i] }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 3);

    const box = document.getElementById(containerId);
    box.innerHTML = `
      <div class="panel-header">
        <h3>${entry.label}</h3>
        <span class="tag-pill">Query: "${sim.words[qIdx]}"</span>
      </div>
      <p style="font-size:0.86rem;color:#cbd5e1;">"${entry.srcText}"</p>
      <div class="compare-matrix-wrap">
        <canvas class="cmp-matrix" width="185" height="185"></canvas>
        <div style="flex:1;min-width:160px;">
          <div class="sub-label">Top Attended Keys for "${sim.words[qIdx]}"</div>
          <div class="top-attn-list">
            ${ranked.map((r) => `<div class="attn-item"><span>"${r.word}"</span><strong>${(r.prob * 100).toFixed(1)}%</strong></div>`).join('')}
          </div>
        </div>
      </div>
      <p style="font-size:0.84rem;color:#94a3b8;">${entry.insight}</p>
    `;
    drawAttentionMatrix(box.querySelector('.cmp-matrix'), sim.words, sim.encAttn, qIdx);
  }

  function renderComparison() {
    renderCompareCard('compare-card-a', state.compareA);
    renderCompareCard('compare-card-b', state.compareB);
  }

  function renderQuiz() {
    const wrap = document.getElementById('quiz-container');
    wrap.innerHTML = '';
    QUIZ.forEach((item, qIdx) => {
      const card = document.createElement('div');
      card.className = 'quiz-card';
      const chosen = state.quizAnswers[qIdx];
      const answered = chosen !== undefined;
      card.innerHTML = `
        <div class="quiz-q">${item.q}</div>
        <div class="quiz-opts">
          ${item.opts.map((opt, oIdx) => {
            let cls = 'quiz-opt';
            if (answered) {
              if (oIdx === item.ans) cls += ' correct';
              else if (oIdx === chosen) cls += ' wrong';
            }
            return `<button class="${cls}" type="button" data-q="${qIdx}" data-o="${oIdx}" ${answered ? 'disabled' : ''}>${opt}</button>`;
          }).join('')}
        </div>
        ${answered ? `<div class="quiz-exp">${item.exp}</div>` : ''}
      `;
      wrap.appendChild(card);
    });

    wrap.querySelectorAll('.quiz-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = Number(btn.dataset.q);
        const o = Number(btn.dataset.o);
        state.quizAnswers[q] = o;
        const score = QUIZ.reduce((s, item, idx) => s + (state.quizAnswers[idx] === item.ans ? 1 : 0), 0);
        document.getElementById('quiz-score').textContent = `Score: ${score} / ${QUIZ.length}`;
        renderQuiz();
      });
    });
  }

  // Event wiring
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setCameraPreset(btn.dataset.cam);
    });
  });

  document.getElementById('btn-autorotate').addEventListener('click', (e) => {
    const next = !engine.autoRotate;
    engine.setAutoRotate(next);
    e.target.textContent = `Auto-Orbit: ${next ? 'On' : 'Off'}`;
    e.target.classList.toggle('active', next);
  });

  document.getElementById('btn-toggle-waves').addEventListener('click', (e) => {
    state.showWaves = !state.showWaves;
    engine.setShowWaves(state.showWaves);
    e.target.textContent = `3D Waves: ${state.showWaves ? 'On' : 'Off'}`;
    e.target.classList.toggle('active', state.showWaves);
  });

  document.getElementById('select-freq-pair').addEventListener('change', (e) => {
    state.freqPair = Number(e.target.value);
    engine.setFreqPair(state.freqPair);
    updateInspector();
  });

  document.getElementById('select-head').addEventListener('change', (e) => {
    state.headMode = Number(e.target.value);
    recompute(false);
    renderComparison();
  });

  document.getElementById('select-layer').addEventListener('change', (e) => {
    state.layerDepth = Number(e.target.value);
    recompute(false);
    renderComparison();
  });

  document.getElementById('btn-prev-step').addEventListener('click', () => {
    stopTour();
    setStage((state.stage - 1 + STAGES.length) % STAGES.length);
  });

  document.getElementById('btn-next-step').addEventListener('click', () => {
    stopTour();
    setStage((state.stage + 1) % STAGES.length);
  });

  document.getElementById('btn-play-tour').addEventListener('click', toggleTour);

  document.getElementById('compare-a').addEventListener('change', (e) => {
    state.compareA = e.target.value;
    renderComparison();
  });

  document.getElementById('compare-b').addEventListener('change', (e) => {
    state.compareB = e.target.value;
    renderComparison();
  });

  document.getElementById('custom-sentence-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const val = document.getElementById('custom-sentence-input').value.trim();
    if (!val) return;
    const entry = createCustomEntry(val);
    state.entries.push(entry);
    state.activeId = entry.id;
    state.compareB = entry.id;
    renderSentenceBar();
    populateCompareSelects();
    recompute(true);
    renderComparison();
  });

  // Boot
  renderSentenceBar();
  populateCompareSelects();
  setStage(3);
  recompute(true);
  renderComparison();
  renderQuiz();
  engine.start();
})();
