# Transformer ("Attention Is All You Need") 3D Explorer — arXiv:1706.03762

An interactive 3D web application explaining **"Attention Is All You Need"** ([arXiv:1706.03762](https://arxiv.org/pdf/1706.03762)) by Ashish Vaswani et al. (Google Brain & Research, NeurIPS 2017).

## Features
- **Interactive 3D Encoder–Decoder Pipeline (`engine3d.js`)**:
  - 360° orbit camera, zoom, camera presets (*Isometric*, *Encoder Focus*, *Decoder & Mask*, *Top-Down*), and auto-orbit.
  - Step-by-step animated walkthrough across all 6 stages:
    0. Token Embeddings ($d_{\text{model}} = 512$)
    1. Sinusoidal Positional Encoding ($\sin / \cos$ 3D wave pins)
    2. Scaled Dot-Product Attention ($\text{softmax}(QK^\top / \sqrt{d_k})V$)
    3. Multi-Head Encoder Self-Attention ($h = 8$ heads, $N = 6$ layers)
    4. Decoder Causal Mask (`-∞`) & Cross-Attention Bridge
    5. Linear Projection + Softmax Next-Token Probabilities
  - Click any 3D word token to inspect its attention arcs, positional encoding waveform, and $n \times n$ attention matrix.
- **How One Transformer Works Across Different Sentences (`sequences.js`)**:
  - 5 built-in examples (including the Winograd `"too tired"` vs `"too wide"` pair and Figure 4 `"The Law will never be perfect..."`) plus **Custom Sentence Input**.
  - Side-by-side **Sentence A vs. Sentence B Comparison Lab** demonstrating how changing one word redirects `softmax(QKᵀ/√d_k)` with identical weights.
- **Paper Breakdown & Quiz**:
  - Table 1 (Complexity per layer, Sequential ops, Maximum path length), Base vs. Big model specs (`65M` vs `213M`), WMT 2014 EN-DE (`28.4` BLEU) & EN-FR (`41.8` BLEU), and a 5-question quiz.

## Run Locally
```bash
cd /home/sivamohanbabu/transformer-3d-explorer
python3 -m http.server 8080
```
Open `http://localhost:8080/index.html` in your browser.
