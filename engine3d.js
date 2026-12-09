/**
 * engine3d.js — Interactive 3D Encoder-Decoder Transformer Engine
 * Reference: "Attention Is All You Need" (arXiv:1706.03762)
 */

window.Transformer3DEngine = class Transformer3DEngine {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.cam = {
      yaw: -0.42,
      pitch: 0.34,
      distance: 870,
      targetX: 0,
      targetY: 0,
      targetZ: 0
    };
    this.desiredCam = { ...this.cam };
    this.autoRotate = false;

    this.isDragging = false;
    this.dragMoved = false;
    this.lastMouse = { x: 0, y: 0 };
    this.hoverToken = null;
    this.selectedToken = 0; // Index into source words
    this.hitRegions = [];

    this.stage = 3; // 0..5
    this.headMode = 1;
    this.layerDepth = 6;
    this.showWaves = true;
    this.freqPair = 0;
    this.entry = null;
    this.sim = null;
    this.time = 0;

    this._bindEvents();
    this._resize();
    window.addEventListener('resize', () => this._resize());
  }

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(320, rect.width);
    this.height = Math.max(380, rect.height);
    this.canvas.width = this.width * dpr;
    this.canvas.height = this.height * dpr;
    this.dpr = dpr;
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.dragMoved = false;
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });

    window.addEventListener('mousemove', (e) => {
      const rect = c.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (this.isDragging) {
        const dx = e.clientX - this.lastMouse.x;
        const dy = e.clientY - this.lastMouse.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) this.dragMoved = true;
        this.desiredCam.yaw += dx * 0.0065;
        this.desiredCam.pitch = Math.max(-1.15, Math.min(1.15, this.desiredCam.pitch + dy * 0.0065));
        this.lastMouse = { x: e.clientX, y: e.clientY };
        this.autoRotate = false;
        if (this.callbacks.onAutoRotateChange) this.callbacks.onAutoRotateChange(false);
      } else if (mx >= 0 && my >= 0 && mx <= rect.width && my <= rect.height) {
        this._updateHover(mx, my);
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (this.isDragging && !this.dragMoved) {
        const rect = c.getBoundingClientRect();
        this._handleClick(e.clientX - rect.left, e.clientY - rect.top);
      }
      this.isDragging = false;
    });

    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.desiredCam.distance = Math.max(400, Math.min(1480, this.desiredCam.distance + e.deltaY * 0.55));
    }, { passive: false });

    let lastTouch = null;
    c.addEventListener('touchstart', (e) => {
      if (e.touches.length === 1) {
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
        this.dragMoved = false;
      }
    }, { passive: true });

    c.addEventListener('touchmove', (e) => {
      if (e.touches.length === 1 && lastTouch) {
        const dx = e.touches[0].clientX - lastTouch.x;
        const dy = e.touches[0].clientY - lastTouch.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) this.dragMoved = true;
        this.desiredCam.yaw += dx * 0.007;
        this.desiredCam.pitch = Math.max(-1.15, Math.min(1.15, this.desiredCam.pitch + dy * 0.007));
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
        this.autoRotate = false;
      }
    }, { passive: true });
  }

  _updateHover(mx, my) {
    let found = null;
    for (let i = this.hitRegions.length - 1; i >= 0; i--) {
      const h = this.hitRegions[i];
      if (mx >= h.x - h.r && mx <= h.x + h.r && my >= h.y - h.r && my <= h.y + h.r) {
        found = h.tokenIndex;
        break;
      }
    }
    this.hoverToken = found;
    this.canvas.style.cursor = found !== null ? 'pointer' : (this.isDragging ? 'grabbing' : 'grab');
  }

  _handleClick(mx, my) {
    this._updateHover(mx, my);
    if (this.hoverToken !== null) {
      this.selectedToken = this.hoverToken;
      if (this.callbacks.onSelectToken) this.callbacks.onSelectToken(this.selectedToken);
    }
  }

  setData({ entry, sim, headMode, layerDepth }) {
    this.entry = entry;
    this.sim = sim;
    this.headMode = headMode;
    this.layerDepth = layerDepth;
    if (sim && this.selectedToken >= sim.tokens.length) {
      this.selectedToken = 0;
    }
  }

  setSelectedToken(idx) {
    this.selectedToken = idx;
  }

  setAutoRotate(val) {
    this.autoRotate = val;
  }

  setShowWaves(val) {
    this.showWaves = val;
  }

  setFreqPair(idx) {
    this.freqPair = idx;
  }

  setStage(stage) {
    this.stage = stage;
    const presets = {
      0: { yaw: -0.24, pitch: 0.20, distance: 660, targetX: -240, targetY: 0, targetZ: 0 },
      1: { yaw: -0.52, pitch: 0.30, distance: 620, targetX: -235, targetY: 0, targetZ: 0 },
      2: { yaw: -0.38, pitch: 0.36, distance: 740, targetX: -120, targetY: 0, targetZ: 0 },
      3: { yaw: -0.38, pitch: 0.36, distance: 800, targetX: -35, targetY: 0, targetZ: 0 },
      4: { yaw: -0.44, pitch: 0.34, distance: 840, targetX: 65, targetY: 0, targetZ: 0 },
      5: { yaw: -0.42, pitch: 0.28, distance: 860, targetX: 110, targetY: 0, targetZ: 0 }
    };
    if (presets[stage]) this.desiredCam = { ...presets[stage] };
  }

  setCameraPreset(name) {
    const presets = {
      overview: { yaw: -0.42, pitch: 0.34, distance: 870, targetX: 0, targetY: 0, targetZ: 0 },
      waves: { yaw: -0.62, pitch: 0.28, distance: 560, targetX: -245, targetY: 0, targetZ: 0 },
      encoder: { yaw: -0.46, pitch: 0.36, distance: 660, targetX: -155, targetY: 0, targetZ: 0 },
      decoder: { yaw: -0.34, pitch: 0.36, distance: 680, targetX: 135, targetY: 0, targetZ: 0 },
      top: { yaw: 0.0, pitch: 1.05, distance: 920, targetX: 0, targetY: 0, targetZ: 0 }
    };
    if (presets[name]) this.desiredCam = { ...presets[name] };
  }

  project(x, y, z) {
    const cx = x - this.cam.targetX;
    const cy = y - this.cam.targetY;
    const cz = z - this.cam.targetZ;

    const cosY = Math.cos(this.cam.yaw);
    const sinY = Math.sin(this.cam.yaw);
    const x1 = cx * cosY - cz * sinY;
    const z1 = cx * sinY + cz * cosY;

    const cosP = Math.cos(this.cam.pitch);
    const sinP = Math.sin(this.cam.pitch);
    const y2 = cy * cosP - z1 * sinP;
    const z2 = cy * sinP + z1 * cosP;

    const camZ = z2 + this.cam.distance;
    const fov = 770;
    if (camZ < 40) return null;
    const scale = fov / camZ;
    return {
      x: this.width * 0.5 + x1 * scale,
      y: this.height * 0.52 + y2 * scale,
      scale,
      depth: camZ
    };
  }

  start() {
    const loop = (ts) => {
      this.time = ts * 0.001;
      this._step();
      this._render();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  _step() {
    if (this.autoRotate && !this.isDragging) {
      this.desiredCam.yaw += 0.003;
    }
    const k = 0.09;
    this.cam.yaw += (this.desiredCam.yaw - this.cam.yaw) * k;
    this.cam.pitch += (this.desiredCam.pitch - this.cam.pitch) * k;
    this.cam.distance += (this.desiredCam.distance - this.cam.distance) * k;
    this.cam.targetX += (this.desiredCam.targetX - this.cam.targetX) * k;
    this.cam.targetY += (this.desiredCam.targetY - this.cam.targetY) * k;
    this.cam.targetZ += (this.desiredCam.targetZ - this.cam.targetZ) * k;
  }

  _drawQuad3D(pts, fillStyle, strokeStyle, lineWidth = 1) {
    const proj = pts.map((p) => this.project(p[0], p[1], p[2]));
    if (proj.some((p) => !p)) return null;
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(proj[0].x, proj[0].y);
    for (let i = 1; i < proj.length; i++) ctx.lineTo(proj[i].x, proj[i].y);
    ctx.closePath();
    if (fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
    if (strokeStyle) {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
    return proj;
  }

  _drawLabel3D(x, y, z, text, color = '#e2e8f0', fontSize = 11, align = 'center') {
    const p = this.project(x, y, z);
    if (!p) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.font = `600 ${Math.max(9, Math.round(fontSize * Math.min(1.2, p.scale)))}px Inter, system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.shadowColor = 'rgba(0,0,0,0.85)';
    ctx.shadowBlur = 4;
    ctx.fillText(text, p.x, p.y);
    ctx.restore();
  }

  _render() {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const bg = ctx.createRadialGradient(this.width * 0.5, this.height * 0.45, 30, this.width * 0.5, this.height * 0.5, this.width * 0.78);
    bg.addColorStop(0, '#101d3c');
    bg.addColorStop(0.55, '#070d1d');
    bg.addColorStop(1, '#040711');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, this.width, this.height);

    this.hitRegions = [];
    this._drawFloorGrid();

    if (!this.sim || !this.sim.tokens.length) {
      ctx.restore();
      return;
    }

    const drawables = [];
    const tokens = this.sim.tokens;
    const n = tokens.length;
    const sel = this.selectedToken;
    const attnRow = this.sim.encAttn[sel] || [];

    const srcStep = Math.min(25, 255 / Math.max(1, n));
    const srcStartY = -((n - 1) * srcStep) * 0.5;
    const inputX = -290;

    // =========================================================
    // ZONE 1: Input Token Embeddings + Sinusoidal PE (X = -290)
    // =========================================================
    const srcPositions = [];
    for (let i = 0; i < n; i++) {
      const ty = srcStartY + i * srcStep;
      const tz = Math.sin(i * 0.55) * 26;
      srcPositions.push([inputX, ty, tz]);
      const cp = this.project(inputX, ty, tz);
      if (!cp) continue;

      const t = tokens[i];
      const isSel = i === sel;
      const isHov = i === this.hoverToken;
      const wAttn = attnRow[i] || 0;

      drawables.push({
        depth: cp.depth,
        draw: () => {
          const sz = isSel ? 10 : 7.5;
          const fill = isSel
            ? 'rgba(250, 204, 21, 0.95)'
            : this.stage >= 2 && wAttn > 0.12
              ? `rgba(56, 189, 248, ${0.45 + Math.min(0.55, wAttn * 2.2)})`
              : t.role === 'pronoun'
                ? 'rgba(192, 132, 252, 0.85)'
                : t.role === 'verb'
                  ? 'rgba(52, 211, 153, 0.8)'
                  : 'rgba(99, 102, 241, 0.72)';

          const stroke = isSel ? '#ffffff' : isHov ? '#facc15' : 'rgba(226, 232, 240, 0.45)';

          // 3D Extruded Token Box
          this._drawQuad3D(
            [[inputX - 12, ty - sz, tz - sz], [inputX - 12, ty - sz, tz + sz], [inputX, ty - sz, tz + sz], [inputX, ty - sz, tz - sz]],
            'rgba(15, 23, 42, 0.85)', stroke, 0.8
          );
          this._drawQuad3D(
            [[inputX, ty - sz, tz - sz], [inputX, ty - sz, tz + sz], [inputX, ty + sz, tz + sz], [inputX, ty + sz, tz - sz]],
            fill, stroke, isSel ? 2.1 : 1
          );

          // Sinusoidal Positional Encoding 3D wave pins
          if (this.stage >= 1) {
            const peAmp = t.pe[0] * 18 + t.pe[2] * 10;
            const pA = this.project(inputX + 10, ty, tz);
            const pB = this.project(inputX + 10, ty, tz + peAmp);
            if (pA && pB) {
              ctx.beginPath();
              ctx.moveTo(pA.x, pA.y);
              ctx.lineTo(pB.x, pB.y);
              ctx.strokeStyle = '#38bdf8';
              ctx.lineWidth = 2.6;
              ctx.stroke();

              ctx.fillStyle = '#fde68a';
              ctx.beginPath();
              ctx.arc(pB.x, pB.y, 2.5, 0, Math.PI * 2);
              ctx.fill();
            }
          }

          this._drawLabel3D(inputX - 18, ty + 4, tz, `${t.word}`, isSel ? '#facc15' : '#e2e8f0', isSel ? 12 : 10, 'right');

          this.hitRegions.push({
            x: cp.x,
            y: cp.y,
            r: Math.max(12, sz * 1.9 * cp.scale),
            tokenIndex: i
          });
        }
      });
    }

    // =========================================================
    // ZONE 1B: 3D Continuous Sine & Cosine Positional Wave Ribbons
    // =========================================================
    if (this.showWaves && this.stage >= 1 && n > 1) {
      const waveBands = [
        { pairIdx: 0, x: -248, label: 'i=0 (Fast)', amp: 24 },
        { pairIdx: 1, x: -222, label: 'i=1 (Med)', amp: 22 },
        { pairIdx: 2, x: -196, label: 'i=2 (Slow)', amp: 20 }
      ];
      const yTop = srcStartY - 8;
      const yBot = srcStartY + (n - 1) * srcStep + 8;

      waveBands.forEach((band) => {
        const wc = this.project(band.x, 0, 0);
        if (!wc) return;
        const isActiveBand = band.pairIdx === Math.min(2, this.freqPair);
        const divTerm = Math.pow(10000, (2 * band.pairIdx) / 16);

        drawables.push({
          depth: wc.depth - 2,
          draw: () => {
            const ctx2 = this.ctx;
            ctx2.save();

            // Subtle axis rail
            const axA = this.project(band.x, yTop, 0);
            const axB = this.project(band.x, yBot, 0);
            if (axA && axB) {
              ctx2.beginPath();
              ctx2.moveTo(axA.x, axA.y);
              ctx2.lineTo(axB.x, axB.y);
              ctx2.strokeStyle = 'rgba(148, 163, 184, 0.2)';
              ctx2.lineWidth = 1;
              ctx2.stroke();
            }

            const steps = 64;
            // Draw continuous sin(pos / divTerm) in cyan & cos(pos / divTerm) in gold
            [
              { fn: Math.sin, col: isActiveBand ? 'rgba(56, 189, 248, 0.96)' : 'rgba(56, 189, 248, 0.45)', lw: isActiveBand ? 2.6 : 1.4, phase: 0 },
              { fn: Math.cos, col: isActiveBand ? 'rgba(250, 204, 21, 0.92)' : 'rgba(250, 204, 21, 0.40)', lw: isActiveBand ? 2.4 : 1.3, phase: 0 }
            ].forEach((curve) => {
              ctx2.beginPath();
              let started = false;
              for (let s = 0; s <= steps; s++) {
                const frac = s / steps;
                const posVal = frac * (n - 1);
                const wy = srcStartY + posVal * srcStep;
                const wz = curve.fn((posVal / divTerm) + this.time * 0.35 * (this.stage === 1 ? 1 : 0.25)) * band.amp;
                const pr = this.project(band.x, wy, wz);
                if (!pr) continue;
                if (!started) { ctx2.moveTo(pr.x, pr.y); started = true; }
                else ctx2.lineTo(pr.x, pr.y);
              }
              ctx2.strokeStyle = curve.col;
              ctx2.lineWidth = curve.lw;
              ctx2.stroke();
            });

            // Sample nodes at each discrete token position (exact PE formula without time drift)
            for (let i = 0; i < n; i++) {
              const wy = srcStartY + i * srcStep;
              const sinZ = Math.sin(i / divTerm) * band.amp;
              const cosZ = Math.cos(i / divTerm) * band.amp;
              const pSin = this.project(band.x, wy, sinZ);
              const pCos = this.project(band.x, wy, cosZ);

              if (pSin) {
                ctx2.fillStyle = i === sel ? '#ffffff' : '#38bdf8';
                ctx2.beginPath();
                ctx2.arc(pSin.x, pSin.y, i === sel ? 4.2 : 2.1, 0, Math.PI * 2);
                ctx2.fill();
              }
              if (pCos) {
                ctx2.fillStyle = i === sel ? '#ffffff' : '#facc15';
                ctx2.beginPath();
                ctx2.arc(pCos.x, pCos.y, i === sel ? 4.2 : 2.1, 0, Math.PI * 2);
                ctx2.fill();
              }

              // Connect selected token to its active sin/cos wave coordinates
              if (i === sel && isActiveBand && pSin && pCos) {
                const tokProj = this.project(...srcPositions[sel]);
                if (tokProj) {
                  ctx2.beginPath();
                  ctx2.moveTo(tokProj.x, tokProj.y);
                  ctx2.lineTo(pSin.x, pSin.y);
                  ctx2.moveTo(tokProj.x, tokProj.y);
                  ctx2.lineTo(pCos.x, pCos.y);
                  ctx2.strokeStyle = 'rgba(255, 255, 255, 0.55)';
                  ctx2.setLineDash([3, 3]);
                  ctx2.lineWidth = 1.2;
                  ctx2.stroke();
                  ctx2.setLineDash([]);
                }
              }
            }

            if (this.stage === 1 || isActiveBand) {
              this._drawLabel3D(band.x, yTop - 10, 0, band.label, isActiveBand ? '#7dd3fc' : '#64748b', 9);
            }
            ctx2.restore();
          }
        });
      });
    }

    // =========================================================
    // ZONE 2: 6-Layer Encoder Stack & Self-Attention Arcs (X = -135 .. -30)
    // =========================================================
    const encOutX = -25;
    const encOutPos = srcPositions.map(([, ty, tz]) => [encOutX, ty, tz]);

    if (this.stage >= 2) {
      [-155, -90].forEach((lx, idx) => {
        const lc = this.project(lx, 0, 0);
        if (!lc) return;
        drawables.push({
          depth: lc.depth + 12,
          draw: () => {
            const h = 142, w = 54;
            const active = this.stage === 2 || this.stage === 3;
            this._drawQuad3D(
              [[lx, -h, -w], [lx, -h, w], [lx, h, w], [lx, h, -w]],
              active ? 'rgba(56, 189, 248, 0.13)' : 'rgba(51, 65, 85, 0.12)',
              active ? 'rgba(56, 189, 248, 0.72)' : 'rgba(148, 163, 184, 0.3)',
              active ? 1.7 : 1
            );
            const lbl = idx === 0 ? `Encoder MSA (H${this.headMode})` : `Encoder FFN (L${this.layerDepth})`;
            this._drawLabel3D(lx, -h - 12, 0, lbl, active ? '#7dd3fc' : '#94a3b8', 10);
          }
        });
      });

      // Encoder Self-Attention 3D Bezier Arcs from selected token
      drawables.push({
        depth: (this.project(-115, 0, 0)?.depth || 500) - 6,
        draw: () => {
          const ctx2 = this.ctx;
          ctx2.save();
          const sPos = srcPositions[sel];
          const sProj = this.project(...sPos);
          if (!sProj) { ctx2.restore(); return; }

          for (let j = 0; j < n; j++) {
            const w = attnRow[j] || 0;
            if (w < 0.03 && j !== sel) continue;

            const dPos = encOutPos[j];
            const dProj = this.project(...dPos);
            if (!dProj) continue;

            const arcZ = (j % 2 === 0 ? 1 : -1) * (28 + w * 185);
            const mPos = [
              (sPos[0] + dPos[0]) * 0.5,
              (sPos[1] + dPos[1]) * 0.5 - w * 28,
              (sPos[2] + dPos[2]) * 0.5 + arcZ
            ];
            const mProj = this.project(...mPos);
            if (!mProj) continue;

            const normW = Math.min(1, w * 3.4);
            ctx2.beginPath();
            ctx2.moveTo(sProj.x, sProj.y);
            ctx2.quadraticCurveTo(mProj.x, mProj.y, dProj.x, dProj.y);
            ctx2.strokeStyle = `rgba(250, 204, 21, ${0.15 + normW * 0.85})`;
            ctx2.lineWidth = 0.8 + normW * 3.8;
            ctx2.stroke();

            if (normW > 0.22) {
              const u = (this.time * 0.78 + j * 0.14) % 1;
              const px = (1 - u) * (1 - u) * sProj.x + 2 * (1 - u) * u * mProj.x + u * u * dProj.x;
              const py = (1 - u) * (1 - u) * sProj.y + 2 * (1 - u) * u * mProj.y + u * u * dProj.y;
              ctx2.fillStyle = '#ffffff';
              ctx2.beginPath();
              ctx2.arc(px, py, 2.2 + normW * 1.6, 0, Math.PI * 2);
              ctx2.fill();
            }
          }
          ctx2.restore();
        }
      });

      // Encoder Output Contextual Representations
      for (let i = 0; i < n; i++) {
        const [ox, oy, oz] = encOutPos[i];
        const cp = this.project(ox, oy, oz);
        if (!cp) continue;
        const w = attnRow[i] || 0;
        drawables.push({
          depth: cp.depth,
          draw: () => {
            const sz = 5.5 + w * 12;
            this._drawQuad3D(
              [[ox, oy - sz, oz - sz], [ox, oy - sz, oz + sz], [ox, oy + sz, oz + sz], [ox, oy + sz, oz - sz]],
              i === sel ? '#facc15' : `rgba(56, 189, 248, ${0.4 + Math.min(0.6, w * 2.5)})`,
              '#bae6fd',
              1.1
            );
          }
        });
      }
    }

    // =========================================================
    // ZONE 3: Decoder Stack, Causal Mask & Cross-Attention (X = +60 .. +180)
    // =========================================================
    const tgt = this.sim.tgtTokens;
    const m = tgt.length;
    const decX = 165;
    const decStep = Math.min(26, 195 / Math.max(1, m));
    const decStartY = -((m - 1) * decStep) * 0.5;
    const decPositions = tgt.map((_, i) => [decX, decStartY + i * decStep, Math.cos(i * 0.6) * 20]);

    if (this.stage >= 4) {
      // Causal Mask Glass Barrier (prevents attending to future target tokens)
      const maskX = 85;
      const mc = this.project(maskX, 0, 0);
      if (mc) {
        drawables.push({
          depth: mc.depth + 8,
          draw: () => {
            const h = 128, w = 52;
            this._drawQuad3D(
              [[maskX, -h, -w], [maskX, -h, w], [maskX, h, w], [maskX, h, -w]],
              'rgba(244, 63, 94, 0.10)',
              'rgba(251, 113, 133, 0.7)',
              1.5
            );
            this._drawLabel3D(maskX, -h - 12, 0, 'Decoder Causal Mask (-∞) + Cross-Attn', '#fda4af', 10);
          }
        });
      }

      // Cross-Attention Arcs: Encoder K,V -> Last Decoder Query token
      const lastDecIdx = m - 1;
      const crossRow = this.sim.crossAttn[lastDecIdx] || [];
      drawables.push({
        depth: (this.project(65, 0, 0)?.depth || 500) - 5,
        draw: () => {
          const ctx2 = this.ctx;
          ctx2.save();
          const dProj = this.project(...decPositions[lastDecIdx]);
          if (!dProj) { ctx2.restore(); return; }

          for (let j = 0; j < n; j++) {
            const w = crossRow[j] || 0;
            if (w < 0.05) continue;
            const sPos = encOutPos[j];
            const sProj = this.project(...sPos);
            if (!sProj) continue;

            const mPos = [
              (sPos[0] + decPositions[lastDecIdx][0]) * 0.5,
              (sPos[1] + decPositions[lastDecIdx][1]) * 0.5 - 35 * w,
              (sPos[2] + decPositions[lastDecIdx][2]) * 0.5 + 55 * w
            ];
            const mProj = this.project(...mPos);
            if (!mProj) continue;

            ctx2.beginPath();
            ctx2.moveTo(sProj.x, sProj.y);
            ctx2.quadraticCurveTo(mProj.x, mProj.y, dProj.x, dProj.y);
            ctx2.strokeStyle = `rgba(192, 132, 252, ${0.2 + Math.min(0.8, w * 2.8)})`;
            ctx2.lineWidth = 0.8 + Math.min(3.5, w * 8);
            ctx2.stroke();
          }
          ctx2.restore();
        }
      });

      // Decoder Target Token Cubes
      for (let i = 0; i < m; i++) {
        const [dx, dy, dz] = decPositions[i];
        const cp = this.project(dx, dy, dz);
        if (!cp) continue;
        drawables.push({
          depth: cp.depth,
          draw: () => {
            const isActiveQuery = i === lastDecIdx;
            const sz = isActiveQuery ? 9 : 6.5;
            this._drawQuad3D(
              [[dx, dy - sz, dz - sz], [dx, dy - sz, dz + sz], [dx, dy + sz, dz + sz], [dx, dy + sz, dz - sz]],
              isActiveQuery ? '#c084fc' : 'rgba(168, 85, 247, 0.6)',
              isActiveQuery ? '#f5d0fe' : 'rgba(216, 180, 254, 0.5)',
              isActiveQuery ? 2 : 1
            );
            this._drawLabel3D(dx + 12, dy + 4, dz, tgt[i], isActiveQuery ? '#f5d0fe' : '#cbd5e1', 10, 'left');
          }
        });
      }
    }

    // =========================================================
    // ZONE 4: Linear + Softmax Next-Token Output (X = +295)
    // =========================================================
    if (this.stage >= 4 && this.entry) {
      const outX = 295;
      const lastDec = decPositions[m - 1];
      drawables.push({
        depth: this.project(outX, 0, 0)?.depth || 500,
        draw: () => {
          const pA = this.project(...lastDec);
          const pB = this.project(outX - 35, -20, 0);
          if (pA && pB) {
            ctx.beginPath();
            ctx.moveTo(pA.x, pA.y);
            ctx.lineTo(pB.x, pB.y);
            ctx.strokeStyle = 'rgba(192, 132, 252, 0.85)';
            ctx.lineWidth = 2.4;
            ctx.stroke();
          }

          this._drawQuad3D(
            [[outX - 35, -72, -40], [outX - 35, -72, 40], [outX - 35, 72, 40], [outX - 35, 72, -40]],
            'rgba(52, 211, 153, 0.14)',
            'rgba(52, 211, 153, 0.78)',
            1.6
          );
          this._drawLabel3D(outX - 35, -86, 0, 'Linear + Softmax', '#6ee7b7', 11);

          this.entry.nextProbs.forEach((item, idx) => {
            const by = -45 + idx * 31;
            const len = 18 + item.prob * 88;
            const bx0 = outX - 18;
            const bx1 = bx0 + len;
            const bh = 9;
            this._drawQuad3D(
              [[bx0, by - bh, -8], [bx1, by - bh, -8], [bx1, by + bh, -8], [bx0, by + bh, -8]],
              idx === 0 ? 'rgba(52, 211, 153, 0.92)' : 'rgba(56, 189, 248, 0.65)',
              idx === 0 ? '#6ee7b7' : '#7dd3fc',
              1.2
            );
            this._drawLabel3D(
              bx1 + 8, by + 4, -8,
              `"${item.token}" (${(item.prob * 100).toFixed(1)}%)`,
              idx === 0 ? '#6ee7b7' : '#cbd5e1',
              idx === 0 ? 11 : 10,
              'left'
            );
          });
        }
      });
    }

    drawables.sort((a, b) => b.depth - a.depth);
    for (let i = 0; i < drawables.length; i++) drawables[i].draw();

    // Floor labels
    this._drawLabel3D(-290, 152, 0, '1. Embeddings + Sin/Cos PE', '#94a3b8', 11);
    if (this.stage >= 2) this._drawLabel3D(-95, 160, 0, '2. Encoder (N=6, Self-Attention)', '#94a3b8', 11);
    if (this.stage >= 4) this._drawLabel3D(120, 160, 0, '3. Decoder (Mask + Cross-Attn)', '#94a3b8', 11);
    if (this.stage >= 4) this._drawLabel3D(295, 148, 0, '4. Next-Token Softmax', '#94a3b8', 11);

    ctx.restore();
  }

  _drawFloorGrid() {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.lineWidth = 1;
    const y = 140;
    for (let x = -400; x <= 400; x += 50) {
      const a = this.project(x, y, -220);
      const b = this.project(x, y, 220);
      if (a && b) {
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }
    for (let z = -200; z <= 200; z += 50) {
      const a = this.project(-400, y, z);
      const b = this.project(400, y, z);
      if (a && b) {
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }
    ctx.restore();
  }
};
