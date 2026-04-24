/* ── PrivacyPulse — 3D Particle Network Background ────────────────────
   Pure canvas — animated floating nodes with connecting lines,
   depth simulation (z-axis), subtle rotation, colour-coded per page.
──────────────────────────────────────────────────────────────────── */

(function () {
  const canvas = document.getElementById("bg-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  // Detect theme from URL
  const isFL = location.pathname === "/fl";
  const accentHex = isFL ? "#f59e0b" : "#00e5c3";
  const accentR   = isFL ? 245 : 0;
  const accentG   = isFL ? 158 : 229;
  const accentB   = isFL ? 11  : 195;

  let W, H, cx, cy;
  let nodes = [];
  let mouse = { x: 0, y: 0 };
  let raf;

  const N_NODES   = 70;
  const MAX_DIST  = 160;
  const DEPTH     = 600;

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
    cx = W / 2;
    cy = H / 2;
  }

  function mkNode() {
    return {
      x:  (Math.random() - 0.5) * W  * 1.6,
      y:  (Math.random() - 0.5) * H  * 1.6,
      z:  Math.random() * DEPTH,
      vx: (Math.random() - 0.5) * 0.18,
      vy: (Math.random() - 0.5) * 0.18,
      vz: (Math.random() - 0.5) * 0.35,
      r:  1.2 + Math.random() * 2.2,
      pulse: Math.random() * Math.PI * 2,
    };
  }

  function init() {
    nodes = Array.from({ length: N_NODES }, mkNode);
  }

  function project(x, y, z) {
    const fov  = DEPTH;
    const scale = fov / (fov + z);
    return {
      sx:    cx + x * scale,
      sy:    cy + y * scale,
      scale: scale,
      alpha: scale * 0.85,
    };
  }

  let t = 0;

  function draw() {
    ctx.clearRect(0, 0, W, H);

    // Subtle radial gradient fog
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(W, H) * 0.7);
    grad.addColorStop(0,   `rgba(${accentR},${accentG},${accentB},0.03)`);
    grad.addColorStop(0.5, "rgba(8,12,20,0)");
    grad.addColorStop(1,   "rgba(8,12,20,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    t += 0.004;

    // Gentle mouse-influenced rotation offset
    const rotX = (mouse.y / H - 0.5) * 0.3;
    const rotY = (mouse.x / W - 0.5) * 0.3;

    // Update + project nodes
    const projected = nodes.map(n => {
      n.x += n.vx + rotY * 0.5;
      n.y += n.vy + rotX * 0.5;
      n.z += n.vz;
      n.pulse += 0.025;

      // Wrap around boundaries
      if (n.x > W)     n.x = -W;
      if (n.x < -W)    n.x =  W;
      if (n.y > H)     n.y = -H;
      if (n.y < -H)    n.y =  H;
      if (n.z > DEPTH) n.z = 0;
      if (n.z < 0)     n.z = DEPTH;

      return { n, ...project(n.x, n.y, n.z) };
    });

    // Sort back-to-front
    projected.sort((a, b) => a.scale - b.scale);

    // Draw connections
    for (let i = 0; i < projected.length; i++) {
      const pi = projected[i];
      for (let j = i + 1; j < projected.length; j++) {
        const pj = projected[j];
        const dx = pi.sx - pj.sx;
        const dy = pi.sy - pj.sy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < MAX_DIST) {
          const a = (1 - dist / MAX_DIST) * Math.min(pi.alpha, pj.alpha) * 0.55;
          ctx.beginPath();
          ctx.moveTo(pi.sx, pi.sy);
          ctx.lineTo(pj.sx, pj.sy);
          ctx.strokeStyle = `rgba(${accentR},${accentG},${accentB},${a.toFixed(3)})`;
          ctx.lineWidth   = Math.min(pi.scale, pj.scale) * 0.7;
          ctx.stroke();
        }
      }
    }

    // Draw nodes
    projected.forEach(({ n, sx, sy, scale, alpha }) => {
      const pulse = 0.85 + Math.sin(n.pulse) * 0.15;
      const r     = n.r * scale * pulse;
      const a     = alpha * 0.9;

      // Glow
      const grd = ctx.createRadialGradient(sx, sy, 0, sx, sy, r * 4);
      grd.addColorStop(0,   `rgba(${accentR},${accentG},${accentB},${(a * 0.35).toFixed(3)})`);
      grd.addColorStop(1,   `rgba(${accentR},${accentG},${accentB},0)`);
      ctx.beginPath();
      ctx.arc(sx, sy, r * 4, 0, Math.PI * 2);
      ctx.fillStyle = grd;
      ctx.fill();

      // Core dot
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${accentR},${accentG},${accentB},${a.toFixed(3)})`;
      ctx.fill();
    });

    raf = requestAnimationFrame(draw);
  }

  window.addEventListener("resize", () => { resize(); });
  window.addEventListener("mousemove", e => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
  });

  resize();
  init();
  draw();
})();
