/* ============================================================
   xInfer Documentation — Main JavaScript
   ============================================================ */

const THEMES = ['light', 'dark', 'enflame'];

function getPreferredTheme() {
  const stored = localStorage.getItem('theme');
  if (stored && THEMES.includes(stored)) return stored;
  return 'light';
}

function setTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('theme', theme);
  const sel = document.querySelector('.theme-select');
  if (sel) sel.value = theme;
}

setTheme(getPreferredTheme());

const LANG_KEY = 'lang';
const LEGACY_LANG_KEY = 'xl';

function getLang() {
  const stored = localStorage.getItem(LANG_KEY);
  if (stored === 'zh' || stored === 'en') return stored;
  const legacy = localStorage.getItem(LEGACY_LANG_KEY);
  if (legacy === 'cn') return 'zh';
  if (legacy === 'en') return 'en';
  return 'en';
}
function setLang(lang) {
  localStorage.setItem(LANG_KEY, lang);
  localStorage.setItem(LEGACY_LANG_KEY, lang === 'zh' ? 'cn' : 'en');
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.querySelectorAll('[data-zh][data-en]').forEach(el => {
    el.textContent = el.getAttribute('data-' + lang);
  });
  const btn = document.querySelector('.lang-toggle');
  if (btn) btn.textContent = lang === 'zh' ? 'EN' : '中文';
}

window.addEventListener('storage', event => {
  if (event.key === LANG_KEY || event.key === LEGACY_LANG_KEY) {
    setLang(getLang());
  }
});

document.addEventListener('DOMContentLoaded', () => {
  const sel = document.querySelector('.theme-select');
  if (sel) {
    sel.value = getPreferredTheme();
    sel.addEventListener('change', () => setTheme(sel.value));
  }

  const langBtn = document.querySelector('.lang-toggle');
  if (langBtn) {
    langBtn.addEventListener('click', () => {
      setLang(getLang() === 'zh' ? 'en' : 'zh');
    });
  }
  setLang(getLang());

  initScrollProgress();
  initHeaderScroll();
  initReveal();
  initCounters();
  initTabs();
  initCopyButtons();
  initSidebarTracking();
  initSearch();
  initParticles();
  initCardTracking();
  initTypingAnimation();
  initActiveNav();
  initMobileNav();
  initDemoVideo();
  initDownloads();
});

function initScrollProgress() {
  const bar = document.querySelector('.scroll-progress');
  if (!bar) return;
  window.addEventListener('scroll', () => {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    bar.style.width = h > 0 ? (window.scrollY / h * 100) + '%' : '0%';
  }, { passive: true });
}

function initHeaderScroll() {
  const header = document.querySelector('.site-header');
  if (!header) return;
  window.addEventListener('scroll', () => {
    header.classList.toggle('scrolled', window.scrollY > 10);
  }, { passive: true });
}

function initReveal() {
  const els = document.querySelectorAll('.reveal');
  if (!els.length) return;
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('visible'); observer.unobserve(e.target); } });
  }, { threshold: 0.08 });
  els.forEach(el => observer.observe(el));
}

function initCounters() {
  const cards = document.querySelectorAll('[data-counter]');
  if (!cards.length) return;
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        animateCounter(e.target);
        observer.unobserve(e.target);
      }
    });
  }, { threshold: 0.3 });
  cards.forEach(c => observer.observe(c));
}

function animateCounter(el) {
  const target = Number(el.dataset.target);
  const decimals = el.dataset.target.split('.')[1]?.length || 0;
  const suffix = el.getAttribute('data-suffix') || '';
  const duration = 2000;
  const start = performance.now();
  function update(now) {
    const t = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = (ease * target).toFixed(decimals) + suffix;
    if (t < 1) requestAnimationFrame(update);
  }
  requestAnimationFrame(update);
}

function initTabs() {
  document.querySelectorAll('.tab-btn[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      const group = btn.closest('.tabs') || btn.parentElement;
      const contentParent = group.parentElement;
      group.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      contentParent.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
      const target = contentParent.querySelector('#' + btn.getAttribute('data-tab'));
      if (target) target.classList.add('active');
    });
  });
}

function initCopyButtons() {
  document.querySelectorAll('.copy-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const text = btn.getAttribute('data-copy-text') || btn.closest('pre')?.querySelector('code')?.textContent || '';
      navigator.clipboard.writeText(text).then(() => {
        const orig = btn.textContent;
        btn.textContent = '✓';
        setTimeout(() => { btn.textContent = orig; }, 1500);
      });
    });
  });
}

function initSidebarTracking() {
  const links = document.querySelectorAll('.doc-sidebar a[href^="#"]');
  if (!links.length) return;
  const sections = Array.from(links).map(a => document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
  window.addEventListener('scroll', () => {
    let current = '';
    for (const sec of sections) {
      if (sec.getBoundingClientRect().top <= 120) current = sec.id;
    }
    links.forEach(a => {
      a.classList.toggle('active', a.getAttribute('href') === '#' + current);
    });
  }, { passive: true });
}

const SEARCH_INDEX = [
  { title: 'Home', url: 'index.html', desc: 'xInfer overview, features, and quick start', keywords: 'home overview features performance xinfer' },
  { title: 'Getting Started', url: 'getting-started.html', desc: 'Installation, prerequisites, and first run', keywords: 'install setup prerequisites cuda metal docker build npm pip' },
  { title: 'DeepSeek V4.1 Flash 1214', url: 'getting-started.html#deepseek41', desc: 'GGUF selection, Engram and DSpark-3 on CUDA and Metal', keywords: 'deepseek v4.1 1214 iq1_m iq1_s iq2_xxs ngram draft-model mmproj 推测解码 量化' },
  { title: 'User Guide', url: 'user-guide.html', desc: 'Model loading, quantization, KV cache, multi-GPU, PD disaggregation', keywords: 'model gguf fp8 quantization kv cache multi-gpu turbo pd disaggregation mtp' },
  { title: 'Developer Guide', url: 'developer-guide.html', desc: 'Architecture, contributing, extending models', keywords: 'architecture scheduler pipeline contributing extend model rust crate' },
  { title: 'API Reference', url: 'api-reference.html', desc: 'CLI flags, REST endpoints, environment variables', keywords: 'cli api rest openai endpoint flag env structured outputs guided decoding' },
];

function initSearch() {
  const overlay = document.querySelector('.search-overlay');
  if (!overlay) return;
  const input = overlay.querySelector('.search-input');
  const results = overlay.querySelector('.search-results');
  const triggers = document.querySelectorAll('[data-search-trigger]');

  function open() { overlay.classList.add('active'); setTimeout(() => input.focus(), 100); }
  function close() { overlay.classList.remove('active'); input.value = ''; results.innerHTML = '<div class="search-hint">Type to search documentation...</div>'; }

  triggers.forEach(t => t.addEventListener('click', open));
  overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'k') { e.preventDefault(); open(); }
    if (e.key === 'Escape') close();
  });

  input.addEventListener('input', () => {
    const q = input.value.toLowerCase().trim();
    if (!q) { results.innerHTML = '<div class="search-hint">Type to search documentation...</div>'; return; }
    const matches = SEARCH_INDEX.filter(item =>
      item.title.toLowerCase().includes(q) || item.desc.toLowerCase().includes(q) || item.keywords.includes(q)
    );
    if (!matches.length) { results.innerHTML = '<div class="search-hint">No results found</div>'; return; }
    results.innerHTML = matches.map(m =>
      `<a class="search-result-item" href="${m.url}"><div class="search-result-title">${m.title}</div><div class="search-result-desc">${m.desc}</div></a>`
    ).join('');
  });
}

function initParticles() {
  const canvas = document.getElementById('particles');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let w, h, particles = [], mouse = { x: -999, y: -999 };

  function resize() { w = canvas.width = canvas.offsetWidth; h = canvas.height = canvas.offsetHeight; }
  resize();
  window.addEventListener('resize', resize);
  canvas.addEventListener('mousemove', e => { mouse.x = e.offsetX; mouse.y = e.offsetY; });
  canvas.addEventListener('mouseleave', () => { mouse.x = -999; mouse.y = -999; });

  function getColors() {
    const theme = document.documentElement.getAttribute('data-theme');
    if (theme === 'dark') return { r: 129, g: 140, b: 248 };
    if (theme === 'enflame') return { r: 245, g: 158, b: 11 };
    return { r: 99, g: 102, b: 241 };
  }

  for (let i = 0; i < 50; i++) {
    particles.push({
      x: Math.random() * 2000, y: Math.random() * 1000,
      vx: (Math.random() - 0.5) * 0.5, vy: (Math.random() - 0.5) * 0.5,
      size: Math.random() * 2 + 1
    });
  }

  function draw() {
    ctx.clearRect(0, 0, w, h);
    const c = getColors();
    particles.forEach(p => {
      const dx = mouse.x - p.x, dy = mouse.y - p.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < 150) { p.vx += dx * 0.0003; p.vy += dy * 0.0003; }
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0 || p.x > w) p.vx *= -1;
      if (p.y < 0 || p.y > h) p.vy *= -1;
      p.x = Math.max(0, Math.min(w, p.x));
      p.y = Math.max(0, Math.min(h, p.y));
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${c.r},${c.g},${c.b},0.4)`;
      ctx.fill();
    });
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < 130) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(${c.r},${c.g},${c.b},${0.15 * (1 - d / 130)})`;
          ctx.stroke();
        }
      }
    }
    requestAnimationFrame(draw);
  }
  draw();
}

function initCardTracking() {
  document.querySelectorAll('.feature-card, .community-card').forEach(card => {
    card.addEventListener('mousemove', e => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--mouse-x', ((e.clientX - rect.left) / rect.width * 100) + '%');
      card.style.setProperty('--mouse-y', ((e.clientY - rect.top) / rect.height * 100) + '%');
    });
  });
}

function initTypingAnimation() {
  const container = document.getElementById('hero-typing-code');
  if (!container) return;
  const codeEl = container.querySelector('code');
  if (!codeEl) return;

  const lines = [
    { text: '$ xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4 --ui-server', html: '<span class="token-comment">$</span> <span class="token-keyword">xinfer</span> <span class="token-flag">--m</span> <span class="token-string">Qwen/Qwen3.6-27B-FP8</span> <span class="token-flag">--kvcache-dtype</span> <span class="token-value">turbo4</span> <span class="token-flag">--ui-server</span>' },
    { text: '', html: '' },
    { text: '  Loading model weights... ████████████ 100%', html: '  Loading model weights... <span class="token-value">████████████</span> <span class="token-number">100%</span>' },
    { text: '  KV cache: turbo4, ~3.7x compression', html: '  KV cache: <span class="token-value">turbo4</span>, ~<span class="token-number">3.7x</span> compression' },
    { text: '  CUDA graphs captured for batch 1..32', html: '  CUDA graphs captured for batch <span class="token-number">1</span>..<span class="token-number">32</span>' },
    { text: '', html: '' },
    { text: '  ✓ API server ready at http://0.0.0.0:8000', html: '  <span class="token-value">✓</span> API server ready at <span class="token-string">http://0.0.0.0:8000</span>' },
    { text: '  ✓ Web UI ready at http://0.0.0.0:8001', html: '  <span class="token-value">✓</span> Web UI ready at <span class="token-string">http://0.0.0.0:8001</span>' },
  ];

  const CHAR_DELAY = 14;
  const LINE_PAUSE = 60;
  let lineIdx = 0, charIdx = 0, currentLines = [];

  function renderCurrent() {
    const html = currentLines.map((l, i) => {
      if (i < lineIdx) return l.html;
      if (i === lineIdx) return l.text.substring(0, charIdx) + '<span class="typing-cursor"></span>';
      return '';
    }).join('\n');
    codeEl.innerHTML = html;
  }

  function typeNext() {
    if (lineIdx >= lines.length) {
      codeEl.innerHTML = currentLines.map(l => l.html).join('\n');
      return;
    }
    if (charIdx < lines[lineIdx].text.length) {
      charIdx++;
      renderCurrent();
      setTimeout(typeNext, CHAR_DELAY);
    } else {
      currentLines[lineIdx].typed = true;
      codeEl.innerHTML = currentLines.map((l, i) => i <= lineIdx ? l.html : '').join('\n');
      lineIdx++;
      charIdx = 0;
      if (lineIdx < lines.length) {
        currentLines.push({ ...lines[lineIdx] });
        setTimeout(typeNext, LINE_PAUSE);
      } else {
        codeEl.innerHTML = currentLines.map(l => l.html).join('\n');
      }
    }
  }

  currentLines.push({ ...lines[0] });
  setTimeout(typeNext, 500);
}

function initActiveNav() {
  const path = window.location.pathname.split('/').pop() || 'index.html';
  document.querySelectorAll('.nav-links a').forEach(a => {
    const href = a.getAttribute('href');
    a.classList.toggle('active', href === path);
  });
}

function initMobileNav() {
  const toggle = document.querySelector('.mobile-toggle');
  const nav = document.querySelector('.nav-links');
  if (!toggle || !nav) return;
  toggle.addEventListener('click', () => nav.classList.toggle('mobile-open'));
}

function initDemoVideo() {
  const vid = document.getElementById('demo-vid');
  if (!vid) return;
  const obs = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) vid.play().catch(() => {});
      else vid.pause();
    });
  }, { threshold: 0.4 });
  obs.observe(vid);
}

function initDownloads() {
  const grid = document.getElementById('dl-cards');
  const pipGrid = document.getElementById('pip-grid');
  if (!grid) return;

  const XINFER_VER = '0.14.12';
  const DL_BASE = 'https://github.com/guoqingbao/xinfer/releases/download/v' + XINFER_VER + '/';
  const archs = [
    { sm: 'sm70',  n: '70',  name: 'SM70',  gpu: 'V100',                  cuda: 'CUDA 12.6', arch: 'x64' },
    { sm: 'sm75',  n: '75',  name: 'SM75',  gpu: 'T4 / Turing',           cuda: 'CUDA 12.6', arch: 'x64' },
    { sm: 'sm80',  n: '80',  name: 'SM80',  gpu: 'A100 / A10',            cuda: 'CUDA 12.6', arch: 'x64' },
    { sm: 'sm89',  n: '89',  name: 'SM89',  gpu: 'RTX 4090 / L40',        cuda: 'CUDA 12.6', arch: 'x64' },
    { sm: 'sm90',  n: '90',  name: 'SM90',  gpu: 'H800 / H200',           cuda: 'CUDA 13', arch: 'x64' },
    { sm: 'sm100', n: '100', name: 'SM100', gpu: 'B100 / B200',           cuda: 'CUDA 13', arch: 'x64' },
    { sm: 'sm120', n: '120', name: 'SM120', gpu: 'RTX 5090 / RTX PRO 6000', cuda: 'CUDA 13', arch: 'x64' },
    { sm: 'sm121', n: '121', name: 'SM121', gpu: 'DGX Spark / GB10',      cuda: 'CUDA 13', arch: 'arm64' },
  ];
  const metalArch = { sm: 'metal', n: 'metal', name: 'Metal', gpu: 'macOS Apple Silicon', cuda: '' };

  function renderCards(type) {
    grid.innerHTML = '';
    const items = archs.slice();
    if (type !== 'deb') items.push(metalArch);
    const lang = getLang();
    const dlText = lang === 'zh' ? '下载 →' : 'Download →';
    items.forEach(a => {
      const cpuArch = a.arch || 'x64';
      let fname;
      if (type === 'deb') {
        fname = 'xinfer-linux-' + cpuArch + '-' + a.sm + '.deb';
      } else if (type === 'tar') {
        fname = a.sm === 'metal'
          ? 'xinfer-' + XINFER_VER + '-darwin-arm64-metal.tar.gz'
          : 'xinfer-' + XINFER_VER + '-linux-' + cpuArch + '-' + a.sm + '.tar.gz';
      } else {
        const platTag = cpuArch === 'arm64' ? 'manylinux_2_34_aarch64' : 'manylinux_2_34_x86_64';
        fname = a.sm === 'metal'
          ? 'xinfer-' + XINFER_VER + '-metal-cp38-abi3-macosx_14_0_arm64.whl'
          : 'xinfer-' + XINFER_VER + '-' + a.n + '-cp38-abi3-' + platTag + '.whl';
      }
      const el = document.createElement('a');
      el.href = DL_BASE + fname;
      el.target = '_blank';
      el.className = 'dl-card reveal';
      el.innerHTML =
        '<h4>' + a.name + ' — ' + a.gpu + '</h4>' +
        (a.cuda ? '<div class="dl-desc">' + a.cuda + '</div>' : '<div class="dl-desc">Apple Silicon</div>') +
        '<span class="dl-file">' + fname + '</span>' +
        '<span class="dl-action">' + dlText + '</span>';
      grid.appendChild(el);
    });
    initReveal();
  }

  renderCards('deb');

  document.querySelectorAll('.dl-tabs button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.dl-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderCards(btn.getAttribute('data-dt'));
    });
  });

  if (pipGrid) {
    const sms = ['sm70', 'sm75', 'sm80', 'sm89', 'sm90', 'sm100', 'sm120', 'sm121', 'metal'];
    sms.forEach(v => {
      const cmd = 'pip install xinfer --index-url https://guoqingbao.github.io/xinfer/' + v + '/';
      const div = document.createElement('div');
      div.className = 'pip-item';
      div.innerHTML = '<code>' + cmd + '</code><button class="copy-btn" data-copy-text="' + cmd + '">Copy</button>';
      div.querySelector('.copy-btn').addEventListener('click', function() {
        const b = this;
        navigator.clipboard.writeText(cmd).then(() => {
          b.textContent = '✓';
          setTimeout(() => { b.textContent = 'Copy'; }, 1500);
        });
      });
      pipGrid.appendChild(div);
    });
  }
}
