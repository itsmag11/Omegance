(function () {
  const STEPS = 20;
  const CENTER = STEPS / 2;

  // Higher file indices carry less detail (positive ω); img10 is the original output.
  const frame = (scene, v) => `imgs/slider${scene}/img${STEPS - v}.jpg?v=12`;

  function initDemo() {
    document.querySelectorAll('.omega-item').forEach((item) => {
      const scene = item.dataset.scene;
      const image = item.querySelector('img');
      const label = item.querySelector('.demo-label');
      const slider = item.querySelector('.omega-range');
      let preloaded = false;

      function render() {
        const v = Number(slider.value);
        image.src = frame(scene, v);
        const level = Math.abs(v - CENTER);
        label.textContent = level === 0 ? 'Original' : `${v < CENTER ? 'Smoother' : 'Richer'} · ${level}/${CENTER}`;
      }

      slider.addEventListener('pointerdown', () => {
        if (preloaded) return;
        preloaded = true;
        for (let v = 0; v <= STEPS; v++) new Image().src = frame(scene, v);
      });
      slider.addEventListener('input', render);
      render();
    });
  }

  function initCompare() {
    const compares = [...document.querySelectorAll('#cmp .compare')];
    const ranges = compares.map((el) => el.querySelector('.compare-range'));

    function setPos(value) {
      compares.forEach((el, i) => {
        ranges[i].value = value;
        el.style.setProperty('--pos', `${value}%`);
      });
    }

    ranges.forEach((range) => {
      range.addEventListener('input', () => setPos(range.value));
    });
    setPos(ranges[0].value);

    const scenesEl = document.getElementById('cmp-scenes');
    const viewers = document.querySelectorAll('#cmp .compare');
    const scenes = ['comp_img2', 'comp_img3', 'comp_img4', 'comp_img5', 'comp_img1'];

    function show(dir) {
      viewers.forEach((el) => {
        const suffix = el.dataset.kind === 'less' ? 'detail-' : 'detail+';
        el.querySelector('.compare-top').src = `imgs/${dir}/original.jpg?v=12`;
        el.querySelector('.compare-base').src = `imgs/${dir}/${encodeURIComponent(suffix)}.jpg?v=12`;
      });
    }

    scenes.forEach((dir, i) => {
      const btn = document.createElement('button');
      btn.className = 'demo-thumb' + (i === 0 ? ' is-active' : '');
      btn.setAttribute('aria-label', `Scene ${i + 1}`);
      btn.innerHTML = `<img src="imgs/${dir}/original.jpg?v=12" alt="">`;
      btn.addEventListener('click', () => {
        scenesEl.querySelectorAll('.demo-thumb').forEach((b) => b.classList.toggle('is-active', b === btn));
        show(dir);
      });
      scenesEl.appendChild(btn);
    });

    show(scenes[0]);
  }

  function initNav() {
    const links = document.querySelectorAll('.topnav-links a[href^="#"]');
    const sections = [...links].map((a) => document.querySelector(a.getAttribute('href')));

    function update() {
      const y = window.scrollY + window.innerHeight * 0.35;
      let current = -1;
      sections.forEach((s, i) => { if (s.getBoundingClientRect().top + window.scrollY <= y) current = i; });
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) current = sections.length - 1;
      links.forEach((a, i) => a.classList.toggle('is-active', i === current));
    }

    window.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    update();
  }

  function initCopy() {
    const btn = document.getElementById('copy-bibtex');
    const text = btn.querySelector('span');
    btn.addEventListener('click', () => {
      navigator.clipboard.writeText(document.getElementById('bibtex-code').textContent).then(() => {
        text.textContent = 'Copied';
        setTimeout(() => { text.textContent = 'Copy'; }, 1500);
      });
    });
  }

  function initStars() {
    const REPO = 'itsmag11/Omegance';
    const CACHE_KEY = 'omegance-stars';
    const CACHE_MS = 60 * 60 * 1000;
    const format = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1).replace(/\.0$/, '') + 'k' : String(n));

    function show(count) {
      document.querySelectorAll('[data-gh-stars]').forEach((el) => {
        el.querySelector('b').textContent = format(count);
        el.hidden = false;
      });
    }

    // The unauthenticated GitHub API allows 60 requests per hour per visitor IP, so cache locally.
    try {
      const cached = JSON.parse(localStorage.getItem(CACHE_KEY) || 'null');
      if (cached && Date.now() - cached.time < CACHE_MS) {
        show(cached.count);
        return;
      }
    } catch (e) { /* ignore malformed cache */ }

    fetch(`https://api.github.com/repos/${REPO}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((data) => {
        if (typeof data.stargazers_count !== 'number') return;
        show(data.stargazers_count);
        try { localStorage.setItem(CACHE_KEY, JSON.stringify({ count: data.stargazers_count, time: Date.now() })); } catch (e) { /* storage unavailable */ }
      })
      .catch(() => {});
  }

  initDemo();
  initCompare();
  initNav();
  initCopy();
  initStars();
})();
