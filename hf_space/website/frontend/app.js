/* MLEE Scan Lab - single-page frontend (vanilla JS + Chart.js). */
const $ = (s, r = document) => r.querySelector(s);
const app = $('#app');
const MN = { pca_svm_rbf: 'PCA + SVM (RBF)', pca_logreg: 'PCA + Logistic Reg.', mlp: 'MLP', simple_cnn: 'Simple CNN', resnet18: 'ResNet-18 (transfer)' };
const MODELS = Object.keys(MN);
const DN = { chest_covid_radiography: 'Chest X-ray (COVID-19)', chest_tb: 'Chest X-ray (TB)', brain_mri: 'Brain MRI', malaria_cells: 'Malaria cells' };
const SRC = { chest_covid_radiography: 'COVID-19 Radiography Database (Kaggle)', chest_tb: 'Tuberculosis Chest X-ray Database (Kaggle)', brain_mri: 'Brain Tumor MRI Dataset (Kaggle)', malaria_cells: 'Cell Images for Detecting Malaria (Kaggle / NIH)' };
const COL = ['#1558C9', '#2f78ee', '#7aa8f5', '#D4FF24', '#8A99B5'];
let VER = null, SERVED = 'v2', M = null, charts = [], state = { rds: null, rmodel: 'resnet18', sort: ['f1_macro', -1] };
const pct = v => (v * 100).toFixed(1) + '%';
const f3 = v => (v == null || isNaN(v) ? '-' : v.toFixed(3));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

Chart.defaults.color = '#8A99B5'; Chart.defaults.borderColor = '#1c2432'; Chart.defaults.font.family = 'Inter';
function killCharts() { charts.forEach(c => c.destroy()); charts = []; }
function chart(el, cfg) { const c = new Chart(el, cfg); charts.push(c); return c; }
async function loadMetrics() {
  if (M) return M;
  if (!VER) { try { SERVED = (await fetch('/api/version').then(r => r.json())).served || 'v2'; } catch (e) { SERVED = 'v1'; } VER = SERVED; }
  const r = await fetch('/api/metrics?version=' + VER); if (!r.ok) throw new Error('metrics not available');
  M = await r.json(); return M;
}
const DS = () => Object.keys(M.datasets);

/* ------------------------------------------------ router */
const routes = { home, analyze, results, training, metrics: metricsPage, methods };
async function route() {
  killCharts();
  const r = (location.hash.replace('#/', '') || 'home').split('?')[0];
  document.querySelectorAll('#links a').forEach(a => a.classList.toggle('on', a.dataset.r === r));
  app.innerHTML = '<p class="lead">Loading...</p>';
  try { await (routes[r] || home)(); } catch (e) { app.innerHTML = `<p class="err">Error: ${esc(e.message)}</p>`; console.error(e); }
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route); route();

/* ------------------------------------------------ HOME */
async function home() {
  await loadMetrics();
  const best = Math.max(...DS().map(d => M.datasets[d].models.resnet18.accuracy));
  app.innerHTML = `
  <div class="kicker">Multi-disease medical image classification</div>
  <h1 class="hero">See what<br>the scan <em>says</em></h1>
  <p class="lead">Upload an X-ray, MRI or blood-cell image and a ResNet-18 trained on public datasets tells you what it sees &mdash; and shows <i>where</i> it looked. Every metric, confusion matrix and training detail behind it is on this site.</p>
  <div class="btns"><a class="btn main" href="#/analyze">Try it &rarr;</a><a class="btn" href="#/results">See results</a></div>
  <div class="stats">
    <div class="stat"><b>4</b><small>Diseases / datasets</small></div>
    <div class="stat"><b>7</b><small>Methods compared</small></div>
    <div class="stat"><b>${pct(best)}</b><small>Best ResNet-18 accuracy</small></div>
    <div class="stat"><b>${DS().reduce((a, d) => a + M.datasets[d].split.test, 0).toLocaleString()}</b><small>Held-out test images</small></div>
  </div>
  <h3>What is inside</h3>
  <div class="grid g3">
    ${[['Analyze', 'Run a prediction with Grad-CAM heatmap.', 'analyze'], ['Results', 'Accuracy, recall, F1, AUC, confusion matrices, TP / FP / FN / TN.', 'results'], ['Training', 'Data, split, hyper-parameters, loss curves and saved weights.', 'training'], ['Metrics explained', 'Plain-language definitions with an interactive example.', 'metrics'], ['Methods', 'PCA, SVM, k-means, GMM, MLP, CNN, transfer learning.', 'methods']]
      .map(([t, d, r]) => `<a class="card" href="#/${r}" style="color:inherit"><div class="kicker">${t}</div><p style="margin:8px 0 0">${d}</p></a>`).join('')}
  </div>`;
}

/* ------------------------------------------------ ANALYZE */
async function analyze() {
  const [meta, samples] = await Promise.all([fetch('/api/meta').then(r => r.json()), fetch('/api/samples').then(r => r.json())]);
  let ds = meta.datasets[0].id, file = null, sel = null;
  fetch('/api/version').then(r => r.json()).then(v => { const b = $('#vbadge'); if (b) b.textContent = v.served === 'v2' ? 'robust v2 models (10 epochs, strong augmentation, label smoothing, mixup)' : 'standard v1 models'; }).catch(() => {});
  app.innerHTML = `
  <div class="kicker">Live demo</div><h2>Analyze an <em>image</em></h2>
  <p class="lead">Pick a disease type, choose a sample or upload your own image, then press Analyze.</p>
  <div class="note" style="margin-top:0"><b style="color:var(--text)">Research demo for coursework &mdash; not a medical diagnosis.</b> Do not upload real patient images you are not allowed to share. Serving: <b id="vbadge" style="color:var(--lime)">robust v2 models</b>.</div>
  <div class="tabs" id="dstabs">${meta.datasets.map(d => `<button class="tab" data-d="${d.id}">${DN[d.id]}</button>`).join('')}</div>
  <div class="grid g2">
    <div class="card">
      <div class="kicker" id="dtitle"></div>
      <div class="thumbs" id="thumbs"></div>
      <label class="drop" id="drop">Drop an image here or click to upload<input id="fi" type="file" accept="image/*" hidden></label>
      <div id="chosen" class="lead" style="font-size:14px;margin-top:10px"></div>
      <div class="btns"><button class="btn main" id="go" disabled>Analyze</button></div>
    </div>
    <div class="card" id="out"><div class="lead">Results will appear here.</div></div>
  </div>`;
  const setDs = id => {
    ds = id; file = null; sel = null;
    document.querySelectorAll('#dstabs .tab').forEach(t => t.classList.toggle('on', t.dataset.d === id));
    const m = meta.datasets.find(d => d.id === id);
    $('#dtitle').textContent = m.title + ' - classes: ' + m.classes.join(', ');
    $('#thumbs').innerHTML = samples[id].map((s, i) => `<div class="thumb" data-i="${i}" title="true class: ${esc(s.true_class)}"><img src="${s.url}"></div>`).join('');
    document.querySelectorAll('.thumb').forEach(t => t.onclick = async () => {
      document.querySelectorAll('.thumb').forEach(x => x.classList.remove('on')); t.classList.add('on');
      const s = samples[id][+t.dataset.i]; const b = await (await fetch(s.url)).blob();
      file = new File([b], s.file, { type: b.type }); sel = s; $('#chosen').textContent = `Sample selected (true label: ${s.true_class})`; $('#go').disabled = false;
    });
    $('#chosen').textContent = ''; $('#go').disabled = true; $('#out').innerHTML = '<div class="lead">Results will appear here.</div>';
  };
  document.querySelectorAll('#dstabs .tab').forEach(t => t.onclick = () => setDs(t.dataset.d));
  const fi = $('#fi'), drop = $('#drop');
  const pick = f => { if (!f) return; file = f; sel = null; document.querySelectorAll('.thumb').forEach(x => x.classList.remove('on')); $('#chosen').textContent = 'Uploaded: ' + f.name; $('#go').disabled = false; };
  fi.onchange = () => pick(fi.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); pick(e.dataTransfer.files[0]); };
  $('#go').onclick = async () => {
    const b = $('#go'); b.disabled = true; b.innerHTML = '<span class="spin"></span> Analyzing';
    const fd = new FormData(); fd.append('file', file); fd.append('dataset', ds);
    try {
      const r = await fetch('/api/predict', { method: 'POST', body: fd });
      if (r.status === 400) { $('#out').innerHTML = `<div class="note" style="border-color:var(--warn)"><b style="color:var(--warn)">Can't analyze this image.</b> ${esc((await r.json()).detail)}</div>`; }
      else if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      else show(await r.json(), sel);
    } catch (e) { $('#out').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    b.disabled = false; b.textContent = 'Analyze';
  };
  function show(r, s) {
    const idx = r.probabilities.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const dsName = { chest_covid_radiography: 'chest X-ray', chest_tb: 'chest X-ray', brain_mri: 'brain MRI', malaria_cells: 'blood-cell image' }[r.dataset];
    const nr = r.verdict === 'Not reliable', unc = r.verdict === 'Uncertain';
    const cls = nr ? 'bad' : unc ? 'warn' : 'ok';
    const color = nr ? 'var(--bad)' : unc ? 'var(--warn)' : 'var(--lime)';
    const flagged = !r.in_distribution;
    $('#out').innerHTML = `
      <div class="kicker">Verdict</div>
      <div class="big" style="color:${color}">${esc(r.verdict)}</div>
      <div style="color:var(--muted);font-size:14px">${nr ? 'The prediction below should not be trusted.' : unc ? 'The model is not sure enough. Treat the answer as a guess.' : 'The model is sure, stable under small changes, and a second model agrees.'}</div>
      ${(r.reasons || []).length ? `<ul style="margin:12px 0 0;padding-left:20px;font-size:14px">${r.reasons.map(x => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
      ${(r.notes || []).length ? `<div style="color:var(--muted);font-size:13px;margin-top:8px">Note: ${r.notes.map(esc).join(' ')}</div>` : ''}
      ${(r.suggestions || []).length ? `<div class="btns" style="margin:12px 0 0">${r.suggestions.map((sg, i) => `<button class="btn sug" data-i="${i}">Looks like ${esc(sg.title)} &mdash; switch &amp; re-run</button>`).join('')}</div>` : ''}
      ${flagged && r.reason === 'wrong_modality' ? `<div style="color:var(--muted);font-size:13px;margin-top:8px">The image looks like: ${esc(r.gate.predicted.replace('_', ' '))} (${pct(r.gate.probability)} sure), not a ${dsName}.</div>` : ''}
      ${nr ? `<div style="margin-top:10px"><label style="cursor:pointer"><input type="checkbox" id="showany"> show the model's answer anyway</label></div>` : ''}
      <div id="reliable" style="${nr ? 'display:none' : ''}">
        <h3>Model's best guess</h3>
        <div style="font:400 34px/1 Anton;text-transform:uppercase">${esc(r.top_class)}</div>
        <div style="color:var(--muted);font-size:14px;margin-top:6px" title="Calibrated, averaged over 8 slightly altered copies. Confidence is how sure the model is, not whether it is correct.">Model confidence: <b style="color:var(--text)">${(r.confidence_low * 100).toFixed(0)}&ndash;${(r.confidence_high * 100).toFixed(0)}%</b> across 8 altered copies (average ${pct(r.confidence)}) &#9432;</div>
        <div style="color:var(--muted);font-size:13px">Second model (simple CNN) says: ${esc(r.cnn_top)} ${r.models_agree ? '(agrees)' : '(disagrees)'}</div>
        ${s ? `<div style="color:var(--muted);font-size:13px;margin-top:4px">True label: <b style="color:var(--text)">${esc(s.true_class)}</b> ${s.true_class === r.top_class ? '(match)' : '(model differs)'}</div>` : ''}
        <h3>Average class probabilities (calibrated)</h3>
        ${idx.map(([p, i], k) => `<div class="bar ${k === 0 ? 'top' : ''}"><span>${esc(r.classes[i])}</span><div class="track"><div class="fill" data-w="${p * 100}"></div></div><span>${pct(p)}</span></div>`).join('')}
        <h3>Grad-CAM: where the model looked</h3>
        <div class="cam"><img src="${r.original}"><img class="over" id="ov" src="${r.heatmap}" style="opacity:.6"></div>
        <input type="range" id="sl" min="0" max="100" value="60"><div style="color:var(--muted);font-size:12px">Original &larr; slider &rarr; heatmap</div>
        <div class="note">Grad-CAM highlights (red/yellow) the regions that pushed the ResNet-18 most towards its top class. It shows what the network used, not proof of disease.</div>
      </div>
      <div class="note" style="border-color:var(--cobalt)"><b style="color:var(--text)">Please read:</b> these models learned from a few public datasets collected at a small number of hospitals. Such datasets are known to let models pick up shortcuts (hospital markers, text, image source) instead of disease. So even a calibrated confidence only means <i>how sure the model is</i>, not <i>how likely a patient is ill</i>. See <a href="#/metrics">Metrics explained</a>.</div>`;
    const fillBars = () => document.querySelectorAll('.fill').forEach(f => f.style.width = f.dataset.w + '%');
    requestAnimationFrame(fillBars);
    $('#sl').oninput = e => $('#ov').style.opacity = e.target.value / 100;
    if (nr) $('#showany').onchange = e => { $('#reliable').style.display = e.target.checked ? 'block' : 'none'; requestAnimationFrame(fillBars); };
    document.querySelectorAll('.sug').forEach(bt => bt.onclick = () => { const sg = r.suggestions[+bt.dataset.i]; const f = file, sl = sel; setDs(sg.dataset); file = f; sel = sl; $('#chosen').textContent = 'Re-running with ' + sg.title; $('#go').disabled = false; $('#go').click(); });
  }
  setDs(ds);
}

/* ------------------------------------------------ RESULTS */
let CAL = null;
async function results() {
  await loadMetrics();
  if (!CAL) CAL = await fetch('/api/calibration?version=' + VER).then(r => r.json()).catch(() => null);
  state.rds = state.rds || DS()[0];
  const rows = [];
  DS().forEach(d => MODELS.forEach(m => rows.push({ d, m, ...M.datasets[d].models[m] })));
  const cols = [['accuracy', 'Accuracy'], ['balanced_accuracy', 'Bal. acc.'], ['precision_macro', 'Precision'], ['recall_macro', 'Recall'], ['f1_macro', 'F1'], ['roc_auc_ovr', 'ROC-AUC']];
  app.innerHTML = `
  <div class="kicker">Evaluation on held-out test images</div><h2>Results <em>&amp; metrics</em></h2>
  <p class="lead">Every method was trained on the same 70% train split and scored on the same untouched 15% test split. Macro metrics average the per-class values. Click a row to inspect its confusion matrix.</p>
  <div class="tabs" id="vtabs"><span class="kicker" style="align-self:center;margin-right:6px">Model version</span>
    <button class="tab ${VER === 'v2' ? 'on' : ''}" data-v="v2">v2 robust${SERVED === 'v2' ? ' (served on Analyze)' : ''}</button><button class="tab ${VER === 'v1' ? 'on' : ''}" data-v="v1">v1 standard${SERVED === 'v1' ? ' (served on Analyze)' : ''}</button></div>
  <div style="color:var(--muted);font-size:13px;margin:-6px 0 8px">${VER === 'v2' ? 'v2 = SimpleCNN and ResNet-18 retrained for robustness (10 epochs, strong augmentation, label smoothing, mixup, weight decay 5e-4). PCA/SVM/logistic regression and the MLP are unchanged from v1.' : 'v1 = standard training (6 epochs, light augmentation).'}</div>
  <div class="tabs"><button class="tab on" data-t="m">Accuracy &amp; metrics</button><button class="tab" data-t="r">Robustness (stress test)</button></div>
  <div id="mres">
  <h3>F1 score per method</h3><div class="card"><canvas id="bc" height="110"></canvas></div>
  <h3>All metrics <span style="text-transform:none;letter-spacing:0">(click a column header to sort)</span></h3>
  <div class="card scroll"><table id="tbl"></table></div>
  <div id="detail"></div><div id="calib"></div></div><div id="rres" style="display:none"></div>`;
  chart($('#bc'), { type: 'bar', data: { labels: DS().map(d => DN[d]), datasets: MODELS.map((m, i) => ({ label: MN[m], data: DS().map(d => M.datasets[d].models[m].f1_macro), backgroundColor: m === 'resnet18' ? '#D4FF24' : ['#1558C9', '#2f78ee', '#4a6fa8', '#7aa8f5'][i], borderRadius: 4 })) },
    options: { scales: { y: { min: 0, max: 1, title: { display: true, text: 'macro F1' } } }, plugins: { legend: { position: 'bottom' } } } });
  function table() {
    const [k, dir] = state.sort;
    const sorted = [...rows].sort((a, b) => k === 'd' ? dir * DN[a.d].localeCompare(DN[b.d]) : dir * (a[k] - b[k]) * -1);
    const bestPer = {}; DS().forEach(d => bestPer[d] = Math.max(...MODELS.map(m => M.datasets[d].models[m].f1_macro)));
    $('#tbl').innerHTML = `<tr><th data-k="d">Dataset</th><th>Model</th>${cols.map(c => `<th data-k="${c[0]}">${c[1]}</th>`).join('')}</tr>` +
      sorted.map(r => `<tr class="row ${r.d === state.rds && r.m === state.rmodel ? 'sel' : ''}" data-d="${r.d}" data-m="${r.m}"><td>${DN[r.d]}</td><td>${MN[r.m]}</td>${cols.map(c => `<td class="${c[0] === 'f1_macro' && r.f1_macro === bestPer[r.d] ? 'best' : ''}">${f3(r[c[0]])}</td>`).join('')}</tr>`).join('');
    document.querySelectorAll('#tbl th[data-k]').forEach(th => th.onclick = () => { state.sort = [th.dataset.k, state.sort[0] === th.dataset.k ? -state.sort[1] : -1]; table(); });
    document.querySelectorAll('#tbl tr.row').forEach(tr => tr.onclick = () => { state.rds = tr.dataset.d; state.rmodel = tr.dataset.m; table(); detail(); $('#detail').scrollIntoView({ behavior: 'smooth' }); });
  }
  let rocChart = null;
  function detail() {
    const d = M.datasets[state.rds], m = d.models[state.rmodel], cls = d.classes, cm = m.confusion_matrix;
    const mx = Math.max(...cm.flat());
    const grid = `<div class="cm" style="grid-template-columns:auto repeat(${cls.length},1fr)"><div class="h"></div>${cls.map(c => `<div class="h">pred<br>${esc(c)}</div>`).join('')}` +
      cm.map((row, i) => `<div class="h" style="text-align:right">true ${esc(cls[i])}</div>` + row.map((v, j) => {
        const a = v / mx; const diag = i === j;
        return `<div style="background:${diag ? `rgba(212,255,36,${.1 + .55 * a})` : `rgba(248,113,113,${v ? .12 + .6 * a : 0})`};color:${diag && a > .5 ? '#0a0d00' : 'var(--text)'}">${v}</div>`;
      }).join('')).join('') + '</div>';
    $('#detail').innerHTML = `
      <h3>${DN[state.rds]} &mdash; ${MN[state.rmodel]}</h3>
      <div class="tabs">${MODELS.map(x => `<button class="tab ${x === state.rmodel ? 'on' : ''}" data-m="${x}">${MN[x]}</button>`).join('')}</div>
      <div class="tabs">${DS().map(x => `<button class="tab ${x === state.rds ? 'on' : ''}" data-d="${x}">${DN[x]}</button>`).join('')}</div>
      <div class="grid g2">
        <div class="card"><div class="kicker">Confusion matrix (rows = truth, columns = prediction)</div>${grid}
          <div style="color:var(--muted);font-size:13px">Lime diagonal = correct. Red = mistakes; darker means more.</div></div>
        <div class="card"><div class="kicker">ROC curves (one-vs-rest)</div><canvas id="roc" height="200"></canvas></div>
      </div>
      <h3>Per-class breakdown</h3>
      <div class="card scroll"><table><tr><th>Class</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall (sensitivity)</th><th>Specificity</th><th>F1</th><th>AUC</th><th>Support</th></tr>
      ${m.per_class.map(c => `<tr><td>${esc(c.name)}</td><td>${c.TP}</td><td>${c.FP}</td><td>${c.FN}</td><td>${c.TN}</td><td>${f3(c.precision)}</td><td>${f3(c.recall)}</td><td>${f3(c.specificity)}</td><td>${f3(c.f1)}</td><td>${f3(c.roc.auc)}</td><td>${c.support}</td></tr>`).join('')}</table></div>
      <div class="note">TP/FP/FN/TN are computed one-vs-rest for each class: that class is "positive", every other class together is "negative".</div>
      <div class="grid g2">
        <div class="card"><div class="kicker">Unsupervised (no labels used for fitting)</div>
          <table><tr><th>Method</th><th>ARI</th><th>NMI</th><th>Homogeneity</th></tr>
          ${Object.entries(d.unsupervised).map(([k, v]) => `<tr><td>${k === 'kmeans' ? 'k-means' : 'GMM (EM)'}</td><td>${f3(v.ARI)}</td><td>${f3(v.NMI)}</td><td>${f3(v.homogeneity)}</td></tr>`).join('')}</table>
          <div style="color:var(--muted);font-size:13px;margin-top:8px">PCA: ${d.pca.pca_components} components keep ${pct(d.pca.variance_kept)} of the variance. Low scores mean raw pixels do not cluster by disease on their own.</div></div>
        <div class="card"><div class="kicker">PCA &amp; clusters</div><img class="plot" src="/api/plot/${state.rds}/pca_clusters.png" alt="PCA plot"></div>
      </div>`;
    document.querySelectorAll('#detail .tab[data-m]').forEach(b => b.onclick = () => { state.rmodel = b.dataset.m; table(); detail(); });
    document.querySelectorAll('#detail .tab[data-d]').forEach(b => b.onclick = () => { state.rds = b.dataset.d; table(); detail(); });
    renderCalib();
    if (rocChart) { rocChart.destroy(); charts = charts.filter(c => c !== rocChart); }
    rocChart = chart($('#roc'), { type: 'line', data: { datasets: [...m.per_class.map((c, i) => ({ label: `${c.name} (AUC ${c.roc.auc.toFixed(3)})`, data: c.roc.fpr.map((x, k) => ({ x, y: c.roc.tpr[k] })), borderColor: ['#D4FF24', '#2f78ee', '#f87171', '#fbbf24'][i % 4], pointRadius: 0, borderWidth: 2, tension: 0 })), { label: 'chance', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#4a5568', borderDash: [5, 5], pointRadius: 0 }] },
      options: { parsing: false, scales: { x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'False positive rate' } }, y: { min: 0, max: 1, title: { display: true, text: 'True positive rate (recall)' } } }, plugins: { legend: { position: 'bottom' } } } });
  }
  let stress = null, rchart = null, rstate = { ds: null, net: 'resnet18' };
  async function renderRobust() {
    if (!stress) stress = await fetch('/api/stress').then(r => r.json()).catch(() => ({}));
    const el = $('#rres');
    if (!stress.v1) { el.innerHTML = '<p class="lead">Stress test results are not available yet.</p>'; return; }
    rstate.ds = rstate.ds || DS()[0];
    const v1 = stress.v1, v2 = stress.v2;
    const e1 = v1.datasets[rstate.ds][rstate.net], e2 = v2 && v2.datasets[rstate.ds] && v2.datasets[rstate.ds][rstate.net];
    const names = v1.corruptions.filter(c => c in e1.corrupted);
    const row = (k, a, b, f) => `<tr><td>${k}</td><td>${f(a)}</td><td>${b == null ? '<span style="color:var(--muted)">training...</span>' : f(b)}</td></tr>`;
    const P = x => (x * 100).toFixed(1) + '%';
    const cross = Object.entries(v1.cross_source).filter(([k]) => k.endsWith(rstate.net));
    el.innerHTML = `<h3>What this tests</h3><div class="note" style="margin-top:0">The test images of each dataset are damaged in 9 ways at two strengths (blur, noise, JPEG, brightness/contrast, low resolution, rotation, crop/zoom, drawn coloured annotations, greyscale annotations). A model that only memorised its training source collapses; a robust one degrades gently. <b style="color:var(--text)">v1</b> = standard training; <b style="color:var(--text)">v2</b> = strong augmentation + label smoothing + mixup + weight decay. Test accuracy on clean images, calibration and robustness are three different things.</div>
      <div class="tabs">${DS().map(d => `<button class="tab ${d === rstate.ds ? 'on' : ''}" data-d="${d}">${DN[d]}</button>`).join('')}</div>
      <div class="tabs">${['resnet18', 'simple_cnn'].map(n => `<button class="tab ${n === rstate.net ? 'on' : ''}" data-n="${n}">${MN[n]}</button>`).join('')}</div>
      <div class="card"><canvas id="rc" height="150"></canvas></div>
      <div class="grid g2" style="margin-top:18px"><div class="card scroll"><div class="kicker">Summary</div><table><tr><th></th><th>v1</th><th>v2</th></tr>
        ${row('Clean accuracy', e1.clean.accuracy, e2 && e2.clean.accuracy, P)}${row('Mean corrupted accuracy', e1.mean_corrupted_accuracy, e2 && e2.mean_corrupted_accuracy, P)}
        ${row('Worst corruption', e1.worst, e2 && e2.worst, w => `${P(w.accuracy)} <span style="color:var(--muted)">(${w.corruption})</span>`)}
        ${row('Mean ECE under corruption', e1.mean_ece_corrupted, e2 && e2.mean_ece_corrupted, x => x.toFixed(3))}</table></div>
        <div class="card scroll"><div class="kicker">Cross-source check: Normal chest X-rays from the other dataset</div><table><tr><th></th><th>v1 predicted Normal</th><th>v2 predicted Normal</th></tr>
        ${cross.map(([k, v]) => row(k.replace(' ' + rstate.net, ''), v.predicted_normal, v2 && v2.cross_source[k] && v2.cross_source[k].predicted_normal, P)).join('')}</table></div></div>`;
    el.querySelectorAll('.tab[data-d]').forEach(b => b.onclick = () => { rstate.ds = b.dataset.d; renderRobust(); });
    el.querySelectorAll('.tab[data-n]').forEach(b => b.onclick = () => { rstate.net = b.dataset.n; renderRobust(); });
    if (rchart) { rchart.destroy(); charts = charts.filter(x => x !== rchart); }
    rchart = chart($('#rc'), { type: 'bar', data: { labels: ['clean', ...names], datasets: [
      { label: 'v1', data: [e1.clean.accuracy, ...names.map(n => e1.corrupted[n].accuracy)], backgroundColor: '#1558C9', borderRadius: 3 },
      ...(e2 ? [{ label: 'v2 (robust)', data: [e2.clean.accuracy, ...names.map(n => e2.corrupted[n] ? e2.corrupted[n].accuracy : null)], backgroundColor: '#D4FF24', borderRadius: 3 }] : [])] },
      options: { scales: { y: { min: 0, max: 1, title: { display: true, text: 'test accuracy' } }, x: { ticks: { maxRotation: 60, minRotation: 40, font: { size: 10 } } } }, plugins: { legend: { position: 'bottom' } } } });
  }
  document.querySelectorAll('#vtabs .tab[data-v]').forEach(b => b.onclick = () => { if (b.dataset.v === VER) return; VER = b.dataset.v; M = null; CAL = null; route(); });
  document.querySelectorAll('.tab[data-t]').forEach(b => b.onclick = () => {
    document.querySelectorAll('.tab[data-t]').forEach(x => x.classList.toggle('on', x === b));
    $('#mres').style.display = b.dataset.t === 'm' ? 'block' : 'none'; $('#rres').style.display = b.dataset.t === 'r' ? 'block' : 'none';
    if (b.dataset.t === 'r') renderRobust();
  });
  let relChart = null;
  function renderCalib() {
    if (!CAL) { $('#calib').innerHTML = ''; return; }
    const key = `${state.rds}__resnet18`, c = CAL[key];
    const rows = Object.values(CAL).filter(v => v.dataset === state.rds);
    $('#calib').innerHTML = `<h3>Calibration &mdash; ${DN[state.rds]}</h3>
      <div class="grid g2"><div class="card"><div class="kicker">Reliability diagram (ResNet-18, test images)</div><canvas id="rel" height="200"></canvas>
        <div style="color:var(--muted);font-size:13px">If the model were perfectly calibrated, points would sit on the dashed line: &ldquo;90% confident&rdquo; would be right 90% of the time. Temperature scaling (one number fitted on validation images) nudges the curve toward it.</div></div>
      <div class="card"><div class="kicker">Calibration error (ECE, 15 bins) and NLL on test images &mdash; lower is better</div>
        <table><tr><th>Model</th><th>Temperature</th><th>ECE before</th><th>ECE after</th><th>NLL before</th><th>NLL after</th></tr>
        ${rows.map(v => `<tr><td>${MN[v.net]}</td><td>${v.temperature.toFixed(2)}</td><td>${v.ece_before.toFixed(3)}</td><td>${v.ece_after.toFixed(3)}</td><td>${v.nll_before.toFixed(3)}</td><td>${v.nll_after.toFixed(3)}</td></tr>`).join('')}</table>
        <div style="color:var(--muted);font-size:13px;margin-top:10px">Good calibration here only holds for images like the test set. It does <b>not</b> protect against images from other sources &mdash; see Metrics explained.</div></div></div>`;
    if (relChart) { relChart.destroy(); charts = charts.filter(x => x !== relChart); }
    const pts = k => c[k].map(b => ({ x: b.confidence, y: b.accuracy }));
    relChart = chart($('#rel'), { type: 'line', data: { datasets: [
      { label: 'before', data: pts('reliability_before'), borderColor: '#8A99B5', pointRadius: 4, borderWidth: 2 },
      { label: 'after temperature scaling', data: pts('reliability_after'), borderColor: '#D4FF24', pointRadius: 4, borderWidth: 2 },
      { label: 'perfect', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#4a5568', borderDash: [5, 5], pointRadius: 0 }] },
      options: { parsing: false, scales: { x: { type: 'linear', min: 0.3, max: 1, title: { display: true, text: 'stated confidence' } }, y: { min: 0, max: 1, title: { display: true, text: 'actual accuracy' } } }, plugins: { legend: { position: 'bottom' } } } });
  }
  table(); detail();
}

/* ------------------------------------------------ TRAINING */
async function training() {
  await loadMetrics();
  const S = M.setup, w = await fetch('/api/weights').then(r => r.json());
  const nets = ['mlp', 'simple_cnn', 'resnet18'];
  let cur = DS()[0];
  app.innerHTML = `
  <div class="kicker">How the models were trained</div><h2>Training <em>setup</em></h2>
  <p class="lead">Seven methods, one pipeline: identical splits, preprocessing and metrics for every method so the comparison is fair.</p>
  <div class="note"><b style="color:var(--text)">Showing:</b> ${VER === 'v2' ? 'v2 (robust) neural nets' : 'v1 (standard)'} &mdash; switch versions on the Results page. <b style="color:var(--text)">Honest caveat:</b> this is a reduced CPU run (${S.image_size}&times;${S.image_size} px, up to ${S.max_per_class} images per class, ${S.epochs} epochs). The final thesis numbers will come from a full GPU run (224 px, all images, more epochs).</div>
  <h3>Datasets &amp; split</h3>
  <div class="card scroll"><table><tr><th>Dataset</th><th>Source</th><th>Classes (images used)</th><th>Train</th><th>Val</th><th>Test</th></tr>
  ${DS().map(d => { const x = M.datasets[d]; return `<tr><td>${DN[d]}</td><td style="white-space:normal">${SRC[d]}</td><td style="white-space:normal;text-align:left">${Object.entries(x.class_counts).map(([c, n]) => `${esc(c)}: ${n}`).join(' &middot; ')}</td><td>${x.split.train}</td><td>${x.split.val}</td><td>${x.split.test}</td></tr>`; }).join('')}</table></div>
  <div class="grid g2" style="margin-top:18px">
    <div class="card"><div class="kicker">Hyper-parameters</div><dl class="kv" style="margin-top:12px">
      ${[['Image size', S.image_size + ' x ' + S.image_size + ' RGB'], ['Epochs', S.epochs], ['Batch size', S.batch_size], ['Optimizer', S.optimizer + ' (gradient descent + backprop)'], ['Learning rate', S.learning_rate], ['Weight decay', S.weight_decay], ['LR schedule', S.lr_schedule], ['Loss', S.loss], ['Augmentation', S.augmentation], ['Normalization', S.normalization], ['Split', S.split], ['Model selection', S.model_selection], ['Hardware', S.device], ['Classical features', S.classical_features]].map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl></div>
    <div class="card"><div class="kicker">Model size &amp; training time</div>
      <div class="scroll"><table><tr><th>Dataset</th><th>Model</th><th>Params</th><th>Time</th><th>Best val acc</th></tr>
      ${DS().flatMap(d => nets.map(n => { const m = M.datasets[d].models[n]; return `<tr><td>${DN[d]}</td><td>${MN[n]}</td><td>${(m.params / 1e6).toFixed(2)}M</td><td>${(m.train_seconds / 60).toFixed(1)} min</td><td>${f3(m.best_val_accuracy)}</td></tr>`; })).join('')}</table></div>
      <div style="color:var(--muted);font-size:13px;margin-top:8px">ResNet-18 starts from ImageNet pre-trained weights (transfer learning); MLP and Simple CNN start from random weights.</div></div>
  </div>
  <h3>Learning curves</h3>
  <div class="tabs" id="ctabs">${DS().map(d => `<button class="tab" data-d="${d}">${DN[d]}</button>`).join('')}</div>
  <div class="grid g2"><div class="card"><div class="kicker">Loss (train vs validation)</div><canvas id="lc" height="170"></canvas></div><div class="card"><div class="kicker">Accuracy (train vs validation)</div><canvas id="ac" height="170"></canvas></div></div>
  <h3>Saved model weights</h3>
  <div class="card scroll"><table><tr><th>File</th><th>Size</th><th></th></tr>
  ${w.map(f => `<tr><td>${f.file}</td><td>${f.mb} MB</td><td><a href="/api/weights/${f.file}">download</a></td></tr>`).join('')}</table>
  <div style="color:var(--muted);font-size:13px;margin-top:10px">Each file stores the state dict, class names, image size and network name. Load with <span class="formula">torch.load(path)</span> then rebuild with <span class="formula">mlee.models.build(net, n_classes, size)</span>.</div></div>`;
  let lc, ac;
  function curves() {
    document.querySelectorAll('#ctabs .tab').forEach(t => t.classList.toggle('on', t.dataset.d === cur));
    [lc, ac].forEach(c => { if (c) { c.destroy(); charts = charts.filter(x => x !== c); } });
    const mk = (id, key1, key2, yt) => chart($(id), { type: 'line', data: { labels: M.datasets[cur].models.resnet18.history.map(h => h.epoch), datasets: nets.flatMap((n, i) => [
      { label: MN[n] + ' train', data: M.datasets[cur].models[n].history.map(h => h[key1]), borderColor: COL[i], borderWidth: 2, tension: .25 },
      { label: MN[n] + ' val', data: M.datasets[cur].models[n].history.map(h => h[key2]), borderColor: COL[i], borderDash: [5, 4], borderWidth: 2, tension: .25 }]) },
      options: { scales: { x: { title: { display: true, text: 'epoch' } }, y: { title: { display: true, text: yt } } }, plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } } } } });
    lc = mk('#lc', 'train_loss', 'val_loss', 'loss'); ac = mk('#ac', 'train_acc', 'val_acc', 'accuracy');
  }
  document.querySelectorAll('#ctabs .tab').forEach(t => t.onclick = () => { cur = t.dataset.d; curves(); });
  curves();
}

/* ------------------------------------------------ METRICS EXPLAINED */
async function metricsPage() {
  app.innerHTML = `
  <div class="kicker">Understanding the numbers</div><h2>Metrics <em>explained</em></h2>
  <p class="lead">A model's prediction for a "positive" case (say, <i>tuberculosis</i>) lands in one of four boxes.</p>
  <div class="grid g2">
    <div class="card"><div class="kicker">The four outcomes</div>
      <div class="cm" style="grid-template-columns:auto 1fr 1fr;margin-top:14px"><div class="h"></div><div class="h">Predicted<br>positive</div><div class="h">Predicted<br>negative</div>
      <div class="h" style="text-align:right">Actually<br>positive</div><div style="background:rgba(212,255,36,.3)">TP<br><small>correct alarm</small></div><div style="background:rgba(248,113,113,.35)">FN<br><small>missed disease</small></div>
      <div class="h" style="text-align:right">Actually<br>negative</div><div style="background:rgba(251,191,36,.3)">FP<br><small>false alarm</small></div><div style="background:rgba(212,255,36,.15)">TN<br><small>correct all-clear</small></div></div>
      <p style="color:var(--muted);font-size:14px">With more than two classes (e.g. four brain-tumor types) the same table is built one-vs-rest for each class, and the full grid is the <b>confusion matrix</b>.</p></div>
    <div class="card"><div class="kicker">Try it yourself</div>
      <div class="grid" style="grid-template-columns:1fr 1fr;gap:10px;margin:14px 0">
        ${[['TP', 80], ['FN', 20], ['FP', 10], ['TN', 90]].map(([k, v]) => `<label style="font-size:13px;color:var(--muted)">${k}: <b id="v${k}" style="color:var(--text)">${v}</b><input type="range" min="0" max="200" value="${v}" data-k="${k}"></label>`).join('')}
      </div>
      <div id="calc"></div></div>
  </div>
  <h3>The metrics</h3>
  <div class="grid g2">
    ${[
      ['Accuracy', '(TP + TN) / all', 'Share of all predictions that were right. Misleading when classes are imbalanced: a model that always says "normal" can still score high.'],
      ['Balanced accuracy', 'mean of per-class recall', 'Accuracy that treats every class equally, so a rare class counts as much as a common one.'],
      ['Precision', 'TP / (TP + FP)', 'When the model raises an alarm, how often is it right? Low precision = many false alarms.'],
      ['Recall / sensitivity', 'TP / (TP + FN)', 'Of all truly sick cases, how many did the model catch? Low recall = missed disease.'],
      ['Specificity', 'TN / (TN + FP)', 'Of all healthy cases, how many were correctly cleared?'],
      ['F1 score', '2 x P x R / (P + R)', 'Harmonic mean of precision and recall - one number that is low if either is low.'],
      ['Macro average', 'mean over classes', 'Compute the metric per class, then average, giving every class equal weight. Used for the table headings here.'],
      ['ROC curve &amp; AUC', 'TPR vs FPR over all thresholds', 'Shows the trade-off between catching disease and false alarms as the decision threshold moves. AUC = area under it: 1.0 perfect, 0.5 coin flip.'],
      ['ARI / NMI / homogeneity', 'cluster vs true labels', 'Score for unsupervised methods (k-means, GMM): how well the discovered groups match the real classes, without the model ever seeing labels. 0 = random, 1 = perfect.'],
    ].map(([t, f, d]) => `<div class="card"><div class="kicker">${t}</div><div class="formula">${f}</div><p style="margin:6px 0 0;color:var(--muted);font-size:14px">${d}</p></div>`).join('')}
  </div>
  <h3>Test accuracy, calibration and robustness are different things</h3>
  <div class="card"><p style="color:var(--muted);font-size:14px;margin:0"><b style="color:var(--text)">Accuracy</b> asks: on held-out images from the <i>same source</i>, how often is the model right? <b style="color:var(--text)">Calibration</b> asks: when it says 90%, is it right 90% of the time (on that same kind of image)? <b style="color:var(--text)">Robustness</b> asks: what happens when the images are slightly different &mdash; blurrier, compressed, rotated, annotated, from another hospital? A model can score 99% on the first, be well calibrated on the second, and still collapse on the third. The Results page now has a stress test that measures it, and compares the standard model (v1) with a model trained for robustness (v2).</p></div>
  <h3>Why a model can be confidently wrong</h3>
  <div class="grid g2">
    <div class="card"><div class="kicker">Softmax always picks something</div><p style="color:var(--muted);font-size:14px">At the end, a classifier turns its raw scores into percentages that must add up to 100%. It was only ever taught the classes in its training data, so it has no "none of the above" option. Show it a screenshot and it still spreads 100% over COVID / Normal / Opacity / Pneumonia &mdash; and often one wins loudly. <b>Model confidence is not accuracy</b>: accuracy is measured on held-out test images (Results page); confidence is just how peaked one answer is.</p></div>
    <div class="card"><div class="kicker">Out-of-distribution inputs</div><p style="color:var(--muted);font-size:14px">An image unlike anything in training (a screenshot, a different organ, noise) is called out-of-distribution (OOD). The model's answer on it is meaningless, but nothing in the softmax output shows that.</p></div>
  </div>
  <div class="card" style="margin-top:18px"><div class="kicker">How our check works</div>
    <p style="color:var(--muted);font-size:14px">1. Inside ResNet-18, every image becomes a list of 512 numbers (its "features"). 2. For each disease dataset we learn what those features normally look like on the <i>training</i> images: their average and how they vary together. 3. For a new image we measure how far its features are from that normal cloud (Mahalanobis distance &mdash; distance that accounts for the cloud's shape). 4. <b>The threshold</b> is set so that only 1% of genuine <i>validation</i> images of that dataset would be flagged. Anything farther than that is called "not a typical scan" and its prediction is greyed out. The check also tries the other three datasets and suggests the one the image fits.</p>
    <p style="color:var(--muted);font-size:14px"><b style="color:var(--text)">Shortcut learning:</b> the public datasets we use come from a small number of hospitals. Models trained on them can learn shortcuts (hospital markers, text burned into the image, scanner or image-source differences) instead of the disease itself. Such a model can look excellent on test images from the same source and still be confidently wrong on an image from somewhere else, such as a textbook diagram.</p>
    <p style="color:var(--muted);font-size:14px"><b style="color:var(--text)">Calibration and the verdict:</b> calibration (temperature scaling) makes the percentage honest for images <i>like the test set</i>: &ldquo;90% confident&rdquo; should be right about 90% of the time there. It cannot fix images from other sources. So the site shows a verdict (Confident / Uncertain / Not reliable) built from calibrated confidence averaged over 8 slightly altered copies of the image, how much those copies disagree, whether a second model agrees, and the input checks above &mdash; and shows confidence as a range, not one number. Even so, confidence means <i>how sure the model is</i>, never <i>how likely a patient is ill</i>.</p>
    <p style="color:var(--muted);font-size:14px;margin-bottom:0">It is a safety net, not a guarantee: about 1% of real scans get flagged by design, and a clever fake could still slip through. Obvious junk (tiny or blank images) is rejected before the model is even run.</p></div>
  <div class="card" style="margin-top:18px"><div class="kicker">How the site checks inputs (in this order)</div>
    <ol style="color:var(--muted);font-size:14px;margin:10px 0 0;padding-left:20px">
      <li><b style="color:var(--text)">Basic checks:</b> images under 64 px or nearly blank are rejected outright.</li>
      <li><b style="color:var(--text)">Modality gate:</b> a small classifier on top of a frozen ImageNet ResNet-18 answers "what kind of image is this?": chest X-ray, brain MRI, malaria cell, or other (junk). If it says "other", is under 70% sure, or names a different kind than the dataset you picked, the result is greyed out and the site offers the right model (both chest models for an X-ray).</li>
      <li><b style="color:var(--text)">Typicality check:</b> if the gate agrees, the image's features are compared with the training images of that dataset (the 99th-percentile distance rule above). Far away = flagged.</li>
      <li><b style="color:var(--text)">Prediction:</b> only then is the model's answer shown as reliable.</li></ol>
    <div class="scroll" style="margin-top:14px"><table><tr><th>Test (share flagged)</th><th>Result</th></tr>
      <tr><td>Genuine test images wrongly flagged (all 4 datasets)</td><td>0.3 &ndash; 2.4%</td></tr>
      <tr><td>Wrong kind of scan (e.g. MRI into the chest model)</td><td>100%</td></tr>
      <tr><td>Synthetic junk: colours, noise, gradients, text screenshots</td><td>100%</td></tr>
      <tr><td>Junk made differently from the training junk (rings, plasma, blobs, dashboards)</td><td>100%</td></tr>
      <tr><td>Chest COVID model fed TB X-rays (same kind of image)</td><td>2.4% &mdash; cannot be told apart, by design</td></tr>
      <tr><td>Gate: which kind of image is it? (held-out test)</td><td>100% accurate; right suggestion in every wrong-kind case</td></tr></table></div>
    <p style="color:var(--muted);font-size:13px;margin-bottom:0">Honest limits: the gate separates kinds of image very easily, so 100% here does not mean it is unfoolable. Real photos of other things, or scans of other organs, were not available to test. It also cannot tell a COVID X-ray from a TB X-ray from a healthy one &mdash; that is the model's job, and it can still be wrong.</p></div>
  <div class="note"><b style="color:var(--text)">Why recall matters most in screening:</b> a false negative sends a sick patient home untreated, whereas a false positive usually only triggers a follow-up test. So for medical screening we watch recall (sensitivity) first, then precision and specificity to keep false alarms manageable.</div>`;
  const v = { TP: 80, FN: 20, FP: 10, TN: 90 };
  const calc = () => {
    const { TP, FN, FP, TN } = v, n = TP + FN + FP + TN, d = (a, b) => b ? a / b : 0;
    const P = d(TP, TP + FP), R = d(TP, TP + FN);
    const rows = [['Accuracy', d(TP + TN, n)], ['Precision', P], ['Recall (sensitivity)', R], ['Specificity', d(TN, TN + FP)], ['F1', d(2 * P * R, P + R)]];
    $('#calc').innerHTML = rows.map(([k, x]) => `<div class="bar" style="grid-template-columns:140px 1fr 56px"><span>${k}</span><div class="track"><div class="fill" style="width:${x * 100}%"></div></div><span>${(x * 100).toFixed(1)}%</span></div>`).join('');
  };
  document.querySelectorAll('input[data-k]').forEach(i => i.oninput = () => { v[i.dataset.k] = +i.value; $('#v' + i.dataset.k).textContent = i.value; calc(); });
  calc();
}

/* ------------------------------------------------ METHODS */
async function methods() {
  const C = [
    ['PCA', 'Principal Component Analysis', 'Rotates the data onto the directions of greatest variance and keeps the top 50. Shrinks 3,072 pixel values to 50 numbers per image.', 'Feature step before SVM, logistic regression, k-means and GMM; scatter plots on the Results page.'],
    ['SVM', 'Support Vector Machine (RBF kernel)', 'Finds the boundary with the widest margin between classes; the RBF kernel lets that boundary curve.', 'Classifier on PCA features ("PCA + SVM").'],
    ['LogReg', 'Logistic regression', 'A linear model that outputs class probabilities via a sigmoid / softmax.', 'Baseline classifier on PCA features.'],
    ['k-means', 'Clustering', 'Groups images into k clusters by repeatedly moving centroids to the mean of their members. No labels used.', 'Unsupervised table: ARI, NMI, homogeneity.'],
    ['GMM', 'Gaussian Mixture with EM', 'Models data as overlapping Gaussian blobs, fitted by Expectation-Maximisation (soft cluster assignments).', 'Unsupervised table alongside k-means.'],
    ['MLP', 'Multi-layer perceptron', 'Fully-connected layers trained by backpropagation and gradient descent (Adam).', 'Neural baseline on raw pixels; saved as <i>dataset__mlp.pth</i>.'],
    ['CNN', 'Convolutional neural network', 'Learns small image filters that slide across the picture, so it respects spatial structure. Ours has 3 conv blocks (356k parameters).', 'Simple CNN; weights saved as <i>dataset__simple_cnn.pth</i>.'],
    ['ResNet-18', 'Transfer learning', 'An 18-layer residual network pre-trained on ImageNet, with its last layer replaced and fine-tuned on our data. Skip connections let gradients flow.', 'Best model on every dataset; powers the Analyze page with Grad-CAM.'],
  ];
  app.innerHTML = `<div class="kicker">The syllabus in practice</div><h2>Methods <em>used</em></h2>
  <p class="lead">Each classic machine-learning method from the course is applied to the same four medical datasets.</p>
  <div class="grid g2" style="margin-top:22px">${C.map(([t, s, d, w]) => `<div class="card"><div class="kicker">${s}</div><h2 style="font-size:30px;margin:6px 0">${t}</h2><p style="color:var(--muted);margin:0 0 10px;font-size:15px">${d}</p><div style="font-size:13px"><b style="color:var(--lime)">In this project:</b> ${w}</div></div>`).join('')}</div>`;
}
