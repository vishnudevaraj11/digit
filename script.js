(function(){

  // ---------------- UI refs ----------------
  const statusEl = document.getElementById('status');
  const statusText = document.getElementById('statusText');
  const statusFill = document.getElementById('statusFill');
  const canvasShell = document.getElementById('canvasShell');
  const canvasHint = document.getElementById('canvasHint');
  const canvas = document.getElementById('draw');
  const ctx = canvas.getContext('2d');
  const clearBtn = document.getElementById('clearBtn');
  const bigDigit = document.getElementById('bigDigit');
  const confidenceReadout = document.getElementById('confidenceReadout');
  const barsEl = document.getElementById('bars');

  const barFills = [], barPcts = [], barRows = [];
  for (let d = 0; d < 10; d++) {
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `<div class="bar-label">${d}</div>
      <div class="bar-track"><div class="bar-fill" id="fill-${d}"></div></div>
      <div class="bar-pct" id="pct-${d}">0%</div>`;
    barsEl.appendChild(row);
    barRows.push(row);
    barFills.push(row.querySelector(`#fill-${d}`));
    barPcts.push(row.querySelector(`#pct-${d}`));
  }

  function setStatus(text, pct, mode){
    statusText.textContent = text;
    statusFill.style.width = (pct||0) + '%';
    statusEl.classList.remove('ready','error');
    if (mode) statusEl.classList.add(mode);
  }

  // ---------------- Drawing ----------------
  let drawing = false, lastX = 0, lastY = 0, hasInk = false;

  function initCanvas(){
    ctx.fillStyle = '#000';
    ctx.fillRect(0,0,canvas.width, canvas.height);
    ctx.lineWidth = 18;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#fff';
  }
  initCanvas();

  function posFromEvent(e){
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return { x: (e.clientX - rect.left) * scaleX, y: (e.clientY - rect.top) * scaleY };
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (canvasShell.classList.contains('disabled')) return;
    drawing = true; hasInk = true;
    const p = posFromEvent(e);
    lastX = p.x; lastY = p.y;
    ctx.beginPath();
    ctx.arc(p.x, p.y, ctx.lineWidth/2, 0, Math.PI*2);
    ctx.fillStyle = '#fff';
    ctx.fill();
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const p = posFromEvent(e);
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    lastX = p.x; lastY = p.y;
  });
  function endStroke(){
    if (!drawing) return;
    drawing = false;
    if (hasInk) predict();
  }
  canvas.addEventListener('pointerup', endStroke);
  canvas.addEventListener('pointerleave', endStroke);

  clearBtn.addEventListener('click', () => {
    initCanvas();
    hasInk = false;
    bigDigit.textContent = '–';
    bigDigit.classList.add('empty');
    confidenceReadout.innerHTML = 'Draw a digit on the left.<br>The model\'s best guess and its confidence will show up here.';
    barFills.forEach(f => f.style.width = '0%');
    barPcts.forEach(p => p.textContent = '0%');
    barRows.forEach(r => r.classList.remove('top'));
  });

  // ---------------- Synthetic digit generator (no external data needed) ----------------
  const DIGIT_FONTS = [
    "Kalam, cursive", "Georgia, serif", "Arial, sans-serif",
    '"Courier New", monospace', '"Trebuchet MS", sans-serif',
    '"Comic Sans MS", cursive', "Verdana, sans-serif", '"Times New Roman", serif'
  ];

  function randBetween(a, b){ return a + Math.random() * (b - a); }

  const bigCanvas = document.createElement('canvas');
  bigCanvas.width = 140; bigCanvas.height = 140;
  const bctx = bigCanvas.getContext('2d');

  const smallCanvas = document.createElement('canvas');
  smallCanvas.width = 28; smallCanvas.height = 28;
  const sctxGen = smallCanvas.getContext('2d');

  function renderDigitPixels(digit){
    const size = 140;
    bctx.fillStyle = '#000';
    bctx.fillRect(0, 0, size, size);
    bctx.save();
    bctx.translate(size/2 + randBetween(-8, 8), size/2 + randBetween(-8, 8));
    bctx.rotate(randBetween(-0.28, 0.28));
    const scale = randBetween(0.75, 1.05);
    bctx.scale(scale, scale);
    const font = DIGIT_FONTS[Math.floor(Math.random() * DIGIT_FONTS.length)];
    const fontSize = randBetween(80, 112);
    bctx.font = `${fontSize}px ${font}`;
    bctx.fillStyle = '#fff';
    bctx.textAlign = 'center';
    bctx.textBaseline = 'middle';
    bctx.fillText(String(digit), 0, 4);
    bctx.restore();

    sctxGen.clearRect(0, 0, 28, 28);
    sctxGen.imageSmoothingEnabled = true;
    sctxGen.drawImage(bigCanvas, 0, 0, 28, 28);
    const imgData = sctxGen.getImageData(0, 0, 28, 28).data;
    const out = new Float32Array(28 * 28);
    for (let i = 0; i < 28 * 28; i++) {
      let v = imgData[i * 4] / 255;
      v += (Math.random() - 0.5) * 0.06;
      out[i] = Math.min(1, Math.max(0, v));
    }
    return out;
  }

  function makeBatch(batchSize){
    const xs = new Float32Array(batchSize * 784);
    const ys = new Float32Array(batchSize * 10);
    for (let i = 0; i < batchSize; i++) {
      const digit = Math.floor(Math.random() * 10);
      const img = renderDigitPixels(digit);
      xs.set(img, i * 784);
      ys[i * 10 + digit] = 1;
    }
    return {
      xs: tf.tensor4d(xs, [batchSize, 28, 28, 1]),
      labels: tf.tensor2d(ys, [batchSize, 10])
    };
  }

  async function waitForFonts(){
    try {
      await Promise.race([
        document.fonts.ready,
        new Promise((res) => setTimeout(res, 3000))
      ]);
    } catch (e) { /* proceed with fallback fonts */ }
  }

  // ---------------- Model ----------------
  function buildModel(){
    const model = tf.sequential();
    model.add(tf.layers.conv2d({ inputShape: [28,28,1], kernelSize: 5, filters: 8, strides: 1, activation: 'relu', kernelInitializer: 'varianceScaling' }));
    model.add(tf.layers.maxPooling2d({ poolSize: [2,2], strides: [2,2] }));
    model.add(tf.layers.conv2d({ kernelSize: 5, filters: 16, strides: 1, activation: 'relu', kernelInitializer: 'varianceScaling' }));
    model.add(tf.layers.maxPooling2d({ poolSize: [2,2], strides: [2,2] }));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dropout({ rate: 0.15 }));
    model.add(tf.layers.dense({ units: 10, kernelInitializer: 'varianceScaling', activation: 'softmax' }));
    model.compile({ optimizer: tf.train.adam(0.001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    return model;
  }

  let model;

  async function trainModel(){
    const BATCH_SIZE = 64;
    const TOTAL_BATCHES = 110;
    let lastAcc = null;

    const testSet = makeBatch(150);

    for (let i = 0; i < TOTAL_BATCHES; i++) {
      const batch = makeBatch(BATCH_SIZE);
      await model.fit(batch.xs, batch.labels, { batchSize: BATCH_SIZE, epochs: 1 });
      tf.dispose([batch.xs, batch.labels]);

      if (i % 10 === 0 || i === TOTAL_BATCHES - 1) {
        const evalRes = model.evaluate(testSet.xs, testSet.labels);
        lastAcc = (await evalRes[1].data())[0];
        tf.dispose(evalRes);
      }

      const pct = Math.round(((i+1) / TOTAL_BATCHES) * 100);
      setStatus(`Training… batch ${i+1}/${TOTAL_BATCHES}` + (lastAcc !== null ? ` · test accuracy ${(lastAcc*100).toFixed(1)}%` : ''), pct);
      await tf.nextFrame();
    }
    tf.dispose([testSet.xs, testSet.labels]);
    return lastAcc;
  }

  async function init(){
    try {
      try { await tf.setBackend('webgl'); } catch(e) {}
      await tf.ready();

      setStatus('Loading fonts…', 5);
      await waitForFonts();

      setStatus('Building the network…', 12);
      model = buildModel();

      const acc = await trainModel();

      canvasShell.classList.remove('disabled');
      canvasHint.style.display = 'none';
      setStatus(`Ready — test accuracy ${acc !== null ? (acc*100).toFixed(1) : '~85'}%. Start drawing.`, 100, 'ready');
    } catch (err) {
      console.error(err);
      setStatus('Something went wrong training the model — see console for details, then reload.', 0, 'error');
      canvasHint.textContent = 'training failed';
    }
  }

  // ---------------- Prediction ----------------
  const predSmall = document.createElement('canvas');
  predSmall.width = 28; predSmall.height = 28;
  const predCtx = predSmall.getContext('2d');

  function predict(){
    if (!model) return;
    predCtx.clearRect(0,0,28,28);
    predCtx.drawImage(canvas, 0, 0, 28, 28);

    const result = tf.tidy(() => {
      const img = tf.browser.fromPixels(predSmall, 1).toFloat().div(255);
      const batched = img.reshape([1,28,28,1]);
      const logits = model.predict(batched);
      return logits.dataSync();
    });

    const probs = Array.from(result);
    let top = 0;
    for (let i = 1; i < 10; i++) if (probs[i] > probs[top]) top = i;

    bigDigit.textContent = top;
    bigDigit.classList.remove('empty');
    bigDigit.style.transform = `rotate(${(Math.random()*6-3).toFixed(1)}deg)`;
    confidenceReadout.innerHTML = `Best guess: <b>${top}</b><br>${(probs[top]*100).toFixed(1)}% confidence`;

    probs.forEach((p, d) => {
      const pct = Math.round(p*100);
      barFills[d].style.width = pct + '%';
      barPcts[d].textContent = pct + '%';
      barRows[d].classList.toggle('top', d === top);
    });
  }

  init();
})();
