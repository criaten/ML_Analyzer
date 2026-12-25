// === Bar animation on load ===
document.addEventListener('DOMContentLoaded', () => {
  setTimeout(() => {
    document.querySelectorAll('.feat-bar-fill').forEach(b => {
      b.style.width = b.dataset.w || '0%';
    });
  }, 400);
});

// === CSRF Token Helper ===
function getCookie(name) {
  let cookieValue = null;
  if (document.cookie && document.cookie !== '') {
    document.cookie.split(';').forEach(cookie => {
      const c = cookie.trim();
      if (c.startsWith(name + '=')) {
        cookieValue = decodeURIComponent(c.substring(name.length + 1));
      }
    });
  }
  return cookieValue;
}

// === File upload logic ===
let selectedFile     = null;
let lastAnalysisData = null;
window._chatOutputs  = [];

function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.add('drag-active');
}
function handleDragLeave(e) {
  document.getElementById('uploadZone').classList.remove('drag-active');
}
function handleDrop(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.remove('drag-active');
  const file = e.dataTransfer.files[0];
  if (file) processFile(file);
}
function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) processFile(file);
}

function processFile(file) {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    showToast('❌ Only CSV files are accepted!');
    return;
  }
  selectedFile = file;
  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = formatSize(file.size);
  document.getElementById('fileStatus').classList.add('show');
  document.getElementById('uploadBtn').disabled = false;
}

function removeFile() {
  selectedFile = null;
  document.getElementById('fileStatus').classList.remove('show');
  document.getElementById('fileInput').value = '';
  document.getElementById('progressWrap').classList.remove('show');
  document.getElementById('progressBar').style.width = '0%';
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

// === Upload + Backend ===
async function startUpload() {
  if (!selectedFile) {
    showToast('⚠️ Please select a CSV file first');
    return;
  }

  const btn          = document.getElementById('uploadBtn');
  const progressWrap = document.getElementById('progressWrap');
  const bar          = document.getElementById('progressBar');
  const pct          = document.getElementById('progressPct');

  btn.disabled    = true;
  btn.textContent = 'Analyzing...';
  progressWrap.classList.add('show');
  window._chatOutputs = [];

  let progress = 0;
  const interval = setInterval(() => {
    progress += Math.random() * 15 + 5;
    if (progress >= 90) { progress = 90; clearInterval(interval); }
    bar.style.width = progress + '%';
    pct.textContent = Math.round(progress) + '%';
  }, 180);

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const response = await fetch('/api/analyze/', {
      method: 'POST',
      headers: { 'X-CSRFToken': getCookie('csrftoken') },
      body: formData,
    });
    const data = await response.json();
    clearInterval(interval);
    bar.style.width      = '100%';
    pct.textContent      = '100%';
    btn.textContent      = '✓ Analysis Complete';
    btn.style.background = '#059669';
    showToast('✓ Analysis complete!');
    displayResults(data);
  } catch (error) {
    clearInterval(interval);
    showToast('❌ Cannot connect to backend!');
    btn.disabled    = false;
    btn.textContent = 'Upload Dataset';
  }
}

// === Update UI with real data ===
function displayResults(data) {
  lastAnalysisData = data;

  const infoLists = document.querySelectorAll('.info-list');
  if (infoLists[0]) {
    infoLists[0].innerHTML = `
      <li>Rows: <strong>${data.rows}</strong></li>
      <li>Missing Values: <strong>${data.missing_percent}%</strong></li>
      <li>Target Column: <em>${data.target_column}</em></li>
    `;
  }

  const modelName     = document.querySelector('.model-name');
  const accuracyBadge = document.querySelector('.accuracy-badge');
  const problemBadge  = document.querySelector('.model-card .info-card-title');

  if (modelName) modelName.textContent = data.best_model;
  if (problemBadge) {
    problemBadge.textContent = data.problem_type === 'classification'
      ? 'Best Model Selected 🔵 Classification'
      : 'Best Model Selected 🟠 Regression';
  }
  if (accuracyBadge) {
    accuracyBadge.textContent = data.problem_type === 'classification'
      ? 'Accuracy : ' + data.accuracy + '%'
      : 'R² Score : ' + data.final_score + '%';
  }

  if (infoLists[1]) {
    infoLists[1].innerHTML = data.preprocessing.map(step => `<li>${step}</li>`).join('');
  }

  const featBars = document.querySelector('.feat-bars');
  if (featBars && data.feature_importance) {
    const barColors = ['top-bar', 'bar-age', 'bar-fare', 'bar-pclass', 'bar-gender'];
    featBars.innerHTML = data.feature_importance.map((f, i) => `
      <div class="feat-bar-row">
        <div class="feat-label">${f.feature}</div>
        <div class="feat-bar-bg">
          <div class="feat-bar-fill ${barColors[i] || ''}"
               data-w="${Math.round(f.importance * 100)}%"
               style="width:${Math.round(f.importance * 100)}%"></div>
        </div>
      </div>
    `).join('');
  }

  if (data.confusion_matrix) {
    const cm = data.confusion_matrix;
    const tp = document.querySelector('.cm-tp');
    const fp = document.querySelector('.cm-fp');
    const fn = document.querySelector('.cm-fn');
    const tn = document.querySelector('.cm-tn');
    if (tp) tp.textContent = cm[0][0];
    if (fp) fp.textContent = cm[0][1];
    if (fn) fn.textContent = cm[1][0];
    if (tn) tn.textContent = cm[1][1];
  }

  if (data.roc_curve) {
    const aucText = document.querySelector('.roc-svg text[fill="white"]');
    if (aucText) aucText.textContent = 'AUC: ' + data.roc_curve.auc;
  }
}

// === Download Report ===
document.addEventListener('DOMContentLoaded', () => {
  const downloadBtn = document.querySelector('.btn-download');
  if (downloadBtn) {
    downloadBtn.addEventListener('click', async () => {
      if (!lastAnalysisData) { showToast('⚠️ Run analysis first!'); return; }
      showToast('📄 Generating report...');
      try {
        const response = await fetch('/api/report/', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
          body: JSON.stringify({ ...lastAnalysisData, chat_outputs: window._chatOutputs || [] }),
        });
        if (!response.ok) throw new Error('Failed');
        const blob = await response.blob();
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href = url; a.download = 'ML_Analysis_Report.pdf'; a.click();
        URL.revokeObjectURL(url);
        showToast('✅ Report downloaded!');
      } catch { showToast('❌ Failed to generate report!'); }
    });
  }
});

// === Toast ===
function showToast(msg) {
  const t = document.getElementById('toast');
  document.getElementById('toastMsg').textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3000);
}


// ============================================================
// AI CHAT
// ============================================================
(function () {
  const fabBtn    = document.getElementById('chatFabBtn');
  const chatWin   = document.getElementById('chatWindow');
  const msgList   = document.getElementById('chatMessages');
  const input     = document.getElementById('chatInput');
  const sendBtn   = document.getElementById('chatSendBtn');
  const maxBtn    = document.getElementById('chatMaxBtn');
  const iconChat  = fabBtn ? fabBtn.querySelector('.icon-chat')  : null;
  const iconClose = fabBtn ? fabBtn.querySelector('.icon-close') : null;

  if (!fabBtn || !chatWin) return;

  let isOpen      = false;
  let isMaximized = false;
  let chatHistory = [];
  let isLoading   = false;

  // ✅ Maximize / Restore
  function toggleMaximize() {
    isMaximized = !isMaximized;

    if (isMaximized) {
      chatWin.classList.add('chat-maximized');
    } else {
      chatWin.classList.remove('chat-maximized');
    }

    const iconMax = maxBtn.querySelector('.icon-maximize');
    const iconRes = maxBtn.querySelector('.icon-restore');
    if (iconMax) iconMax.style.display = isMaximized ? 'none'  : 'block';
    if (iconRes) iconRes.style.display = isMaximized ? 'block' : 'none';
    maxBtn.title = isMaximized ? 'Restore chat' : 'Expand chat';

    // scroll to bottom after resize
    setTimeout(() => { msgList.scrollTop = msgList.scrollHeight; }, 320);
  }

  if (maxBtn) maxBtn.addEventListener('click', toggleMaximize);

  // ✅ Open / Close
  fabBtn.addEventListener('click', () => {
    isOpen = !isOpen;
    chatWin.classList.toggle('open', isOpen);
    if (iconChat)  iconChat.style.display  = isOpen ? 'none'  : 'block';
    if (iconClose) iconClose.style.display = isOpen ? 'block' : 'none';
    if (isOpen) { setTimeout(() => input.focus(), 100); }

    // إقفال مع reset للـ maximize
    if (!isOpen && isMaximized) {
      isMaximized = false;
      chatWin.classList.remove('chat-maximized');
      const iconMax = maxBtn ? maxBtn.querySelector('.icon-maximize') : null;
      const iconRes = maxBtn ? maxBtn.querySelector('.icon-restore')  : null;
      if (iconMax) iconMax.style.display = 'block';
      if (iconRes) iconRes.style.display = 'none';
    }
  });

  // === بناء رسالة ===
  function addMessage(content, role) {
    const wrap = document.createElement('div');
    wrap.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
    const avatarHtml = role !== 'user'
      ? `<div class="msg-avatar"><svg viewBox="0 0 24 24"><path d="M12 2a10 10 0 100 20A10 10 0 0012 2zm0 18a8 8 0 110-16 8 8 0 010 16z"/></svg></div>`
      : '';
    wrap.innerHTML = avatarHtml + `<div class="msg-bubble">${formatMessage(content)}</div>`;
    wrap.querySelectorAll('.run-code-btn').forEach(btn => {
      btn.addEventListener('click', () => runCode(btn.dataset.code, btn));
    });
    wrap.querySelectorAll('.pdf-code-btn').forEach(btn => {
      btn.addEventListener('click', () => generatePdfFromCode(btn.dataset.code));
    });
    msgList.appendChild(wrap);
    msgList.scrollTop = msgList.scrollHeight;
    return wrap;
  }

  // === تنسيق الرسالة ===
  function formatMessage(text) {
    text = text.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
    text = text.replace(/```python([\s\S]*?)```/g, (_, code) => {
      const escaped = code.trim().replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      const raw = encodeURIComponent(code.trim());
      return `
        <div class="code-block">
          <div class="code-header">
            <span>Python</span>
            <div class="code-actions">
              <button class="run-code-btn" data-code="${raw}">▶ Run</button>
              <button class="pdf-code-btn" data-code="${raw}">📄 PDF</button>
            </div>
          </div>
          <pre><code>${escaped}</code></pre>
          <div class="code-output" id="out_${Math.random().toString(36).slice(2)}"></div>
        </div>`;
    });
    text = text.replace(/```([\s\S]*?)```/g, (_, code) => {
      const escaped = code.trim().replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      return `<pre><code>${escaped}</code></pre>`;
    });
    return text
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.*?)\*/g, '<em>$1</em>')
      .replace(/\n/g, '<br>');
  }

  // === Typing indicator ===
  function showTyping() {
    const wrap = document.createElement('div');
    wrap.className = 'msg bot'; wrap.id = 'typingIndicator';
    wrap.innerHTML =
      `<div class="msg-avatar"><svg viewBox="0 0 24 24"><path d="M12 2a10 10 0 100 20A10 10 0 0012 2zm0 18a8 8 0 110-16 8 8 0 010 16z"/></svg></div>` +
      `<div class="msg-bubble"><div class="typing-bubble"><span></span><span></span><span></span></div></div>`;
    msgList.appendChild(wrap);
    msgList.scrollTop = msgList.scrollHeight;
  }
  function removeTyping() {
    const t = document.getElementById('typingIndicator');
    if (t) t.remove();
  }

  // === Fetch مع retry و timeout ===
  async function fetchWithRetry(url, options, timeoutMs = 180000, retries = 2) {
    for (let i = 0; i <= retries; i++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const res = await fetch(url, { ...options, signal: controller.signal });
        clearTimeout(timer);
        return res;
      } catch (err) {
        clearTimeout(timer);
        if (i === retries) throw err;
        await new Promise(r => setTimeout(r, 2000));
      }
    }
  }

  // === إرسال رسالة ===
  async function sendMessage() {
    const text = input.value.trim();
    if (!text || isLoading) return;
    isLoading = true; input.value = ''; sendBtn.disabled = true;
    addMessage(text, 'user');
    chatHistory.push({ role: 'user', content: text });
    showTyping();

    try {
      const response = await fetchWithRetry('/api/chat/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify({ message: text, history: chatHistory.slice(-20), analysis: lastAnalysisData || {} }),
      }, 180000);

      const data = await response.json();
      removeTyping();
      if (data.error) {
        addMessage('❌ خطأ: ' + data.error, 'bot');
      } else {
        chatHistory.push({ role: 'assistant', content: data.reply });
        addMessage(data.reply, 'bot');
      }
    } catch (err) {
      removeTyping();
      addMessage(err.name === 'AbortError'
        ? '⏱️ Ollama اتأخر — حاول تاني أو اسأل سؤال أبسط.'
        : '❌ مش قادر أوصل للـ AI. تأكد إن Ollama شغال.', 'bot');
    }

    isLoading = false; sendBtn.disabled = false; input.focus();
  }

  // === تنفيذ الكود ===
  async function runCode(encodedCode, btn) {
    const code      = decodeURIComponent(encodedCode);
    const outputDiv = btn.closest('.code-block').querySelector('.code-output');
    btn.textContent = '⏳ جاري الإعداد...'; btn.disabled = true;
    outputDiv.style.display = 'block';
    outputDiv.className     = 'code-output running';
    outputDiv.textContent   = '⚙️ جاري تجهيز البيئة...';

    try {
      const resp   = await fetch('/api/execute/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify({ code }),
      });
      const result = await resp.json();

      if (result.success) {
        outputDiv.className   = 'code-output success';
        outputDiv.textContent = result.output || '✅ تم التنفيذ بدون output';
        btn.textContent       = '✅';
        window._chatOutputs.push({
          code:   code.slice(0, 300) + (code.length > 300 ? '...' : ''),
          output: (result.output || '').slice(0, 500),
        });
      } else {
        outputDiv.className   = 'code-output error';
        outputDiv.textContent = result.error || result.output || '❌ خطأ غير معروف';
        btn.textContent       = '▶ Run';
        input.value = `الكود ده فيه error:\n\`\`\`\n${result.error}\n\`\`\`\nممكن تصلحه؟`;
        showToast('🔧 بعتت الـ error للـ AI عشان يصلحه');
      }
    } catch {
      outputDiv.className   = 'code-output error';
      outputDiv.textContent = '❌ فشل الاتصال بالـ backend';
      btn.textContent       = '▶ Run';
    }
    btn.disabled = false;
  }

  // === تصدير PDF ===
  async function generatePdfFromCode(encodedCode) {
    if (!lastAnalysisData) { showToast('⚠️ لازم تحلل dataset الأول!'); return; }
    showToast('📄 جاري إنشاء الـ PDF...');
    try {
      const response = await fetch('/api/report/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify({ ...lastAnalysisData, chat_outputs: window._chatOutputs || [] }),
      });
      if (!response.ok) throw new Error('Failed');
      const blob = await response.blob();
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement('a');
      a.href = url; a.download = 'AI_Analysis_Report.pdf'; a.click();
      URL.revokeObjectURL(url);
      showToast('✅ PDF اتحمل!');
    } catch { showToast('❌ فشل إنشاء الـ PDF'); }
  }

  // === Event listeners ===
  sendBtn.addEventListener('click', sendMessage);
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) sendMessage(); });

  // === CSS للـ code blocks و typing ===
  const style = document.createElement('style');
  style.textContent = `
    .msg-bubble pre { background:#0f172a; border-radius:8px; padding:10px 12px; overflow-x:auto; margin:6px 0; }
    .msg-bubble code { color:#e2e8f0; font-family:'Courier New',monospace; font-size:12px; line-height:1.6; }

    .code-block  { background:#0f172a; border-radius:8px; margin:6px 0; overflow:hidden; border:1px solid #1e293b; }
    .code-header { display:flex; justify-content:space-between; align-items:center; padding:6px 12px; background:#1e293b; }
    .code-header span { font-size:11px; color:#64748b; font-family:monospace; }
    .code-actions { display:flex; gap:6px; }
    .run-code-btn,.pdf-code-btn { background:#2563eb; color:white; border:none; border-radius:4px; padding:3px 10px; font-size:11px; cursor:pointer; transition:background 0.15s; }
    .pdf-code-btn       { background:#059669; }
    .run-code-btn:hover { background:#1d4ed8; }
    .pdf-code-btn:hover { background:#047857; }
    .code-block pre { margin:0; padding:10px 12px; background:transparent; border-radius:0; }
    .code-output { display:none; padding:8px 12px; font-family:monospace; font-size:12px; white-space:pre-wrap; border-top:1px solid #1e293b; }
    .code-output.running { color:#94a3b8; }
    .code-output.success { color:#4ade80; background:#052e16; }
    .code-output.error   { color:#f87171; background:#1c0a0a; }

    .typing-bubble { display:flex; gap:4px; align-items:center; padding:4px 2px; }
    .typing-bubble span { width:7px; height:7px; border-radius:50%; background:#94a3b8; animation:typingBounce 1.2s infinite; display:inline-block; }
    .typing-bubble span:nth-child(2){ animation-delay:0.2s; }
    .typing-bubble span:nth-child(3){ animation-delay:0.4s; }
    @keyframes typingBounce { 0%,60%,100%{transform:translateY(0)} 30%{transform:translateY(-6px)} }
  `;
  document.head.appendChild(style);

})();