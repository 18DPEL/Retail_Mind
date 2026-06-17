/* =====================================================
   RAG AI Console — Frontend Logic
   Connects to FastAPI backend (app.py + main.py)
   ===================================================== */

// ─── Theme (runs immediately before DOMContentLoaded) ──
(function () {
  const saved = localStorage.getItem('rag-theme');
  if (saved === 'light') {
    document.documentElement.setAttribute('data-theme', 'light');
  }
})();

// ─── State ───────────────────────────────────────────
const state = {
  config: {},
  dbStats: { total_chunks: 0, documents: [] },
  chatHistory: [],
  isSending: false,
};

// ─── Utility: Toast ──────────────────────────────────
function showToast(message, type = 'info', duration = 3500) {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  const icons = { success: '✓', error: '✕', info: 'ℹ' };
  toast.innerHTML = `<span style="font-weight:700">${icons[type] || ''}</span> ${message}`;
  container.appendChild(toast);
  setTimeout(() => { toast.style.opacity = '0'; toast.style.transition = 'opacity 0.3s'; setTimeout(() => toast.remove(), 350); }, duration);
}

// ─── Fetch helpers ────────────────────────────────────
async function apiGet(endpoint) {
  const res = await fetch(endpoint);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiPost(endpoint, body) {
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ─── Config ──────────────────────────────────────────
async function loadConfig() {
  try {
    state.config = await apiGet('/config');

    document.getElementById('system-prompt-input').value = state.config.system_prompt || '';
    document.getElementById('config-agent-name').value = state.config.agent_name || '';
    document.getElementById('config-greeting').value = state.config.greeting || '';
    document.getElementById('config-top-k').value = state.config.top_k || 5;
    document.getElementById('config-model').value = state.config.model_name || 'llama-3.3-70b-versatile';

    // Update greeting in welcome banner
    const greetingEl = document.getElementById('welcome-greeting');
    if (greetingEl && state.config.greeting) {
      greetingEl.textContent = state.config.greeting;
    }

    // Update sidebar agent name
    const agentNameEl = document.getElementById('sidebar-agent-name');
    if (agentNameEl) agentNameEl.textContent = state.config.agent_name || 'Agent';

    // Update page title / topbar
    const topbarTitle = document.getElementById('topbar-title');
    if (topbarTitle) topbarTitle.textContent = `${state.config.agent_name || 'AI'} Assistant`;

  } catch (e) {
    console.error('loadConfig error', e);
  }
}

async function saveConfig() {
  const payload = {
    agent_name: document.getElementById('config-agent-name').value.trim(),
    greeting: document.getElementById('config-greeting').value.trim(),
    system_prompt: document.getElementById('system-prompt-input').value.trim(),
    top_k: parseInt(document.getElementById('config-top-k').value) || 5,
    model_name: document.getElementById('config-model').value,
  };

  try {
    await apiPost('/config', payload);
    state.config = payload;
    showToast('Configuration saved!', 'success');
    // Update UI live
    const agentNameEl = document.getElementById('sidebar-agent-name');
    if (agentNameEl) agentNameEl.textContent = payload.agent_name;
    const topbarTitle = document.getElementById('topbar-title');
    if (topbarTitle) topbarTitle.textContent = `${payload.agent_name} Assistant`;
  } catch (e) {
    showToast(`Save failed: ${e.message}`, 'error');
  }
}

// ─── DB Stats ─────────────────────────────────────────
async function loadDbStats() {
  try {
    state.dbStats = await apiGet('/db-stats');
    renderDbStats();
    updateDbStatusBadge();
  } catch (e) {
    console.error('loadDbStats error', e);
  }
}

function renderDbStats() {
  const { total_chunks, documents, status } = state.dbStats;

  // Stat cards
  const chunkCount = document.getElementById('stat-chunks');
  const docCount = document.getElementById('stat-docs');
  if (chunkCount) chunkCount.textContent = total_chunks.toLocaleString();
  if (docCount) docCount.textContent = documents.length;

  // Doc list
  const docListEl = document.getElementById('db-doc-list');
  if (!docListEl) return;
  docListEl.innerHTML = '';
  if (!documents.length) {
    docListEl.innerHTML = `<p style="font-size:13px;color:var(--text-muted);text-align:center;padding:20px 0;">No documents in knowledge base yet.</p>`;
    return;
  }
  documents.forEach(doc => {
    const item = document.createElement('div');
    item.className = 'doc-item';
    item.innerHTML = `
      <div class="doc-item-info">
        <span class="doc-item-name">📄 ${doc.name}</span>
        <span class="doc-item-path">${doc.path || 'Uploaded file'}</span>
      </div>
      <button class="doc-delete-btn" onclick="deleteDocument('${doc.name.replace(/'/g, "\\'")}')">Delete</button>
    `;
    docListEl.appendChild(item);
  });
}

function updateDbStatusBadge() {
  const badge = document.getElementById('db-status-badge');
  if (!badge) return;
  const { status, total_chunks } = state.dbStats;
  if (status === 'connected') {
    badge.className = 'db-status-badge';
    badge.innerHTML = `<span class="dot"></span> ${total_chunks} chunks`;
  } else {
    badge.className = 'db-status-badge error';
    badge.innerHTML = `<span class="dot"></span> DB Error`;
  }
}

async function deleteDocument(docName) {
  if (!confirm(`Delete "${docName}" from the knowledge base?`)) return;
  try {
    await apiPost('/db/delete', { document_name: docName });
    showToast(`"${docName}" deleted.`, 'success');
    await loadDbStats();
  } catch (e) {
    showToast(`Delete failed: ${e.message}`, 'error');
  }
}

// ─── File Upload ─────────────────────────────────────
async function uploadFile(file) {
  const progressEl = document.getElementById('upload-progress');
  const progressFill = document.getElementById('progress-fill');
  const progressLabel = document.getElementById('progress-label');

  progressEl.classList.add('active');
  progressFill.style.width = '10%';
  progressLabel.textContent = 'Uploading…';

  const formData = new FormData();
  formData.append('file', file);

  try {
    progressFill.style.width = '40%';
    const res = await fetch('/db/upload', { method: 'POST', body: formData });
    progressFill.style.width = '80%';

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    progressFill.style.width = '100%';
    progressLabel.textContent = data.message || 'Done!';
    showToast(data.message || 'Upload successful!', 'success');
    await loadDbStats();
  } catch (e) {
    progressLabel.textContent = `Error: ${e.message}`;
    showToast(`Upload failed: ${e.message}`, 'error');
  } finally {
    setTimeout(() => {
      progressEl.classList.remove('active');
      progressFill.style.width = '0%';
    }, 2500);
  }
}

// ─── Chat ─────────────────────────────────────────────
function renderMessage(role, text, sources = []) {
  const messagesEl = document.getElementById('chat-messages');
  const msgEl = document.createElement('div');
  msgEl.className = `message ${role === 'user' ? 'user' : ''}`;

  const isAi = role === 'assistant';

  // Format AI text: detect first line as title if it's short
  let bubbleContent = '';
  if (isAi) {
    const lines = text.split('\n').filter(l => l.trim());
    if (lines.length > 1 && lines[0].length < 60) {
      bubbleContent = `<span class="ai-title">${escHtml(lines[0])}</span>` +
        lines.slice(1).map(l => `<p>${formatInlineMarkdown(l)}</p>`).join('');
    } else {
      bubbleContent = lines.map(l => `<p>${formatInlineMarkdown(l)}</p>`).join('');
    }
  } else {
    bubbleContent = `<p>${escHtml(text)}</p>`;
  }

  // Sources
  let sourcesHtml = '';
  if (sources && sources.length) {
    const chips = sources.map(s =>
      `<div class="source-chip"><strong>${escHtml(s.document_name)}</strong> · Chunk ${s.chunk_id} · dist ${s.distance}</div>`
    ).join('');
    sourcesHtml = `
      <div class="sources-accordion">
        <button class="sources-toggle" onclick="this.nextElementSibling.classList.toggle('open');this.textContent=this.nextElementSibling.classList.contains('open')?'▲ Hide sources':'▼ ${sources.length} sources'">▼ ${sources.length} sources</button>
        <div class="sources-list">${chips}</div>
      </div>`;
  }

  msgEl.innerHTML = `
    <div class="msg-avatar ${isAi ? 'ai' : 'user-av'}">${isAi ? '🤖' : 'U'}</div>
    <div class="msg-body">
      <span class="msg-name">${isAi ? (state.config.agent_name || 'Assistant') : 'You'}</span>
      <div class="msg-bubble">${bubbleContent}</div>
      ${sourcesHtml}
    </div>`;

  messagesEl.appendChild(msgEl);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return msgEl;
}

function showTypingIndicator() {
  const messagesEl = document.getElementById('chat-messages');
  const indicator = document.createElement('div');
  indicator.className = 'message typing-indicator';
  indicator.id = 'typing-indicator';
  indicator.innerHTML = `
    <div class="msg-avatar ai">🤖</div>
    <div class="msg-body">
      <span class="msg-name">${state.config.agent_name || 'Assistant'}</span>
      <div class="msg-bubble">
        <div class="dot-pulse"><span></span><span></span><span></span></div>
      </div>
    </div>`;
  messagesEl.appendChild(indicator);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeTypingIndicator() {
  const el = document.getElementById('typing-indicator');
  if (el) el.remove();
}

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const question = input.value.trim();
  if (!question || state.isSending) return;

  state.isSending = true;
  input.value = '';
  input.style.height = 'auto';
  document.getElementById('send-btn').disabled = true;

  // Hide suggestions after first message
  const suggestionsEl = document.querySelector('.suggestions-section');
  if (suggestionsEl) suggestionsEl.style.display = 'none';

  // Append user message
  renderMessage('user', question);
  showTypingIndicator();

  try {
    const data = await apiPost('/chat', { question });
    removeTypingIndicator();
    renderMessage('assistant', data.answer || 'No response.', data.sources || []);
  } catch (e) {
    removeTypingIndicator();
    renderMessage('assistant', `❌ Error: ${e.message}`);
    showToast(e.message, 'error');
  } finally {
    state.isSending = false;
    document.getElementById('send-btn').disabled = false;
    input.focus();
  }
}

function sendSuggestion(text) {
  const input = document.getElementById('chat-input');
  input.value = text;
  sendMessage();
}

// ─── Inline Markdown formatter ────────────────────────
function formatInlineMarkdown(text) {
  return escHtml(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/`(.+?)`/g, '<code>$1</code>');
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ─── New Chat ─────────────────────────────────────────
function newChat() {
  const messagesEl = document.getElementById('chat-messages');
  // Keep welcome banner, remove messages
  const msgs = messagesEl.querySelectorAll('.message');
  msgs.forEach(m => m.remove());
  // Show suggestions again
  const suggestionsEl = document.querySelector('.suggestions-section');
  if (suggestionsEl) suggestionsEl.style.display = '';
  state.chatHistory = [];
}

// ─── Modal (DB Stats) ─────────────────────────────────
function openDbModal() {
  loadDbStats();
  document.getElementById('db-modal').classList.add('open');
}

function closeDbModal() {
  document.getElementById('db-modal').classList.remove('open');
}

// ─── Nav tabs ─────────────────────────────────────────
function setActiveNav(id) {
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const el = document.getElementById(id);
  if (el) el.classList.add('active');
}

// ─── Init ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  await loadConfig();
  await loadDbStats();

  // ── Send button
  document.getElementById('send-btn').addEventListener('click', sendMessage);

  // ── Enter to send (Shift+Enter = newline)
  document.getElementById('chat-input').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // ── Auto-resize textarea
  document.getElementById('chat-input').addEventListener('input', function () {
    this.style.height = 'auto';
    this.style.height = Math.min(this.scrollHeight, 120) + 'px';
  });

  // ── Save config button
  document.getElementById('save-config-btn').addEventListener('click', saveConfig);

  // ── New chat button
  document.getElementById('new-chat-btn').addEventListener('click', newChat);

  // ── Upload Doc button (topbar)
  document.getElementById('upload-doc-btn').addEventListener('click', () => {
    document.getElementById('file-upload-input').click();
  });

  // ── Hidden file input
  document.getElementById('file-upload-input').addEventListener('change', e => {
    const file = e.target.files[0];
    if (file) uploadFile(file);
    e.target.value = '';
  });

  // ── Drag & drop on upload zone
  const uploadZone = document.getElementById('upload-zone');
  if (uploadZone) {
    uploadZone.addEventListener('click', () => document.getElementById('file-upload-input').click());
    uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
    uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
    uploadZone.addEventListener('drop', e => {
      e.preventDefault();
      uploadZone.classList.remove('drag-over');
      const file = e.dataTransfer.files[0];
      if (file) uploadFile(file);
    });
  }

  // ── DB Stats modal
  document.getElementById('open-db-btn').addEventListener('click', openDbModal);
  document.getElementById('modal-close-btn').addEventListener('click', closeDbModal);
  document.getElementById('db-modal').addEventListener('click', e => {
    if (e.target === document.getElementById('db-modal')) closeDbModal();
  });

  // ── Nav items
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', () => {
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      item.classList.add('active');
    });
  });

  // ── Theme toggle (real light / dark switching)
  const themeToggle = document.getElementById('theme-toggle');
  const themeLabel  = document.getElementById('theme-label');

  function applyTheme(isLight) {
    if (isLight) {
      document.documentElement.setAttribute('data-theme', 'light');
      themeToggle.classList.add('on');
      if (themeLabel) themeLabel.textContent = 'Dark Mode';
    } else {
      document.documentElement.removeAttribute('data-theme');
      themeToggle.classList.remove('on');
      if (themeLabel) themeLabel.textContent = 'Light Mode';
    }
    localStorage.setItem('rag-theme', isLight ? 'light' : 'dark');
  }

  // Apply saved preference on load
  const savedTheme = localStorage.getItem('rag-theme');
  applyTheme(savedTheme === 'light');

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      const isCurrentlyLight = document.documentElement.getAttribute('data-theme') === 'light';
      applyTheme(!isCurrentlyLight);
    });
  }
});
