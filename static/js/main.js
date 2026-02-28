// Loading screen
window.addEventListener('load', () => {
  const overlay = document.getElementById('loading-overlay');
  if (overlay) {
    setTimeout(() => {
      overlay.style.opacity = '0';
      overlay.style.transition = 'opacity 0.5s ease';
      setTimeout(() => overlay.remove(), 500);
    }, 1200);
  }
});

// Flash message auto-dismiss
document.querySelectorAll('.alert').forEach(alert => {
  setTimeout(() => {
    alert.style.opacity = '0';
    alert.style.transition = 'opacity 0.5s';
    setTimeout(() => alert.remove(), 500);
  }, 5000);
});

// Tab switching
function switchTab(tabId, element) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  element.classList.add('active');
}

// Animate numbers on scroll
function animateCounter(el) {
  const target = parseInt(el.getAttribute('data-target') || el.textContent.replace(/[^0-9]/g, ''));
  if (!target || isNaN(target)) return;
  const duration = 1500;
  const step = target / (duration / 16);
  let current = 0;
  const timer = setInterval(() => {
    current += step;
    if (current >= target) {
      current = target;
      clearInterval(timer);
    }
    el.textContent = Math.round(current).toLocaleString();
  }, 16);
}

const observer = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('fade-in');
      if (entry.target.classList.contains('animate-count')) {
        animateCounter(entry.target);
      }
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.1 });

document.querySelectorAll('.stat-card, .card, .content-card, .animate-count').forEach(el => {
  observer.observe(el);
});

// Progress bar animation
document.querySelectorAll('.progress-fill').forEach(bar => {
  const width = bar.style.width || '0%';
  bar.style.width = '0%';
  setTimeout(() => { bar.style.width = width; }, 300);
});

// CHATBOT
const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const chatSend = document.getElementById('chat-send');

function appendMessage(text, type) {
  if (!chatMessages) return;
  const div = document.createElement('div');
  div.className = `chat-message ${type === 'user' ? 'user' : ''}`;
  div.innerHTML = `
    <div class="chat-avatar ${type === 'user' ? 'user-av' : 'bot'}">${type === 'user' ? '👤' : '🤖'}</div>
    <div class="chat-bubble ${type === 'user' ? 'user-msg' : 'bot'}">${text}</div>
  `;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showTyping() {
  const div = document.createElement('div');
  div.className = 'chat-message';
  div.id = 'typing-indicator';
  div.innerHTML = `
    <div class="chat-avatar bot">🤖</div>
    <div class="chat-bubble bot"><div class="typing-dots">
      <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
    </div></div>
  `;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeTyping() {
  const el = document.getElementById('typing-indicator');
  if (el) el.remove();
}

async function sendChat() {
  if (!chatInput) return;
  const msg = chatInput.value.trim();
  if (!msg) return;
  chatInput.value = '';
  appendMessage(msg, 'user');
  showTyping();
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg })
    });
    const data = await res.json();
    removeTyping();
    appendMessage(data.response, 'bot');
  } catch (e) {
    removeTyping();
    appendMessage('Connection error. Please try again.', 'bot');
  }
}

if (chatSend) chatSend.addEventListener('click', sendChat);
if (chatInput) {
  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
}

// Prediction form
const predictForm = document.getElementById('predict-form');
if (predictForm) {
  predictForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(predictForm);
    const data = Object.fromEntries(formData.entries());
    data.release_year = parseInt(data.release_year) || 2020;
    data.sentiment_score = parseFloat(data.sentiment_score) || 0.5;
    data.duration = data.duration || '90 min';
    data.description = data.description || '';
    data.rating = data.rating || 'TV-MA';
    data.platform = data.platform || 'Netflix';
    data.type = data.type || 'Movie';
    data.director = data.director || 'Unknown';
    data.cast = data.cast || 'Unknown';
    data.country = data.country || 'Unknown';
    const btn = predictForm.querySelector('button[type="submit"]');
    btn.disabled = true;
    btn.textContent = 'Analyzing...';
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      const result = await res.json();
      document.getElementById('pred-result').style.display = 'block';
      document.getElementById('pred-label').textContent = result.label || 'Unknown';
      document.getElementById('pred-confidence').textContent = ((result.confidence || 0) * 100).toFixed(1) + '%';
      const colors = { 'Hit': '#34d399', 'Average': '#fb923c', 'Flop': '#f87171' };
      document.getElementById('pred-label').style.color = colors[result.label] || '#fff';
    } catch (err) {
      alert('Prediction error. Make sure models are trained (python train_models.py)');
    }
    btn.disabled = false;
    btn.textContent = 'Predict';
  });
}

// Sentiment analyzer
const sentForm = document.getElementById('sentiment-form');
if (sentForm) {
  sentForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = document.getElementById('sentiment-text').value.trim();
    if (!text) return;
    try {
      const res = await fetch('/api/sentiment', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      document.getElementById('sent-result').style.display = 'block';
      document.getElementById('sent-label').textContent = data.label;
      document.getElementById('sent-score').textContent = ((data.score || 0) * 100).toFixed(1) + '%';
      const colors = { 'Positive': '#34d399', 'Neutral': '#fb923c', 'Negative': '#f87171' };
      document.getElementById('sent-label').style.color = colors[data.label] || '#fff';
    } catch (err) {
      alert('Sentiment error: ' + err.message);
    }
  });
}

// Bar fill animation for chart-less metrics
document.querySelectorAll('[data-width]').forEach(el => {
  const w = el.getAttribute('data-width');
  el.style.width = '0%';
  setTimeout(() => { el.style.width = w + '%'; }, 400);
});
