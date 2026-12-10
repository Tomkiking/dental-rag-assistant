
const chat = document.getElementById('chat');
const q = document.getElementById('q');
const send = document.getElementById('send');
const threadTag = document.getElementById('threadTag');
let threadId = 'default';
let labelSet = false;  // 本会话是否已根据首问命名

// 把第一轮问题凝练成几个字的会话名：去掉常见疑问说法，取核心主题
function condenseLabel(text) {
  let s = text.replace(/[，。？！、,.?!\s]/g, '');
  s = s.replace(/^(请问|我想问|咨询一下|问一下)/, '');
  // 反复剥离句尾的疑问说法，直到没有可去掉的（处理"要花多少钱呢"这种叠加）
  let prev;
  do {
    prev = s;
    s = s.replace(/(大概|大约|一下)?(要花|要|花)?(多少钱|多少钱|几个|疼不疼|痛不痛|怎么样|好不好|要多久|多久|注意事项|需要注意什么|注意什么|可不可以|可以吗|是不是|是吗|吗|呢|吧|啊)$/g, '');
    s = s.trim();
  } while (s !== prev);
  s = s.replace(/^(那|这个|那个)/, '');
  if (!s) return '新会话';
  return s.length > 8 ? s.slice(0, 8) + '…' : s;
}

function scrollBottom() { chat.scrollTop = chat.scrollHeight; }
function addMsg(who, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + who;
  div.innerHTML = `<div class="who">${who === 'user' ? '我' : '助手'}</div><div class="bubble"></div>`;
  div.querySelector('.bubble').textContent = text;
  chat.appendChild(div);
  scrollBottom();
  return div;
}
function welcome() {
  chat.innerHTML = '';
  addMsg('bot', '你好，我可以回答牙周病、根管治疗、种植牙、儿童口腔、拔牙护理相关的问题，而且能记住我们前面聊过什么。试试先问「种植牙疼不疼」，再追问「那大概要花多少钱呢」？');
}

async function ask() {
  const question = q.value.trim();
  if (!question) return;
  q.value = '';
  // 第一轮提问时，用问题内容给会话起个凝练的名字
  if (!labelSet) {
    threadTag.textContent = '会话 · ' + condenseLabel(question);
    labelSet = true;
  }
  send.disabled = true;
  addMsg('user', question);
  const bot = addMsg('bot', '正在检索并思考…');

  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: question, thread_id: threadId })
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '', answer = '', meta = null;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split('\n\n');
    buf = parts.pop();
    for (const part of parts) {
      const ev = part.match(/event: (.+)/)?.[1];
      const raw = part.match(/data: (.+)/)?.[1];
      if (!ev || !raw) continue;
      const data = JSON.parse(raw);
      if (ev === 'delta') {
        answer += data.content;
        bot.querySelector('.bubble').textContent = answer;
        scrollBottom();
      }
      if (ev === 'meta') meta = data;
    }
  }
  if (!answer) bot.querySelector('.bubble').textContent = '（本轮未生成内容）';

  if (meta) {
    if (meta.sources && meta.sources.length) {
      const box = document.createElement('div');
      box.className = 'sources';
      box.innerHTML = '<div style="margin-bottom:4px">参考资料：</div>' +
        meta.sources.map(s => `<div><span class="tag">[${s.index}]</span>${s.source} · ${s.section}（相似度 ${s.score}）</div>`).join('');
      bot.appendChild(box);
    }
  }
  scrollBottom();
  send.disabled = false;
  q.focus();
}

document.getElementById('newChat').onclick = async () => {
  await fetch('/api/chat/history?thread_id=' + encodeURIComponent(threadId), { method: 'DELETE' });
  threadId = 'chat-' + Date.now();
  threadTag.textContent = '会话 · 新会话';
  labelSet = false;
  welcome();
  q.focus();
};

const historyModal = document.getElementById('historyModal');
const historyBody = document.getElementById('historyBody');
const historyTitle = document.getElementById('historyTitle');

document.getElementById('viewHistory').onclick = async () => {
  const res = await fetch('/api/chat/history?thread_id=' + encodeURIComponent(threadId));
  const data = await res.json();
  historyTitle.textContent = '历史会话（共 ' + data.messages.length + ' 条）';
  if (!data.messages.length) {
    historyBody.innerHTML = '<div class="hist-empty">当前会话还没有记忆，先聊几句吧</div>';
  } else {
    historyBody.innerHTML = data.messages.map(m => {
      const bot = m.role !== 'human';
      return `<div class="hist-item ${bot ? 'bot' : ''}">
        <div class="hist-role">${bot ? '助手' : '用户'}</div>
        <div class="hist-text"></div>
      </div>`;
    }).join('');
    // 用 textContent 填内容，避免消息里的 HTML 被当成标签渲染
    historyBody.querySelectorAll('.hist-item').forEach((el, i) => {
      el.querySelector('.hist-text').textContent = data.messages[i].content;
    });
  }
  historyModal.classList.add('show');
};
document.getElementById('historyClose').onclick = () => historyModal.classList.remove('show');
historyModal.onclick = e => { if (e.target === historyModal) historyModal.classList.remove('show'); };

send.onclick = ask;
q.onkeydown = e => { if (e.key === 'Enter') ask(); };
welcome();
