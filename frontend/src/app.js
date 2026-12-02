const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const chatSubmit = document.getElementById('chat-submit');
const messages = document.getElementById('chat-messages');
const status = document.getElementById('chat-status');
const welcome = document.getElementById('welcome');
const scope = document.getElementById('chat-context');
const scopeName = document.getElementById('chat-context-name');
const category = document.getElementById('category');
let previousRecipes = [];
let activeRecipe = null;
let pending = null;
let turnContext = {};
let request = null;
const storageKey = 'thai-food-chat-v1';
let turns = [];
const mealPreferences = document.getElementById('meal-preferences');

function saveChat() {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify({
      turns, activeRecipe, category: category.value,
    }));
  } catch {
    // The current tab can still converse when browser storage is unavailable.
    try { sessionStorage.removeItem(storageKey); } catch {}
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}

function message(text, user = false) {
  const bubble = element('article', user ? 'message user' : 'message');
  bubble.append(element('p', 'speaker', user ? 'คุณ' : 'ผู้ช่วย'));
  if (text) bubble.append(element('p', 'answer', text));
  messages.append(bubble);
  return bubble;
}

function thinkingMessage() {
  const bubble = message();
  const dots = element('div', 'thinking');
  dots.setAttribute('role', 'status');
  dots.setAttribute('aria-label', 'กำลังคิด');
  for (let i = 0; i < 3; i += 1) dots.append(element('span'));
  bubble.append(dots);
  return bubble;
}

function selectRecipe(recipe) {
  activeRecipe = recipe;
  scope.hidden = !recipe;
  scopeName.textContent = recipe ? 'ถามต่อจาก ' + recipe.recipe_name : '';
  if (recipe && !chatInput.value) {
    chatInput.placeholder = 'ถามวิธีทำ ส่วนผสม หรือการปรับสูตรนี้';
  } else {
    chatInput.placeholder = 'เช่น มีฟักทอง อยากทำอะไรได้บ้าง';
  }
}

function appendField(card, label, value) {
  if (!value) return;
  const section = element('section');
  section.append(element('h3', '', label), element('p', '', value));
  card.append(section);
}

function recipeCard(recipe) {
  const card = element('details', 'recipe');
  card.append(element('summary', '', recipe.recipe_name));
  appendField(card, 'เงื่อนไขที่เปลี่ยน', recipe.note);
  appendField(card, 'ส่วนผสม', recipe.ingredients);
  appendField(card, 'วิธีทำ', recipe.instructions);
  const actions = element('div', 'recipe-actions');
  const source = element('a', '', 'อ่านสูตรต้นฉบับ');
  source.href = '/api/recipes/' + encodeURIComponent(recipe.id) + '/source';
  source.target = '_blank';
  source.rel = 'noopener';
  const followUp = element('button', '', 'ถามต่อเกี่ยวกับสูตรนี้');
  followUp.type = 'button';
  followUp.addEventListener('click', () => {
    selectRecipe(recipe);
    saveChat();
    chatInput.focus();
  });
  actions.append(source, followUp);
  card.append(actions);
  return card;
}

function showReply(data) {
  const reply = message(data.answer);
  if (data.citations.length) {
    const recipes = element('div', 'recipe-list');
    data.citations.forEach(recipe => recipes.append(recipeCard(recipe)));
    reply.append(recipes);
  }
  if (data.alternatives?.length) {
    const alternatives = element('div', 'recipe-list');
    alternatives.append(element('p', 'recipe-label', 'ทางเลือกเมื่อยอมเปลี่ยนเงื่อนไข'));
    data.alternatives.forEach(recipe => alternatives.append(recipeCard(recipe)));
    reply.append(alternatives);
  }
  if (data.adaptations?.length) {
    const adaptations = element('div', 'recipe-list');
    adaptations.append(element('p', 'recipe-label', 'ข้อเสนอปรับสูตร'));
    for (const recipe of data.adaptations) {
      const card = element('div', 'recipe');
      appendField(card, recipe.recipe_name, recipe.description);
      const source = element('a', 'recipe-actions', 'ดูสูตรต้นฉบับก่อนปรับ');
      source.href = '/api/recipes/' + encodeURIComponent(recipe.id) + '/source';
      source.target = '_blank';
      source.rel = 'noopener';
      card.append(source);
      adaptations.append(card);
    }
    reply.append(adaptations);
  }
  if (data.choices.length) {
    const choices = element('div', 'choices');
    data.choices.forEach(question => {
      const button = element('button', '', question);
      button.type = 'button';
      button.addEventListener('click', () => send(question), { once: true });
      choices.append(button);
    });
    reply.append(choices);
  }
  scrollToLatest();
}

function showPreferences() {
  const parts = [];
  if (turnContext.meal === 'soft') parts.push('อาหารเนื้อนุ่ม');
  if (turnContext.avoid?.length) parts.push('เลี่ยง ' + turnContext.avoid.join(', '));
  if (turnContext.allergens?.length) parts.push('แพ้ ' + turnContext.allergens.join(', '));
  mealPreferences.textContent = parts.join(' · ');
}

async function send(value) {
  const question = value.trim();
  if (!question || request) return;
  const controller = new AbortController();
  request = controller;
  const body = {
    question,
    recipe_id: activeRecipe?.id ?? null,
    previous_recipe_ids: previousRecipes,
    pending,
    category: category.value || null,
    context: turnContext,
    history: turns.slice(-6).map(turn => ({
      question: turn.question,
      answer: turn.reply.answer || '',
    })),
  };
  welcome.hidden = true;
  chatInput.value = '';
  chatSubmit.disabled = true;
  status.textContent = '';
  message(question, true);
  const thinking = thinkingMessage();
  scrollToLatest();

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === 'string' ? data.detail : 'ส่งข้อความไม่สำเร็จ');
    }
    if (request !== controller) return;
    pending = data.pending;
    turnContext = data.context || {};
    showPreferences();
    previousRecipes = turnContext.last_recipe_ids || data.citations.map(recipe => recipe.id);
    selectRecipe(null);
    turns.push({question, reply: data});
    turns = turns.slice(-12);
    saveChat();
    thinking.remove();
    showReply(data);
  } catch (error) {
    if (request !== controller) return;
    status.textContent = error.message || 'ส่งข้อความไม่สำเร็จ ลองใหม่อีกครั้ง';
    if (!chatInput.value) chatInput.value = question;
  } finally {
    if (request === controller) {
      request = null;
      thinking.remove();
      chatSubmit.disabled = false;
      chatInput.focus();
    }
  }
}

chatForm.addEventListener('submit', event => {
  event.preventDefault();
  send(chatInput.value);
});
chatInput.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});
welcome.querySelectorAll('[data-question]').forEach(button => {
  button.addEventListener('click', () => send(button.dataset.question));
});
document.getElementById('clear-chat-context').addEventListener('click', () => {
  selectRecipe(null);
  saveChat();
  chatInput.focus();
});
document.getElementById('new-chat').addEventListener('click', () => {
  request?.abort();
  request = null;
  pending = null;
  previousRecipes = [];
  turnContext = {};
  turns = [];
  try { sessionStorage.removeItem(storageKey); } catch {}
  showPreferences();
  selectRecipe(null);
  category.value = '';
  chatInput.value = '';
  status.textContent = '';
  chatSubmit.disabled = false;
  messages.replaceChildren(welcome);
  welcome.hidden = false;
  chatInput.focus();
});

category.addEventListener('change', saveChat);
try {
  const saved = JSON.parse(sessionStorage.getItem(storageKey));
  if (saved?.turns?.length) {
    turns = saved.turns.slice(-12);
    const last = turns[turns.length - 1].reply;
    turnContext = last.context || {};
    previousRecipes = turnContext.last_recipe_ids || [];
    pending = last.pending;
    category.value = saved.category || '';
    welcome.hidden = true;
    for (const turn of turns) {
      message(turn.question, true);
      showReply(turn.reply);
    }
    selectRecipe(saved.activeRecipe || null);
    showPreferences();
  }
} catch {
  // A browser may disable storage or discard an old session.
}

fetch('/api/health').then(async response => {
  if (!response.ok) return;
  const { recipe_count: count } = await response.json();
  document.getElementById('catalog-count').textContent = count.toLocaleString('th-TH') + ' สูตร';
}).catch(() => {});
