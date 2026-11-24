let selectedCategory = '';

const searchForm = document.getElementById('search-form');
const queryInput = document.getElementById('query-input');
const resultsList = document.getElementById('results-list');
const resultsCount = document.getElementById('results-count');
const loadingSpinner = document.getElementById('loading-spinner');
const emptyState = document.getElementById('empty-state');
const categoryPills = document.querySelectorAll('.cat-pill');
const defaultEmptyState = emptyState.textContent;

function createElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = String(text);
  return element;
}

function appendRecipeField(container, label, value) {
  if (!value) return;

  const section = document.createElement('div');
  section.appendChild(createElement('span', 'font-medium text-slate-700', label + ':'));
  section.appendChild(createElement('p', 'mt-0.5 whitespace-pre-line leading-relaxed', value));
  container.appendChild(section);
}

// สลับหมวดหมู่
categoryPills.forEach((pill) => {
  pill.addEventListener('click', () => {
    categoryPills.forEach((categoryPill) => {
      categoryPill.className = 'cat-pill px-3 py-1 rounded-lg text-xs font-medium transition-all text-slate-500 hover:text-slate-800 hover:bg-slate-100';
    });
    pill.className = 'cat-pill px-3 py-1 rounded-lg text-xs font-medium transition-all bg-slate-900 text-white';

    selectedCategory = pill.dataset.category || '';
    if (queryInput.value.trim()) {
      performSearch(queryInput.value.trim());
    }
  });
});

// ดักจับการส่งฟอร์มค้นหา
searchForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (query) performSearch(query);
});

// ฟังก์ชันค้นหา
async function performSearch(query) {
  resultsList.replaceChildren();
  emptyState.classList.add('hidden');
  emptyState.textContent = defaultEmptyState;
  resultsCount.classList.add('hidden');
  loadingSpinner.classList.remove('hidden');

  try {
    let url = '/api/search?q=' + encodeURIComponent(query) + '&top_k=8';
    if (selectedCategory) {
      url += '&category=' + encodeURIComponent(selectedCategory);
    }

    const response = await fetch(url);
    if (!response.ok) throw new Error('Search request failed: ' + response.status);
    const data = await response.json();

    loadingSpinner.classList.add('hidden');

    if (!data.results || data.results.length === 0) {
      emptyState.classList.remove('hidden');
      return;
    }

    resultsCount.textContent = 'พบ ' + data.results.length + ' สูตรที่เกี่ยวข้อง';
    resultsCount.classList.remove('hidden');
    renderRecipes(data.results);
  } catch (error) {
    console.error('Search error:', error);
    loadingSpinner.classList.add('hidden');
    emptyState.textContent = 'ค้นหาไม่สำเร็จ กรุณาลองใหม่อีกครั้ง';
    emptyState.classList.remove('hidden');
  }
}

// เรนเดอร์การ์ดสูตรโดยแสดงข้อมูลจาก API เป็นข้อความ
function renderRecipes(recipes) {
  recipes.forEach((item) => {
    const card = createElement('article', 'border border-slate-200 rounded-xl p-4 transition-all hover:border-slate-300 bg-white');
    const header = createElement('div', 'flex items-baseline justify-between gap-2 mb-1');
    const name = createElement('h3', 'text-sm font-semibold text-slate-800 tracking-tight', item.recipe_name || 'ไม่ทราบชื่อเมนู');
    const category = [item.category, item.meal_type].filter(Boolean).join(' • ');
    header.append(name, createElement('span', 'text-[11px] text-slate-400', category));
    card.appendChild(header);

    if (item.intro) {
      card.appendChild(createElement('p', 'text-xs text-slate-500 mb-3 leading-relaxed', item.intro));
    }

    const ingredients = createElement('div', 'text-xs text-slate-600 bg-slate-50/80 rounded-lg p-2.5 mb-2 leading-relaxed whitespace-pre-line border border-slate-100');
    ingredients.appendChild(createElement('span', 'font-medium text-slate-700 block mb-1', 'ส่วนผสม:'));
    ingredients.appendChild(createElement('div', '', item.ingredients || 'ดูขั้นตอนฉบับเต็ม'));
    card.appendChild(ingredients);

    const actions = createElement('div', 'flex items-center justify-between pt-1');
    const toggleButton = createElement('button', 'text-xs text-slate-500 hover:text-slate-800 font-medium transition-colors flex items-center gap-1', 'ดูวิธีทำ ↓');
    toggleButton.type = 'button';
    const recipeId = createElement('span', 'text-[10px] text-slate-400', item.id || '');
    actions.append(toggleButton, recipeId);
    card.appendChild(actions);

    const details = createElement('div', 'hidden mt-3 pt-3 border-t border-slate-100 text-xs text-slate-600 space-y-2');
    appendRecipeField(details, 'การเตรียม', item.prep);
    appendRecipeField(details, 'วิธีปรุง', item.instructions);
    appendRecipeField(details, 'แหล่งข้อมูล', item.source);
    card.appendChild(details);

    toggleButton.addEventListener('click', () => {
      const isHidden = details.classList.toggle('hidden');
      toggleButton.textContent = isHidden ? 'ดูวิธีทำ ↓' : 'ย่อวิธีทำ ↑';
    });

    resultsList.appendChild(card);
  });
}
