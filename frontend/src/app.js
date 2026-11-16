let selectedCategory = '';

const searchForm = document.getElementById('search-form');
const queryInput = document.getElementById('query-input');
const resultsList = document.getElementById('results-list');
const resultsCount = document.getElementById('results-count');
const loadingSpinner = document.getElementById('loading-spinner');
const emptyState = document.getElementById('empty-state');
const categoryPills = document.querySelectorAll('.cat-pill');

// สลับหมวดหมู่
categoryPills.forEach(pill => {
  pill.addEventListener('click', () => {
    categoryPills.forEach(p => {
      p.className = 'cat-pill px-3 py-1 rounded-lg text-xs font-medium transition-all text-slate-500 hover:text-slate-800 hover:bg-slate-100';
    });
    pill.className = 'cat-pill px-3 py-1 rounded-lg text-xs font-medium transition-all bg-slate-900 text-white';
    
    selectedCategory = pill.dataset.category || '';
    if (queryInput.value.trim()) {
      performSearch(queryInput.value.trim());
    }
  });
});

// ดักจับการส่งฟอร์มค้นหา
searchForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (query) {
    performSearch(query);
  }
});

// ฟังก์ชันค้นหา
async function performSearch(query) {
  resultsList.innerHTML = '';
  emptyState.classList.add('hidden');
  resultsCount.classList.add('hidden');
  loadingSpinner.classList.remove('hidden');

  try {
    let url = `/api/search?q=${encodeURIComponent(query)}&top_k=8`;
    if (selectedCategory) {
      url += `&category=${encodeURIComponent(selectedCategory)}`;
    }

    const response = await fetch(url);
    const data = await response.json();

    loadingSpinner.classList.add('hidden');

    if (!data.results || data.results.length === 0) {
      emptyState.classList.remove('hidden');
      return;
    }

    resultsCount.textContent = `พบ ${data.results.length} สูตรที่เกี่ยวข้อง`;
    resultsCount.classList.remove('hidden');

    renderRecipes(data.results);

  } catch (error) {
    console.error('Search error:', error);
    loadingSpinner.classList.add('hidden');
  }
}

// เรนเดอร์การ์ดสูตรอาหารแบบคลีนๆ Minimal
function renderRecipes(recipes) {
  recipes.forEach((item, index) => {
    const card = document.createElement('div');
    card.className = 'border border-slate-150 rounded-xl p-4 transition-all hover:border-slate-300 bg-white';

    card.innerHTML = `
      <div class="flex items-baseline justify-between gap-2 mb-1">
        <h3 class="text-sm font-semibold text-slate-800 tracking-tight">
          ${item.recipe_name}
        </h3>
        <span class="text-[11px] text-slate-400">
          ${item.category} • ${item.meal_type}
        </span>
      </div>

      ${item.intro ? `<p class="text-xs text-slate-500 mb-3 leading-relaxed">${item.intro}</p>` : ''}

      <!-- Ingredients Preview -->
      <div class="text-xs text-slate-600 bg-slate-50/80 rounded-lg p-2.5 mb-2 leading-relaxed whitespace-pre-line border border-slate-100">
        <span class="font-medium text-slate-700 block mb-1">ส่วนผสม:</span>
        ${item.ingredients || 'ดูขั้นตอนฉบับเต็ม'}
      </div>

      <!-- Action -->
      <div class="flex items-center justify-between pt-1">
        <button 
          type="button" 
          onclick="toggleDetails('detail-${index}')"
          class="text-xs text-slate-500 hover:text-slate-800 font-medium transition-colors flex items-center gap-1">
          <span id="label-detail-${index}">ดูวิธีทำ</span>
          <span class="text-[10px]" id="arrow-detail-${index}">↓</span>
        </button>
        <span class="text-[10px] text-slate-300">
          ${item.id}
        </span>
      </div>

      <!-- Collapsible Details -->
      <div id="detail-${index}" class="hidden mt-3 pt-3 border-t border-slate-100 text-xs text-slate-600 space-y-2">
        ${item.prep ? `<div><span class="font-medium text-slate-700">การเตรียม:</span><p class="mt-0.5 whitespace-pre-line">${item.prep}</p></div>` : ''}
        ${item.instructions ? `<div><span class="font-medium text-slate-700">วิธีปรุง:</span><p class="mt-0.5 whitespace-pre-line leading-relaxed">${item.instructions}</p></div>` : ''}
      </div>
    `;

    resultsList.appendChild(card);
  });
}

// ซ่อน/แสดงวิธีทำ
window.toggleDetails = function(id) {
  const el = document.getElementById(id);
  const arrow = document.getElementById(`arrow-${id}`);
  const label = document.getElementById(`label-${id}`);
  if (el.classList.contains('hidden')) {
    el.classList.remove('hidden');
    arrow.textContent = '↑';
    label.textContent = 'ย่อวิธีทำ';
  } else {
    el.classList.add('hidden');
    arrow.textContent = '↓';
    label.textContent = 'ดูวิธีทำ';
  }
};
