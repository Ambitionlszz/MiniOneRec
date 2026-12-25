(() => {
  'use strict';

  const root = document.getElementById('demo-viz');
  if (!root) return;

  // Snapshot of results/trace.json (teacher_pg, seed 42, no graph).
  // Keep it inline so the figure works when opened directly from disk.
  const paths = [
    {
      tokens: ['a_209', 'b_106', 'c_176'], counts: [3686, 35, 3, 1], item: 1985,
      title: 'Kreg SML-C2 2-Inch Washer Head #8 Coarse Pocket Screws, 50 Count',
      zh: 'Kreg SML-C2 2 英寸 8 号粗牙垫圈头斜孔螺钉，50 枚装'
    },
    {
      tokens: ['a_61', 'b_214', 'c_208'], counts: [3686, 42, 1, 1], item: 2491,
      title: 'Kreg SML-F125-100 1-1/4-Inch 7-Fine Washer-Head Pocket Screws, 100-Count',
      zh: 'Kreg SML-F125-100 1¼ 英寸 7 号细牙垫圈头斜孔螺钉，100 枚装'
    },
    {
      tokens: ['a_127', 'b_151', 'c_69'], counts: [3686, 23, 1, 1], item: 495,
      title: 'National Hardware S819-841 CD8377 51 Piece Peg Board Hook Kit in Zinc',
      zh: 'National Hardware S819-841 CD8377 镀锌洞洞板挂钩套装，51 件套'
    }
  ];

  const find = selector => root.querySelector(selector);
  const isChinese = () => document.documentElement.lang.startsWith('zh');
  let selected = 0;

  root.innerHTML = `
    <div class="sid-bar">
      <div class="sid-history"><span></span><b>1 <i>→</i> 2 <i>→</i> 3</b></div>
      <span class="sid-source"></span>
      <div class="sid-ranks" role="radiogroup">
        ${paths.map((_, i) => `
          <label class="sid-rank" data-path="${i}">
            <input type="radio" name="demo-sid-rank" id="demo-sid-${i}" aria-label="Top ${i + 1}"
                   value="${i}" ${i === 0 ? 'checked' : ''}>
            <span>Top ${i + 1}</span>
          </label>`).join('')}
      </div>
    </div>
    <div class="sid-chart" aria-hidden="true">
      <div class="sid-head"></div>
      <div class="sid-tree">
        <svg class="sid-fork" viewBox="0 0 60 60" preserveAspectRatio="none">
          <g>
            <path data-path="0" d="M0 30 C33 30 23 10 60 10"/>
            <path data-path="1" d="M0 30 H60"/>
            <path data-path="2" d="M0 30 C33 30 23 50 60 50"/>
          </g>
        </svg>
        <svg class="sid-catalog" viewBox="0 0 48 48" fill="none" stroke="currentColor"
             stroke-width="1.8" stroke-linejoin="round">
          <path d="M4 32 24 22 44 32 24 42Z" fill="white"/>
          <path d="M4 24 24 14 44 24 24 34Z" fill="white"/>
          <path d="M4 16 24 6 44 16 24 26Z" fill="var(--sid-tint)"/>
        </svg>
        ${paths.map(({ tokens, item }, i) => `
          <label class="sid-route" data-path="${i}" for="demo-sid-${i}">
            ${tokens.map(t => `<span>&lt;${t}&gt;</span>`).join('')}
            <b>#${item}</b>
          </label>`).join('')}
      </div>
    </div>
    <div class="sid-product" role="status" aria-atomic="true"></div>`;

  function render() {
    const zh = isChinese();
    const { tokens, counts, item, title, zh: translated } = paths[selected];
    const rank = `Top ${selected + 1}`;
    const labels = [zh ? '商品目录' : 'Catalog', 'A', 'A + B', 'A + B + C', zh ? '预测商品' : 'Prediction'];
    const matches = counts.map(n => {
      const number = n.toLocaleString('en-US');
      return zh ? `${number} 件` : `${number} item${n === 1 ? '' : 's'}`;
    });

    root.dataset.path = selected;
    root.querySelectorAll('[data-path]').forEach(el => {
      el.classList.toggle('sid-active', Number(el.dataset.path) === selected);
    });
    find('.sid-history span').textContent = zh ? '历史商品' : 'Item history';
    find('.sid-source').textContent = zh ? '单次 CPU 离线推理记录 · 种子 42' : 'One recorded CPU run · Seed 42';
    find('.sid-ranks').setAttribute('aria-label', zh ? '预测排名' : 'Prediction rank');
    find('.sid-head').innerHTML = labels.map((label, i) =>
      `<div>${label}<strong>${matches[i] || rank}</strong></div>`
    ).join('');

    const summary = labels.slice(0, 4).map((label, i) => `${label}: ${matches[i]}`).join(', ');
    const note = counts[2] > 1
      ? (zh ? '前两级仍匹配 3 件商品，完整 SID 只对应这一件。'
            : 'Three items share this A + B prefix. The full SID identifies just one.')
      : (zh ? '前两级已锁定这件商品，完整 SID 与它一一对应。'
            : 'Only this item matches A + B. Its full SID is unique.');
    find('.sid-product').innerHTML = `
      <span class="sid-sr">${rank}. ${summary}. SID: ${tokens.join(', ')}.</span>
      <b>#${item}</b>
      <div><strong>${zh ? translated : title}</strong><span>${note}</span></div>`;
  }

  find('.sid-ranks').addEventListener('change', event => {
    selected = Number(event.target.value);
    render();
  });
  window.addEventListener('project-language', render);
  render();
})();
