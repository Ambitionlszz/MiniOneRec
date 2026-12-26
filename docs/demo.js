(() => {
  const items = [1869,133,1869,23,2490,157,1415,23,2956,2880,450,782,674,23,170,1996];
  const support = [0,0.778431118,0,0,0,0.502380371,0,0,0,0,0.324670345,0,0,0,1,0];
  const mean = support.reduce((a,b) => a+b) / support.length;
  const sd = Math.sqrt(support.reduce((a,x) => a + (x-mean)**2, 0)/(support.length-1));
  const span = Math.max(...support) - Math.min(...support);
  const advantage = support.map(x => (x-mean)/(sd+.0001)*span);
  const demo = document.querySelector('#demo-viz');

  const $ = s => demo.querySelector(s);
  const t = (en,zh) => document.documentElement.lang.startsWith('zh') ? zh : en;
  let repeat = 0, state = 1, draw = 14;
  const choices = (id, labels) => '<div class="selectors">'+labels.map((label,k) =>
    '<button data-'+id+'="'+k+'">'+label+'</button>').join('')+'</div>';
  function render() {
    demo.innerHTML = `
      <div class="repeat-panel">
        <div><small>${t('State signal · training set','状态信号 · 训练集')}</small>
          <h3>${t('One purchase or two?','同一件商品，连续出现了几次？')}</h3>
          ${choices('repeat',['#181','#181 → #181'])}
        </div>
        <div class="repeat-flow">
          <span class="next-event"></span>
          <div class="distribution"><i></i><i></i></div>
          <span class="frequency"></span>
        </div>
      </div>
      <div class="policy">
        <div class="policy-controls"><strong>${t('Group advantage · 0 hits in 16 draws','组内优势 · 16 次采样，0 次命中')}</strong>
          ${choices('reward',[t('Binary','二值奖励'),t('State-aware','状态奖励')])}</div>
        <div class="draws">${items.map((id,k)=>'<button data-draw="'+k+'"><i></i><span>'+String(k+1).padStart(2,'0')+'</span></button>').join('')}</div>
        <div class="adv-readout" aria-live="polite"></div>
      </div>
      <div class="effect"><div><small>${t('Groups with nonzero advantages','产生非零优势的采样组')}</small><strong>44.09% <svg aria-hidden="true" class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg> 91.22%</strong></div>
      <p>${t('We split users into five folds and learn transitions from the other four. On the same three-seed rollouts, more than nine in ten groups now contribute a policy signal.','按用户分五折，每条训练样本的教师只从另外四折学习转移概率。在三个种子的同批采样中，超过九成的组都能为策略更新提供信号。')}</p></div>`;
    update();
  }
  function update() {
    for (const [key,sel] of Object.entries({repeat,reward:state,draw})) {
      demo.querySelectorAll('[data-'+key+']').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset[key])===sel));
    }
    // Empirical transitions for #181 and the separate recorded rollout use different examples.
    const [n,total,id] = repeat ? [240,319,182] : [320,338,181];
    $('.next-event').textContent=t('Next product: ','下一件最常见的是 ')+ '#'+id;
    $('.frequency').textContent=n+' / '+total+'  ·  '+(n/total*100).toFixed(1)+'%';
    demo.querySelectorAll('.distribution i').forEach((b,k)=>b.style.width=k===repeat?100*n/total+'%':'0');
    demo.querySelectorAll('.draws button').forEach((b,k)=>{
      const a=state?advantage[k]:0;
      b.title='#'+items[k]+' · '+t('Advantage','优势')+' '+a.toFixed(3);
      b.setAttribute('aria-label',(k+1)+': '+b.title);
      b.classList.toggle('negative',a<0);
      b.classList.toggle('neutral',a===0);
      b.style.setProperty('--height',Math.max(2,Math.abs(a)*23)+'px');
    });
    const score = state ? support[draw] : 0;
    $('.adv-readout').innerHTML='<b>#'+items[draw]+'</b> <span>'+t('Reward','奖励')+' '+score.toFixed(3)+'</span><span>'+
      t('Advantage','优势')+' '+(state?advantage[draw]:0).toFixed(3)+'</span><em>'+
      (!state?t('All 16 rewards are tied.','16 个候选得分相同。'):advantage[draw]>0?t('Above the group mean','高于组内均值'):t('Below the group mean','低于组内均值'))+'</em>';
  }
  demo.addEventListener('click',event=>{
    const b=event.target.closest('button');
    if (!b) return;
    const d=b.dataset;
    if ('draw' in d) draw=Number(d.draw);
    if ('repeat' in d) repeat=Number(d.repeat);
    if ('reward' in d) state=Number(d.reward);
    update();
  });
  render();
  window.addEventListener('project-language',render);
})();

// Replay the earlier single-window decoder independently of the validation comparisons.
(() => {
  'use strict';

  const root = document.getElementById('sid-example');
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
