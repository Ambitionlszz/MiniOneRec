(() => {
  const items = [1869,133,1869,23,2490,157,1415,23,2956,2880,450,782,674,23,170,1996];
  const support = [0,0.778431118,0,0,0,0.502380371,0,0,0,0,0.324670345,0,0,0,1,0];
  const mean = support.reduce((a,b) => a+b) / support.length;
  const sd = Math.sqrt(support.reduce((a,x) => a + (x-mean)**2, 0)/(support.length-1));
  const span = Math.max(...support) - Math.min(...support);
  const advantage = support.map(x => (x-mean)/(sd+.0001)*span);
  const demo = document.querySelector('#demo-viz');
  const windows = document.querySelector('#windows');
  const t = (en,zh) => document.documentElement.lang.startsWith('zh') ? zh : en;
  let repeat = 0, reward = 1, draw = 14, dual = 1;
  const modes = (id, labels, selected) => '<div class="selectors">'+labels.map((label,k) =>
    '<button data-'+id+'="'+k+'" aria-pressed="'+(selected===k)+'">'+label+'</button>').join('')+'</div>';

  function render() {
    demo.innerHTML = `
      <div class="behavior">
        <div><h3>${t('One item, two different next steps','同一件商品，下一步却不同')}</h3>
        <p>${t('Catalog entries #181 and #182 share a name and the prefix a_176, b_42. Final codes c_98 and c_81 separate them.','同名温湿度计 #181 和 #182 共享前缀 a_176、b_42，末码 c_98、c_81 将它们区分开。')}</p></div>
        <div><div class="state-head">${t('History ends in','历史末尾')}${modes('repeat',['#181','#181 → #181'],repeat)}</div>
          <div class="distribution"><i></i><i></i></div><div class="stateline"></div>
        </div>
      </div>
      <div class="state-head"><h3>${t('One group · 16 misses','一组真实采样 · 16 次全错')}</h3>
        ${modes('reward',[t('Binary','二值奖励'),t('State-aware','状态奖励')],reward)}
      </div>
      <div class="draws">${items.map((id,k)=>'<button data-draw="'+k+'" aria-label="'+(k+1)+': #'+id+'"><span>'+String(k+1).padStart(2,'0')+'</span><i></i></button>').join('')}</div>
      <div class="adv-readout" aria-live="polite"></div>
      <p class="summary-text">${t('The teacher learns item transitions from the other four user folds. Across the three training seeds the share of groups with a nonzero policy advantage rises from','教师从另外四折训练用户中学习状态转移。在三个种子的同批训练采样上，策略优势非零的组占比从')} <strong>44.09% → 91.22%</strong>${t('.','。')}</p>`;
    windows.innerHTML = `<div class="state-head"><h3>${t('Same weights · seed average','同一份权重 · 三种子平均')}</h3>
      ${modes('dual',[t('Full history','单窗口'),t('Full + last two','双窗口')],dual)}</div>
      <div class="stream">
        <div class="tracks">${[0,1].map((k)=>'<div><small>'+ (k?t('Last two','最近两件'):t('Full input','完整输入'))+'</small>'+
          Array.from({length:8},(_,j)=>'<i class="'+(j>=6?'recent':'')+'"></i>').join('')+'</div>').join('')}</div>
        <b>Qwen2.5-0.5B</b><em>Beam 50</em>
      </div>
      <div class="window-stats" aria-live="polite"></div>`;
    update();
  }

  function update() {
    for(const [key,sel] of Object.entries({repeat, reward, draw, dual})) {
      document.querySelectorAll('[data-'+key+']').forEach(b=>b.setAttribute('aria-pressed', Number(b.dataset[key])===sel));
    }
    const amounts = repeat ? [0,240,319] : [320,0,338];
    demo.querySelectorAll('.distribution i').forEach((b,k)=>b.style.width=amounts[k]/amounts[2]*100+'%');
    demo.querySelector('.stateline').textContent = t('Next item: ','下一件：')+(repeat?'#182':'#181')+
      ' · '+amounts[repeat]+' / '+amounts[2]+(repeat?' (75.2%)':' (94.7%)');
    demo.querySelectorAll('.draws button').forEach((b,k)=>{
      const a = reward ? advantage[k] : 0;
      b.title = '#'+items[k]+' · '+t('Advantage','优势')+' '+a.toFixed(3);
      b.classList.toggle('negative',a<0);
      b.style.setProperty('--height',Math.max(2,Math.abs(a)*25)+'px');
    });
    demo.querySelector('.adv-readout').innerHTML = '<b>#'+items[draw]+'</b><span>'+t('Reward','奖励')+' '+(reward?support[draw]:0).toFixed(3)+'</span><span>'+
      t('Advantage','优势')+' '+(reward?advantage[draw]:0).toFixed(3)+'</span>';
    windows.querySelector('.stream').classList.toggle('dual',!!dual);
    windows.querySelector('.window-stats').innerHTML =
      [['NDCG@10',dual?'0.12360':'0.12170'],['HR@10',dual?'0.15865':'0.15549'],
      [t('4,532 validation requests','4,532 条验证请求耗时'),dual?'15.96 s':'9.56 s']]
        .map(([k,v])=>'<span>'+k+'<strong>'+v+'</strong></span>').join('');
  }
  function select(event) {
    const b=event.target.closest('button');
    if(!b) return;
    const d=b.dataset;
    if ('draw' in d) draw=Number(d.draw);
    if ('repeat' in d) repeat=Number(d.repeat);
    if ('reward' in d) reward=Number(d.reward);
    if ('dual' in d) dual=Number(d.dual);
    update();
  }
  demo.addEventListener('click',select);
  windows.addEventListener('click',select);
  window.addEventListener('project-language',render);
  render();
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
