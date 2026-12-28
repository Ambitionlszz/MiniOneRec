(() => {
  const root = document.getElementById('sid-story');
  if (!root) return;

  // Industrial R0 export and UN01/index/items.json, keyed by catalog item.
  const items = [{id: 181, last: 98}, {id: 182, last: 81}];
  const title = 'AcuRite 00613 Humidity Monitor with Indoor Thermometer, Digital Hygrometer and Humidity Gauge Indicator';
  const t = (en, cn) => document.documentElement.lang.startsWith('zh') ? cn : en;
  const $ = selector => root.querySelector(selector);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let assigned = true;
  let timer;

  // Lucide (ISC), inlined for offline presentations.
  const paths = {
    replay: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5"/>',
    arrow: '<path d="M5 12h14m-7-7 7 7-7 7"/>',
    lock: '<circle cx="12" cy="16" r="1"/><rect x="3" y="10" width="18" height="12" rx="2"/><path d="M7 10V7a5 5 0 0 1 10 0v3"/>',
    check: '<circle cx="12" cy="12" r="10"/><path d="m16 9-5.5 5.5L8 12"/>',
    alert: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3M12 9v4M12 17h.01"/>',
    split: '<path d="M16 3h5v5M8 3H3v5M12 22v-8.3a4 4 0 0 0-1.172-2.872L3 3m12 6 6-6"/>'
  };
  const icon = name => `<svg class="ss-icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">${paths[name]}</svg>`;

  // Schematic LCD. Both listings have the same model and title.
  const meter = `<svg class="ss-meter" viewBox="0 0 74 88" aria-hidden="true">
    <path d="M10 5H61Q70 5 70 14V75Q70 84 60 84H12Q4 84 4 75V14Q4 6 10 5" fill="#c6d1d5" stroke="#81939c"/>
    <rect x="3.5" y="2.5" width="64" height="79" rx="8" fill="#fafcfc" stroke="#899da6"/>
    <rect x="7" y="6" width="57" height="64" rx="5" fill="#233a44"/>
    <rect x="10" y="9" width="51" height="58" rx="2" fill="#e0eae0"/>
    <path d="M10 12q0-3 3-3h45q3 0 3 3v1H13v54h-3" fill="#b8c9bd"/>
    <path d="M14 42H57" stroke="#8da198"/>
    <path d="M16 36h11v3H16z" fill="#d19b51"/><path d="M28 36h15v3H28z" fill="#259779"/><path d="M44 36h12v3H44z" fill="#6299b5"/>
    <path d="m34 33 2 2 2-2" fill="#203739"/>
    <g fill="none" stroke="#1d3234" stroke-width="2.6" stroke-linecap="square" transform="translate(2 0) skewX(-3)">
      <path d="M19 15v6m0 2v1h8m2-9v7m0 4v5M35 15h9m-9 2v5h8m-9 9h9m2-7v5"/>
      <path d="M19 47h9m1 2v5m-1 1h-9m-1 2v5h10M35 47h9m1 2v5m-1 1h-8m9 2v4m-2 1h-9"/>
    </g>
    <g font-family="sans-serif" font-weight="bold" fill="#233b3b"><text x="48" y="30" font-size="10">%</text><text x="47" y="54" font-size="9">°C</text>
      <text x="36" y="78" text-anchor="middle" font-size="6.8">AcuRite</text></g>
    <path d="M13 74h6m-6 2h6m33-2h6m-6 2h6" stroke="#a0b1b9" stroke-linecap="round"/>
  </svg>`;

  // Each strip is the eight bits of the index in its 256-entry codebook.
  function token(level, value) {
    const bits = value.toString(2).padStart(8, '0');
    return `<span class="ss-code">${level}_${value}<span class="ss-bits" aria-hidden="true">${[...bits].map(bit =>
      `<i style="opacity:${bit === '1' ? 1 : .19}"></i>`).join('')}</span></span>`;
  }

  function wires(out) {
    // The same two lanes turn through 90 degrees in the narrow layout.
    return `<div class="ss-wires ${out ? 'ss-out' : ''}">${[false, true].map(vertical => {
      const point = (x, y) => vertical ? y + ' ' + x : x + ' ' + y;
      return `<svg aria-hidden="true" viewBox="0 0 ${point(100,200)}" preserveAspectRatio="none">${[-1,1].map(sign => {
        const far = 100 + sign * 50, near = 100 + sign * 6;
        const [a,b] = out ? [near,far] : [far,near];
        const d = `M${point(0,a)} C${point(48,a)} ${point(52,b)} ${point(100,b)}`;
        const merged = `M${point(0,a)} C${point(48,a)} ${point(52,100)} ${point(100,100)}`;
        return `<g class="ss-lane"><path d="${d}" data-merged="${merged}" data-split="${d}"/><path class="ss-pulse" pathLength="100" d="${d}"/></g>`;
      }).join('')}</svg>`;
    }).join('')}</div>`;
  }

  function render() {
    const replay = t('Replay assignment', '重播分配过程');
    root.innerHTML = `
      <div class="ss-bar">
        <div class="ss-actions">
          <div class="ss-modes" role="group" aria-label="${t('SID assignment','SID 分配')}">
            <button type="button" data-mode="old">${t('Old index','旧索引')}</button>
            <button type="button" data-mode="new">${t('Reassigned','重新分配')}</button>
          </div>
          <button type="button" class="ss-replay" aria-label="${replay}" title="${replay}">${icon('replay')}</button>
        </div>
        <div class="ss-stats">
          <span>${t('Distinct SIDs','唯一 SID')}</span>
          <b>3,675</b>${icon('arrow')}<b>3,686</b>
          <strong class="ss-count"></strong>
        </div>
      </div>
      <div class="ss-map" aria-hidden="true">
        <div class="ss-products">
          <div class="ss-label">${t('Same title','同名商品')}</div>
          ${items.map(({id}) => `<div class="ss-item ss-lane" title="${title}">
            ${meter}<div><b>#${id}</b><strong>AcuRite 00613</strong><small>${t('Humidity monitor','温湿度计')}</small></div>
          </div>`).join('')}
        </div>
        ${wires(false)}
        <div class="ss-prefix">
          <div class="ss-label">${icon('lock')}${t('Shared prefix','共享前缀')}</div>
          ${token('a',176)}<span class="ss-link"></span>${token('b',42)}
        </div>
        ${wires(true)}
        <div class="ss-results">
          <div class="ss-label"><span>${t('Token 3','末码')}</span><span>${t('Lookup','定位商品')}</span></div>
          ${items.map(({id,last}) => `<div class="ss-result ss-lane">
            ${token('c',last)}${icon('arrow')}<b>${icon('check')}#${id}</b>
          </div>`).join('')}
          <div class="ss-result ss-clash">${token('c',0)}${icon('arrow')}<b>${icon('alert')}${t('2 items','两件商品')}</b></div>
        </div>
      </div>
      <div class="ss-readout" role="status" aria-atomic="true"></div>
      <div class="ss-note">
        <p>${icon('lock')}<span><strong>${t('Keep the prefix.','保留前两码。')}</strong> ${t('Group products by their first two nearest-neighbor codes.','保留初始量化的 a、b，同一前缀的商品一起分配末码。')}</span></p>
        <p>${icon('split')}<span><strong>${t('One-to-one matching.','末码一对一。')}</strong> ${t('Within each prefix, assign distinct final codes to minimize total squared distance from residuals to code vectors. No fourth token.','同一前缀内，为每件商品分配不同的末码，使残差到对应码向量的平方距离之和最小，仍只用三码。')}</span></p>
      </div>`;
    show(assigned);
  }

  function show(next) {
    assigned = next;
    root.dataset.sid = next ? 'new' : 'old';
    root.querySelectorAll('.ss-out [data-split]').forEach(path =>
      path.setAttribute('d', next ? path.dataset.split : path.dataset.merged));
    root.querySelectorAll('[data-mode]').forEach(button =>
      button.setAttribute('aria-pressed', String(button.dataset.mode === root.dataset.sid)));
    const count = next ? t('0 collisions','0 冲突') : t('11 repeated assignments','11 个重复分配');
    $('.ss-count').innerHTML = icon(next ? 'check' : 'alert') + count;
    $('.ss-readout').textContent = title + '. ' + items.map(({id,last}) =>
      `#${id}: a_176 b_42 c_${next ? last : 0}`).join('. ') + '. ' + count;
  }

  function replay() {
    clearTimeout(timer);
    if (reduced.matches) return show(true);
    show(false);
    timer = setTimeout(() => show(true), 1150);
  }

  root.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    clearTimeout(timer);
    if (button.dataset.mode) show(button.dataset.mode === 'new');
    else replay();
  });
  window.addEventListener('project-language', render);
  render();

  const section = root.closest('section');
  if (section) {
    new MutationObserver(() => {
      if (section.hidden) clearTimeout(timer);
      else replay();
    }).observe(section, {attributes:true, attributeFilter:['hidden']});
  }
})();
