(() => {
  const root = document.getElementById('beam-story');
  if (!root) return;
  const icons = {
    // Lucide, bundled for offline use. License below.
    PanelTop: "<rect width=\"18\" height=\"18\" x=\"3\" y=\"3\" rx=\"2\"/><path d=\"M3 9h18\"/>",
    Rows2: "<rect width=\"18\" height=\"18\" x=\"3\" y=\"3\" rx=\"2\"/><path d=\"M3 12h18\"/>",
    RotateCcw: "<path d=\"M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8\"/><path d=\"M3 3v5h5\"/>",
    ArrowRight: "<path d=\"M5 12h14\"/><path d=\"m12 5 7 7-7 7\"/>",
    Ruler: "<path d=\"M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z\"/><path d=\"m14.5 12.5 2-2\"/><path d=\"m11.5 9.5 2-2\"/><path d=\"m8.5 6.5 2-2\"/><path d=\"m17.5 15.5 2-2\"/>",
    Hammer: "<path d=\"m15 12-9.373 9.373a1 1 0 0 1-3.001-3L12 9\"/><path d=\"m18 15 4-4\"/><path d=\"m21.5 11.5-1.914-1.914A2 2 0 0 1 19 8.172v-.344a2 2 0 0 0-.586-1.414l-1.657-1.657A6 6 0 0 0 12.516 3H9l1.243 1.243A6 6 0 0 1 12 8.485V10l2 2h1.172a2 2 0 0 1 1.414.586L18.5 14.5\"/>",
    HardHat: "<path d=\"M10 10V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v5\"/><path d=\"M14 6a6 6 0 0 1 6 6v3\"/><path d=\"M4 15v-3a6 6 0 0 1 6-6\"/><rect x=\"2\" y=\"15\" width=\"20\" height=\"4\" rx=\"1\"/>",
    Drill: "<path d=\"M10 18a1 1 0 0 1 1 1v2a1 1 0 0 1-1 1H5a3 3 0 0 1-3-3 1 1 0 0 1 1-1z\"/><path d=\"M13 10H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1l-.81 3.242a1 1 0 0 1-.97.758H8\"/><path d=\"M14 4h3a1 1 0 0 1 1 1v2a1 1 0 0 1-1 1h-3\"/><path d=\"M18 6h4\"/><path d=\"m5 10-2 8\"/><path d=\"m7 18 2-8\"/>",
    BatteryFull: "<path d=\"M10 10v4\"/><path d=\"M14 10v4\"/><path d=\"M22 14v-4\"/><path d=\"M6 10v4\"/><rect x=\"2\" y=\"6\" width=\"16\" height=\"12\" rx=\"2\"/>",
    Plug: "<path d=\"M12 22v-5\"/><path d=\"M15 8V2\"/><path d=\"M17 8a1 1 0 0 1 1 1v4a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V9a1 1 0 0 1 1-1z\"/><path d=\"M9 8V2\"/>",
    Wrench: "<path d=\"M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.106-3.105c.32-.322.863-.22.983.218a6 6 0 0 1-8.259 7.057l-7.91 7.91a1 1 0 0 1-2.999-3l7.91-7.91a6 6 0 0 1 7.057-8.259c.438.12.54.662.219.984z\"/>",
    Timer: "<line x1=\"10\" x2=\"14\" y1=\"2\" y2=\"2\"/><line x1=\"12\" x2=\"15\" y1=\"14\" y2=\"11\"/><circle cx=\"12\" cy=\"14\" r=\"8\"/>",
  };
  const t = (en, zh) => document.documentElement.lang.startsWith('zh') ? zh : en;
  const icon = (name, size = 17, x = 0, y = 0) =>
    `<svg aria-hidden="true" x="${x}" y="${y}" width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">${icons[name]}</svg>`;
  let dual = true;
  const model = 'Qwen2.5-0.5B';
  const full = 'var(--bs-blue)', recent = 'var(--accent)', ink = 'var(--ink)', gray = 'var(--muted)';
  const views = () => dual ? [full, recent] : [full];
  const label = (x,y,value,color=ink,size=14,weight=600,anchor='middle') =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" dy=".35em" fill="${color}" font-size="${size}" font-weight="${weight}">${value}</text>`;
  const dot = (x,y,r,color) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`;
  const path = (d,color,w=1.5,attrs='') => `<path d="${d}" fill="none" stroke="${color}" stroke-width="${w}" ${attrs}/>`;
  const group = (x,y,body) => `<g transform="translate(${x} ${y})">${body}</g>`;
  const pulse = (body,ms) => `<g class="bs-pulse" style="animation-delay:${ms}ms">${body}</g>`;
  function wire(d,color,delay) {
    return path(d,color,1.6,'opacity=".52"') +
      path(d,color,3.4,`pathLength="100" class="bs-wire" style="animation-delay:${delay}ms"`);
  }

  function history(i) {
    const color = i ? recent : full;
    const items = ['Ruler','Hammer','HardHat','Drill','BatteryFull'];
    const start = i ? 3 : 0;
    let s = label(start*31, -31, i ? t('Last two','最近两件') : t('Full input','完整输入'), color,14,660,'start');
    items.slice(start).forEach((name,j) => {
      const x = 31*(j+start);
      s += pulse(`<g color="${color}">${icon(name,23,x, -11.5)}</g>`, (j+start)*85+i*200);
    });
    if (dual && !i) s += path('M92 15v4h56v-4',recent);
    return s;
  }

  function network() {
    let edges = '', nodes = '';
    const layers = [4,7,9,7,4];
    layers.forEach((n,k) => {
      const x = 21*k;
      const rows = count => Array.from({length:count},(_,i) => (i-(count-1)/2)*12);
      rows(n).forEach(y => {
        const c = dual && y>0 ? recent : full;
        if (k) rows(layers[k-1]).forEach(prev => {
          if (Math.abs(prev-y)<31) edges += path(`M${x-21} ${prev}L${x} ${y}`,c,1,'opacity=".28"');
        });
        nodes += dot(x,y,4.6,'white') + dot(x,y,3.5,y===0 ? ink : c);
      });
    });
    return edges + pulse(nodes,620);
  }

  // Illustrative cumulative P(prefix | window), not token conditionals.
  function sid() {
    let s = '';
    const scores = [[40,20,8],[60,48,24]];
    ['a_12','b_07','c_31'].forEach((token,j) => {
      const x = j*68;
      s += pulse(label(x,dual ? 0 : 26,token,gray,14,540),920+j*370);
      views().forEach((c,i) => {
        const y = dual ? (i ? 38 : -38) : -12;
        if (j) s += wire(`M${x-45} ${y}h21`,c,740+j*370);
        s += pulse(label(x,y,scores[i][j]+'%',c,17,700),920+j*370);
      });
    });
    return s;
  }

  function merge() {
    return pulse(dot(0,0,31,dual?'var(--soft)':'#eff5ff') +
      path('M-32 -2A32 32 0 0 1 32 -2',full,2.4) +
      path('M-32 2A32 32 0 0 0 32 2',dual?recent:full,2.4) +
      label(0,0,dual?'16%':'8%',ink,22,740),2190);
  }
  // A small visible subset of the legal prefix tree.
  function beam() {
    const c = dual ? recent : full;
    let s = '';
    const curve = (x,y,u,v) => `M${x} ${y}C${x+23} ${y} ${u-23} ${v} ${u} ${v}`;
    for (let j=-2;j<=2;j++) {
      s += path(curve(0,0,45,j*20),'#bacbd1');
      for(let i=-1;i<=1;i++) {
        const y=j*20+i*6;
        s += path(curve(45,j*20,93,y),'#ccd8de',1.2)+dot(93,y,2,'#b6c8cf');
      }
      s += dot(45,j*20,3,'#99b2bd');
    }
    for (const dir of [-1,1]) {
      const d=curve(0,0,45,dir*20)+curve(45,dir*20,93,dir*26)+`M93 ${dir*26}h24`;
      const color = dir===-1 ? c : gray;
      s += wire(d,color,2440)+dot(45,dir*20,3.6,color)+dot(93,dir*26,3.6,color);
    }
    return s;
  }

  function products() {
    return [dual,!dual].map((charger,i) => {
      const c = i ? gray : dual ? recent : full;
      const name = charger ? t('Charger','充电器') : t('Wrench','扳手');
      const score = charger ? (dual?16:8) : (dual?10:12);
      return group(0,i?26:-26,pulse(`<g color="${c}">${icon(charger?'Plug':'Wrench',23,0,-11.5)}</g>`+
        label(30,0,name,c,14,650,'start')+label(139,0,score+'%',c,16,690,'end'),2880+i*100));
    }).join('');
  }

  function drawing(small) {
    const shared = t('Shared weights','共享权重');
    const same = t('Charger SID','充电器 · SID 前缀');
    const joint = t('Cumulative probability','累计路径概率');
    const formula = dual ? '(8% + 24%) ÷ 2' : '40% × 50% × 40%';
    const mean = dual ? t('Arithmetic mean','算术平均') : t('Path score','路径得分');
    const legal = t('Top 50 valid prefixes per level','每级保留 50 条合法前缀');
    const title = t('Top items','商品排序');
    const wires = views().map((c,i) => {
      const dy = dual ? (i ? 38 : -38) : -12;
      const start = dual ? (i ? 50 : -41) : 0;
      const port = dual ? (i ? 18 : -18) : -6;
      return group(0,0,group(0,start,history(i)) +
        wire(`M154 ${start}C183 ${start} 176 ${port} 207 ${port}`,c,420) +
        (small ? '' : wire(`M291 ${port}C324 ${port} 318 ${dy} 350 ${dy}`,c,780)));
    }).join('');
    const join = views().map((c,i) => {
      const dy = dual ? (i ? 38 : -38) : -12;
      return wire(`M158 ${dy}C192 ${dy} 185 0 214 0`,c,1780);
    }).join('');
    const inputs = wires + group(207,0,network());
    const scores = group(0,0,sid())+join+group(246,0,merge());
    const output = group(0,0,beam())+group(129,0,products());
    const svg = (w,h,s) => `<svg class="bs-plot" aria-hidden="true" viewBox="0 0 ${w} ${h}">${s}</svg>`;
    if (!small) {
      return svg(1000,208,
        group(3,110,inputs) + label(252,28,model) + label(252,189,shared,gray,13) +
        group(376,110,scores) + label(444,28,same) + label(444,189,joint,gray,13) +
        label(622,28,mean) + label(622,189,formula,gray,13) +
        wire('M654 110H694',dual?recent:full,2300) + group(694,110,output) +
        label(759,28,'Beam 50') + label(900,28,title) + label(830,189,legal,gray,13));
    }
    return svg(320,518,
      group(8,90,inputs) + label(257,15,model) + label(257,160,shared,gray) +
      path('M5 184H315M5 359H315','var(--line)',1) +
      label(93,207,joint) + label(257,207,mean) + group(25,270,scores) +
      label(93,337,same,gray,13) + label(246,337,formula,gray,13) +
      label(84,381,'Beam 50') + label(227,381,title) +
      group(24,445,output) + label(160,508,legal,gray,13));
  }

  function validation() {
    const data = [
      ['NDCG@10','0.12170','0.12360'],
      ['HR@10','0.15549','0.15865'],
      [t('Batch decode time · 4,532 requests','4,532 条请求 · 平均批量解码耗时'),'9.53 s','15.89 s']
    ];
    return `<div class="bs-results">
      <div class="bs-source"><strong>${t('Validation · D','验证集 · D')}</strong>
      <span>${t('Fixed weights · 3 seeds','同一份权重 · 三种子平均')}</span></div>
      ${data.map(([name,a,b])=>`<div class="bs-metric"><span>${name}</span>
        <div><b>${a}</b>${icon('ArrowRight',18)}<b>${b}</b></div></div>`).join('')}
    </div>`;
  }

  const section = root.closest('section');
  let small = root.clientWidth < 790;
  let visible = false;
  function replay() {
    const plot = root.querySelector('.bs-plot');
    plot.replaceWith(plot.cloneNode(true));
  }
  function render() {
    const focused = root.contains(document.activeElement) && document.activeElement.dataset.mode;
    const message = dual ?
      t('The drill and battery lift the charger above the wrench.','加入最近两件，充电器 的得分从 8% 升到 16%，高于扳手。') :
      t('With the full history alone, the wrench ranks first.','只看完整输入，扳手 的得分高于充电器。');
    const alt = dual ?
      t('Full input and its last two items share Qwen2.5-0.5B. For each SID prefix, average the two cumulative path probabilities. The charger scores (8% + 24%) / 2 = 16%, the wrench 10%.',
        '完整输入和最近两件共用 Qwen2.5-0.5B。对同一 SID 前缀的两条累计路径概率取算术平均。充电器为 (8% + 24%) ÷ 2 = 16%，扳手为 10%。') :
      t('Qwen2.5-0.5B reads the full input. The cumulative path probability is 8% for the charger and 12% for the wrench.',
        'Qwen2.5-0.5B 读取完整输入。充电器的累计路径概率为 8%，扳手为 12%。');
    const again = t('Replay decoding','重播解码');
    root.dataset.windows = dual ? '2' : '1';
    root.innerHTML = `<div class="bs-bar">
      <div class="bs-select" role="group" aria-label="${t('History windows','历史窗口')}">
        <button type="button" data-mode="1" aria-pressed="${!dual}">${icon('PanelTop')}${t('Single','单窗口')}</button>
        <button type="button" data-mode="2" aria-pressed="${dual}">${icon('Rows2')}${t('Dual','双窗口')}</button>
      </div>
      <div class="bs-example"><strong>${t('Illustration','原理示例')}</strong>${message}</div>
      <button type="button" data-mode="play" title="${again}" aria-label="${again}">${icon('RotateCcw',19)}</button>
      </div>
      <div class="bs-diagram" role="img" aria-label="${alt} ${t('One beam retains 50 legal prefixes at every level.','每级由同一个 Beam 保留 50 条合法前缀。')}">${drawing(small)}</div>
      ${validation()}`;
    if (focused) root.querySelector(`[data-mode="${focused}"]`)?.focus({preventScroll:true});
  }

  root.addEventListener('click',e => {
    const mode = e.target.closest('button')?.dataset.mode;
    if (!mode) return;
    if (mode === 'play' || mode === root.dataset.windows) return replay();
    dual = mode === '2';
    render();
  });
  window.addEventListener('project-language',render);
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width;
    if (width && small !== (width < 790)) {
      small = width < 790;
      root.querySelector('.bs-diagram').innerHTML = drawing(small);
    }
  }).observe(root);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) replay();
  }, {threshold:0.2}).observe(root);
  if (section) new MutationObserver(() => {
    if (!section.hidden && visible) replay();
  }).observe(section,{attributeFilter:['hidden']});
  render();
})();

/*
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

The following Lucide icons are derived from the Feather project:

airplay, alert-circle, alert-octagon, alert-triangle, aperture, arrow-down-circle, arrow-down-left, arrow-down-right, arrow-down, arrow-left-circle, arrow-left, arrow-right-circle, arrow-right, arrow-up-circle, arrow-up-left, arrow-up-right, arrow-up, at-sign, calendar, cast, check, chevron-down, chevron-left, chevron-right, chevron-up, chevrons-down, chevrons-left, chevrons-right, chevrons-up, circle, clipboard, clock, code, columns, command, compass, corner-down-left, corner-down-right, corner-left-down, corner-left-up, corner-right-down, corner-right-up, corner-up-left, corner-up-right, crosshair, database, divide-circle, divide-square, dollar-sign, download, external-link, feather, frown, hash, headphones, help-circle, info, italic, key, layout, life-buoy, link-2, link, loader, lock, log-in, log-out, maximize, meh, minimize, minimize-2, minus-circle, minus-square, minus, monitor, moon, more-horizontal, more-vertical, move, music, navigation-2, navigation, octagon, pause-circle, percent, plus-circle, plus-square, plus, power, radio, rss, search, server, share, shopping-bag, sidebar, smartphone, smile, square, table-2, tablet, target, terminal, trash-2, trash, triangle, tv, type, upload, x-circle, x-octagon, x-square, x, zoom-in, zoom-out

The MIT License (MIT) (for the icons listed above)

Copyright (c) 2013-present Cole Bemis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
