import html
import json
from datetime import datetime
from typing import Any, Dict, Tuple

from src.config import GEMINI_API_KEY, ProjectConfig, save_latest_and_benchmark_text
from src.gemini_core import GeminiTranslatorCore


_BENCHMARK_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>Benchmark Report — __PROJ_TITLE__</title>
  <style>
    :root {
      --bg: #080c14;
      --surface: #0f1623;
      --surface-alt: #161f30;
      --row-hover: #1c273d;
      --border: #232f46;
      --text: #e2e8f0;
      --text-muted: #8b9bb4;
      --primary: #38bdf8;
      --th-bg: #111927;
      --diff-mac-bg: rgba(239, 68, 68, 0.24);
      --diff-mac-fg: #fca5a5;
      --search-hl: #854d0e;
    }
    body.light {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --row-hover: #eff6ff;
      --border: #cbd5e1;
      --text: #0f172a;
      --text-muted: #475569;
      --primary: #2563eb;
      --th-bg: #e2e8f0;
      --diff-mac-bg: #fee2e2;
      --diff-mac-fg: #991b1b;
      --search-hl: #fef08a;
    }
    * { box-sizing: border-box; }
    body {
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      margin: 0;
      padding: 12px 16px 32px 16px;
      background: var(--bg);
      color: var(--text);
      font-size: 12px;
    }
    .top-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }
    .top-bar h2 { margin: 0; font-size: 15px; font-weight: 700; color: #f8fafc; }
    body.light .top-bar h2 { color: #0f172a; }
    .sub { font-size: 12px; color: var(--text-muted); margin-left: 6px; }

    .btn {
      padding: 5px 10px;
      border-radius: 5px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      cursor: pointer;
      font-size: 12px;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .btn:hover { border-color: var(--primary); color: var(--primary); }
    .btn.active { background: rgba(56, 189, 248, 0.16); color: var(--primary); border-color: var(--primary); }
    .btn:disabled { opacity: 0.4; cursor: not-allowed; }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(140px, 1fr)) 2.5fr;
      gap: 8px;
      margin-bottom: 10px;
    }
    @media (max-width: 1150px) {
      .summary-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 11px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    .card .lbl { font-size: 10.5px; color: var(--text-muted); font-weight: 600; text-transform: uppercase; }
    .card .val { font-size: 16px; font-weight: 700; color: var(--primary); margin-top: 2px; }
    .card .hint { font-size: 11px; color: var(--text-muted); }

    .dist-bar {
      display: flex;
      height: 8px;
      border-radius: 4px;
      overflow: hidden;
      background: var(--bg);
      margin: 5px 0;
    }
    .dist-seg { height: 100%; cursor: pointer; }
    .dist-seg:hover { opacity: 0.8; }
    .dist-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 4px 10px;
      font-size: 11px;
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      cursor: pointer;
    }
    .legend-item:hover { color: var(--primary); }
    .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

    .controls {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px 6px 0 0;
      padding: 8px 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 0;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 30;
    }
    input, select {
      padding: 4px 8px;
      border: 1px solid var(--border);
      border-radius: 4px;
      background: var(--bg);
      color: var(--text);
      font-size: 12px;
      height: 28px;
    }
    input:focus, select:focus { outline: none; border-color: var(--primary); }

    .table-wrap {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: none;
      border-radius: 0 0 6px 6px;
      overflow: visible;
    }
    table {
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 14px;
      line-height: 1.48;
    }
    th, td {
      border-bottom: 1px solid var(--border);
      border-right: 1px solid var(--border);
      padding: 9px 12px;
      text-align: left;
      vertical-align: top;
      word-break: break-word;
    }
    th:last-child, td:last-child { border-right: none; }
    th {
      background: var(--th-bg);
      position: sticky;
      top: var(--sticky-th-top, 44px);
      z-index: 20;
      font-weight: 700;
      font-size: 11px;
      text-transform: uppercase;
      color: var(--text-muted);
      padding: 9px 12px;
      border-top: 1px solid var(--border);
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.4);
    }
    tbody tr:nth-child(even) td { background: rgba(255, 255, 255, 0.015); }
    tbody tr:hover td { background: var(--row-hover); }

    .txt-box {
      white-space: pre-wrap;
      position: relative;
      padding-right: 22px;
      margin: 0;
    }
    .sim-pill {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-size: 11px;
      line-height: 1.35;
      text-align: center;
      min-width: 50px;
    }
    .s-100 { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
    .s-90  { background: rgba(56, 189, 248, 0.18); color: #38bdf8; }
    .s-75  { background: rgba(234, 179, 8, 0.18); color: #facc15; }
    .s-50  { background: rgba(249, 115, 22, 0.18); color: #fb923c; }
    .s-low { background: rgba(239, 68, 68, 0.20); color: #f87171; }
    body.light .s-100 { background: #dcfce7; color: #166534; }
    body.light .s-90  { background: #dbeafe; color: #1e40af; }
    body.light .s-75  { background: #fef3c7; color: #92400e; }
    body.light .s-50  { background: #ffedd5; color: #9a3412; }
    body.light .s-low { background: #fee2e2; color: #991b1b; }

    .cat-tag {
      font-size: 10.5px;
      font-weight: 600;
      padding: 2px 6px;
      line-height: 1.35;
      display: inline-block;
      border-radius: 4px;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
    }
    .diff-del {
      background: var(--diff-mac-bg);
      color: var(--diff-mac-fg);
      padding: 1px 4px;
      border-radius: 3px;
    }
    mark.q-hl {
      background: var(--search-hl);
      color: inherit;
      padding: 0 2px;
      border-radius: 2px;
    }
    .copy-btn {
      position: absolute;
      top: 0;
      right: 0;
      opacity: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      border-radius: 3px;
      padding: 1px 4px;
      font-size: 10px;
      line-height: 1.2;
      cursor: pointer;
    }
    tr:hover .copy-btn { opacity: 1; }
    .copy-btn:hover { color: var(--primary); border-color: var(--primary); }

    .pager {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 12px;
      font-size: 12px;
      color: var(--text-muted);
    }
    .toast {
      position: fixed;
      bottom: 16px;
      right: 16px;
      background: #0284c7;
      color: #fff;
      padding: 6px 12px;
      border-radius: 5px;
      font-size: 12px;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.2s;
      z-index: 99;
    }
    .toast.show { opacity: 1; }
  </style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h2 style="display:inline;">📊 Benchmark — __PROJ_TITLE__</h2>
      <span class="sub">(__FILE_TITLE__)</span>
    </div>
    <div style="display:flex; gap:6px;">
      <button id="toggleDiff" class="btn active">🖍️ Highlight lệch AI: BẬT</button>
      <button id="toggleTheme" class="btn">☀️ Nền sáng</button>
    </div>
  </div>

  <div class="summary-grid">
    <div class="card">
      <div class="lbl">Hợp lệ</div>
      <div class="val">__PAIRED_COUNT__/__TOTAL_ROWS__</div>
      <div class="hint">Bỏ qua __SKIPPED_ROWS__ dòng trống</div>
    </div>
    <div class="card">
      <div class="lbl">Khớp 100%</div>
      <div class="val" style="color:#4ade80;">__EXACT_RATE__%</div>
      <div class="hint">__EXACT_COUNT__ dòng chuẩn xác</div>
    </div>
    <div class="card">
      <div class="lbl">Tương đồng TB</div>
      <div class="val">__AVG_SIM__%</div>
      <div class="hint">RapidFuzz Ratio</div>
    </div>
    <div class="card">
      <div class="lbl">UI / Lore TB</div>
      <div class="val">__UI_AVG_SIM__% / __LORE_AVG_SIM__%</div>
      <div class="hint">UI: __UI_COUNT__ | Lore: __LORE_COUNT__</div>
    </div>
    <div class="card">
      <div class="lbl">Phân bổ mức khớp (Bấm để lọc)</div>
      <div class="dist-bar" id="distBar"></div>
      <div class="dist-legend" id="distLegend"></div>
    </div>
  </div>

  <div class="controls" id="controlsBar">
    <input id="q" placeholder="🔍 Tìm từ khóa (Anh / Việt / Máy / ID)..." style="width:230px;" />
    <select id="cat">
      <option value="all">📂 Tất cả (UI + Lore)</option>
      <option value="UI">🏷️ Chỉ UI (&lt;5 từ)</option>
      <option value="Lore">📜 Chỉ Lore (&ge;5 từ)</option>
    </select>
    <select id="tier">
      <option value="diff">⚡ Khác nhau (&lt;100%)</option>
      <option value="all">📋 Tất cả (0% - 100%)</option>
      <option value="100">🟢 Khớp 100%</option>
      <option value="90">🔵 Cực khớp (90–99.9%)</option>
      <option value="75">🟡 Khớp nhiều (75–89.9%)</option>
      <option value="50">🟠 Khớp TB (50–74.9%)</option>
      <option value="low">🔴 Khớp ít (&lt;50%)</option>
    </select>
    <select id="sortBy">
      <option value="id_asc" selected>🔢 Sort: ID Gốc (Tăng dần)</option>
      <option value="id_desc">🔢 Sort: ID Gốc (Giảm dần)</option>
      <option value="sim_asc">⬆️ Sort: Khớp Thấp → Cao</option>
      <option value="sim_desc">⬇️ Sort: Khớp Cao → Thấp</option>
      <option value="len_desc">📏 Sort: Dài → Ngắn</option>
    </select>
    <select id="pageSizeSel" title="Số dòng hiển thị mỗi trang">
      <option value="300" selected>300 dòng / trang</option>
      <option value="100">100 dòng / trang</option>
      <option value="600">600 dòng / trang</option>
      <option value="999999">Hiển thị tất cả</option>
    </select>
    <span id="cnt" style="margin-left:auto; font-weight:600; font-size:12px; color:var(--primary);"></span>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th style="width:60px;">ID</th>
          <th style="width:56px;">Loại</th>
          <th style="width:72px;">Khớp</th>
          <th style="width:28%;">Tiếng Anh (Gốc)</th>
          <th style="width:31%;">Tiếng Việt (Dịch tay — Chuẩn)</th>
          <th style="width:31%;">Dịch Máy (AI) <span style="font-weight:400; text-transform:none;">(Đỏ: từ lệch)</span></th>
        </tr>
      </thead>
      <tbody id="tb"></tbody>
    </table>
  </div>

  <div class="pager">
    <div id="pageInfo"></div>
    <div style="display:flex; gap:6px; align-items:center;">
      <button id="prevPage" class="btn">◀ Trang trước</button>
      <button id="nextPage" class="btn">Trang sau ▶</button>
    </div>
  </div>

  <div id="toast" class="toast">Đã sao chép!</div>

  <script>
    const ROWS = __ALL_ROWS_JSON__;
    let showDiff = true;
    let currentPage = 1;

    function syncStickyHeaderOffset() {
      const bar = document.getElementById('controlsBar');
      if (bar) {
        document.documentElement.style.setProperty('--sticky-th-top', bar.offsetHeight + 'px');
      }
    }
    window.addEventListener('resize', syncStickyHeaderOffset);

    const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    const cleanText = s => String(s ?? '').trim();

    function showToast(msg) {
      const t = document.getElementById('toast');
      t.textContent = msg;
      t.classList.add('show');
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => t.classList.remove('show'), 1400);
    }

    function copyText(e, txt, label) {
      e.stopPropagation();
      navigator.clipboard.writeText(txt).then(() => showToast(`Đã copy ${label}`));
    }

    function highlightSearch(escapedHtml, q) {
      if (!q) return escapedHtml;
      const safeQ = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const re = new RegExp(`(${safeQ})`, 'gi');
      return escapedHtml.replace(/(<[^>]+>)|([^<]+)/g, (m, tag, text) => {
        if (tag) return tag;
        return text.replace(re, '<mark class="q-hl">$1</mark>');
      });
    }

    function computeMachineDiff(humanStr, machineStr) {
      const hTokens = String(humanStr ?? '').split(/(\s+)/);
      const mTokens = String(machineStr ?? '').split(/(\s+)/);

      const hWords = [];
      hTokens.forEach(t => { if (t.trim()) hWords.push(t); });

      const mWords = [], mMap = [];
      mTokens.forEach((t, i) => { if (t.trim()) { mWords.push(t); mMap.push(i); } });

      if (hWords.length > 180 || mWords.length > 180) {
        return esc(machineStr);
      }

      const n = hWords.length, m = mWords.length;
      const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
      for (let i = n - 1; i >= 0; i--) {
        const hw = hWords[i].toLowerCase();
        for (let j = m - 1; j >= 0; j--) {
          if (hw === mWords[j].toLowerCase()) dp[i][j] = 1 + dp[i + 1][j + 1];
          else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
        }
      }

      const mMatched = new Set();
      let i = 0, j = 0;
      while (i < n && j < m) {
        if (hWords[i].toLowerCase() === mWords[j].toLowerCase()) {
          mMatched.add(mMap[j]); i++; j++;
        } else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
        else j++;
      }

      return mTokens.map((tok, idx) => !tok.trim() ? esc(tok) : (mMatched.has(idx) ? esc(tok) : `<span class="diff-del">${esc(tok)}</span>`)).join('');
    }

    function getSimClass(s) {
      if (s >= 100) return 's-100';
      if (s >= 90) return 's-90';
      if (s >= 75) return 's-75';
      if (s >= 50) return 's-50';
      return 's-low';
    }

    function buildDistribution() {
      const total = ROWS.length || 1;
      const buckets = [
        { key: '100', label: '100%', color: '#22c55e', count: ROWS.filter(r => r.is_exact).length },
        { key: '90',  label: '90-99.9%', color: '#38bdf8', count: ROWS.filter(r => !r.is_exact && r.similarity >= 90).length },
        { key: '75',  label: '75-89.9%', color: '#eab308', count: ROWS.filter(r => r.similarity >= 75 && r.similarity < 90).length },
        { key: '50',  label: '50-74.9%', color: '#f97316', count: ROWS.filter(r => r.similarity >= 50 && r.similarity < 75).length },
        { key: 'low', label: '<50%', color: '#ef4444', count: ROWS.filter(r => r.similarity < 50).length },
      ];

      document.getElementById('distBar').innerHTML = buckets.map(b => {
        const pct = (b.count / total * 100).toFixed(2);
        return `<div class="dist-seg" style="width:${pct}%; background:${b.color};" title="${b.label}: ${b.count} dòng (${pct}%)" onclick="selectTier('${b.key}')"></div>`;
      }).join('');

      document.getElementById('distLegend').innerHTML = buckets.map(b => {
        const pct = (b.count / total * 100).toFixed(1);
        return `<div class="legend-item" onclick="selectTier('${b.key}')">
          <span class="dot" style="background:${b.color};"></span>
          <span>${b.label}: <strong>${b.count}</strong> (${pct}%)</span>
        </div>`;
      }).join('');
    }

    window.selectTier = function(tierVal) {
      document.getElementById('tier').value = tierVal;
      currentPage = 1;
      render();
    };

    function render() {
      const q = document.getElementById('q').value.trim();
      const qLow = q.toLowerCase();
      const cat = document.getElementById('cat').value;
      const tier = document.getElementById('tier').value;
      const sortBy = document.getElementById('sortBy').value;
      const pageSize = parseInt(document.getElementById('pageSizeSel').value, 10) || 300;

      let filtered = ROWS.filter(r => {
        if (cat !== 'all' && r.category !== cat) return false;
        if (tier === 'diff' && r.is_exact) return false;
        if (tier === '100' && !r.is_exact) return false;
        if (tier === '90' && (r.is_exact || r.similarity < 90)) return false;
        if (tier === '75' && (r.similarity < 75 || r.similarity >= 90)) return false;
        if (tier === '50' && (r.similarity < 50 || r.similarity >= 75)) return false;
        if (tier === 'low' && r.similarity >= 50) return false;
        if (qLow) {
          const hay = `${r.id} ${r.source} ${r.human} ${r.machine}`.toLowerCase();
          if (!hay.includes(qLow)) return false;
        }
        return true;
      });

      filtered.sort((a, b) => {
        if (sortBy === 'id_asc' || sortBy === 'id_desc') {
          const na = Number(a.id), nb = Number(b.id);
          const cmp = (!Number.isNaN(na) && !Number.isNaN(nb)) ? (na - nb) : String(a.id).localeCompare(String(b.id));
          return sortBy === 'id_asc' ? cmp : -cmp;
        }
        if (sortBy === 'sim_asc') return a.similarity - b.similarity;
        if (sortBy === 'sim_desc') return b.similarity - a.similarity;
        if (sortBy === 'len_desc') return String(b.source).length - String(a.source).length;
        return 0;
      });

      const totalFiltered = filtered.length;
      const totalPages = Math.max(1, Math.ceil(totalFiltered / pageSize));
      if (currentPage > totalPages) currentPage = totalPages;
      const startIdx = (currentPage - 1) * pageSize;
      const pageRows = filtered.slice(startIdx, startIdx + pageSize);

      document.getElementById('cnt').textContent = `Hiển thị ${totalFiltered} / ${ROWS.length} dòng`;
      document.getElementById('pageInfo').textContent = `Trang ${currentPage} / ${totalPages} (Dòng ${totalFiltered ? startIdx + 1 : 0} – ${Math.min(startIdx + pageSize, totalFiltered)})`;
      document.getElementById('prevPage').disabled = currentPage <= 1;
      document.getElementById('nextPage').disabled = currentPage >= totalPages;

      document.getElementById('tb').innerHTML = pageRows.map(r => {
        const srcClean = cleanText(r.source);
        const humClean = cleanText(r.human);
        const macClean = cleanText(r.machine);

        let srcHtml = esc(srcClean);
        let humHtml = esc(humClean);
        let macHtml = (showDiff && !r.is_exact) ? computeMachineDiff(humClean, macClean) : esc(macClean);

        if (q) {
          srcHtml = highlightSearch(srcHtml, q);
          humHtml = highlightSearch(humHtml, q);
          macHtml = highlightSearch(macHtml, q);
        }

        const rowJson = esc(JSON.stringify({ id: r.id, en: r.source, human: r.human, machine: r.machine }));

        return `
          <tr>
            <td><strong>${esc(r.id)}</strong></td>
            <td><span class="cat-tag">${esc(r.category)}</span></td>
            <td><span class="sim-pill ${getSimClass(r.similarity)}">${r.similarity}%</span></td>
            <td>
              <div class="txt-box">${srcHtml}<button class="copy-btn" title="Copy JSON" onclick="copyText(event, this.dataset.payload, 'ID ${esc(r.id)}')" data-payload="${rowJson}">📋</button></div>
            </td>
            <td>
              <div class="txt-box">${humHtml}<button class="copy-btn" title="Copy Dịch tay" onclick="copyText(event, this.dataset.txt, 'Dịch tay')" data-txt="${esc(r.human)}">📋</button></div>
            </td>
            <td>
              <div class="txt-box">${macHtml}<button class="copy-btn" title="Copy Dịch máy" onclick="copyText(event, this.dataset.txt, 'Dịch máy')" data-txt="${esc(r.machine)}">📋</button></div>
            </td>
          </tr>
        `;
      }).join('');

      syncStickyHeaderOffset();
    }

    ['q', 'cat', 'tier', 'sortBy', 'pageSizeSel'].forEach(id => {
      document.getElementById(id).addEventListener('input', () => {
        currentPage = 1;
        render();
      });
    });

    document.getElementById('prevPage').addEventListener('click', () => {
      if (currentPage > 1) { currentPage--; render(); window.scrollTo(0, 0); }
    });
    document.getElementById('nextPage').addEventListener('click', () => {
      currentPage++; render(); window.scrollTo(0, 0);
    });

    document.getElementById('toggleDiff').addEventListener('click', function() {
      showDiff = !showDiff;
      this.classList.toggle('active', showDiff);
      this.textContent = showDiff ? '🖍️ Highlight lệch AI: BẬT' : '🖍️ Highlight lệch AI: TẮT';
      render();
    });

    document.getElementById('toggleTheme').addEventListener('click', function() {
      const isLight = document.body.classList.toggle('light');
      this.textContent = isLight ? '🌙 Nền tối' : '☀️ Nền sáng';
    });

    buildDistribution();
    render();
    syncStickyHeaderOffset();
  </script>
</body>
</html>"""


def render_benchmark_html(proj: ProjectConfig, bench_result: Dict[str, Any]) -> str:
    """Sinh mã HTML báo cáo đối chiếu tương tác từ kết quả của run_benchmark_pipeline(include_all_rows=True)."""
    all_rows_json = json.dumps(bench_result.get("all_rows", []), ensure_ascii=False).replace("</", "<\\/")
    paired_count = int(bench_result.get("paired_count", 0))
    total_rows = int(bench_result.get("total_rows", 0))
    ui_stats = bench_result.get("ui_stats", {})
    lore_stats = bench_result.get("lore_stats", {})

    replacements = {
        "__PROJ_TITLE__": html.escape(proj.project_name),
        "__FILE_TITLE__": html.escape(str(bench_result.get("analyzed_file", ""))),
        "__PAIRED_COUNT__": str(paired_count),
        "__TOTAL_ROWS__": str(total_rows),
        "__SKIPPED_ROWS__": str(max(0, total_rows - paired_count)),
        "__EXACT_RATE__": str(bench_result.get("exact_rate", 0.0)),
        "__EXACT_COUNT__": str(bench_result.get("exact_count", 0)),
        "__AVG_SIM__": str(bench_result.get("avg_sim", 0.0)),
        "__UI_AVG_SIM__": str(ui_stats.get("avg_sim", 0.0)),
        "__LORE_AVG_SIM__": str(lore_stats.get("avg_sim", 0.0)),
        "__UI_COUNT__": str(ui_stats.get("count", 0)),
        "__LORE_COUNT__": str(lore_stats.get("count", 0)),
        "__ALL_ROWS_JSON__": all_rows_json,
    }
    output = _BENCHMARK_HTML_TEMPLATE
    for key, val in replacements.items():
        output = output.replace(key, val)
    return output


def export_benchmark_html(proj: ProjectConfig, bench_result: Dict[str, Any]) -> Tuple[str, str]:
    """Xuất và xoay vòng file báo cáo HTML vào latest/ và benchmarks/."""
    content = render_benchmark_html(proj, bench_result)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return save_latest_and_benchmark_text(
        content=content,
        proj=proj,
        prefix="BENCHMARK_REPORT",
        ext="html",
        timestamp=ts,
    )


def run_feedback_patch(
    proj: ProjectConfig,
    bench_result: Dict[str, Any],
    auto_apply: bool = False,
    api_key: str = GEMINI_API_KEY,
    core: GeminiTranslatorCore = None,
) -> Dict[str, Any]:
    """Phân tích Top các dòng lệch nhất bằng Gemini để sinh bản vá glossary & rules đề xuất."""
    worst_cases = bench_result.get("worst_cases") or []
    if bench_result.get("status") != "ok" or not worst_cases:
        return {"status": "empty", "message": "Không có dòng lệch để phân tích."}
    if not api_key and core is None:
        return {"status": "skipped", "message": "Thiếu GEMINI_API_KEY trong .env, bỏ qua bước tự học từ lỗi."}

    with open(proj.glossary_path, "r", encoding="utf-8") as f:
        current_glossary = json.load(f)

    mismatches = [
        {"en": r["source"], "human": r["human"], "machine": r["machine"]}
        for r in worst_cases
        if not r.get("is_exact")
    ]
    if not mismatches:
        return {"status": "clean", "message": "Không có dòng lệch nào cần phân tích!"}

    active_core = core or GeminiTranslatorCore(api_key=api_key)
    prompt = (
        "Phân tích các cặp câu dịch máy bị lệch so với bản dịch tay bên dưới. "
        "Trả về JSON object gồm 3 khóa: "
        "'summary' (string ngắn gọn chẩn đoán lỗi chính), "
        "'new_glossary_terms' (object {EN: VI} cho các thuật ngữ mới chưa có trong existing_glossary), "
        "'new_rules_to_append' (array string các quy tắc hành động ngắn gọn giúp dịch máy khớp bản dịch tay hơn)."
    )
    payload = {"existing_glossary": current_glossary, "mismatches": mismatches}
    parsed = active_core.generate_json(
        contents=json.dumps(payload, ensure_ascii=False),
        system_instruction=prompt,
        temperature=0.1,
    )
    summary = str(parsed.get("summary", "")).strip()
    new_terms = parsed.get("new_glossary_terms", {}) or {}
    new_rules = parsed.get("new_rules_to_append", []) or []

    patch_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    patch_json_str = json.dumps({
        "project": proj.project_name,
        "analyzed_file": bench_result.get("analyzed_file", ""),
        "root_cause_summary": summary,
        "new_glossary_terms": new_terms,
        "new_rules_to_append": new_rules,
    }, ensure_ascii=False, indent=2)

    latest_patch_path, bench_patch_path = save_latest_and_benchmark_text(
        content=patch_json_str,
        proj=proj,
        prefix="BENCHMARK_LEARNED_PATCH",
        ext="json",
        timestamp=patch_ts,
    )

    applied = False
    if auto_apply and (new_terms or new_rules):
        current_glossary.update(new_terms)
        with open(proj.glossary_path, "w", encoding="utf-8") as f:
            json.dump(current_glossary, f, ensure_ascii=False, indent=2)
        with open(proj.rules_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n## Quy tắc rút ra từ Benchmark ({patch_ts})\n")
            for r in new_rules:
                f.write(f"- {r}\n")
        applied = True

    return {
        "status": "ok",
        "summary": summary,
        "new_terms": new_terms,
        "new_rules": new_rules,
        "latest_patch_path": latest_patch_path,
        "bench_patch_path": bench_patch_path,
        "applied": applied,
    }
