"use strict";

const node = (id) => document.getElementById(id);
const pct = (x) => (100 * x).toFixed(3) + "%";
const ir = (x) => x.toFixed(2);
const esc = (text) => String(text).replace(/[&<>"']/g, (m) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[m]));
const block = (title, value, foot, blocked = false) =>
  '<div class="stat' + (blocked ? " blocked" : "") + '"><span>' + esc(title) +
  "</span><strong>" + esc(value) + "</strong><small>" + esc(foot) + "</small></div>";
const table = (columns, rows) => '<div class="table-scroll"><table><thead><tr>' +
  columns.map((value) => '<th scope="col">' + esc(value) + "</th>").join("") +
  "</tr></thead><tbody>" + rows.join("") + "</tbody></table></div>";
const row = (name, values) => '<tr><th scope="row">' + esc(name) + "</th>" +
  values.map((value) => '<td class="mono">' + value + "</td>").join("") + "</tr>";

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
function selectTab(index, focus) {
  tabs.forEach((tab, i) => {
    tab.setAttribute("aria-selected", i === index ? "true" : "false");
    tab.tabIndex = i === index ? 0 : -1;
    node(tab.getAttribute("aria-controls")).hidden = i !== index;
  });
  if (focus) tabs[index].focus();
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(index, false));
  tab.addEventListener("keydown", (event) => {
    const offsets = {ArrowLeft: -1, ArrowRight: 1};
    if (!Object.hasOwn(offsets, event.key) && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
      (index + offsets[event.key] + tabs.length) % tabs.length;
    selectTab(next, true);
  });
});

function render(data) {
  const archive = data.readiness.indices;
  const csi = data.replication.find((r) => r.code === "000852");
  const weekly = data.enhancement.find((r) => r.id === "xgb_top_bottom" && r.cost_bp === 10 &&
    r.start.startsWith("2022") && r.end.startsWith("2024"));
  const ready = archive.reduce((n, r) => n + r.eligible, 0);
  const scheduled = archive.reduce((n, r) => n + r.scheduled, 0);
  node("headline").innerHTML = block("中证1000 · 年化跟踪误差", pct(csi.te), csi.start + " 起的核验窗口") +
    block("周频 · 历史主动 Sharpe", ir(weekly.ir), "同调仓日对照 · 2022–2024 · 10 bp") +
    block("正式回放 · 已通过窗口", ready + " / " + scheduled, ready === scheduled ? "证据已齐" : "归档准入受阻", ready < scheduled);

  function showReplication() {
    const horizon = node("window").value;
    node("replication").innerHTML = table(["指数", "核验区间", "年化误差", "滚动最高", "以 0.5% 为验收线"],
      data.replication.map((r) => row(r.name, [
        esc(r.start) + " — " + esc(r.end), pct(r.te), pct(r.rolling[horizon]),
        '<div class="track" aria-label="' + pct(r.rolling[horizon]) + '"><span style="width:' +
          Math.min(100, 100 * r.rolling[horizon] / .005) + '%"></span></div>'
      ])));
  }

  function showEnhancement() {
    const fee = Number(node("fee").value);
    const [start, end] = node("period").value.split("-");
    const items = data.enhancement.filter((r) => r.cost_bp === fee &&
      r.start.startsWith(start) && r.end.startsWith(end));
    const lo = Math.min(-1, ...items.map((r) => r.ir_ci_lower));
    const hi = Math.max(2, ...items.map((r) => r.ir_ci_upper));
    const position = (x) => 100 * (x - lo) / (hi - lo);
    const chart = '<div class="chart" aria-hidden="true">' + items.map((r) =>
      '<div class="point-row"><span>' + esc(r.name) + '</span><div class="interval">' +
      '<i class="zero" style="left:' + position(0) + '%"></i>' +
      '<i class="whisker" style="left:' + position(r.ir_ci_lower) + '%;width:' +
      (position(r.ir_ci_upper) - position(r.ir_ci_lower)) + '%"></i>' +
      '<i class="point' + (r.ir < 0 ? " negative" : "") + '" style="left:' + position(r.ir) + '%"></i>' +
      '</div><span class="mono">' + ir(r.ir) + '</span></div>').join("") + "</div>";
    node("enhancement").innerHTML = chart + table(["策略", "主动 Sharpe", "95% 区间", "年化净超额", "跟踪误差"],
      items.map((r) => row(r.name, [ir(r.ir), ir(r.ir_ci_lower) + " 至 " + ir(r.ir_ci_upper),
        pct(r.geometric_excess_annual), pct(r.te_annual)])));
  }

  const selector = node("audit-index");
  archive.forEach((r) => selector.add(new Option(r.name, r.code)));
  selector.value = "000852";
  const evidence = [
    ["权重快照完整", "weights_complete"], ["下单前权重可用", "published_pre_order"],
    ["生效名单核实", "membership_verified"], ["估值核实", "valuation_verified"]
  ];
  function showReadiness() {
    const r = archive.find((i) => i.code === selector.value);
    const verdict = r.status === "ready" ? "证据齐全" : "待补证据";
    node("readiness").innerHTML = '<div class="audit-grid">' +
      evidence.map(([label, key]) => block(label, r[key] + " / " + r.scheduled,
        r[key] === r.scheduled ? "证据齐全" : verdict, r[key] < r.scheduled)).join("") +
      '</div><p class="note">' + esc(r.first_execution) + " 至 " + esc(r.last_execution) +
      "，共 " + r.eligible + " 个调仓窗口满足全部归档条件。该统计基于权重、名单与行情验收台账。</p>";
  }
  function showUncertainty() {
    const window = node("evidence-window").value;
    const fee = Number(node("evidence-fee").value);
    const rows = data.uncertainty.filter((r) => r.window === window && r.fee_bp === fee);
    const first = rows[0];
    node("uncertainty").innerHTML = block("置零最强 5 日 · 年化净超额",
      pct(first.annual_excess_neutralize_top5), "原值 " + pct(first.annual_geometric_excess) +
      " · " + first.sessions + " 个交易日", first.annual_excess_neutralize_top5 < 0) +
      table(["抽样块长度", "主动 Sharpe", "95% 区间"],
        rows.map((r) => row(r.block_sessions + " 日", [ir(r.active_sharpe), ir(r.ir_low) + " 至 " + ir(r.ir_high)])));
  }
  node("timing").innerHTML = data.timing.map((r) => block("使用前 " + r.lag_sessions + " 个交易日的分数",
    r.weeks_with_all_rows_prior + " / " + r.weeks, "全部归档行的可用日期早于下单日",
    r.weeks_with_all_rows_prior < r.weeks)).join("");
  node("window").addEventListener("change", showReplication);
  node("fee").addEventListener("change", showEnhancement);
  node("period").addEventListener("change", showEnhancement);
  selector.addEventListener("change", showReadiness);
  node("evidence-window").addEventListener("change", showUncertainty);
  node("evidence-fee").addEventListener("change", showUncertainty);
  showReplication();
  showEnhancement();
  showReadiness();
  showUncertainty();
}

fetch("evidence.json")
  .then((response) => {
    if (!response.ok) throw new Error(response.status);
    return response.json();
  })
  .then(render)
  .catch(() => {
    node("error").textContent = "无法加载证据。请通过项目说明中的本地 HTTP 服务打开看板。";
    node("error").hidden = false;
  });
