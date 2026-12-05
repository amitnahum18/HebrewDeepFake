"use strict";
const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat("he");
const currency = new Intl.NumberFormat("en-US", {style:"currency",currency:"USD",minimumFractionDigits:2,maximumFractionDigits:4});
const usd = micros => currency.format((micros || 0) / 1e6);
const sum = counts => Object.values(counts).reduce((a,b)=>a+b,0);
const splitNames = {train:"אימון",validation:"אימות",test:"מבחן"};
const rowStates = {pending:"ממתינה",running:"בסינתזה",review:"ממתינה להאזנה",accepted:"אושרה",rejected:"נדחתה",failed:"נכשלה"};
const pageSize = 10;
let selected, status, rows = [], page = 0, lastSignature = "", lastModels = "", lastClips = "", localError = "", refreshing = false;

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "הבקשה נכשלה");
  return data;
}

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function action(label, click, secondary = false) {
  const button = element("button", label, secondary ? "secondary" : "");
  button.type = "button";
  button.addEventListener("click", click);
  return button;
}

function renderStatus() {
  const {totals, costs, cap, models, active} = status;
  $("generated").textContent = number.format(status.produced) + " / " + number.format(sum(totals));
  $("generated-detail").textContent = (totals.review || 0) + " להאזנה · " + (totals.failed || 0) + " נכשלו";
  $("accepted").textContent = number.format(totals.accepted || 0);
  $("budget").textContent = usd(costs.accounted) + " / " + usd(cap);
  $("meter").value = (costs.accounted || 0) / 1e6;
  $("remaining").textContent = "יתרה " + usd(Math.max(0, cap - (costs.accounted || 0)));
  $("reported").textContent = usd(costs.reported);
  $("measured").textContent = usd(costs.measured);
  $("estimate").textContent = usd(costs.estimate);
  $("held").textContent = usd(costs.held);
  $("tokens").textContent = number.format(costs.input_tokens || 0) + " / " + number.format(costs.output_tokens || 0);
  $("characters").textContent = number.format(costs.billed_chars || 0);
  const routes = Object.values(models).map(model=>model.route);
  const missing = [...new Set(routes.map(route=>route==="OpenRouter" ? "OPENROUTER_API_KEY" : "OPENAI_API_KEY"))]
    .filter(key=>!status.keys[key]);
  $("keys").textContent = missing.length ? "חסרים מפתחות ב־.env · " + missing.join(" / ") : "";
  $("stop").disabled = !active || active === "billing";
  $("reconcile").disabled = Boolean(active) || !status.keys.OPENROUTER_API_KEY;
  $("reconcile").hidden = !routes.includes("OpenRouter");
  $("feedback").textContent = localError || status.export_error || status.message || (active ? "הדשבורד עובד…" : "");
  const modelSignature = JSON.stringify([selected, ...Object.values(models).map(m=>m.counts)]);
  if (modelSignature !== lastModels) {
    lastModels = modelSignature;
    $("models").replaceChildren(...Object.entries(models).map(([id, model])=>{
      const button = action("", ()=>selectModel(id));
      button.className = "model-button";
      button.setAttribute("aria-pressed", String(selected === id));
      const title = element("span", model.label);
      title.dir = "ltr";
      const count = element("b", (model.produced || 0) + "/" + sum(model.counts));
      count.dir = "ltr";
      button.append(title, count);
      return button;
    }));
  }
  const model = models[selected];
  $("model-name").textContent = model.label;
  $("model-name").dir = "ltr";
  $("model-info").textContent = model.route + " · לחיוב/שריון " + usd(model.cost.accounted)
    + (model.sunset ? " · סגירה מתוכננת " + model.sunset : "");
  $("model-count").textContent = (model.produced || 0) + " מתוך " + sum(model.counts);
  $("model-progress").max = Math.max(1, sum(model.counts));
  $("model-progress").value = model.produced || 0;
  $("splits").replaceChildren(...Object.entries(splitNames).map(([id,label])=>{
    const counts = model.splits[id] || {};
    return element("span", label + " · " + (model.split_produced?.[id] || 0) + "/" + sum(counts));
  }));
  $("model-block").textContent = model.blocked || (costs.accounted >= cap ? "התקציב נוצל." : "");
  $("start").disabled = Boolean(active || model.blocked || !model.counts.pending || costs.accounted >= cap);
  $("count").max = Math.max(1, model.counts.pending || 0);
}

function player(row, kind, title) {
  const label = element("label",title);
  const audio = element("audio");
  audio.controls = true;
  audio.preload = "none";
  audio.src = "/api/clips/" + encodeURIComponent(row.id) + "/" + kind + ".wav";
  label.append(audio);
  return label;
}

function renderClips() {
  const filter = $("filter").value, split = $("split-filter").value;
  const matching = rows.filter(r=>(filter==="all" || r.status===filter) && (split==="all" || r.split===split));
  page = Math.min(page, Math.max(0, Math.ceil(matching.length / pageSize) - 1));
  const visible = matching.slice(page * pageSize, (page+1) * pageSize);
  const signature = JSON.stringify([selected, filter, split, page, Boolean(status.active),visible]);
  if (signature === lastClips) return;
  lastClips = signature;
  const expanded = [...$("clips").querySelectorAll("details[open]")].map(node=>node.dataset.pair);
  $("clips").replaceChildren(...visible.map(row=>{
    const card = element("details", "", "clip");
    card.dataset.pair = row.id;
    card.open = expanded.includes(row.id);
    card.append(element("summary", rowStates[row.status] + " · " + splitNames[row.split] + " · " + row.voice + " · " + row.id));
    card.append(element("p", row.text));
    if (row.error) card.append(element("p", row.error, "warning"));
    if (row.has_audio) {
      const players = element("div", "", "players");
      if (row.has_real_audio) players.append(player(row,"real","מקור אמיתי"));
      players.append(player(row,"synthetic","אודיו שנוצר בסינתזה"));
      card.append(players);
    }
    const controls = element("div", "", "clip-actions");
    if (row.status === "review") {
      for (const [label, decision] of [["אישור לאחר האזנה","accepted"],["דחייה","rejected"]]) {
        controls.append(action(label, ()=>send("/api/clips/" + encodeURIComponent(row.id) + "/review",{decision}),decision==="rejected"));
      }
    }
    if (["failed","rejected"].includes(row.status) && row.attempt_count < 2 && !status.active && !status.models[selected].blocked) {
      controls.append(action("ניסיון נוסף בתשלום", ()=>send("/api/start",{model:selected,count:1,pair:row.id}),true));
    }
    if (controls.children.length) card.append(controls);
    return card;
  }));
  if (!matching.length) $("clips").append(element("p","אין הקלטות בתצוגה זו."));
  $("page-label").textContent = matching.length ? (page * pageSize + 1) + "–" + (page * pageSize + visible.length)
    + " מתוך " + matching.length : "0";
  $("prev").disabled = !page;
  $("next").disabled = (page + 1) * pageSize >= matching.length;
}

async function refresh(force = false) {
  if (refreshing) return;
  refreshing = true;
  try {
    status = await api("/api/status");
    selected ||= Object.keys(status.models)[0];
    renderStatus();
    const signature = JSON.stringify([selected,status.models[selected].counts,status.models[selected].cost.attempts]);
    if (force || signature !== lastSignature) {
      const model = selected;
      const current = await api("/api/clips?model=" + encodeURIComponent(model));
      if (model !== selected) return;
      lastSignature = signature;
      rows = current;
    }
    renderClips();
  } catch (error) {
    $("feedback").textContent = error.message;
  } finally {
    refreshing = false;
  }
}

function selectModel(id) {
  if (selected === id) return;
  selected = id;
  page = 0;
  rows = [];
  $("count").value = 1;
  renderStatus();
  renderClips();
  refresh(true);
}

async function send(path, body) {
  localError = "";
  try {
    const result = await api(path,body);
    if (result.message) localError = result.message;
  } catch (error) {
    localError = error.message;
  }
  await refresh(true);
}

$("batch").addEventListener("submit", event=>{
  event.preventDefault();
  send("/api/start",{model:selected,count:Number($("count").value)});
});
$("stop").addEventListener("click",()=>send("/api/stop",{}));
$("reconcile").addEventListener("click",()=>send("/api/reconcile",{}));
$("export").addEventListener("click",()=>send("/api/export",{}));
for (const id of ["filter","split-filter"]) $(id).addEventListener("change",()=>{page=0;renderClips();});
$("prev").addEventListener("click",()=>{page--;renderClips();});
$("next").addEventListener("click",()=>{page++;renderClips();});
refresh();
setInterval(refresh,1500);
