"use strict";
const $ = id => document.getElementById(id);
const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const panel = $("panel"), search = $("search");
let nodes = [], edges = [], sources = [], byId = new Map();
let selected, hovered, dragging, mode = "memories";
let width, height, scale = 1, x = 0, y = 0;
const element = (tag, text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
const count = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const dot = type => {
  const icon = element("i", "");
  icon.className = type;
  return icon;
};
const verb = edge => edge.rel.replaceAll("_", " ");
const other = (edge, node) => edge.a === node ? edge.b : edge.a;

async function get(path) {
  const response = await fetch(path, {cache: "no-store"});
  if (!response.ok) throw new Error("Viewer unavailable");
  return response.json();
}

// Place each connected component around its highest-degree node. Allocate
// angular space by leaf count so branches stay together without a simulation.
function layout() {
  const seen = new Set(), groups = [];
  for (const root of [...nodes].sort((a, b) => b.edges.length - a.edges.length)) {
    if (seen.has(root)) continue;
    seen.add(root);
    const group = [root];
    for (const node of group) {
      node.children = [];
      for (const edge of node.edges) {
        const child = other(edge, node);
        if (seen.has(child)) continue;
        seen.add(child);
        node.children.push(child);
        group.push(child);
      }
    }
    for (let i = group.length - 1; i >= 0; i--) {
      const n = group[i];
      n.weight = n.children.reduce((sum, c) => sum + c.weight, 0) || 1;
    }
    Object.assign(root, {start: root.children.length === 2 ? -Math.PI / 2 : -Math.PI,
                         span: Math.PI * 2, x: 0, y: 0, radius: 0});
    for (const node of group) {
      let angle = node.start;
      for (const child of node.children) {
        child.start = angle;
        child.span = node.span * child.weight / node.weight;
        const mid = angle + child.span / 2;
        child.radius = Math.max(node.radius + 210, 155 / child.span);
        child.x = Math.cos(mid) * child.radius;
        child.y = Math.sin(mid) * child.radius;
        angle += child.span;
      }
    }
    groups.push(group);
  }
  const columns = Math.ceil(Math.sqrt(groups.length * 0.75));
  let left = 0, top = 0, bottom = 0;
  groups.forEach((group, i) => {
    if (i % columns === 0) { left = 0; top = bottom; }
    const minX = Math.min(...group.map(n => n.x));
    const minY = Math.min(...group.map(n => n.y));
    for (const n of group) {
      n.x += left - minX;
      n.y += top - minY;
      bottom = Math.max(bottom, n.y + 200);
    }
    left = Math.max(...group.map(n => n.x)) + 270;
  });
}

function fit() {
  if (nodes.length) {
    const xs = nodes.map(n => n.x), ys = nodes.map(n => n.y);
    const l = Math.min(...xs), r = Math.max(...xs), t = Math.min(...ys), b = Math.max(...ys);
    scale = Math.min(1.6, Math.max(60, width - 200) / (r - l || 1),
                     Math.max(60, height - 230) / (b - t || 1));
    x = width / 2 - scale * (l + r) / 2;
    y = height / 2 - scale * (t + b) / 2 - 15;
  }
  draw();
}

function zoom(factor, cx = width / 2, cy = height / 2) {
  const next = Math.max(0.0001, Math.min(12, scale * factor));
  x = cx + (x - cx) * next / scale;
  y = cy + (y - cy) * next / scale;
  scale = next;
  draw();
}

function label(text, cx, cy, color, size, limit) {
  ctx.font = `550 ${size}px system-ui`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 7;
  ctx.strokeStyle = "#f6f9f7";
  ctx.lineJoin = "round";
  ctx.strokeText(text, cx, cy, limit);
  ctx.fillStyle = color;
  ctx.fillText(text, cx, cy, limit);
}

function draw() {
  ctx.clearRect(0, 0, width, height);
  const focus = hovered || selected;
  const neighbors = new Set(focus?.edges.map(e => other(e, focus)));
  for (const n of nodes) {
    n.px = x + n.x * scale;
    n.py = y + n.y * scale;
    n.r = Math.max(2, Math.min(21, (10 + Math.sqrt(n.edges.length) * 2) * Math.sqrt(scale)));
  }
  const labeled = new Set();
  for (const edge of edges) {
    const {a, b} = edge;
    const active = focus && (focus === a || focus === b);
    const dx = b.px - a.px, dy = b.py - a.py;
    const len = Math.hypot(dx, dy);
    ctx.strokeStyle = active ? "#197464" : focus ? "#d7e1df" : "#91aaa6";
    ctx.lineWidth = active ? 2 : Math.min(1.4, 0.5 + scale);
    ctx.beginPath();
    if (a === b) {
      ctx.arc(a.px, a.py - a.r, a.r, 0, Math.PI * 2);
    } else {
      ctx.moveTo(a.px, a.py);
      ctx.lineTo(b.px, b.py);
      if (len > 55) {
        ctx.save();
        ctx.translate(b.px, b.py);
        ctx.rotate(Math.atan2(dy, dx));
        ctx.moveTo(-b.r - 14, -4);
        ctx.lineTo(-b.r - 6, 0);
        ctx.lineTo(-b.r - 14, 4);
        ctx.restore();
      }
    }
    ctx.stroke();
    if (len > 135 && (active || (!focus && edges.length <= 12))) {
      const cx = a.px + dx / 2, cy = a.py + dy / 2;
      const cell = `${Math.round(cx / 100)},${Math.round(cy / 32)}`;
      if (!labeled.has(cell)) label(verb(edge), cx, cy, "#425f5a", 13, len - 75);
      labeled.add(cell);
    }
  }
  for (const n of nodes) {
    const {px, py, r} = n;
    if (px < -110 || py < -80 || px > width + 110 || py > height + 80) continue;
    const active = n === focus || neighbors.has(n);
    ctx.globalAlpha = (focus && !active) || n.dim ? 0.28 : 1;
    ctx.fillStyle = n.color;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fill();
    if (n === focus) {
      ctx.strokeStyle = n.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, r + 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (n === focus || nodes.length <= 4 || scale >= 0.75 ||
        (scale > 0.45 && n.label.length < 12 && !focus) ||
        (active && scale >= 0.45) || (!n.dim && search.value && mode === "memories")) {
      const limit = Math.min(176, 195 * scale);
      n.lines.forEach((line, i) => label(line, px, py + r + 21 + i * 18, "#182f31", 14,
        active || (search.value && !n.dim) ? 176 : Math.max(96, limit)));
    }
  }
  ctx.globalAlpha = 1;
}

function showSource(source) {
  const details = element("details", "");
  const title = element("summary", source.title);
  title.append(element("small", `${source.collection} · ${new Date(source.created * 1000).toLocaleString()}`));
  details.append(title);
  if (source.location) details.append(element("small", source.location));
  const text = element("pre", "");
  details.append(text);
  details.ontoggle = async () => {
    if (!details.open) { text.textContent = ""; return; }
    text.textContent = "Loading…";
    details.scrollIntoView({block: "nearest"});
    try {
      const data = await get("source/" + source.hash);
      if (details.open) {
        text.textContent = data.text;
        panel.scrollTop += details.getBoundingClientRect().top - panel.getBoundingClientRect().top;
      }
    } catch {
      text.textContent = "Could not read source. Check that Pre-Cortex is running and reopen this entry.";
    }
  };
  panel.append(details);
}

function item(node, caption) {
  const button = element("button", "");
  const name = element("span", node.label);
  name.append(element("small", caption));
  button.append(dot(node.type), name);
  button.onclick = () => inspect(node);
  panel.append(button);
}

function inspect(node) {
  selected = node;
  hovered = null;
  mode = "memories";
  search.value = "";
  for (const n of nodes) n.dim = false;
  $("memories").setAttribute("aria-pressed", true);
  $("sources").setAttribute("aria-pressed", false);
  search.hidden = true;
  panel.replaceChildren();
  const back = element("button", "← All memories");
  back.className = "back";
  back.onclick = () => browse("memories");
  panel.append(back, element("small", node.type), element("h2", node.label));
  if (node.summary) panel.append(element("p", node.summary));
  panel.append(element("h3", `Connections (${node.edges.length})`));
  for (const e of node.edges) {
    item(other(e, node), (node === e.a ? "→ " : "← ") + verb(e) +
      (e.hits > 1 ? ` · ${e.hits} mentions` : ""));
  }
  const records = sources.filter(s => node.sources.has(s.hash));
  panel.append(element("h3", `Sources (${records.length})`));
  records.forEach(showSource);
  panel.scrollTop = 0;
  back.focus({preventScroll: true});
  if (scale < 0.7 || node.px < 80 || node.px > width - 80 || node.py < 60 || node.py > height - 80) {
    scale = Math.max(scale, 1);
    x = width / 2 - node.x * scale;
    y = height / 2 - node.y * scale;
  }
  draw();
}

function browse(tab) {
  if (mode !== tab || selected) search.value = "";
  mode = tab;
  selected = hovered = null;
  for (const name of ["memories", "sources"]) $(name).setAttribute("aria-pressed", name === tab);
  search.hidden = false;
  search.placeholder = `Search ${tab}…`;
  search.setAttribute("aria-label", `Search ${tab}`);
  const term = search.value.trim().toLowerCase();
  panel.replaceChildren();
  for (const n of nodes) {
    n.dim = tab === "memories" && !n.search.includes(term);
    if (tab === "memories" && !n.dim) item(n, `${n.type} · ${count(n.edges.length, "connection")}`);
  }
  if (tab === "sources") {
    for (const s of sources) {
      if (`${s.title} ${s.collection} ${s.location}`.toLowerCase().includes(term)) showSource(s);
    }
  }
  if (!panel.childElementCount) panel.append(element("p", term ? "No matches." : `No ${tab} yet.`));
  panel.scrollTop = 0;
  draw();
}

async function refresh() {
  $("refresh").disabled = true;
  try {
    const data = await get("data");
    nodes = data.nodes;
    edges = data.edges;
    sources = data.sources;
    byId = new Map(nodes.map(n => [n.id, n]));
    const colors = new Map();
    $("legend").replaceChildren();
    for (const n of nodes) {
      if (!colors.has(n.type)) {
        const key = element("span", n.type);
        const icon = dot(n.type);
        key.prepend(icon);
        $("legend").append(key);
        colors.set(n.type, getComputedStyle(icon).backgroundColor);
      }
      n.color = colors.get(n.type);
      const split = n.label.lastIndexOf(" ", 23);
      const end = split > 8 ? split : 22;
      const tail = n.label.slice(end).trim();
      n.lines = n.label.length <= 22 ? [n.label] : [
        n.label.slice(0, end), tail.length > 22 ? tail.slice(0, 21) + "…" : tail
      ];
      n.sources = new Set();
      n.edges = [];
    }
    for (const [id, hash] of data.links) byId.get(id).sources.add(hash);
    for (const e of edges) {
      e.a = byId.get(e.src);
      e.b = byId.get(e.dst);
      e.a.edges.push(e);
      if (e.a !== e.b) e.b.edges.push(e);
    }
    for (const n of nodes) n.search = [n.label, n.type, n.summary, ...n.edges.map(verb)].join(" ").toLowerCase();
    $("counts").textContent = `${count(nodes.length, "node")} · ${count(edges.length, "connection")}`;
    $("notice").textContent = nodes.length ? "" : "No memories yet. Save a fact with memory_write, then refresh.";
    layout();
    const current = byId.get(selected?.id);
    hovered = selected = null;
    fit();
    if (current) inspect(current);
    else browse(mode);
  } catch {
    $("notice").textContent = "Could not refresh. Check that pre-cortex graph is running and open its current URL.";
  } finally {
    $("refresh").disabled = false;
  }
}

function hit(event) {
  let closest, distance = Infinity;
  for (const n of nodes) {
    const d = Math.hypot(event.offsetX - n.px, event.offsetY - n.py);
    if (d < distance && d <= Math.max(14, n.r + 5)) {
      closest = n;
      distance = d;
    }
  }
  return closest;
}
canvas.onpointerdown = event => {
  canvas.setPointerCapture(event.pointerId);
  dragging = {x, y, left: event.clientX, top: event.clientY};
};
canvas.onpointermove = event => {
  if (dragging) {
    x = dragging.x + event.clientX - dragging.left;
    y = dragging.y + event.clientY - dragging.top;
    hovered = null;
  } else {
    const node = hit(event);
    if (hovered === node) return;
    hovered = node;
    canvas.style.cursor = node ? "pointer" : "grab";
  }
  draw();
};
canvas.onpointerup = event => {
  if (dragging && Math.hypot(x - dragging.x, y - dragging.y) < 5) {
    const node = hit(event);
    if (node) inspect(node);
    else browse("memories");
  }
  dragging = null;
};
canvas.onpointercancel = () => { dragging = null; };
canvas.onpointerleave = () => { hovered = null; draw(); };
canvas.onwheel = event => {
  event.preventDefault();
  zoom(Math.exp(-event.deltaY * 0.002), event.offsetX, event.offsetY);
};
$("fit").onclick = fit;
$("plus").onclick = () => zoom(1.3);
$("minus").onclick = () => zoom(1 / 1.3);
$("refresh").onclick = refresh;
$("memories").onclick = () => browse("memories");
$("sources").onclick = () => browse("sources");
search.oninput = () => browse(mode);
new ResizeObserver(() => {
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = width * devicePixelRatio;
  canvas.height = height * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  fit();
}).observe(canvas);
refresh();
