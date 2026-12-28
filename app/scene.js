/* The duel table in 3D.

   Everything on the table is a page element placed in space with CSS transforms: the text of the cards
   stays sharp and clickable, and no library is needed. Only the arcs of the attacks are drawn, on a canvas
   that uses the same camera.

   Space: x goes right, y goes along the table towards the person, z goes up from the table. The unit is
   1/16 rem, and demo.js sizes the rem so that the scene fills the window.

   A monster in attack position stands, a monster in defense position lies down, a hidden card lies flat. */
"use strict";

/* A page element with its attributes and its children. */
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(3).filter(k => k !== null && k !== undefined && k !== false));
  return e;
}

const Scene = (() => {
  const CARD = [94, 128],
    TICKET = [94, 54]; // a card, and a spell or a trap on the table
  const STAND = 68,
    LIE = 15,
    OPEN = 24,
    FLAT = 1,
    HELD = 51; // how far a card is raised, in degrees
  const PITCH = 107;
  const ROW = { them: { monsters: -158, spells: -84 }, you: { monsters: 136, spells: 214 } };
  const LIFE = { them: { x: -318, y: -172 }, you: { x: -318, y: 120 } };
  const PILE = { them: { deck: [316, -222], grave: [316, -104] }, you: { deck: [316, 44], grave: [316, 168] } };
  const COLOUR = { v1: "#D9480F", v2: "#1C5FB8", v3: "#B8235A", you: "#0C2A21" };

  const stage = document.getElementById("stage"),
    set = document.getElementById("set");
  const sway = document.getElementById("sway"),
    world = document.getElementById("world");
  const canvas = document.getElementById("arcs");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const rem = u => `${u / 16}rem`;
  const unit = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 16;
  let words = {}; // the texts of the current language
  let onHover = () => {},
    onPick = () => {};

  /* ------------------------------------------------------------------ line work and textures */
  function image(w, h, draw, type = "image/png") {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    draw(c.getContext("2d"), w, h);
    return `url(${c.toDataURL(type, 0.93)})`;
  }
  const hash = s => [...s].reduce((h, ch) => (h * 31 + ch.codePointAt(0)) >>> 0, 7);

  /* A guilloche, the woven lines engraved on banknotes: sine curves between two scalloped circles. */
  function guilloche(g, x, y, R, { petals, weave, lines, hole, outer, inner, turn = 0 }) {
    for (let k = 0; k < lines; k++) {
      g.beginPath();
      for (let s = 0; s <= 720; s++) {
        const a = (s * Math.PI) / 360,
          wave = Math.cos(petals * a);
        const far = R * (1 - outer + outer * wave),
          near = R * (hole + inner * wave);
        const d = (far + near) / 2 + ((far - near) / 2) * Math.sin(weave * a + (k * 2 * Math.PI) / lines);
        g.lineTo(x + d * Math.sin(a + turn), y - d * Math.cos(a + turn));
      }
      g.stroke();
    }
  }

  /* The engraving of a card, drawn from its own numbers: as many petals as its level, deeper on the outside
     when its ATK is high, deeper on the inside when its DEF is high. */
  const seals = new Map();
  function seal(c, size = 176) {
    const key = c.name + size;
    if (!seals.has(key)) {
      const monster = c.kind === "monster",
        h = hash(c.name);
      const ink = { monster: "#0F6B4F", spell: "#A87200", trap: "#6B2F63" }[c.kind];
      seals.set(
        key,
        image(size, size, (g, w) => {
          g.strokeStyle = ink;
          g.lineWidth = w / 230;
          g.globalAlpha = 0.82;
          const petals = monster ? Math.max(3, c.level) : 9 + (h % 5);
          guilloche(g, w / 2, w / 2, w / 2 - 1, {
            petals,
            weave: petals * (monster ? 3 : 2),
            lines: monster ? 10 : 7,
            hole: monster ? 0.6 : 0.34,
            outer: monster ? 0.03 + (0.1 * c.atk) / 3000 : 0.05,
            inner: monster ? 0.02 + (0.07 * c.defense) / 3000 : 0.12,
          });
        }),
      );
    }
    return seals.get(key);
  }
  const back = image(188, 256, (g, w, h) => {
    g.fillStyle = "#0E3F31";
    g.fillRect(0, 0, w, h);
    g.strokeStyle = "#8FC4AC";
    g.lineWidth = 0.8;
    g.globalAlpha = 0.75;
    guilloche(g, w / 2, h / 2, 82, { petals: 12, weave: 24, lines: 10, hole: 0.42, outer: 0.07, inner: 0.05 });
    guilloche(g, w / 2, h / 2, 30, { petals: 6, weave: 12, lines: 5, hole: 0.2, outer: 0.1, inner: 0.1 });
    g.globalAlpha = 1;
    g.lineWidth = 2;
    g.strokeRect(7, 7, w - 14, h - 14);
    g.lineWidth = 0.8;
    g.strokeRect(12, 12, w - 24, h - 24);
  });
  const column = i => (i - 2) * PITCH;
  const glaze = image(
    1472,
    1200,
    (g, w, h) => {
      // two pixels per unit, the origin in the middle
      const light = g.createLinearGradient(0, 0, w * 0.75, h);
      light.addColorStop(0, "#C3DFD1");
      light.addColorStop(0.42, "#93C0AB");
      light.addColorStop(1, "#5E9680");
      g.fillStyle = light;
      g.fillRect(0, 0, w, h);
      g.strokeStyle = "rgba(8, 58, 44, .24)";
      g.lineWidth = 1.1;
      guilloche(g, w / 2, h / 2 - 22, 610, { petals: 16, weave: 48, lines: 14, hole: 0.66, outer: 0.06, inner: 0.04 });
      guilloche(g, w / 2, h / 2 - 22, 372, { petals: 8, weave: 32, lines: 12, hole: 0.42, outer: 0.09, inner: 0.08 });
      const groove = (x, y, gw, gh) => {
        // engraved: its upper edge is in the shade
        const path = dy => {
          g.beginPath();
          g.roundRect(w / 2 + 2 * x, h / 2 + 2 * y + dy, 2 * gw, 2 * gh, 10);
        };
        path(0);
        g.fillStyle = "rgba(143, 189, 167, .62)";
        g.fill();
        path(3);
        g.strokeStyle = "rgba(235, 250, 242, .6)";
        g.lineWidth = 2.5;
        g.stroke();
        path(0);
        g.strokeStyle = "rgba(6, 40, 30, .46)";
        g.lineWidth = 2;
        g.stroke();
      };
      for (const side of ["them", "you"])
        for (let i = 0; i < 5; i++) {
          groove(column(i) - 50, ROW[side].monsters - 131, 100, 136);
          groove(column(i) - 50, ROW[side].spells - 57, 100, 62);
        }
      for (const p of Object.values(PILE).flatMap(Object.values)) groove(p[0] - 35, p[1] - 4, 70, 94);
    },
    "image/jpeg",
  );
  const blurred = (w, h, draw) =>
    image(w, h, g => {
      g.filter = "blur(9px)";
      g.fillStyle = "#0C2A21";
      draw(g);
    });
  for (const [name, value] of Object.entries({
    back,
    glaze,
    tall: blurred(260, 170, g => {
      g.beginPath();
      g.moveTo(28, 26);
      g.lineTo(214, 26);
      g.lineTo(240, 128);
      g.lineTo(74, 128);
      g.fill();
    }),
    low: blurred(260, 300, g => g.fillRect(28, 28, 204, 244)),
    grain: image(120, 120, (g, w, h) => {
      // the fibres of the paper
      for (let i = 0; i < 1500; i++) {
        g.fillStyle = i % 2 ? "rgba(12, 42, 33, .035)" : "rgba(255, 255, 255, .5)";
        g.fillRect(Math.random() * w, Math.random() * h, 1 + Math.random() * 2, 1);
      }
    }),
  }))
    stage.style.setProperty(`--${name}`, value);

  /* --------------------------------------------------------------------------- the camera */
  const sheen = document.querySelector("#slab .glaze b");
  let lean = [0, 0],
    goal = [0, 0],
    leaning = false,
    foil = 0; // the table follows the pointer a little
  function follow() {
    lean = lean.map((v, i) => v + (goal[i] - v) * 0.09);
    sway.style.transform = `rotateX(${lean[1].toFixed(3)}deg) rotateY(${lean[0].toFixed(3)}deg)`;
    sheen.style.transform = `translateX(${(lean[0] * -2.4).toFixed(2)}rem)`; // the light slides on the glaze
    const now = lean[0] * 9 + lean[1] * 6; // and on the strips of the cards, in small steps
    if (Math.abs(now - foil) > 2.5) {
      foil = now;
      slab.style.setProperty("--foil", `${now.toFixed(1)}%`);
    }
    leaning = Math.hypot(goal[0] - lean[0], goal[1] - lean[1]) > 0.02;
    if (shown.length) draw();
    if (leaning) requestAnimationFrame(follow);
  }
  stage.addEventListener("pointermove", e => {
    if (still.matches) return;
    goal = [(e.clientX / innerWidth - 0.35) * 7, (0.5 - e.clientY / innerHeight) * 4];
    if (!leaning) {
      leaning = true;
      requestAnimationFrame(follow);
    }
  });

  /* The place on the screen of a point of the table, with the camera as it is now. */
  function projector() {
    const s = getComputedStyle(stage),
      d = parseFloat(s.perspective),
      u = unit();
    const [ox, oy] = s.perspectiveOrigin.split(" ").map(parseFloat);
    const lens = new DOMMatrix();
    lens.m34 = -1 / d;
    const local = node => {
      const c = getComputedStyle(node),
        [x, y, z = 0] = c.transformOrigin.split(" ").map(parseFloat);
      const m = c.transform === "none" ? new DOMMatrix() : new DOMMatrix(c.transform);
      return new DOMMatrix()
        .translate(node.offsetLeft + x, node.offsetTop + y, z)
        .multiply(m)
        .translate(-x, -y, -z);
    };
    const m = new DOMMatrix()
      .translate(ox, oy)
      .multiply(lens)
      .translate(-ox, -oy)
      .multiply(local(set))
      .multiply(local(sway))
      .multiply(local(world));
    return ([x, y, z]) => {
      const p = new DOMPoint(x * u, y * u, z * u).matrixTransform(m);
      return [p.x / p.w, p.y / p.w, u / p.w];
    };
  }

  /* -------------------------------------------------------------- cards, placed in the space */
  const items = new Map(),
    slab = document.getElementById("items");
  const lives = {},
    piles = {};
  const lifted = z => `translateZ(${rem(z)})`;

  function face(c) {
    // what is printed on the front of a card
    const name = el("span", { class: "name" + (c.name.length > 26 ? " long" : "") }, c.name);
    const foil = el("i", { class: "foil" });
    if (c.kind !== "monster") return [foil, name, el("span", { class: "kind" }, words[c.kind])];
    const down = c.position && c.position !== "attack"; // a monster that defends shows its DEF first
    return [
      foil,
      name,
      el("b", { class: "value" }, String(down ? c.defense : c.atk)),
      el("span", { class: "unit" }, down ? "DEF" : "ATK"),
      el("span", { class: "other" }, down ? `ATK ${c.atk}` : `DEF ${c.defense}`),
    ];
  }
  function write(item, c) {
    item.c = c;
    const known = !!c.name,
      hidden = !known || c.position === "face-down";
    if (known) {
      item.front.className = `face front ${c.kind}`;
      item.front.style.setProperty("--seal", seal(c));
      item.front.replaceChildren(...face(c));
    }
    item.back.replaceChildren(
      ...(known && hidden
        ? [el("span", { class: "tag" }, c.name)]
        : hidden
          ? [el("span", { class: "tag ask" }, "?")]
          : []),
    );
    item.plate.dataset.kind = known ? c.kind : "";
    item.el.setAttribute("aria-label", words.describe(c));
  }
  function make(uid, c, ticket) {
    const [w, h] = ticket ? TICKET : CARD;
    const item = {
      uid,
      ticket,
      w,
      h,
      shade: el("i", { class: "shade" }),
      front: el("span", { class: "face front" }),
      back: el("span", { class: "face back" }),
    };
    item.plate = el(
      "span",
      { class: "plate" },
      item.front,
      item.back,
      ["up", "low", "left", "right"].map(k => el("i", { class: `edge ${k}` })),
    );
    item.lift = el("span", { class: "lift" }, item.plate);
    item.el = el(
      "div",
      {
        class: "item" + (ticket ? " ticket" : ""),
        role: "button",
        tabindex: "0",
        onpointerenter: () => onHover(item),
        onpointerleave: () => onHover(null),
        onfocus: () => onHover(item),
        onblur: () => onHover(null),
        onclick: () => onPick(item),
        onkeydown: e => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            e.stopPropagation();
            onPick(item);
          }
        },
      },
      item.shade,
      item.lift,
    );
    item.el.style.setProperty("--w", rem(w));
    item.el.style.setProperty("--h", rem(h));
    write(item, c);
    slab.append(item.el);
    return item;
  }
  function place(item, at, { instant = false, delay = 0, hop = 0 } = {}) {
    const from = item.at;
    item.at = at;
    item.el.classList.toggle("instant", instant);
    for (const n of [item.el, item.lift, item.plate, item.shade]) n.style.transitionDelay = `${delay}ms`;
    item.el.style.transform = `translate3d(${rem(at.x)}, ${rem(at.y)}, 0)`;
    item.lift.style.transform = lifted(at.z);
    item.plate.style.transform = `rotateX(${-at.raise}deg) rotateY(${at.hidden ? 180 : 0}deg) rotateZ(${at.spin || 0}deg)`;
    item.el.dataset.pose = at.pose;
    if (instant)
      item.el.getBoundingClientRect(); // written before the next change
    else if (hop && from && !still.matches)
      // a card that travels goes above the others
      item.lift.animate(
        [
          { transform: lifted(from.z) },
          { transform: lifted(Math.max(from.z, at.z) + hop), offset: 0.45 },
          { transform: lifted(at.z) },
        ],
        { duration: 620, delay, easing: "ease-in-out", fill: "backwards" },
      );
  }
  function slot({ c, side, row, i, n }) {
    if (row === "hand") {
      const off = i - (n - 1) / 2;
      return {
        x: off * Math.min(92, 520 / n),
        y: 408 + Math.abs(off) * 1.5,
        z: -58 + i,
        raise: HELD,
        spin: off * 1.6,
        pose: "held",
      };
    }
    const hidden = !c.name || c.position === "face-down",
      stands = c.position === "attack";
    const at = { x: column(i), y: ROW[side][row], z: 3, hidden, pose: "lies" };
    if (row === "spells") return { ...at, raise: hidden ? FLAT : OPEN };
    return { ...at, raise: stands ? STAND : hidden ? FLAT : LIE, pose: stands ? "stands" : "lies" };
  }
  const onPile = (side, kind) => ({
    x: PILE[side][kind][0],
    y: PILE[side][kind][1] + 88,
    z: 30,
    raise: FLAT,
    hidden: kind === "deck",
    pose: "lies",
  });

  function clear() {
    // the cards are swept off the table
    rewindNow();
    arcs([]);
    coins([]);
    stamp(null);
    for (const item of items.values()) {
      item.el.classList.add("gone");
      place(item, { ...item.at, x: item.at.x - 900, z: item.at.z + 30 });
      setTimeout(() => item.el.remove(), 450);
    }
    items.clear();
  }

  /* Bring the table to what the person sees now. Cards are followed by their number in the engine: a card
     that changes place travels, a new one comes from the deck (or the hand of its owner), and one that left
     goes to a graveyard. */
  function update(view, { deal = false } = {}) {
    rewindNow();
    const now = new Map();
    for (const [side, p] of [
      ["them", view.opponent],
      ["you", view.you],
    ])
      for (const [row, list] of [
        ["monsters", p.monsters],
        ["spells", p.spells_traps],
        ["hand", p.hand || []],
      ])
        list.forEach((c, i) => c && now.set(c.uid, { c, side, row, i, n: list.length }));
    for (const [uid, item] of items) {
      const to = now.get(uid);
      if (to && item.ticket === (to.row === "spells")) continue;
      items.delete(uid);
      if (to) {
        item.el.remove();
        to.from = item.at;
        continue;
      } // from the hand to the spell row
      if (!item.cut) {
        const name = item.c.name,
          before = piles[item.side].names;
        const side =
          name &&
          view.opponent.graveyard.filter(n => n === name).length > piles.them.names.filter(n => n === name).length
            ? "them"
            : name && view.you.graveyard.filter(n => n === name).length > piles.you.names.filter(n => n === name).length
              ? "you"
              : before && item.side;
        place(item, onPile(side, "grave"), { hop: 60 });
      }
      setTimeout(() => item.el.remove(), item.cut ? 0 : 560);
    }
    let order = 0;
    for (const [uid, to] of now) {
      let item = items.get(uid),
        delay = 0;
      if (!item) {
        item = make(uid, to.c, to.row === "spells");
        items.set(uid, item);
        const start =
          to.from ||
          (deal || to.row === "hand"
            ? onPile(to.side, "deck")
            : { ...LIFE[to.side], x: LIFE[to.side].x + 40, z: 60, raise: STAND, hidden: true, pose: "held" });
        place(item, start, { instant: true });
        delay = deal ? 60 + 45 * order++ : 0;
      } else if (JSON.stringify(item.c) !== JSON.stringify(to.c)) write(item, to.c);
      item.side = to.side;
      item.row = to.row;
      const at = slot(to),
        far = !item.at || Math.hypot(at.x - item.at.x, at.y - item.at.y) > 90;
      place(item, at, { delay, hop: far ? 70 : 0 });
    }
    for (const [side, p] of [
      ["them", view.opponent],
      ["you", view.you],
    ]) {
      life(side, p.lp, { instant: deal });
      lives[side].cards.textContent = words.hand(p.hand ? p.hand.length : p.hand_size);
      pile(side, "deck", p.deck_size);
      pile(side, "grave", p.graveyard.length, p.graveyard.at(-1));
      piles[side].names = p.graveyard;
    }
    phase(view);
  }

  /* ------------------------------------------------------- life points, piles, the turn */
  for (const side of ["them", "you"]) {
    const l = {
      at: { ...LIFE[side], z: 3, raise: STAND },
      w: 94,
      h: 84,
      who: el("span", { class: "who" }),
      num: el("b", { class: "num" }),
      cards: el("span", { class: "cards" }),
    };
    l.plate = el(
      "span",
      { class: "plate" },
      el("span", { class: "face front" }, l.who, l.num, l.cards),
      ["up", "low", "left", "right"].map(k => el("i", { class: `edge ${k}` })),
    );
    l.el = el("div", { class: "life", "data-pose": "stands" }, el("i", { class: "shade" }), l.plate);
    l.el.style.transform = `translate3d(${rem(l.at.x)}, ${rem(l.at.y)}, ${rem(3)})`;
    lives[side] = l;
    piles[side] = { names: [] };
    for (const kind of ["deck", "grave"]) {
      const p = { top: el("span", { class: "top" }), count: el("b"), label: el("span"), card: null };
      p.el = el(
        "div",
        { class: `pile ${kind}` },
        p.top,
        el("i", { class: "wall front" }),
        el("i", { class: "wall left" }),
        el("p", {}, p.label, " ", p.count),
      );
      p.el.style.transform = `translate3d(${rem(PILE[side][kind][0] - 31)}, ${rem(PILE[side][kind][1])}, 0)`;
      piles[side][kind] = p;
    }
    world.append(l.el, piles[side].deck.el, piles[side].grave.el);
  }
  const track = document.getElementById("track");

  function life(side, value, { instant = false } = {}) {
    const l = lives[side],
      from = l.value;
    const show = v => {
      l.num.textContent = Math.max(0, Math.round(v)).toLocaleString(document.documentElement.lang);
    };
    l.value = value;
    if (instant) l.el.querySelectorAll(".change").forEach(e => e.remove());
    if (instant || from === undefined || from === value || still.matches) return show(value);
    const t0 = performance.now(),
      run = now => {
        if (l.value !== value) return; // another change came in the meantime
        const q = Math.min(1, (now - t0) / 650);
        show(from + (value - from) * (1 - (1 - q) ** 3));
        if (q < 1) requestAnimationFrame(run);
      };
    requestAnimationFrame(run);
    const change = el(
      "span",
      { class: "change" },
      (value > from ? "+" : "\u2212") + Math.abs(value - from).toLocaleString(document.documentElement.lang),
    );
    l.el.append(change);
    setTimeout(() => change.remove(), 1700);
    l.el.animate(
      [
        { translate: "0" },
        { translate: ".3rem" },
        { translate: "-.22rem" },
        { translate: ".1rem" },
        { translate: "0" },
      ],
      { duration: 320 },
    );
  }
  let catalogue = {};
  function pile(side, kind, n, name) {
    // as thick as its number of cards
    const p = piles[side][kind];
    p.el.style.setProperty("--high", rem(Math.min(48, n * 0.95)));
    p.el.classList.toggle("empty", !n);
    p.count.textContent = n;
    p.label.textContent = words[kind];
    if (kind === "grave") {
      const c = catalogue[name];
      p.top.className = `top front ${c ? c.kind : ""}`;
      p.top.replaceChildren(...(c ? face(c) : []));
      if (c) p.top.style.setProperty("--seal", seal(c));
    }
  }
  function phase(view) {
    const step = (id, text, on) => el("span", { "data-phase": id, class: on ? "on" : "" }, text);
    track.replaceChildren(
      step("turn", words.turn(view.turn), true),
      ...["main1", "battle", "main2", "end"].map(p => step(p, words.phases[p], p === view.phase)),
    );
  }

  /* ----------------------------------------------- the numbers of the moves, on the cards */
  const coin = (n, cls = "") => el("span", { class: `coin ${cls}` }, String(n));
  function coins(list) {
    // { n, on: a card or "main2" / "end", cls, tags: [[text, class]] }
    document.querySelectorAll("#world .coins").forEach(e => e.remove());
    const at = new Map();
    for (const c of list) {
      const host = items.get(c.on)?.plate || track.querySelector(`[data-phase="${c.on}"]`);
      if (!host) continue;
      if (!at.has(host)) {
        at.set(host, el("span", { class: "coins" }));
        host.append(at.get(host));
      }
      at.get(host).append(
        el(
          "span",
          { class: "spot" },
          coin(c.n, c.cls),
          c.tags?.length
            ? el(
                "span",
                { class: "votes" },
                c.tags.map(([text, cls]) => el("i", { class: cls }, text)),
              )
            : null,
        ),
      );
    }
  }
  function mark(sets) {
    // { class name: the cards that wear it }
    for (const [name, uids] of Object.entries(sets))
      for (const [uid, item] of items) item.el.classList.toggle(name, uids.includes(uid));
  }

  /* --------------------------------------------------------------- the arcs of the attacks */
  let shown = [],
    growing = 0;
  const font = getComputedStyle(document.body).fontFamily;
  /* An attack crosses the table low, between the two rows, so that it hides no number: it joins the top edge
     of the near card and the foot of the far one. */
  function ends(a, b, side) {
    const top = (item, gap) => [
      item.at.x + side * 17,
      item.at.y - item.h * Math.cos((item.at.raise * Math.PI) / 180),
      item.at.z + item.h * Math.sin((item.at.raise * Math.PI) / 180) + gap,
    ];
    const foot = (item, gap) => [item.at.x + side * 17, item.at.y + gap, 3];
    return a.at.y > b.at.y ? [top(a, 1), foot(b, 40)] : [foot(a, 12), top(b, 16)];
  }
  function draw() {
    const dpr = Math.min(devicePixelRatio, 2),
      w = stage.clientWidth,
      h = stage.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!shown.length) return;
    const project = projector(),
      q = 1 - (1 - growing) ** 3,
      labels = [];
    const cards = new Path2D(); // the shadows fall behind the cards that stand
    cards.rect(0, 0, w, h);
    for (const { at, w: wide, h: high } of [...items.values(), ...Object.values(lives)].filter(i => i.at.raise > 40)) {
      const c = Math.cos((at.raise * Math.PI) / 180) * high,
        s = Math.sin((at.raise * Math.PI) / 180) * high;
      [
        [-1, 0],
        [1, 0],
        [1, 1],
        [-1, 1],
      ]
        .map(([x, q]) => project([at.x + (x * wide) / 2, at.y - q * c, at.z + q * s]))
        .forEach(([x, y], i) => (i ? cards.lineTo(x, y) : cards.moveTo(x, y)));
      cards.closePath();
    }
    for (const floor of [true, false])
      for (const arc of shown) {
        const a = items.get(arc.from),
          b = items.get(arc.to) || lives[arc.to];
        if (!a || !b) continue;
        const [A, B] = ends(a, b, arc.side),
          far = Math.min(A[1], B[1]);
        const C =
          a.at.y > b.at.y
            ? [A[0] + (B[0] - A[0]) * 0.72 + arc.side * 12, far + Math.abs(A[1] - B[1]) * 0.2, 15]
            : [(A[0] + B[0]) / 2 + 16, (A[1] + B[1]) / 2, (A[2] + B[2]) / 2 + 12]; // towards the person: nearly straight
        const line = [];
        for (let s = floor ? 11 : 0; s <= 30; s++) {
          const t = (q * s) / 30,
            u = 1 - t;
          const p = [0, 1, 2].map(k => u * u * A[k] + 2 * u * t * C[k] + t * t * B[k]);
          line.push(project(floor ? [p[0] + p[2] * 0.22, p[1] + p[2] * 0.3, 2] : p));
        }
        const width = 2 + 11 * arc.p,
          end = line.at(-1),
          prev = line.at(-4);
        if (floor) {
          // a soft shadow: a few wide strokes, a blur is slow
          const path = new Path2D();
          line.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
          g.save();
          g.clip(cards, "evenodd");
          g.strokeStyle = COLOUR.you;
          g.lineCap = "round";
          g.globalAlpha = 0.045;
          for (const wide of [0, 4, 8, 12]) {
            g.lineWidth = (width + wide) * end[2];
            g.stroke(path);
          }
          g.restore();
          continue;
        }
        const turn = Math.atan2(end[1] - prev[1], end[0] - prev[0]),
          head = (width * 0.95 + 6) * end[2];
        const left = [],
          right = [];
        line.forEach(([x, y, s], i) => {
          const [x0, y0] = line[Math.max(0, i - 1)],
            [x1, y1] = line[Math.min(line.length - 1, i + 1)];
          const n = Math.hypot(x1 - x0, y1 - y0) || 1,
            half = ((width * s) / 2) * (0.35 + 0.65 * Math.min(1, i / 9));
          left.push([x - ((y1 - y0) / n) * half, y + ((x1 - x0) / n) * half]);
          right.unshift([x + ((y1 - y0) / n) * half, y - ((x1 - x0) / n) * half]);
        });
        const shape = new Path2D();
        [...left, ...right].forEach(([x, y], i) => (i ? shape.lineTo(x, y) : shape.moveTo(x, y)));
        shape.closePath();
        const tip = new Path2D();
        tip.moveTo(end[0] + Math.cos(turn) * head * 1.25, end[1] + Math.sin(turn) * head * 1.25);
        tip.lineTo(end[0] + Math.cos(turn + 2.2) * head, end[1] + Math.sin(turn + 2.2) * head);
        tip.lineTo(end[0] + Math.cos(turn - 2.2) * head, end[1] + Math.sin(turn - 2.2) * head);
        tip.closePath();
        g.save();
        g.globalAlpha = arc.p > 0.5 || arc.chosen ? 1 : 0.62;
        g.fillStyle = COLOUR[arc.who];
        g.fill(shape);
        g.fill(tip);
        if (width > 6) {
          // the light on its upper edge
          g.beginPath();
          right.slice(2, -2).forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
          g.strokeStyle = "rgba(255, 255, 255, .45)";
          g.lineWidth = 1.4;
          g.stroke();
        }
        g.restore();
        if (arc.label) labels.push([arc, line[Math.round(line.length * 0.4)]]);
      }
    for (const [arc, [x, y]] of labels) {
      const u = unit();
      g.globalAlpha = q;
      g.font = `700 ${14 * u}px ${font}`;
      g.textAlign = "center";
      g.textBaseline = "middle";
      const wide = g.measureText(arc.label).width + 16 * u,
        mid = x + arc.side * (wide / 2 - 8 * u); // on its own side
      g.fillStyle = COLOUR[arc.who];
      g.beginPath();
      g.roundRect(mid - wide / 2, y - 12 * u, wide, 24 * u, 6 * u);
      g.fill();
      g.fillStyle = "#fff";
      g.fillText(arc.label, mid, y + u);
      g.globalAlpha = 1;
    }
  }
  function arcs(list, { instant = false } = {}) {
    // { from, to, p, who, side, label, chosen }
    shown = list;
    if (instant || still.matches || !list.length) {
      growing = 1;
      return draw();
    }
    const t0 = performance.now(),
      run = now => {
        if (shown !== list) return;
        growing = Math.min(1, (now - t0) / 560);
        draw();
        if (growing < 1) requestAnimationFrame(run);
      };
    growing = 0;
    requestAnimationFrame(run);
  }

  /* -------------------------------------------- a battle: played, then taken back if needed */
  let acts = [],
    rush = false;
  const waiting = new Set();
  const wait = ms =>
    rush
      ? Promise.resolve()
      : new Promise(done => {
          const go = () => {
            clearTimeout(id);
            waiting.delete(go);
            done();
          };
          const id = setTimeout(go, still.matches ? Math.min(ms, 700) : ms);
          waiting.add(go);
        });
  function hurry(on) {
    // the person does not want to wait
    rush = on;
    if (on) {
      waiting.forEach(go => go());
      acts.forEach(a => a.finish());
    }
  }
  const act = (node, frames, options) => {
    const a = node.animate(frames, { fill: "forwards", easing: "ease-in-out", ...options });
    if (rush || still.matches) a.finish();
    acts.push(a);
  };
  function cut(item) {
    // the card is cut in two and falls
    item.cut = true;
    item.el.classList.add("cut");
    const halves = [
      ["polygon(0 0, 100% 0, 100% 36%, 0 64%)", -1],
      ["polygon(0 64%, 100% 36%, 100% 100%, 0 100%)", 1],
    ].map(([clip, way]) => {
      const half = (item.at.hidden && !item.c.name ? item.back : item.front).cloneNode(true);
      half.classList.add("half");
      half.style.clipPath = clip;
      item.plate.append(half);
      act(
        half,
        [
          { transform: "translateZ(.16rem)", opacity: 1 },
          {
            transform: `translate3d(${way * 0.5}rem, ${way * 0.35}rem, 1.4rem) rotateZ(${way * 5}deg)`,
            opacity: 1,
            offset: 0.3,
          },
          {
            transform: `translate3d(${way * 2.4}rem, ${way * 1.7 + 1.5}rem, .4rem) rotateX(${way * 34}deg) rotateZ(${way * 24}deg)`,
            opacity: 0,
          },
        ],
        { duration: 900, easing: "cubic-bezier(.2, .6, .5, 1)" },
      );
      return half;
    });
    item.halves = halves;
  }
  async function strike(from, to, { own, other, hit }) {
    // own, other: which cards are destroyed
    const a = items.get(from),
      b = items.get(to) || lives[to];
    if (!a || !b) return hit?.();
    const dx = (b.at.x - a.at.x) * 0.86,
      dy = (b.at.y - a.at.y) * (b.at.y < a.at.y ? 0.78 : 0.86);
    const at = (qx, qy, more) => ({
      transform: `translate3d(${rem(a.at.x + dx * qx)}, ${rem(a.at.y + dy * qy)}, 0)`,
      ...more,
    });
    const up = [
      { transform: lifted(a.at.z) },
      { transform: lifted(34), offset: 0.3 },
      { transform: lifted(30), offset: 0.55 },
      { transform: lifted(own ? 14 : a.at.z) },
    ];
    act(a.lift, up, { duration: 1050 });
    act(
      a.el,
      [
        at(0, 0),
        at(-0.07, -0.1, { offset: 0.3, easing: "cubic-bezier(.55, 0, 1, .7)" }),
        at(1, 1, { offset: 0.55 }),
        own ? at(0.86, 0.86) : at(0, 0),
      ],
      { duration: 1050 },
    );
    await wait(560);
    hit?.();
    const ring = el("i", { class: "ring" });
    b.plate.append(ring);
    setTimeout(() => ring.remove(), 600);
    act(
      b.plate,
      [0, -7, 5, -2, 0].map(d => ({ rotate: `${d}deg` })),
      { duration: 380 },
    );
    if (other && b.front) cut(b);
    if (own) cut(a);
    await wait(500);
  }
  async function rewind() {
    // everything goes back to its place
    const all = acts;
    acts = [];
    await Promise.all(
      all.map(a => {
        if (rush || still.matches) return a.cancel();
        a.updatePlaybackRate(-2.6);
        a.play();
        return a.finished.catch(() => {}).then(() => a.cancel());
      }),
    );
    mend();
  }
  function mend() {
    for (const item of items.values())
      if (item.cut) {
        item.halves.forEach(h => h.remove());
        item.cut = false;
        item.el.classList.remove("cut");
      }
  }
  function rewindNow() {
    // before new cards or a new state
    acts.forEach(a => a.cancel());
    acts = [];
    for (const item of items.values()) if (item.cut) item.el.style.visibility = "hidden";
  }
  const verdict = document.getElementById("stamp");
  function stamp(text, who = "") {
    // the verdict, stamped on the table
    verdict.className = who;
    verdict.textContent = text || "";
    if (text && !still.matches)
      verdict.animate(
        [
          { transform: "translate(-50%, -50%) rotate(-7deg) scale(2.1)", opacity: 0 },
          { transform: "translate(-50%, -50%) rotate(-7deg) scale(.94)", opacity: 1, offset: 0.7 },
          { transform: "translate(-50%, -50%) rotate(-7deg) scale(1)" },
        ],
        { duration: 300, easing: "ease-in" },
      );
  }

  addEventListener("resize", () => requestAnimationFrame(draw));
  return {
    items,
    update,
    clear,
    coin,
    coins,
    mark,
    arcs,
    strike,
    rewind,
    stamp,
    wait,
    hurry,
    seal,
    face,
    life,
    lives,
    speak(t, names) {
      words = t;
      lives.them.who.textContent = names.them;
      lives.you.who.textContent = names.you;
    },
    know(cards) {
      catalogue = cards;
    },
    listen(handlers) {
      onHover = handlers.hover;
      onPick = handlers.pick;
    },
  };
})();
