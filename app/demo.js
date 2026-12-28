/* What happens on the page: the two parts, the two sides of the table, both languages.
   The table itself is in scene.js, and app/demo.py answers the requests. */
"use strict";

const T = {
  fr: {
    title: "L’agent de duel",
    tabLab: "Qui choisit le mieux\u00a0?",
    tabDuel: "Une partie contre l’agent",
    loading: "Le modèle se charge, moins d’une minute",
    downloading: d => `Premier lancement\u00a0: le modèle se télécharge, ${d.replaceAll(".", ",")}\u00a0Go`,
    reading: v => `Le modèle lit la consigne de la ${v}`,
    ready: m => `${m} est prêt, sur ce PC`,
    error: d => `Le modèle s’est arrêté\u00a0: ${d}`,
    notDownloaded: "Le modèle n’a pas pu être téléchargé. Vérifiez la connexion, puis relancez la démo.",
    gone: "La démo est arrêtée sur ce PC. Relancez-la, la page repartira toute seule.",
    you: "Vous",
    them: "En face",
    hand: n => `${n} en main`,
    deck: "Deck",
    grave: "Cimetière",
    turn: n => `Tour ${n}`,
    phases: { main1: "Principale 1", battle: "Combat", main2: "Principale 2", end: "Fin" },
    monster: "Monstre",
    spell: "Magie",
    trap: "Piège",
    level: n => `niveau ${n}`,
    atk: "en attaque",
    def: "en défense",
    set: "face cachée",
    hidden: "Carte cachée",
    noEffect: "Pas d’effet, seules ses valeurs comptent.",
    unused: "Son effet n’est pas utilisé dans notre moteur, seules ses valeurs comptent.",
    seal: n => `Sa gravure est tracée à partir de ses nombres\u00a0: ${n} pétales pour son niveau.`,
    ask: "Quel est le meilleur coup\u00a0?",
    askSub: "Le modèle réfléchit en même temps que vous.",
    turnOf: n => `À ${n} de choisir.`,
    voted: "Tout le monde a choisi.",
    reveal: "Voir les réponses",
    next: "Combat suivant",
    flip: "Retourner la table",
    unflip: "Revenir au duel",
    skip: "Passer",
    waiting: "attend",
    thinking: s => `lit depuis ${s} s`,
    done: "a répondu",
    stopped: "s’est arrêté",
    plays: (v, i) => `${v} joue le ${i}`,
    same: i => `v1 et v2 jouent le ${i}`,
    waitFor: v => `La ${v} réfléchit encore`,
    noAnswer: "Le modèle n’a pas répondu",
    good: "bon coup",
    bad: "mauvais coup",
    verdicts: {
      "you win the duel": "duel gagné",
      "you lose the duel": "duel perdu",
      "it is a draw": "égalité",
      "you win this battle": "gagné",
      "you lose this battle": "perdu",
      none: "sans effet",
      unknown: "inconnu",
    },
    goods: l =>
      l.length > 1
        ? `Les bons coups d’après le moteur\u00a0: ${l.slice(0, -1).join(", ")} et ${l.at(-1)}.`
        : `Le bon coup d’après le moteur\u00a0: le ${l[0]}.`,
    byRule: "La règle a retiré toutes ses attaques\u00a0: elles ne pouvaient que perdre.",
    ruleNote: "Une règle retire à la v2 les attaques perdantes.",
    removed: "retirée",
    chosen: "choisi",
    noModel: "Choisi sans appeler le modèle",
    reads: "Ce que lit le modèle",
    tokens: n =>
      `Le modèle ne voit pas la table\u00a0: il lit ce texte, coupé ici en ses ${n} jetons (tokens). Un nombre comme 2500 en fait quatre.`,
    notYet: "Le modèle n’a pas encore ouvert cette position.",
    notRead: "Le modèle n’a pas été appelé\u00a0: après la règle, il ne restait que des changements de phase.",
    later: "La v2 lit en plus le résultat de chaque attaque. Son texte se montre après les réponses.",
    reply: "Sa réponse est un seul jeton, le numéro d’un coup. Voici la probabilité qu’il donne à chacun\u00a0:",
    replyWait: "Sa réponse sera un seul jeton\u00a0: le numéro d’un coup.",
    replyLetter:
      "Sa réponse est un seul jeton, la lettre d’un coup. Voici la probabilité qu’il donne à chacune\u00a0:",
    asked:
      "Pas de liste ici\u00a0: après la table, le modèle reçoit la même question pour chaque coup, jugé seul, et répond oui ou non. La v3 joue le coup dont le oui est le plus probable.",
    shown: (n, all) => `On voit ici les ${n} premiers sur ${all}.`,
    left: (n, all) =>
      `${n} ${n > 1 ? "coups" : "coup"} sur ${all} ${n > 1 ? "ne lui ont pas été proposés" : "ne lui a pas été proposé"}\u00a0: perdant, inutile, ou possible plus tard dans le tour.`,
    ruled: l =>
      l.length > 1
        ? `La règle a retiré avant la lecture les coups ${l.slice(0, -1).join(", ")} et ${l.at(-1)}.`
        : `La règle a retiré avant la lecture le coup ${l[0]}.`,
    renumbered: (a, b) => `Son ${a} est le ${b} de la table.`,
    startH: "Une partie contre l’agent",
    startSub: "Une vraie partie sur notre moteur. L’agent met 10 à 30 secondes à choisir un coup.",
    deckOf: "Votre deck",
    yugi: "Dark Magician, pièges",
    kaiba: "Blue-Eyes, attaque",
    against: "Votre adversaire",
    v1: "les valeurs seules",
    v2: "le résultat est écrit",
    v3: "chaque coup est expliqué",
    first: "Qui commence",
    me: "Vous",
    it: "L’agent",
    start: "Commencer la partie",
    yourTurn: "À vous de jouer",
    answer: "Voulez-vous répondre\u00a0?",
    window: {
      summon: a => `L’agent vient d’invoquer ${a}. Vous pouvez activer un piège posé.`,
      attack: (a, b) => `L’agent attaque ${b || "directement"} avec ${a}. Vous pouvez activer un piège posé.`,
    },
    final: (turn, lp) => `Au tour ${turn}. Il reste ${lp} LP au gagnant.`,
    agentThinks: s => `L’agent réfléchit, ${s} s`,
    tip: "Cliquez sur une carte pour voir ses coups.",
    all: "Tous les coups",
    secret: "On y lit aussi sa main.",
    noThought: "Le modèle n’a encore rien eu à choisir dans cette partie.",
    took: s => `Décidé en ${s} s.`,
    news: "Ce que l’agent vient de jouer",
    sure: p => `sûr à ${p}`,
    yes: p => `oui à ${p}`,
    yesAt: p => `oui ${p}`,
    log: "Journal du moteur",
    human: "Vous avez gagné",
    agent: "L’agent a gagné",
    draw: "Égalité",
    again: "Nouvelle partie",
    ended: "La partie s’est arrêtée avec la démo.",
    describe: c =>
      c.name
        ? `${c.name}, ${c.kind === "monster" ? `ATK ${c.atk}, DEF ${c.defense}` : T.fr[c.kind]}${{ attack: ", en attaque", defense: ", en défense", "face-down": ", face cachée" }[c.position] || ""}`
        : "Carte cachée",
  },
  en: {
    title: "The duel agent",
    tabLab: "Who chooses best?",
    tabDuel: "A game against the agent",
    loading: "The model is loading, less than a minute",
    downloading: d => `First start: the model is downloading, ${d}\u00a0GB`,
    reading: v => `The model reads the instructions of ${v}`,
    ready: m => `${m} is ready, on this computer`,
    error: d => `The model stopped: ${d}`,
    notDownloaded: "The model could not be downloaded. Check the network, then start the demo again.",
    gone: "The demo is stopped on this computer. Start it again, the page will go on by itself.",
    you: "You",
    them: "Opponent",
    hand: n => `${n} in hand`,
    deck: "Deck",
    grave: "Graveyard",
    turn: n => `Turn ${n}`,
    phases: { main1: "Main 1", battle: "Battle", main2: "Main 2", end: "End" },
    monster: "Monster",
    spell: "Spell",
    trap: "Trap",
    level: n => `Level ${n}`,
    atk: "attack position",
    def: "defense position",
    set: "face-down",
    hidden: "Hidden card",
    noEffect: "No effect, only its values count.",
    unused: "Its effect is not used in our engine, only its values count.",
    seal: n => `Its engraving is drawn from its numbers: ${n} petals for its Level.`,
    ask: "Which move is the best?",
    askSub: "The model is thinking at the same time as you.",
    turnOf: n => `${n} chooses.`,
    voted: "Everybody has chosen.",
    reveal: "Show the answers",
    next: "Next battle",
    flip: "Turn the table over",
    unflip: "Back to the duel",
    skip: "Skip",
    waiting: "is waiting",
    thinking: s => `reading for ${s} s`,
    done: "has answered",
    stopped: "stopped",
    plays: (v, i) => `${v} plays ${i}`,
    same: i => `v1 and v2 play ${i}`,
    waitFor: v => `${v} is still thinking`,
    noAnswer: "The model did not answer",
    good: "good move",
    bad: "bad move",
    verdicts: {
      "you win the duel": "duel won",
      "you lose the duel": "duel lost",
      "it is a draw": "a draw",
      "you win this battle": "won",
      "you lose this battle": "lost",
      none: "no effect",
      unknown: "unknown",
    },
    goods: l =>
      l.length > 1
        ? `The good moves according to the engine: ${l.slice(0, -1).join(", ")} and ${l.at(-1)}.`
        : `The good move according to the engine: ${l[0]}.`,
    byRule: "The rule removed all its attacks: they could only lose.",
    ruleNote: "A rule removes the losing attacks from v2.",
    removed: "removed",
    chosen: "chosen",
    noModel: "Chosen without the model",
    reads: "What the model reads",
    tokens: n =>
      `The model does not see the table: it reads this text, cut here into its ${n} tokens. A number like 2500 is four of them.`,
    notYet: "The model has not opened this position yet.",
    notRead: "The model was not asked: after the rule, only phase changes were left.",
    later: "v2 also reads the result of each attack. Its text is shown after the answers.",
    reply: "Its answer is one token, the number of a move. This is the probability it gives to each:",
    replyWait: "Its answer will be one token: the number of a move.",
    replyLetter: "Its answer is one token, the letter of a move. This is the probability it gives to each one:",
    asked:
      "No list here: after the board, the model gets the same question for each move, judged alone, and answers yes or no. v3 plays the move with the most probable yes.",
    shown: (n, all) => `These are the first ${n} of ${all}.`,
    left: (n, all) =>
      `${n} of the ${all} moves ${n > 1 ? "were" : "was"} not offered: losing, useless, or still possible later in the turn.`,
    ruled: l =>
      l.length > 1
        ? `Before the reading, the rule removed the moves ${l.slice(0, -1).join(", ")} and ${l.at(-1)}.`
        : `Before the reading, the rule removed the move ${l[0]}.`,
    renumbered: (a, b) => `Its ${a} is number ${b} on the table.`,
    startH: "A game against the agent",
    startSub: "A real game on our engine. The agent takes 10 to 30 seconds to choose a move.",
    deckOf: "Your deck",
    yugi: "Dark Magician, traps",
    kaiba: "Blue-Eyes, attack",
    against: "Your opponent",
    v1: "the values only",
    v2: "the result is written",
    v3: "every move is explained",
    first: "Who starts",
    me: "You",
    it: "The agent",
    start: "Start the game",
    yourTurn: "Your turn",
    answer: "Do you want to respond?",
    window: {
      summon: a => `The agent just summoned ${a}. You may activate a trap you Set.`,
      attack: (a, b) => `The agent attacks ${b || "directly"} with ${a}. You may activate a trap you Set.`,
    },
    final: (turn, lp) => `On turn ${turn}. The winner has ${lp} LP left.`,
    agentThinks: s => `The agent is thinking, ${s} s`,
    tip: "Click on a card to see its moves.",
    all: "All the moves",
    secret: "It also tells its hand.",
    noThought: "The model has had nothing to choose in this game yet.",
    took: s => `Decided in ${s} s.`,
    news: "What the agent just played",
    sure: p => `${p} sure`,
    yes: p => `yes at ${p}`,
    yesAt: p => `yes ${p}`,
    log: "Engine log",
    human: "You won",
    agent: "The agent won",
    draw: "A draw",
    again: "New game",
    ended: "The game ended with the demo.",
    describe: c =>
      c.name
        ? `${c.name}, ${c.kind === "monster" ? `ATK ${c.atk}, DEF ${c.defense}` : T.en[c.kind]}${{ attack: ", attack position", defense: ", defense position", "face-down": ", face-down" }[c.position] || ""}`
        : "Hidden card",
  },
};

const query = new URLSearchParams(location.search),
  $ = s => document.querySelector(s);
let lang = query.get("lang") === "fr" ? "fr" : "en",
  t = T[lang],
  cards = {};
let tab = "lab",
  night = false;
const pct = p =>
  (100 * p).toLocaleString(lang, { maximumFractionDigits: p > 0.1 ? 0 : 1 }) + (lang === "fr" ? "\u00a0%" : "%");
const secs = s => s.toLocaleString(lang, { maximumFractionDigits: 1 });
const over = j => j.state === "done" || j.state === "error";
const pause = ms => new Promise(r => setTimeout(r, ms));
const pill = (text, cls = "") => el("span", { class: `pill ${cls}` }, text);

async function api(path, body) {
  const r = await fetch(
    path,
    body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
function fit() {
  // the scene is drawn for a window of 80 by 37 rem
  document.documentElement.style.fontSize = `${Math.max(9, Math.min(innerWidth / 80, innerHeight / 36.9))}px`;
}
addEventListener("resize", fit);
fit();

/* ------------------------------------------------------------------- 1. who chooses best? */
const people = (query.get("players") || "")
  .split(",")
  .map(s => s.trim())
  .filter(Boolean);
const voters = () => (people.length ? people : [t.you]);
const lab = {
  i: 0,
  data: null,
  votes: {},
  active: 0,
  stage: "choose",
  progress: null,
  answers: null,
  now: null,
  counted: new Set(),
  score: {},
};

async function openPosition(i) {
  const data = await api(`/api/position?i=${i}`);
  Scene.hurry(false);
  Object.assign(lab, {
    data,
    i: data.i,
    votes: {},
    active: 0,
    stage: "choose",
    progress: null,
    answers: null,
    now: null,
  });
  if (tab !== "lab") return;
  Scene.clear();
  Scene.update(data.view, { deal: true });
  drawLab();
  listen(data.i);
}
async function listen(i) {
  // where the agents are, while people choose
  while (lab.i === i && lab.stage === "choose") {
    try {
      lab.progress = await api(`/api/progress?i=${i}`);
    } catch {
      /* the bar above says it */
    }
    if (lab.i !== i || lab.stage !== "choose" || tab !== "lab") return;
    drawReading();
    if (night) drawNight();
    if (lab.progress && Object.values(lab.progress.agents).every(over)) return;
    await pause(700);
  }
}
function vote(index) {
  if (lab.stage !== "choose" || !lab.data || index >= lab.data.moves.length) return;
  lab.votes[lab.active] = index;
  const missing = voters().findIndex((_, k) => !(k in lab.votes));
  if (missing >= 0) lab.active = missing;
  drawLab();
}
async function answersOf(i, version) {
  // asks until this agent has answered
  while (lab.i === i) {
    try {
      lab.answers = await api(`/api/reveal?i=${i}`);
    } catch {
      await pause(1200);
      continue;
    }
    if (over(lab.answers.agents[version])) return lab.answers.agents[version];
    drawLab();
    await pause(500);
  }
}
/* The answers are played on the table one after the other, then taken back: what v1 does, what v2 does. */
async function showdown() {
  const i = lab.i,
    here = () => lab.i === i && tab === "lab";
  lab.stage = "show";
  Scene.hurry(false);
  turn(false);
  let before = null;
  for (const v of ["v1", "v2"]) {
    lab.now = { v };
    drawLab();
    const job = await answersOf(i, v);
    if (!here()) return;
    if (job.state === "done") await perform(v, job, before && before.answer === job.answer, here);
    if (!here()) return;
    before = job;
  }
  lab.stage = "done";
  lab.now = null;
  Scene.hurry(false);
  Scene.stamp(null);
  if (!lab.counted.has(i)) {
    lab.counted.add(i);
    const add = (name, index) => {
      const s = (lab.score[name] ||= [0, 0]);
      s[0] += lab.answers.good.includes(index);
      s[1] += 1;
    };
    voters().forEach((_, k) => {
      if (k in lab.votes) add(k, lab.votes[k]);
    });
    for (const [v, j] of Object.entries(lab.answers.agents)) if (j.state === "done") add(v, j.answer);
  }
  drawLab();
}
async function perform(v, job, again, here) {
  const m = lab.data.moves[job.answer],
    { view } = lab.data,
    facts = lab.answers.results[m.index].facts;
  const good = lab.answers.good.includes(m.index);
  lab.now = { v, job };
  drawLab();
  Scene.arcs(arcsOf(v, job));
  await Scene.wait(900);
  if (!here()) return;
  if (facts && !again) {
    const hit = () => {
      if (facts.dealt) Scene.life("them", view.opponent.lp - facts.dealt);
      if (facts.taken) Scene.life("you", view.you.lp - facts.taken);
    };
    await Scene.strike(m.card, m.targets[0] ?? "them", { own: facts.own_destroyed, other: facts.opp_destroyed, hit });
    if (!here()) return;
  }
  Scene.stamp(`${v}\u00a0: ${good ? t.good : t.bad}`, v);
  await Scene.wait(1700);
  if (!here()) return;
  Scene.stamp(null);
  Scene.arcs([]);
  await Scene.rewind();
  if (here()) {
    Scene.life("them", view.opponent.lp, { instant: true });
    Scene.life("you", view.you.lp, { instant: true });
  }
}
function arcsOf(v, job, least = 0.03) {
  // as wide as the probability given to the attack
  return lab.data.moves
    .filter(m => m.type.endsWith("attack"))
    .map(m => ({
      who: v,
      from: m.card,
      to: m.targets[0] ?? "them",
      side: v === "v1" ? -1 : 1,
      p: job.probs ? job.probs[m.index] : +(m.index === job.answer),
      chosen: m.index === job.answer,
    }))
    .filter(a => a.p >= least || a.chosen)
    .map(a => ({ ...a, label: a.chosen || a.p > 0.15 ? `${v}  ${pct(a.p)}` : null }))
    .sort((a, b) => a.p - b.p);
}
function labCoins() {
  const a = lab.stage === "done" && lab.answers;
  const chose = a
    ? Object.entries(a.agents).filter(([, j]) => j.state === "done")
    : lab.now?.job
      ? [[lab.now.v, lab.now.job]]
      : [];
  Scene.coins(
    lab.data.moves.map(m => ({
      n: m.index,
      on:
        m.type === "attack"
          ? m.targets[0]
          : m.type === "direct_attack"
            ? m.card
            : m.type === "next_phase"
              ? "main2"
              : "end",
      cls: a && a.good.includes(m.index) ? "good" : "",
      tags: [
        ...voters()
          .filter((_, k) => lab.votes[k] === m.index)
          .map(n => [n[0].toUpperCase()]),
        ...(m.card === null ? chose.filter(([, j]) => j.answer === m.index).map(([v]) => [v, v]) : []),
      ],
    })),
  ); // an attack has its arc
}
function odds(v, j, index) {
  // what an agent thought of a move
  if (j.state !== "done") return el("span");
  const mine = j.answer === index ? ` ${v}` : "";
  if (j.masked.includes(index)) return el("span", { class: "odd out", title: t.ruleNote }, t.removed);
  if (!j.probs) return el("span", { class: "odd" + mine, title: t.noModel }, mine ? t.chosen : "");
  return el(
    "span",
    { class: "odd" + mine },
    pct(j.probs[index]),
    el("i", {}, el("i", { class: v, style: `width: ${100 * j.probs[index]}%` })),
  );
}
function labMove(m) {
  const a = lab.stage === "done" && lab.answers,
    good = a && a.good.includes(m.index),
    now = lab.now?.job?.answer === m.index;
  const chose = voters().filter((_, k) => lab.votes[k] === m.index),
    pills = chose.map(n => pill(n));
  if (a) {
    const result = a.results[m.index],
      said = verdict(result) || (good && t.good);
    return el(
      "li",
      {},
      el(
        "div",
        { class: "move", title: result[lang], onpointerenter: () => point(m), onpointerleave: () => point(null) },
        Scene.coin(m.index, good ? "good" : ""),
        el(
          "span",
          {},
          brief(m[lang]),
          said && ", ",
          said && el("span", { class: "verdict" + (good ? " right" : "") }, said),
          chose.length > 0 &&
            el(
              "span",
              { class: "votes flat" },
              chose.map(n => el("i", { title: n }, n[0].toUpperCase())),
            ),
        ),
        ["v1", "v2"].map(v => odds(v, a.agents[v], m.index)),
      ),
    );
  }
  if (now) pills.push(pill(lab.now.v, lab.now.v));
  return el(
    "li",
    {},
    el(
      lab.stage === "choose" ? "button" : "div",
      {
        class: "move" + (now ? " near" : ""),
        "data-n": m.index,
        onclick: lab.stage === "choose" ? () => vote(m.index) : null,
        onpointerenter: () => point(m),
        onpointerleave: () => point(null),
        onfocus: () => point(m),
        onblur: () => point(null),
      },
      Scene.coin(m.index),
      el(
        "span",
        {},
        lab.data.moves.length > 5 ? brief(m[lang]) : m[lang],
        pills.length > 0 && el("span", { class: "who-votes" }, pills),
      ),
    ),
  );
}
const brief = move =>
  move
    .replace(/ \((ATK|DEF)[^)]*\)/g, "")
    .replace("the opponent's ", "")
    .replace(" with your ", " with ")
    .replace(/ (\d)$/, "\u00a0$1"); // the table shows the rest
const verdict = r =>
  r.facts && (t.verdicts[r.en.split(":")[0]] || (r.facts.known ? t.verdicts.none : t.verdicts.unknown));
function point(m) {
  // shows on the table what a move of the list is about
  if (tab === "lab" ? lab.stage === "show" : duel.busy) return;
  Scene.mark({
    aim: m ? m.targets : [],
    picked: m && m.card !== null ? [m.card] : tab === "duel" && duel.pick ? [duel.pick] : [],
  });
  const attack = m && m.type.endsWith("attack");
  const rest = tab === "duel" ? waitingArc() : lab.stage === "done" ? finalArcs() : [];
  Scene.arcs(
    attack ? [{ who: "you", from: m.card, to: m.targets[0] ?? "them", side: 0, p: 0.35, chosen: true }] : rest,
    { instant: true },
  );
}
function finalArcs() {
  // the attack of v1 and the attack of v2, side by side
  const both = ["v1", "v2"].flatMap(v =>
    lab.answers.agents[v].state === "done" ? arcsOf(v, lab.answers.agents[v]).filter(a => a.chosen) : [],
  );
  const x = a => (Scene.items.get(a.to) || Scene.lives[a.to]).at.x;
  if (both.length === 2 && x(both[0]) > x(both[1])) {
    both[0].side = 1;
    both[1].side = -1;
  }
  return both;
}

function drawLab() {
  const d = lab.data;
  if (!d || tab !== "lab") return;
  const a = lab.answers,
    { stage, now } = lab,
    scroll = $(".moves")?.scrollTop || 0;
  const many = voters().length > 1,
    all = voters().every((_, k) => k in lab.votes);
  let title = t.ask,
    sub = !many ? t.askSub : all ? t.voted : t.turnOf(voters()[lab.active]);
  if (stage === "show") {
    title = now.job ? t.plays(now.v, now.job.answer) : t.waitFor(now.v);
    sub = now.job
      ? a.results[now.job.answer][lang] ||
        (now.job.masked.length && !now.job.probs ? t.byRule : d.moves[now.job.answer][lang])
      : "";
  } else if (stage === "done") {
    const ok = Object.entries(a.agents).filter(([, j]) => j.state === "done");
    title = !ok.length
      ? t.noAnswer
      : ok.length === 2 && ok[0][1].answer === ok[1][1].answer
        ? t.same(ok[0][1].answer)
        : ok.map(([v, j]) => t.plays(v, j.answer)).join(", ");
    sub = t.goods(a.good) + (a.agents.v2.masked?.length ? ` ${t.ruleNote}` : "");
  }
  $("#side").className = stage;
  $("#side").replaceChildren(
    el("h2", { role: "status" }, title),
    el("p", { class: "sub" }, sub),
    ...(many && stage !== "done"
      ? [
          el(
            "div",
            { class: "voters" },
            voters().map((n, k) => {
              const chose = k in lab.votes && el("b", {}, String(lab.votes[k]));
              return stage === "choose"
                ? el(
                    "button",
                    {
                      class: "voter",
                      "aria-pressed": String(k === lab.active),
                      onclick: () => {
                        lab.active = k;
                        drawLab();
                      },
                    },
                    n,
                    chose,
                  )
                : el("span", { class: "voter" }, n, chose);
            }),
          ),
        ]
      : []),
    ...(stage === "done"
      ? [el("div", { class: "heads" }, el("b", {}, pill("v1", "v1")), el("b", {}, pill("v2", "v2")))]
      : []),
    el("ol", { class: "moves" + (d.moves.length > 5 ? " tight" : "") }, d.moves.map(labMove)),
    el(
      "div",
      { class: "foot" },
      stage === "choose" || (stage === "show" && !now.job)
        ? el("div", { class: "reading", id: "reading" })
        : el(
            "div",
            { class: "score" },
            Object.entries(lab.score).map(([n, [g, k]]) =>
              el("span", {}, `${voters()[n] ?? n} `, el("b", {}, `${g}/${k}`)),
            ),
          ),
      stage === "choose"
        ? el(
            "button",
            { class: "key", id: "go", disabled: !Object.keys(lab.votes).length, onclick: showdown },
            t.reveal,
          )
        : stage === "show"
          ? el("button", { class: "key", id: "go", onclick: () => Scene.hurry(true) }, t.skip)
          : el("button", { class: "key", id: "go", onclick: () => openPosition(lab.i + 1) }, t.next),
      el("button", { class: "quiet", onclick: () => turn(true) }, t.flip),
    ),
  );
  $(".moves").scrollTop = scroll;
  labCoins();
  drawReading();
  if (stage === "done") Scene.arcs(finalArcs(), { instant: true });
}
let usual = 12; // seconds per decision, from the last ones
function drawReading() {
  const box = $("#reading"),
    p = lab.stage === "choose" ? lab.progress : lab.answers;
  if (!box) return;
  if (!box.firstChild)
    box.append(
      ...["v1", "v2"].map(v => el("div", {}, el("b", {}, v), " ", el("span"), el("i", {}, el("i", { class: v })))),
    );
  ["v1", "v2"].forEach((v, k) => {
    const j = p?.agents[v] || { state: "waiting" };
    if (j.for_s > usual) usual = j.for_s;
    box.children[k].querySelector("span").textContent =
      j.state === "done"
        ? t.done
        : j.state === "error"
          ? t.stopped
          : j.state === "thinking"
            ? t.thinking(Math.round(j.for_s))
            : t.waiting;
    box.children[k].querySelector("i i").style.transform =
      `scaleX(${j.state === "done" ? 1 : j.state === "thinking" ? Math.min(0.95, j.for_s / usual) : 0})`;
  });
}

/* -------------------------------------------------------------- 2. a game against the agent */
const duel = { data: null, note: "", seen: 0, busy: false, pick: null, waiting: null, news: [] };

function startForm() {
  const choice = (name, value, text, small, on) =>
    el("label", {}, el("input", { type: "radio", name, value, checked: on }), text, small && el("small", {}, small));
  return el(
    "form",
    {
      class: "choices",
      onsubmit: async e => {
        e.preventDefault();
        const f = new FormData(e.target);
        begin(
          await api("/api/duel/new", {
            human: f.get("human"),
            version: f.get("version"),
            human_first: f.get("first") === "me",
          }),
        );
      },
    },
    el(
      "fieldset",
      {},
      el("legend", {}, t.deckOf),
      el(
        "div",
        { class: "row" },
        choice("human", "Yugi", "Yugi", t.yugi, true),
        choice("human", "Kaiba", "Kaiba", t.kaiba),
      ),
    ),
    el(
      "fieldset",
      {},
      el("legend", {}, t.against),
      el(
        "div",
        { class: "row" },
        ["v3", "v2", "v1"].map(v => choice("version", v, v, t[v], v === "v3")),
      ),
    ),
    el(
      "fieldset",
      {},
      el("legend", {}, t.first),
      el("div", { class: "row" }, choice("first", "me", t.me, null, true), choice("first", "agent", t.it)),
    ),
    el("div", {}, el("button", { class: "key" }, t.start)),
  );
}
const bare = {
  turn: 1,
  phase: "main1",
  you: { lp: 8000, deck_size: 40, hand: [], monsters: [], spells_traps: [], graveyard: [] },
  opponent: { lp: 8000, deck_size: 40, hand_size: 0, monsters: [], spells_traps: [], graveyard: [] },
};

function names() {
  const d = tab === "duel" && duel.data;
  Scene.speak(t, { you: d ? d.human : t.you, them: d ? d.agent : t.them });
}
function begin(data) {
  // a new game
  Object.assign(duel, { data, note: "", news: data.played });
  goOn();
}
/* The steps of the game are played back in their order, each one ending with what the person sees after it.
   An attack that waits for an answer is only aimed; it is carried out when the answer is known. */
async function playBack(steps, end) {
  duel.busy = true;
  duel.pick = null;
  Scene.mark({ can: [], aim: [], picked: [] });
  for (const s of steps) {
    duel.seen = Math.max(duel.seen, s.n);
    if (s.fr) {
      duel.news = [...duel.news.filter(x => x.n !== s.n), s];
      drawDuel();
    }
    await carryOut(s.view);
    if (s.type.endsWith("attack")) {
      duel.waiting = {
        from: s.card,
        to: s.targets[0] ?? (s.fr ? "you" : "them"),
        who: s.fr ? duel.data.version : "you",
      };
      Scene.arcs(waitingArc());
      await pause(500);
      if (!s.open) await carryOut(s.view);
    } else {
      Scene.arcs([]);
      Scene.update(s.view);
      await pause(s.fr && s.type !== "end_turn" ? 900 : 250);
    }
  }
  if (end) {
    if (end.window?.event !== "attack") await carryOut(end); // else the person has to answer first
    Scene.arcs(waitingArc());
    Scene.update(end);
    await pause(300);
  }
  duel.busy = false;
}
const waitingArc = () => (duel.waiting ? [{ ...duel.waiting, side: 0, p: 0.5, chosen: true }] : []);
function goOn() {
  // shows a game where it is, after a reload or the other part
  const { data: d } = duel,
    w = d.view.window;
  Object.assign(duel, {
    busy: false,
    pick: null,
    seen: d.played.at(-1)?.n || 0,
    waiting: w?.event === "attack" ? { from: w.source, to: w.target ?? "you", who: d.version } : null,
  });
  names();
  Scene.clear();
  Scene.update(d.view, { deal: true });
  Scene.arcs(waitingArc());
  drawDuel();
  track(d.id);
}
async function carryOut(view) {
  // the attack that was waiting
  const w = duel.waiting;
  if (!w) return;
  duel.waiting = null;
  const left = uid => ![...view.you.monsters, ...view.opponent.monsters].some(c => c && c.uid === uid);
  Scene.arcs([]);
  if (Scene.items.has(w.from))
    await Scene.strike(w.from, w.to, {
      own: left(w.from),
      other: typeof w.to === "number" && left(w.to),
      hit: () => {
        Scene.life("you", view.you.lp);
        Scene.life("them", view.opponent.lp);
      },
    });
  Scene.update(view);
}
async function track(id) {
  // follows the game while it is the agent's turn
  const me = (duel.follower = {}),
    on = () => duel.follower === me && duel.data?.id === id && tab === "duel";
  while (on()) {
    const d = duel.data,
      fresh = d.played.filter(s => s.n > duel.seen);
    if (fresh.length || d.thinking_s === null) {
      await playBack(fresh, d.thinking_s === null ? d.view : null);
      if (duel.data !== d) continue;
      drawDuel();
      if (d.thinking_s === null) return;
    }
    await pause(600);
    let next;
    try {
      next = await api(`/api/duel?thoughts=${night ? 1 : 0}`);
    } catch {
      continue;
    }
    if (!on()) return;
    if (!next.id) {
      duel.data = null;
      duel.note = t.ended;
      names();
      Scene.clear();
      Scene.update(bare, { deal: true });
      return drawDuel();
    }
    duel.data = { ...next, thought: next.thought || d.thought };
    drawDuel();
    if (night) drawNight();
  }
}
async function play(index) {
  const d = duel.data;
  if (duel.busy || d.thinking_s !== null) return;
  duel.busy = true;
  duel.pick = null;
  const next = await api("/api/duel/move", { id: d.id, step: d.step, index });
  duel.data = { ...next, thought: d.thought };
  drawDuel();
  await playBack([next.mine], null);
  drawDuel();
  track(d.id);
}
function asked({ window: w, ...view }) {
  // what the agent just did, when the person may respond
  const said = uid => {
    const c = [...view.you.monsters, ...view.opponent.monsters].find(c => c && c.uid === uid);
    return c && (c.name ? `${c.name} (ATK ${c.atk})` : t.hidden);
  };
  return said(w.source) && t.window[w.event] ? t.window[w.event](said(w.source), said(w.target)) : w.description;
}
function duelMove(m) {
  return el(
    "li",
    {},
    el(
      "button",
      {
        class: "move",
        "data-n": m.index,
        onclick: () => play(m.index),
        onpointerenter: () => point(m),
        onpointerleave: () => point(null),
        onfocus: () => point(m),
        onblur: () => point(null),
      },
      Scene.coin(m.index),
      el("span", {}, m[lang]),
    ),
  );
}
function drawDuel() {
  if (tab !== "duel") return;
  const d = duel.data,
    side = $("#side");
  side.className = "";
  if (!d)
    return side.replaceChildren(
      el("h2", {}, t.startH),
      el("p", { class: "sub" }, duel.note || t.startSub),
      startForm(),
    );
  const free = !duel.busy && d.thinking_s === null && !d.winner,
    focus = document.activeElement?.dataset?.n;
  const line =
    d.winner && !duel.busy
      ? t[d.winner]
      : d.stopped
        ? t.agent + " " + t.stopped
        : d.thinking_s !== null
          ? t.agentThinks(Math.round(d.thinking_s))
          : d.view.window
            ? t.answer
            : t.yourTurn;
  const said = duel.news.filter(s => s.type !== "next_phase" && s.type !== "end_turn");
  const last = duel.news.at(-1),
    moves = free
      ? d.moves.filter(m => duel.pick === null || m.card === duel.pick || m.targets.includes(duel.pick))
      : [];
  side.replaceChildren(
    el("h2", { role: "status" }, line),
    el(
      "p",
      { class: "sub" },
      free && d.view.window
        ? asked(d.view)
        : free
          ? t.tip
          : d.winner === "draw"
            ? t.turn(d.view.turn)
            : d.winner
              ? t.final(d.view.turn, (d.winner === "human" ? d.view.you : d.view.opponent).lp.toLocaleString(lang))
              : last
                ? last[lang]
                : "",
    ),
    ...(moves.length ? [el("ol", { class: "moves" + (moves.length > 6 ? " dense" : "") }, moves.map(duelMove))] : []),
    ...(free && duel.pick !== null
      ? [
          el(
            "div",
            {},
            el(
              "button",
              {
                class: "quiet",
                onclick: () => {
                  duel.pick = null;
                  drawDuel();
                },
              },
              t.all,
            ),
          ),
        ]
      : []),
    d.thinking_s !== null && !d.stopped
      ? el(
          "div",
          { class: "reading one" },
          el(
            "i",
            {},
            el("i", { class: d.version, style: `transform: scaleX(${Math.min(0.95, d.thinking_s / usual)})` }),
          ),
        )
      : "",
    el(
      "div",
      { class: "news" },
      said.length ? el("h3", {}, t.news) : null,
      el(
        "ol",
        {},
        said
          .reverse()
          .map(p =>
            el(
              "li",
              {},
              el("b", {}, p[lang]),
              p.sure === null || p.sure === undefined ? "" : `, ${t[p.said_yes ? "yes" : "sure"](pct(p.sure))}`,
            ),
          ),
      ),
      ...(moves.length > 6
        ? []
        : [
            el("h3", {}, t.log),
            el(
              "ol",
              {},
              d.view.log
                .slice(-10)
                .reverse()
                .map(x => el("li", {}, x)),
            ),
          ]),
    ),
    el(
      "div",
      { class: "foot" },
      d.winner && !duel.busy ? el("button", { class: "key", onclick: fresh }, t.again) : null,
      el("button", { class: "quiet", title: t.secret, onclick: () => turn(true) }, t.flip),
      !d.winner && el("button", { class: "quiet", onclick: fresh }, t.again),
    ),
  );
  if (free) {
    Scene.mark({
      can: duel.pick === null ? d.moves.filter(m => m.card !== null).map(m => m.card) : [],
      picked: duel.pick === null ? [] : [duel.pick],
      aim: duel.pick === null ? [] : moves.flatMap(m => m.targets),
    });
    if (focus) side.querySelector(`[data-n="${focus}"]`)?.focus();
  }
  Scene.stamp(d.winner && !duel.busy ? t[d.winner] : null, d.winner === "agent" ? d.version : "");
}
function fresh() {
  duel.data = null;
  duel.note = "";
  duel.news = [];
  names();
  Scene.clear();
  Scene.update(bare, { deal: true });
  drawDuel();
}

function pick(item) {
  // a click on a card of the table
  if (tab === "lab") {
    const on = lab.stage === "choose" ? lab.data.moves.filter(m => (m.targets[0] ?? m.card) === item.uid) : [];
    if (on.length === 1) vote(on[0].index);
    return;
  }
  const d = duel.data;
  if (!d || duel.busy || d.thinking_s !== null) return;
  if (duel.pick !== null && duel.pick !== item.uid) {
    // a target of the card chosen before
    const on = d.moves.filter(m => m.card === duel.pick && m.targets.includes(item.uid));
    if (on.length === 1) return play(on[0].index);
  }
  duel.pick = duel.pick === item.uid || !d.moves.some(m => m.card === item.uid) ? null : item.uid;
  drawDuel();
}

/* ------------------------------------------------- the other side of the table: the text it reads */
const MOST = 12; // moves shown with their probability, the most probable first
let version = "v1",
  shownText = null;
function turn(on) {
  // the table turns over
  if (on === night) return;
  night = on;
  $("#stage").parentElement.classList.toggle("night", on);
  $("#day").inert = on;
  $("#night").inert = !on;
  zoom(null);
  if (!on) return;
  shownText = null;
  version = tab === "duel" && duel.data ? duel.data.version : "v1";
  drawNight();
  if (tab === "duel" && duel.data)
    api("/api/duel?thoughts=1")
      .then(d => {
        if (duel.data?.id === d.id) {
          duel.data.thought = d.thought;
          drawNight();
        }
      })
      .catch(() => {});
}
function drawNight() {
  const inLab = tab === "lab",
    ready = lab.stage !== "choose" && lab.answers;
  const job = inLab ? (ready ? lab.answers.agents[version] : lab.progress?.agents[version]) : duel.data?.thought;
  const text = inLab ? (ready ? job : version === "v1" && lab.progress?.text) || null : job;
  const page = $("#night"),
    pieces = text?.pieces;
  const key = pieces ? pieces.length + pieces.join("").slice(0, 400) + version + lang + over(job || {}) : null;
  if (key && key === shownText) return light(job);
  shownText = key;
  const answered = pieces && job?.probs,
    kept = text?.kept || [],
    asks = answered && text.asks, // v3 outside the battles: one question for each move, and no list
    letters = answered && /^[A-Z]$/.test(text.labels?.[0]);
  const name = j => (letters ? text.labels[j] : j),
    all = kept.length + (job?.masked?.length || 0);
  const why = !pieces && (inLab ? (job?.state === "done" && ready ? t.notRead : t.notYet) : t.noThought);
  page.replaceChildren(
    el(
      "div",
      { class: "top" },
      el(
        "div",
        {},
        el("h2", {}, t.reads),
        el("p", { class: "lead" }, pieces ? t.tokens(pieces.length + (asks || []).flat().length) : why),
      ),
      inLab &&
        el(
          "div",
          { class: "versions" },
          ["v1", "v2"].map(v =>
            el(
              "button",
              {
                class: v,
                "aria-pressed": String(v === version),
                disabled: v === "v2" && !ready,
                title: v === "v2" && !ready ? t.later : null,
                onclick: () => {
                  version = v;
                  shownText = null;
                  drawNight();
                },
              },
              `${v}, ${t[v]}`,
            ),
          ),
        ),
    ),
    el(
      "div",
      { class: `text ${version}`, tabindex: "0" },
      pieces ? tokens(pieces, answered && !asks ? text.labels[kept.indexOf(job.answer)] : null) : null,
      asks &&
        kept
          .map((m, j) => [m, asks[j], job.yes[m]])
          .sort((a, b) => b[2] - a[2])
          .map(([m, ask, yes], k) =>
            el(
              "div",
              { class: "question" + (m === job.answer ? " best" : "") },
              el("b", {}, t.yesAt(pct(yes)), el("span", {}, el("span", { style: `transform: scaleX(${yes})` }))),
              tokens(k ? firstLine(ask) : ask, null), // it ends with the same words for all the moves
            ),
          ),
    ),
    el(
      "div",
      { class: "reply" },
      el(
        "div",
        {},
        el(
          "p",
          {},
          [
            job?.masked?.length && (version === "v3" ? t.left(job.masked.length, all) : t.ruled(job.masked)),
            answered &&
              version !== "v3" &&
              kept.indexOf(job.answer) !== job.answer &&
              t.renumbered(kept.indexOf(job.answer), job.answer),
            !inLab && job && t.took(secs(job.latency_s)),
            asks
              ? t.asked
              : answered
                ? letters
                  ? t.replyLetter
                  : t.reply
                : inLab && !ready
                  ? `${t.replyWait} ${t.later}`
                  : pieces && t.replyWait,
          ]
            .filter(Boolean)
            .join(" "),
          el("span", { class: "shown" }),
        ),
        answered &&
          !asks &&
          el(
            "div",
            { class: `odds ${version}` },
            kept
              .map((m, j) => [m, j, job.probs[m]])
              .sort((a, b) => (kept.length > 9 ? b[2] - a[2] : 0))
              .slice(0, MOST)
              .map(([m, j, p]) =>
                el("span", { class: m === job.answer ? "best" : p < 0.02 ? "low" : "" }, Scene.coin(name(j)), pct(p)),
              ),
          ),
      ),
      el("button", { class: "key", onclick: () => turn(false) }, t.unflip),
    ),
  );
  const box = page.querySelector(".text"), // the text is set as large as the page allows
    tooLong = () => box.scrollWidth > box.clientWidth + 2;
  for (let size = 0.98; size > (asks ? 0.74 : 0.6) && (size === 0.98 || tooLong()); size -= 0.03)
    box.style.fontSize = `${size}rem`;
  while (asks && tooLong() && box.lastElementChild.previousElementSibling?.matches(".question")) {
    // still too long: the question with the least probable yes is left out
    box.lastElementChild.remove();
    const n = box.querySelectorAll(".question").length;
    page.querySelector(".shown").textContent = ` ${t.shown(n, kept.length)}`;
  }
  light(job);
}
function firstLine(pieces) {
  const n = pieces.findIndex(p => p.includes("\n"));
  return n < 0 ? pieces : [...pieces.slice(0, n), pieces[n].split("\n")[0]];
}
function tokens(pieces, chosen) {
  // the results written for v2 and v3, and the line of the chosen label
  const whole = pieces.join(""),
    marks = [];
  for (const m of whole.matchAll(/^(\d+|[A-Za-z]|Move): (?:.*?)( Result: .*)?$/gm)) {
    if (m[2]) marks.push([m.index + m[0].length - m[2].length, m.index + m[0].length, "result"]);
    if (m[1] === chosen) marks.push([m.index, m.index + m[0].length, "chosen"]);
  }
  let at = 0;
  return pieces.map(p => {
    const from = at;
    at += p.length;
    return el(
      "i",
      {
        class: marks
          .filter(([a, b]) => from >= a && from < b && p !== "\n")
          .map(m => m[2])
          .join(" "),
      },
      p,
    );
  });
}
function light(job) {
  // the tokens light up while the model reads
  const box = $("#night .text");
  if (!box) return;
  const reads = !!job && job.state === "thinking",
    all = box.children;
  box.classList.toggle("reads", reads);
  if (reads)
    for (let k = 0, n = Math.floor(all.length * Math.min(0.97, job.for_s / usual)); k < n; k++)
      all[k].classList.add("on");
}

/* ---------------------------------------------------------------------------- the page */
function zoom(item) {
  // the card under the pointer, from close up
  const c = item?.c,
    box = $("#zoom"),
    full = c && cards[c.name];
  box.hidden = !full || night;
  if (box.hidden) return;
  const place = { attack: t.atk, defense: t.def, "face-down": t.set }[c.position];
  box.style.left = item.at.x < -60 ? "36.5rem" : "1.4rem"; // never over the card itself
  box.style.setProperty("--seal", Scene.seal({ ...full, ...c }, 420));
  box.style.setProperty("--edge", `var(--${c.kind})`);
  box.replaceChildren(
    el("h3", {}, c.name),
    el("div", { class: "art" }, c.kind === "monster" ? String(place === t.atk || !place ? c.atk : c.defense) : ""),
    el(
      "p",
      {},
      [t[c.kind], full.level && t.level(full.level), place].filter(Boolean).join(", "),
      c.kind === "monster" ? el("br") : null,
      c.kind === "monster" ? `ATK ${c.atk}, DEF ${c.defense}` : null,
    ),
    el(
      "p",
      {},
      full.engine === "scripted"
        ? full.text
        : c.kind === "monster"
          ? `${full.engine === "vanilla" ? t.unused : t.noEffect} ${t.seal(Math.max(3, full.level))}`
          : "",
    ),
  );
}
let hover = 0;
Scene.listen({
  pick,
  hover: item => {
    clearTimeout(hover);
    if (item) hover = setTimeout(() => zoom(item), 280);
    else zoom(null);
  },
});

function open(name) {
  tab = name;
  Scene.hurry(false);
  for (const n of ["lab", "duel"]) $(`#tab-${n}`).setAttribute("aria-selected", String(n === name));
  if (night) turn(false);
  names();
  Scene.clear();
  $("#side").replaceChildren();
  if (name === "lab") {
    if (!lab.data) return;
    if (lab.stage === "show") lab.stage = "choose"; // left in the middle of the answers
    Scene.update(lab.data.view, { deal: true });
    drawLab();
    listen(lab.i);
  } else if (duel.data) goOn();
  else {
    Scene.update(bare, { deal: true });
    drawDuel();
  }
}
function speak() {
  t = T[lang];
  document.documentElement.lang = lang;
  document.title = t.title;
  document.querySelectorAll("[data-t]").forEach(e => {
    e.textContent = t[e.dataset.t];
  });
  $("#lang").textContent = lang === "fr" ? "EN" : "FR";
  names();
  shownText = null;
}
let alive = true;
async function status() {
  const m = $("#model");
  try {
    const s = await api("/api/status");
    m.textContent =
      s.state === "ready"
        ? t.ready(s.model)
        : s.state === "loading"
          ? t.loading
          : s.state === "downloading"
            ? t.downloading(s.detail)
            : s.state === "reading"
              ? t.reading(s.detail)
              : s.detail.startsWith("ConnectionError")
                ? t.notDownloaded
                : t.error(s.detail);
    m.className = s.state === "ready" ? "" : s.state === "error" ? "error" : "wait";
    if (!alive) location.reload(); // the demo was started again
  } catch {
    m.textContent = t.gone;
    m.className = "error";
    alive = false;
  }
  setTimeout(status, 1500);
}
$("#tab-lab").onclick = () => open("lab");
$("#tab-duel").onclick = () => open("duel");
$("#lang").onclick = () => {
  lang = lang === "fr" ? "en" : "fr";
  speak();
  open(tab);
};
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.altKey || e.metaKey || e.target.matches("input")) return;
  if (e.key.toLowerCase() === "t") turn(!night);
  else if (e.key === "Escape") turn(false);
  else if (night) return;
  else if (tab === "lab" && /^\d$/.test(e.key)) vote(Number(e.key));
  else if (tab === "lab" && e.key === "Enter" && e.target.tagName !== "BUTTON") $("#go:not(:disabled)")?.click();
});
(async () => {
  speak();
  status();
  cards = await api("/api/cards");
  Scene.know(cards);
  const game = await api("/api/duel"); // the page was reloaded during a game
  if (game.id && !game.winner) Object.assign(duel, { data: game, news: game.played });
  $("#tab-lab").setAttribute("aria-selected", "true");
  $("#tab-duel").setAttribute("aria-selected", "false");
  await openPosition(Number(query.get("i")) || 0);
})();
