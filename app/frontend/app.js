"use strict";

// Served by the backend itself, so the API is on the same origin. Contract: docs/api.md.
const TEXT = {
  fr: {
    intro: "Posez une question de révision. La réponse cite ses sources, ou l’assistant indique qu’il ne peut pas répondre.",
    modeAsk: "Question libre",
    modeMcq: "QCM",
    question: "Votre question",
    options: "Propositions (au moins deux)",
    pasteHint: "Collez ici le QCM entier : les propositions A à E se remplissent toutes seules.",
    submit: "Obtenir la réponse",
    clear: "Effacer",
    examples: "Essayer un exemple",
    disclaimer: "Prototype de recherche pour la révision. Ne constitue pas un avis médical.",
    sourceNote: "Sources : articles médicaux de Wikipédia en français (CC BY-SA 4.0).",
    needQuestion: "Écrivez d’abord une question.",
    needOptions: "Remplissez au moins deux propositions.",
    waiting: (s) => `Recherche et rédaction en cours : ${s} s. Comptez environ 30 secondes.`,
    ready: "La réponse est affichée.",
    refused: "Pas de réponse",
    reasons: {
      no_context: "Aucun passage correspondant n’a été trouvé.",
      low_score: "Les passages trouvés sont trop éloignés de la question.",
      model_refused: "Les passages trouvés ne contiennent pas la réponse.",
      no_valid_citation: "La réponse produite ne citait aucune source valide. Elle a été écartée.",
      unparsable: "La réponse produite était illisible. Vous pouvez réessayer.",
    },
    picked: "Choisie",
    mcqCaution: "Le choix des propositions est souvent incomplet ou faux. Vérifiez-le dans les sources.",
    cited: "Sources citées",
    found: "Passages consultés",
    others: (n) => `Autres passages consultés (${n})`,
    open: "Ouvrir l’article",
    page: "page",
    version: "version",
    source: "Source",
    time: (s, model) => `Réponse en ${s} s avec ${model}`,
    errorTitle: "La réponse n’a pas pu être obtenue.",
    errorModel: "Le modèle de langue ne répond pas. Vérifiez qu’Ollama est lancé.",
    errorNetwork: "Le serveur ne répond pas. Vérifiez qu’il est lancé.",
    errorInput: "La question n’a pas été acceptée. Vérifiez le texte et les propositions.",
    errorOther: "Une erreur s’est produite sur le serveur.",
    retry: "Réessayer",
    ask: [
      "En dessous de quel taux de plaquettes parle-t-on de thrombopénie ?",
      "Quels sont les cinq paramètres évalués par le score d’Apgar ?",
      "Quelle est la dose de charge du citrate de caféine dans les apnées du prématuré ?",
    ],
  },
  en: {
    intro: "Ask a revision question. The answer cites its sources, or the assistant says that it cannot answer.",
    modeAsk: "Open question",
    modeMcq: "Multiple choice",
    question: "Your question",
    options: "Options (at least two)",
    pasteHint: "Paste the whole question here: options A to E fill in by themselves.",
    submit: "Get the answer",
    clear: "Clear",
    examples: "Try an example",
    disclaimer: "Research prototype for exam revision. Not medical advice.",
    sourceNote: "Sources: medical articles from French Wikipedia (CC BY-SA 4.0).",
    needQuestion: "Write a question first.",
    needOptions: "Fill in at least two options.",
    waiting: (s) => `Searching and writing: ${s} s. This takes about 30 seconds.`,
    ready: "The answer is displayed.",
    refused: "No answer",
    reasons: {
      no_context: "No matching passage was found.",
      low_score: "The passages found are too far from the question.",
      model_refused: "The passages found do not contain the answer.",
      no_valid_citation: "The generated answer cited no valid source, so it was discarded.",
      unparsable: "The generated answer could not be read. You can try again.",
    },
    picked: "Selected",
    mcqCaution: "The selected options are often incomplete or wrong. Check them against the sources.",
    cited: "Cited sources",
    found: "Passages consulted",
    others: (n) => `Other passages consulted (${n})`,
    open: "Open the article",
    page: "page",
    version: "version",
    source: "Source",
    time: (s, model) => `Answered in ${s} s with ${model}`,
    errorTitle: "The answer could not be obtained.",
    errorModel: "The language model is not responding. Check that Ollama is running.",
    errorNetwork: "The server is not responding. Check that it is running.",
    errorInput: "The question was not accepted. Check the text and the options.",
    errorOther: "An error occurred on the server.",
    retry: "Try again",
    ask: [
      "Below what platelet count is thrombocytopenia defined?",
      "What are the five parameters assessed by the Apgar score?",
      "What is the loading dose of caffeine citrate for apnoea of prematurity?",
    ],
  },
  ar: {
    intro: "اطرح سؤال مراجعة. تذكر الإجابة مصادرها، أو يوضح المساعد أنه لا يستطيع الإجابة.",
    modeAsk: "سؤال مفتوح",
    modeMcq: "اختيار من متعدد",
    question: "سؤالك",
    options: "الاقتراحات (اثنان على الأقل)",
    pasteHint: "ألصق السؤال كاملًا هنا: تُملأ الاقتراحات من A إلى E تلقائيًا.",
    submit: "الحصول على الإجابة",
    clear: "مسح",
    examples: "جرّب مثالًا",
    disclaimer: "نموذج بحثي للمراجعة، ولا يُعدّ استشارة طبية.",
    sourceNote: "المصادر: مقالات طبية من ويكيبيديا بالفرنسية (CC BY-SA 4.0).",
    needQuestion: "اكتب سؤالًا أولًا.",
    needOptions: "املأ اقتراحين على الأقل.",
    waiting: (s) => `جارٍ البحث والكتابة: ${s} ث. يستغرق ذلك حوالي 30 ثانية.`,
    ready: "تم عرض الإجابة.",
    refused: "لا توجد إجابة",
    reasons: {
      no_context: "لم يتم العثور على أي مقطع مناسب.",
      low_score: "المقاطع التي تم العثور عليها بعيدة عن السؤال.",
      model_refused: "المقاطع التي تم العثور عليها لا تحتوي على الإجابة.",
      no_valid_citation: "لم تذكر الإجابة أي مصدر صالح، لذلك تم استبعادها.",
      unparsable: "تعذرت قراءة الإجابة. يمكنك المحاولة مرة أخرى.",
    },
    picked: "مختار",
    mcqCaution: "كثيرًا ما تكون الاختيارات ناقصة أو خاطئة. تحقق منها في المصادر.",
    cited: "المصادر المذكورة",
    found: "المقاطع المستعملة",
    others: (n) => `مقاطع أخرى (${n})`,
    open: "فتح المقال",
    page: "صفحة",
    version: "نسخة",
    source: "المصدر",
    time: (s, model) => `أُجيب خلال ${s} ث باستعمال ${model}`,
    errorTitle: "تعذر الحصول على الإجابة.",
    errorModel: "نموذج اللغة لا يستجيب. تأكد من تشغيل Ollama.",
    errorNetwork: "الخادم لا يستجيب. تأكد من تشغيله.",
    errorInput: "لم يُقبل السؤال. تحقق من النص والاقتراحات.",
    errorOther: "حدث خطأ في الخادم.",
    retry: "إعادة المحاولة",
    ask: [
      "ما عدد الصفيحات الذي يعرف دونه نقص الصفيحات؟",
      "ما جرعة التحميل لسترات الكافيين في انقطاع التنفس عند الخديج؟",
    ],
  },
};

// MediQAl, development sample (CC BY 4.0). The exam is in French, so there is one example.
const MCQ_EXAMPLE = {
  question: "Les neuroblastomes sont des tumeurs issues :",
  options: {
    A: "Du squelette vertébral",
    B: "De la médullo-surrénale",
    C: "Du système sympathique pré-vertébral",
    D: "Du parenchyme rénal",
    E: "Des ganglions lymphatiques",
  },
};

const KEYS = ["A", "B", "C", "D", "E"];
const CITATION = /\[([^\[\]\s]+#\d+)\]/g;
const $ = (id) => document.getElementById(id);
const state = { lang: "fr", mode: "ask", busy: false, count: 0 };

/** Build an element. Text is always set as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null));
  return node;
}

function setLang(lang) {
  state.lang = lang;
  const t = TEXT[lang];
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-t]").forEach((n) => { n.textContent = t[n.dataset.t]; });
  document.querySelectorAll("[data-lang]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
  });
  $("form-error").textContent = "";
  renderExamples();
}

function setMode(mode) {
  state.mode = mode;
  $("options").hidden = mode !== "mcq";
  $("paste-hint").hidden = mode !== "mcq";
  document.querySelectorAll("[data-mode]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  });
  $("form-error").textContent = "";
  renderExamples();
}

function renderExamples() {
  const examples = state.mode === "mcq"
    ? [MCQ_EXAMPLE]
    : TEXT[state.lang].ask.map((question) => ({ question }));
  $("examples").replaceChildren(...examples.map((ex) => el("button", {
    type: "button",
    textContent: ex.question,
    dir: "auto",
    onclick: () => {
      $("question").value = ex.question;
      fillOptions(ex.options);
      $("question").focus();
    },
  })));
}

function fillOptions(options = {}) {
  KEYS.forEach((k) => { $(`opt-${k}`).value = options[k] ?? ""; });
}

/** Split a pasted question into its text and its options, or return null if it has none.
 *  The letters must follow each other from A, first at the start of lines, then anywhere. */
function splitMcq(text) {
  const clean = text.replace(/\r/g, "").replace(/\n\s*(?:→|réponses?\s*:|answers?\s*:)[\s\S]*$/i, "");
  for (const before of ["(?:^|\\n)[ \\t]*(?:[-•*][ \\t]*)?", "\\s"]) {
    const marks = [];
    for (const key of KEYS) {
      const from = marks.length ? marks[marks.length - 1].end : 0;
      const found = new RegExp(`${before}${key}[ \\t]*[).:\\-–][ \\t]*(?=\\S)`).exec(clean.slice(from));
      if (!found) break;
      marks.push({ key, start: from + found.index, end: from + found.index + found[0].length });
    }
    if (marks.length < 2) continue;
    const tidy = (s) => s.replace(/\s+/g, " ").trim();
    return {
      question: tidy(clean.slice(0, marks[0].start)),
      options: Object.fromEntries(marks.map((m, i) => [m.key, tidy(clean.slice(m.end, marks[i + 1]?.start))])),
    };
  }
  return null;
}

/** Read the form, or show what is missing and return null. */
function readForm() {
  const t = TEXT[state.lang];
  const question = $("question").value.trim();
  const fail = (message, field) => {
    $("form-error").textContent = message;
    field.focus();
    return null;
  };
  if (!question) return fail(t.needQuestion, $("question"));
  const body = { question, lang: state.lang };
  if (state.mode === "mcq") {
    const filled = KEYS.map((k) => [k, $(`opt-${k}`).value.trim()]).filter(([, v]) => v);
    if (filled.length < 2) {
      return fail(t.needOptions, $(filled.length && filled[0][0] === "A" ? "opt-B" : "opt-A"));
    }
    body.options = Object.fromEntries(filled);
  }
  $("form-error").textContent = "";
  return { path: state.mode === "mcq" ? "/mcq" : "/ask", body };
}

async function send(request) {
  if (state.busy) return;
  state.busy = true;
  $("submit").disabled = true;
  const t = TEXT[request.body.lang];
  const waiting = el("p", { className: "waiting", textContent: t.waiting(0) });
  const content = el("div", {}, waiting);
  const entry = el("article", {
    className: "entry",
    lang: request.body.lang,
    dir: request.body.lang === "ar" ? "rtl" : "ltr",
  }, el("p", { className: "asked", dir: "auto", textContent: request.body.question }), content);
  $("thread").prepend(entry);
  $("status").textContent = t.waiting(0);
  entry.scrollIntoView({ block: "nearest" });

  const start = Date.now();
  const timer = setInterval(() => {
    waiting.textContent = t.waiting(Math.round((Date.now() - start) / 1000));
  }, 1000);
  try {
    const response = await fetch(request.path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request.body),
    });
    if (!response.ok) throw Object.assign(new Error("http"), { status: response.status });
    content.replaceChildren(...renderAnswer(await response.json(), request, t));
    $("status").textContent = t.ready;
  } catch (error) {
    const reason = { 503: t.errorModel, 422: t.errorInput }[error.status]
      ?? (error.status ? t.errorOther : t.errorNetwork);
    const retry = el("button", {
      type: "button",
      className: "retry",
      textContent: t.retry,
      onclick: () => { if (!state.busy) { entry.remove(); send(request); } },
    });
    content.replaceChildren(el("div", { className: "notice" },
      el("p", {}, el("strong", { textContent: t.errorTitle })),
      el("p", { textContent: reason }), retry));
    $("status").textContent = `${t.errorTitle} ${reason}`;
  } finally {
    clearInterval(timer);
    state.busy = false;
    $("submit").disabled = false;
  }
}

function renderAnswer(data, request, t) {
  const prefix = `a${++state.count}`;
  const cited = data.citations
    .map((id) => data.sources.find((s) => s.id === id))
    .filter(Boolean);
  const numbers = new Map(cited.map((s, i) => [s.id, i + 1]));
  const parts = [];

  if (data.refused) {
    parts.push(el("div", { className: "notice" },
      el("p", {}, el("strong", { textContent: t.refused })),
      el("p", { textContent: t.reasons[data.refusal_reason] ?? data.answer })));
  } else {
    if (request.body.options) {
      parts.push(el("ul", { className: "choices" },
        ...Object.entries(request.body.options).map(([key, text]) => {
          const picked = data.selected_options.includes(key);
          return el("li", { className: picked ? "picked" : "" },
            el("span", { className: "box", ariaHidden: "true" }),
            el("span", { className: "letter", textContent: key }),
            el("span", { textContent: text, dir: "auto" }),
            picked ? el("span", { className: "tag", textContent: t.picked }) : null);
        })));
    }
    parts.push(withCitations(data.answer, numbers, prefix, t));
    if (request.body.options) {
      parts.push(el("p", { className: "caution", textContent: t.mcqCaution }));
    }
  }

  if (cited.length) {
    parts.push(el("div", { className: "sources" },
      el("h2", { textContent: t.cited }),
      ...cited.map((s) => renderSource(s, numbers.get(s.id), prefix, t))));
  }
  const others = data.sources.filter((s) => !numbers.has(s.id));
  if (others.length) {
    parts.push(el("details", { className: "others" },
      el("summary", { textContent: cited.length ? t.others(others.length) : `${t.found} (${others.length})` }),
      ...others.map((s) => renderSource(s, null, prefix, t))));
  }
  if (data.model !== "none") {
    parts.push(el("p", {
      className: "meta-line",
      textContent: t.time(Math.round(data.latency_s), data.model.replace(/^\w+:(?=.+:)/, "")),
    }));
  }
  return parts;
}

/** Replace each [passage id] with a numbered link to the source below. */
function withCitations(text, numbers, prefix, t) {
  const p = el("p", { className: "answer", dir: "auto" });
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const n = numbers.get(match[1]);
    if (!n) continue;
    p.append(text.slice(last, match.index), el("a", {
      className: "cite",
      href: `#${prefix}-s${n}`,
      textContent: n,
      ariaLabel: `${t.source} ${n}`,
      onclick: () => { $(`${prefix}-s${n}`).open = true; },
    }));
    last = match.index + match[0].length;
  }
  p.append(text.slice(last));
  return p;
}

function renderSource(s, number, prefix, t) {
  const meta = el("p", { className: "meta" });
  if (/^https?:\/\//.test(s.url ?? "")) {
    meta.append(el("a", { href: s.url, target: "_blank", rel: "noopener", textContent: t.open }));
  }
  const facts = [s.page && `${t.page} ${s.page}`, s.version && `${t.version} ${s.version}`].filter(Boolean);
  if (facts.length) meta.append(`${meta.childNodes.length ? " · " : ""}${facts.join(" · ")}`);
  const summary = el("summary", {},
    number ? el("span", { className: "num", textContent: number }) : null,
    el("span", { textContent: s.title, dir: "auto" }),
    s.section ? el("span", { className: "section", textContent: ` · ${s.section}`, dir: "auto" }) : null);
  const details = el("details", { className: "source" }, summary,
    // The passages are in French whatever the language of the interface.
    el("p", { className: "passage", lang: "fr", dir: "auto", textContent: s.text }), meta);
  if (number) details.id = `${prefix}-s${number}`;
  return details;
}

document.querySelectorAll("[data-lang]").forEach((b) => { b.onclick = () => setLang(b.dataset.lang); });
document.querySelectorAll("[data-mode]").forEach((b) => { b.onclick = () => setMode(b.dataset.mode); });
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const request = readForm();
  if (request) send(request);
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("form").requestSubmit();
});

$("question").addEventListener("paste", (event) => {
  const mcq = splitMcq(event.clipboardData.getData("text/plain"));
  if (!mcq) return;
  event.preventDefault();
  setMode("mcq");
  const box = $("question");
  box.setRangeText(mcq.question, box.selectionStart, box.selectionEnd, "end");
  fillOptions(mcq.options);
});
$("clear").onclick = () => {
  $("question").value = "";
  fillOptions();
  $("form-error").textContent = "";
  $("question").focus();
};

const preferred = (navigator.language || "fr").slice(0, 2);
setLang(TEXT[preferred] ? preferred : "fr");
setMode("ask");
