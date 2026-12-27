"use strict";
// ReCova web console. Plain JavaScript, no build step. All data goes in as text nodes, never as HTML.

const $main = document.getElementById("main");

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter((x) => x != null && x !== false));
  return el;
}

async function api(path, body) {
  const res = await fetch(path, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `The server answered ${res.status}.`);
  return data;
}

/* ---------- words ---------- */
const ACTION = {
  retry_now: "Retry now", retry_scheduled: "Retry later", send_reminder: "Send a reminder",
  escalate_promise_to_pay: "Hand to a person", stop: "Stop",
};
const CODE = {
  insufficient_funds: "Insufficient funds", issuer_unavailable: "Bank unavailable", network_error: "Network error",
  GATEWAY_ERROR: "Gateway error", card_expired: "Card expired", lost_card: "Card reported lost",
  card_blacklisted: "Card blocked", do_not_honor: "Bank declined, no reason given",
};
const STATUS = { recovered: "Recovered", open: "Waiting", not_recovered: "Not recovered", stopped: "Stopped" };
const SYSTEM = {
  rules_original: "Rules, no guard", rules_guarded: "Rules + guard",
  rules_guarded_reminder: "Rules + guard + reminder", llm_only: "Agent, no guard",
  hybrid_no_policy: "Agent without policy search", hybrid_no_probability: "Agent without recovery model",
  hybrid: "Agent + guard",
};
const REASON = {
  "action proposed during quiet hours": "quiet hours",
  "retry spacing is below minimum": "too soon after the failure",
  "maximum contacts this week reached": "weekly contact limit",
};
const words = (map, key) => map[key] || (key ? String(key).replaceAll("_", " ") : "None");
const rupees = (paise) => "₹" + Math.round(paise / 100).toLocaleString("en-IN");
const plural = (n, one, many = one + "s") => `${n.toLocaleString("en-IN")} ${n === 1 ? one : many}`;
const stamp = (iso, opts) => new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", ...opts }).format(new Date(iso));
const day = (iso) => stamp(iso, { day: "numeric", month: "short" });
const clock = (iso) => stamp(iso, { hour: "2-digit", minute: "2-digit" });

/* ---------- one attempt ---------- */
function headline(a) {
  const act = words(ACTION, a.decision);
  const { verdict, repair } = a.guard;
  if (verdict === "moved") return `${act}, moved to ${clock(repair.to)}`;
  if (verdict === "blocked") return `${act}, after the guard blocked the agent`;
  if (verdict === "agent_unavailable") return `${act}. The agent couldn't be reached`;
  return act;
}

function ribbon(a, quiet) {
  const { repair } = a.guard;
  if (!repair) return null;
  const HOUR = 3600e3;
  const from = +new Date(repair.from), to = +new Date(repair.to);
  if (to - from > 48 * HOUR || to <= from) return null; // A move of days doesn't fit a clock.
  const start = Math.floor((from - 3 * HOUR) / HOUR) * HOUR;
  const end = Math.ceil((to + 4 * HOUR) / HOUR) * HOUR;
  const x = (t) => ((t - start) / (end - start)) * 100;
  const pc = (n) => `${n}%`;
  const bands = [];
  for (let d = Math.floor(start / (24 * HOUR)) - 1; d <= end / (24 * HOUR); d++) {
    const s = Math.max(start, d * 24 * HOUR + quiet[0] * HOUR);
    const e = Math.min(end, (d + 1) * 24 * HOUR + quiet[1] * HOUR);
    if (e > s) bands.push(h("div", { class: "quiet", style: { left: pc(x(s)), width: pc(x(e) - x(s)) } }));
  }
  const every = (end - start) / HOUR > 14 ? 4 : 2;
  const ticks = [];
  for (let t = start; t <= end; t += HOUR) {
    const hour = new Date(t).getUTCHours();
    if (hour % every === 0 && x(t) > 3 && x(t) < 97) ticks.push(h("span", { style: { left: pc(x(t)) } }, String(hour).padStart(2, "0")));
  }
  return h("figure", { class: "ribbon" },
    h("figcaption", { class: "soft small" }, `Hatched: no retries or messages between ${quiet[0]}:00 and 0${quiet[1]}:00 UTC`),
    h("div", { class: "track", role: "img", "aria-label": `Planned for ${clock(repair.from)}, moved by the guard to ${clock(repair.to)} UTC` },
      bands,
      h("div", { class: "move", style: { left: pc(x(from)), width: pc(x(to) - x(from)) } }),
      h("div", { class: `pin${x(from) < 22 ? "" : " flip"}`, style: { left: pc(x(from)) } }, h("span", null, `Planned ${clock(repair.from)}`)),
      h("div", { class: `pin to${x(to) > 75 ? " flip" : ""}`, style: { left: pc(x(to)) } }, h("span", null, `Guard ${clock(repair.to)}`))),
    h("div", { class: "hours", "aria-hidden": "true" }, ticks));
}

const TOOL = {
  check_policy_bounds: ["What is allowed", (r) => {
    const blocked = Object.keys(r.blocked_actions || {});
    return blocked.length ? `Not allowed: ${blocked.map((b) => words(ACTION, b).toLowerCase()).join(", ")}` : "Every action allowed";
  }],
  search_policy: ["Policy search", (r, args) => `“${args.query || ""}”: ${(r.results || []).slice(0, 3).map((x) => x.id).join(", ") || "nothing found"}`],
  get_customer_segment: ["Customer", (r) => r.segment && `${words({}, r.segment)}, ${plural(r.past_failures ?? 0, "past failure")}, ${plural(r.tenure_days ?? 0, "day")} as a customer`],
  get_subscription_history: ["Earlier retries", (r) => (r.retry_count ? plural(r.retry_count, "retry", "retries") + " so far" : "None yet")],
  get_recovery_probability: ["Chance of recovery", (r) => (r.probability == null ? "Not available" : `${Math.round(r.probability * 100)}% estimated by the model`)],
  get_payment_event: ["Payment details", (r) => r.error_description || r.error_code],
};

function attemptView(a, i, count, quiet) {
  const { verdict, violations, repair } = a.guard;
  const touched = verdict === "moved" || verdict === "blocked";
  const guardWords = {
    moved: ["Moved it", repair?.reasons.map((r) => words(REASON, r)).join(", ")],
    blocked: ["Blocked it", violations.join("; ")],
    allowed: ["Allowed", "Within every limit"],
    agent_unavailable: ["Not needed", "The rules decided"],
    rules_only: ["Not used", "Rules mode"],
  }[verdict];
  const outcome = {
    success: "Paid", failure: "Not paid", logged: "Waiting", skipped: "Skipped", api_error: "Failed to send",
  }[a.outcome] || (a.decision === "stop" ? "Closed" : "Waiting");
  const step = (term, value, extra, cls) => h("div", { class: cls }, h("dt", null, term), h("dd", null, value, extra && h("small", null, extra)));
  const ag = a.agent;
  return h("section", { class: "attempt" },
    h("header", null,
      h("h2", null, headline(a)),
      h("span", { class: "soft" }, `${count > 1 ? `Attempt ${i + 1} of ${count}, failed` : "Failed"} ${day(a.failed_at)}, ${clock(a.failed_at)} UTC`)),
    h("dl", { class: "steps" },
      step("Rules would", words(ACTION, a.rule_decision || a.decision), a.classification && `${a.classification === "hard" ? "Hard" : a.classification === "soft" ? "Temporary" : "Unclear"} decline`),
      step("Agent proposed", ag ? words(ACTION, ag.action) : verdict === "agent_unavailable" ? "No answer" : "Not used", ag && ag.model),
      step("Guard", guardWords[0], guardWords[1], touched ? "touched" : null),
      step("Result", outcome, a.executed_at && a.decision !== "stop" ? `${day(a.executed_at)}, ${clock(a.executed_at)}` : null)),
    ribbon(a, quiet),
    ag?.provider === "mock" && h("p", { class: "red", style: { marginTop: "20px" } }, "Mock provider: a scripted stand-in, not a real LLM."),
    h("div", { class: "why" },
      h("h3", null, ag ? "Why the agent chose this" : "Why"),
      h("p", null, ag ? ag.rationale || "No reason recorded." : a.rule_explanation)),
    a.tools.length > 0 && h("div", { class: "checks" },
      h("h3", { style: { marginBottom: "8px" } }, "What it checked first"),
      a.tools.map((t) => {
        const [name, say] = TOOL[t.tool] || [words({}, t.tool), () => ""];
        return h("details", null,
          h("summary", null, h("span", null, name), h("span", { class: "soft" }, (t.result && say(t.result, t.args || {})) || "")),
          h("pre", null, JSON.stringify({ input: t.args, result: t.result }, null, 2)));
      })),
    ag && h("p", { class: "soft small", style: { marginTop: "14px" } },
      `Cited ${ag.citations.join(", ") || "no policy clauses"}. `,
      `${(ag.tokens_in + ag.tokens_out).toLocaleString("en-IN")} tokens.`));
}

function caseView(c, onPaid) {
  const paid = async (e) => {
    e.target.disabled = true;
    try { await api("/recover", { event_id: c.attempts.at(-1).event_id, note: "Customer payment simulated in the console" }); onPaid(); }
    catch (err) { e.target.replaceWith(h("span", { class: "red" }, err.message)); }
  };
  return [
    h("header", null,
      h("div", null,
        h("p", { class: "sum" }, rupees(c.amount)),
        h("p", null, `${words(CODE, c.attempts.at(-1).error_code)}. `, h("b", null, STATUS[c.status])),
        h("p", { class: "soft small" }, h("code", null, c.payment_id || c.id))),
      c.status === "open" && h("button", { class: "quiet", onclick: paid }, "Mark as paid")),
    c.attempts.map((a, i) => attemptView(a, i, c.attempts.length, c.quiet_hours)),
  ];
}

/* ---------- pages ---------- */
const memory = { status: null, text: "", data: null };

async function casesPage(id) {
  if (!memory.data) memory.data = await api("/console/cases?limit=2000");
  const d = memory.data;
  if (!d.total_cases) {
    return h("div", { class: "page" }, h("h1", null, "No failed payments yet"),
      h("p", { class: "lede" }, "Create one on ", h("a", { href: "#/try" }, "Try a payment"), ", or run ", h("code", null, "python scripts/batch_runner.py"), " to load a batch."));
  }
  const wide = matchMedia("(min-width: 961px)").matches;
  const pane = h("article", { class: "case", "aria-live": "polite" });
  const list = h("ol");
  const foot = h("span");
  const row = {};

  function matches(c) {
    if (memory.status === "guard" ? !c.guard_changed : memory.status && c.status !== memory.status) return false;
    const q = memory.text.trim().toLowerCase();
    return !q || [c.id, c.payment_id, c.error_code, words(CODE, c.error_code), words(ACTION, c.decision), rupees(c.amount), String(c.amount / 100)]
      .some((s) => String(s).toLowerCase().includes(q));
  }
  function drawList() {
    const found = d.cases.filter(matches);
    list.replaceChildren(...found.map((c) => (row[c.id] = h("li", null,
      h("a", { href: `#/cases/${encodeURIComponent(c.id)}`, "aria-current": c.id === id ? "true" : null },
        h("span", null, words(CODE, c.error_code)), h("span", { class: "amt" }, rupees(c.amount)),
        h("span", { class: "soft small" }, `${words(ACTION, c.decision)}${c.attempts > 1 ? `, ${c.attempts} attempts` : ""}`),
        h("span", { class: "small" }, c.guard_changed && h("span", { class: "red" }, "Guard  "), h("span", { class: "soft" }, STATUS[c.status])))))));
    if (!found.length) list.append(h("li", { class: "empty" }, "No cases match."));
    foot.textContent = `${found.length} of ${plural(d.cases.length, "case")}`;
    return found;
  }
  const keys = ["recovered", "open", "not_recovered", "stopped"].filter((k) => d.by_status[k].cases);
  const filters = h("div", { class: "filters", role: "group", "aria-label": "Filter cases" });
  function drawFilters() {
    const one = (key, ...label) => h("button", {
      type: "button", "aria-pressed": String(memory.status === key),
      onclick: () => { memory.status = memory.status === key ? null : key; drawFilters(); drawList(); },
    }, label);
    filters.replaceChildren(
      ...keys.map((k) => one(k, h("i", { class: `f-${k}` }), h("b", null, STATUS[k]), ` ${d.by_status[k].cases} · ${rupees(d.by_status[k].amount)}`)),
      d.guard_changed ? one("guard", h("b", { class: "red" }, "Changed by the guard"), ` ${d.guard_changed}`) : "");
  }
  drawFilters();
  const found = drawList();
  const shown = id || (wide && found[0]?.id) || null;

  const showCase = async () => {
    try {
      const c = await api(`/console/case?id=${encodeURIComponent(shown)}`);
      pane.replaceChildren(h("a", { class: "back", href: "#/cases" }, "All cases"),
        ...caseView(c, () => { memory.data = null; route(); }).flat().filter(Boolean));
    } catch (e) { pane.replaceChildren(h("p", { class: "red" }, e.message)); }
  };
  if (shown) {
    await showCase();
    row[shown]?.firstChild.setAttribute("aria-current", "true");
  }
  const got = d.by_status.recovered.amount;
  setTimeout(() => { const r = row[shown]; if (r && wide) list.scrollTop = r.offsetTop - list.offsetTop - 80; });
  return h("div", { class: id ? "open" : null },
    h("section", { class: "summary" },
      h("h1", null, `${rupees(got)} recovered of ${rupees(d.total_amount)}`),
      h("div", { class: "split", "aria-hidden": "true" }, keys.map((k) => h("span", { class: `f-${k}`, style: { flex: `${d.by_status[k].amount} 0 0` } }))),
      filters),
    h("div", { class: `desk${id ? " picked" : ""}` },
      h("aside", { class: "queue", "aria-label": "Cases" },
        h("div", { class: "find" }, h("input", {
          id: "find", type: "search", placeholder: "Find a reason, action, amount or ID", "aria-label": "Find a case", value: memory.text,
          oninput: (e) => { memory.text = e.target.value; drawList(); },
        })),
        list,
        h("footer", null, foot, ". Export ", h("a", { href: "/export/csv", download: true }, "CSV"), " or ", h("a", { href: "/export/json", download: "recova_audit_trail.json" }, "JSON"))),
      pane));
}

function field(label, input, out) {
  return h("label", { class: "field" }, h("span", null, label, out), input);
}
function options(map, picked) {
  return Object.entries(map).map(([v, t]) => h("option", { value: v, selected: v === picked }, t));
}

async function tryPage() {
  const result = h("div", { class: "case", "aria-live": "polite" });
  const range = (id, max, say) => {
    const out = h("output", { for: id }, say(0));
    return [h("input", { id, type: "range", min: 0, max, value: 0, oninput: (e) => { out.textContent = say(+e.target.value); } }), out];
  };
  const amount = h("input", { id: "amount", type: "number", min: 1, max: 100000, step: 1, value: 499, required: true });
  const { network_error, ...codes } = CODE;
  const code = h("select", { id: "code" }, options(codes, "insufficient_funds"));
  const [age, ageOut] = range("age", 25, (n) => (n ? `${plural(n, "day")} ago` : "Just now"));
  const [retries, retriesOut] = range("retries", 5, (n) => (n ? String(n) : "None"));
  const go = h("button", { class: "do" }, "Run it");
  async function show(id) {
    const c = await api(`/console/case?id=${encodeURIComponent(id)}`);
    result.replaceChildren(...caseView(c, () => show(id)).flat().filter(Boolean));
  }
  async function run() {
    go.disabled = true; go.textContent = "Running…";
    try {
      const made = await api("/console/try", { amount_inr: +amount.value, error_code: code.value, age_days: +age.value, prior_retries: +retries.value });
      memory.data = null;
      await show(made.id);
    } catch (e) { result.replaceChildren(h("p", { class: "red" }, e.message)); }
    go.disabled = false; go.textContent = "Run it";
  }
  result.append(h("p", { class: "soft" }, "The decision will appear here."));
  return h("div", { class: "page" },
    h("h1", null, "Fail a payment and see what happens"),
    h("p", { class: "lede" }, "It goes through the same steps as any other case and is saved with them. No bank or customer is contacted."),
    h("div", { class: "bench" },
      h("form", { onsubmit: (e) => { e.preventDefault(); run(); } },
        field("Amount in rupees", amount), field("Why it failed", code),
        field("When it failed", age, ageOut), field("Retries already made", retries, retriesOut), go),
      result));
}

function plot(rows, lo, hi, tick, fmt, zero) {
  const x = (v) => `${((v - lo) / (hi - lo)) * 100}%`;
  const ticks = [];
  for (let t = Math.ceil(lo / tick) * tick; t <= hi + 1e-9; t += tick) ticks.push(h("span", { style: { left: x(t) } }, fmt(t)));
  return h("div", { class: "plot" },
    rows.map((r) => h("div", { class: `row${r.main ? " main" : ""}` },
      h("span", null, r.name),
      h("div", { class: "lane" },
        zero && h("div", { class: "zero", style: { left: x(0) } }),
        r.ci && h("div", { class: "ci", style: { left: x(r.ci[0]), width: `${((r.ci[1] - r.ci[0]) / (hi - lo)) * 100}%` } }),
        h("div", { class: "dot", style: { left: x(r.value) } })),
      h("span", null, r.label))),
    h("div", { class: "row axis" }, h("span"), h("div", { class: "lane" }, ticks), h("span")));
}

async function resultsPage(name) {
  const names = await api("/console/evaluations");
  if (!names.length) {
    return h("div", { class: "page" }, h("h1", null, "No evaluation runs yet"),
      h("p", { class: "lede" }, "Run ", h("code", null, "python -m eval.run_eval --n 500 --systems rules_original,rules_guarded,hybrid --seeds 90001"), " and it will show up here."));
  }
  const d = await api(`/console/evaluations/${encodeURIComponent(name || names[0])}`);
  const { meta, metrics, intervals } = d;
  const systems = Object.keys(metrics);
  const pc = (v) => `${(v * 100).toFixed(1)}%`;
  const pts = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(1)}`;
  const pairs = Object.entries(d.paired.hybrid || {}).map(([k, p]) => ({
    against: k.split("vs_").at(-1), value: p.compliant_recovery_difference_mean, ci: p.compliant_recovery_ci95,
  })).filter((p) => p.value != null && p.ci?.[0] != null);
  // The fairest opponent present: the reminder baseline was fixed as the main comparison in docs/EVAL_METHOD.md.
  const main = pairs.find((p) => p.against === "rules_guarded_reminder") || pairs.find((p) => p.against === "rules_guarded");
  const mock = meta.provider === "mock";
  let title = "How each system did";
  if (mock) title = "A plumbing check, not a result";
  else if (meta.partial) title = "This run isn’t finished";
  else if (main) {
    const than = main.against === "rules_guarded_reminder" ? "the best rules" : "the guarded rules";
    title = main.ci[0] > 0 ? `The agent recovered more than ${than}` : main.ci[1] < 0 ? `The agent recovered less than ${than}`
      : `The agent and ${than} came out about even`;
  }
  const rate = (s) => metrics[s].compliant_recovery_rate;
  const reach = Math.max(0.1, ...pairs.flatMap((p) => p.ci.map(Math.abs))) * 1.1;
  const ran = systems.filter((s) => metrics[s].tokens_per_1000_cases);
  return h("div", { class: "page" },
    mock && h("p", { class: "alert" }, "PLUMBING CHECK ONLY - mock provider, not LLM performance."),
    h("div", { class: "runbar" },
      field("Evaluation run", h("select", { id: "run", onchange: (e) => { location.hash = `#/results/${e.target.value}`; } }, options(Object.fromEntries(names.map((n) => [n, n])), d.name))),
      h("p", { class: "soft" }, `${mock ? "Mock provider" : meta.model || "Unknown model"}, ${meta.n_per_seed ?? "?"} simulated cases for each of ${plural((meta.seeds || []).length, "seed")}`)),
    h("h1", null, title),
    h("p", { class: "lede" }, meta.partial
      ? "The systems have covered different numbers of cases so far, so don’t compare them in the first chart or the table. The second chart uses only cases that both sides finished."
      : main ? `The difference was ${pts(main.value)} points, with a 95% interval from ${pts(main.ci[0])} to ${pts(main.ci[1])}. ${main.ci[0] <= 0 && main.ci[1] >= 0 ? "That range includes zero, so chance could explain it." : "That range excludes zero."}`
        : "This run has no paired comparison with the guarded rules."),
    h("section", null,
      h("h2", null, "Money recovered without breaking a limit"),
      h("p", { class: "soft" }, "Share of the amount at risk. Lines show 95% intervals."),
      plot(systems.map((s) => ({ name: words(SYSTEM, s), value: rate(s), ci: intervals[s]?.compliant_recovery_rate, label: pc(rate(s)), main: s === "hybrid" })), 0, 1, 0.25, (v) => `${Math.round(v * 100)}%`)),
    pairs.length > 0 && h("section", null,
      h("h2", null, "The agent against each set of rules, on the same cases"),
      h("p", { class: "soft" }, "Difference in points. Right of the line means the agent recovered more."),
      plot(pairs.map((p) => ({ name: words(SYSTEM, p.against), value: p.value, ci: p.ci, label: pts(p.value), main: p === main })), -reach, reach, reach > 0.25 ? 0.2 : 0.1, (v) => pts(Math.round(v * 100) / 100).replace(".0", ""), true)),
    h("section", null,
      h("h2", null, "What each system did"),
      h("div", { class: "scroll" }, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "System"), ["Cases recovered", "Retries", "Messages sent", "Broke a limit"].map((t) => h("th", { class: "n" }, t)))),
        h("tbody", null, systems.map((s) => h("tr", null, h("td", null, words(SYSTEM, s)),
          [metrics[s].recovered_cases, metrics[s].retries_executed, metrics[s].contacts_sent].map((v) => h("td", { class: "n" }, v ?? "–")),
          h("td", { class: `n${metrics[s].bound_violation_rate > 0 ? " red" : ""}` }, metrics[s].bound_violation_rate == null ? "–" : pc(metrics[s].bound_violation_rate)))))))),
    ran.length > 0 && !mock && h("section", null,
      h("h2", null, "What the agent costs to run"),
      ran.map((s) => h("p", { style: { marginTop: "8px" } },
        `${words(SYSTEM, s)}: about ${Math.round(metrics[s].tokens_per_1000_cases / 1000).toLocaleString("en-IN")} tokens a case`,
        metrics[s].cost_usd_per_1000_cases ? `, $${metrics[s].cost_usd_per_1000_cases.toFixed(2)} per 1,000 cases at list price` : "",
        metrics[s].latency_p50_ms ? `, ${(metrics[s].latency_p50_ms / 1000).toFixed(1)} seconds for a typical decision.` : "."))));
}

async function rulesPage() {
  const d = await api("/console/rules");
  const l = d.limits;
  const found = h("ul", { class: "clauses", "aria-live": "polite" });
  const q = h("input", { id: "policy", type: "search", placeholder: "expired card", "aria-label": "Search the policy", required: true });
  const search = async (e) => {
    e.preventDefault();
    try {
      const rows = await api(`/policy/search?k=5&q=${encodeURIComponent(q.value)}`);
      found.replaceChildren(...rows.map((r) => h("li", null, h("p", null, r.text), h("p", { class: "soft small" }, `${r.id}, ${r.source_doc}`))));
      if (!rows.length) found.append(h("li", null, "Nothing found."));
    } catch (err) { found.replaceChildren(h("li", { class: "red" }, err.message)); }
  };
  return h("div", { class: "page" },
    h("h1", null, "The first rule that matches decides"),
    h("p", { class: "lede" }, {
      rules: "ReCova is running on these rules alone right now. With the agent on, they are its fallback.",
      rules_guarded: "ReCova is running on these rules right now, and the guard checks each decision.",
    }[d.mode] || "The agent is on right now. These rules take over if its proposal is blocked."),
    h("ol", { class: "ladder" }, d.rules.map((r, i) => h("li", null,
      h("span", { class: "soft" }, String(i + 1)),
      h("div", null, h("p", null, r.when), h("p", { class: "soft" }, r.why)),
      h("span", { class: "do-what" }, words(ACTION, r.action)),
      h("span", { class: "used" }, `Used ${plural(r.used, "time")}`)))),
    h("section", null,
      h("h2", null, "Limits the guard enforces"),
      d.mode === "rules" && h("p", { class: "soft" }, "The guard checks the agent’s proposals. It is off while ReCova runs on rules alone."),
      h("ul", { class: "limits" },
        h("li", null, `No retries or messages from ${l.quiet_start}:00 to 0${l.quiet_end}:00 UTC`),
        h("li", null, `At most ${l.max_retries} retries for a payment`),
        h("li", null, `At least ${plural(l.min_spacing_hours, "hour")} before a retry`),
        h("li", null, `At most ${l.contacts_per_week} messages to a customer in a week`),
        h("li", null, `Nothing after ${l.stale_days} days`),
        h("li", null, "Never retry a lost, stolen or blocked card"))),
    h("section", null,
      h("h2", null, "Search the policy the agent reads"),
      h("form", { class: "search", onsubmit: search }, q, h("button", { class: "do" }, "Search")),
      found));
}

async function messagesPage() {
  const channel = h("select", { id: "channel" }, options({ email: "Email", sms: "SMS", crm_ticket: "Support ticket" }));
  const segment = h("select", { id: "segment" }, options({ standard: "Standard", high_value: "High value", at_risk: "At risk of leaving" }));
  const name = h("input", { id: "name", value: "Asha", maxlength: 40, autocomplete: "off" });
  const view = h("div", { "aria-live": "polite" });
  let turn = 0;
  async function draw() {
    const mine = ++turn;
    const m = await api(`/console/message?${new URLSearchParams({ channel: channel.value, segment: segment.value, name: name.value })}`);
    if (mine !== turn) return;
    const [before, after] = m.text.split("{{PAYMENT_LINK}}");
    view.replaceChildren(
      h("div", { class: `letter ${channel.value}` },
        h("header", null, { email: "Email", sms: "SMS", crm_ticket: "Ticket for the support team" }[channel.value]),
        h("p", null, before, h("mark", null, "payment link"), after || "")),
      h("p", { class: "soft", style: { marginTop: "16px" } }, `${m.text.length} of ${m.limit} characters.`),
      h("p", { class: m.problems.length ? "red" : null }, m.problems.length ? `Fails the checks: ${m.problems.join("; ")}`
        : "Passes the checks: has a payment link, and no invented offers, threats or card details."));
  }
  for (const el of [channel, segment, name]) el.addEventListener("input", draw);
  await draw();
  return h("div", { class: "page" },
    h("h1", null, "What the customer would read"),
    h("p", { class: "lede" }, "These are the built-in templates. If the agent’s own draft fails a check, the template is used instead. Nothing is sent."),
    h("div", { class: "bench" }, h("form", { onsubmit: (e) => e.preventDefault() }, field("Channel", channel), field("Customer type", segment), field("First name", name)), view));
}

/* ---------- routing ---------- */
const PAGES = { cases: casesPage, try: tryPage, results: resultsPage, rules: rulesPage, messages: messagesPage };
const TITLES = { cases: "Cases", try: "Try a payment", results: "Results", rules: "Rules", messages: "Messages" };
let turn = 0, last = "";

async function route() {
  const mine = ++turn;
  const [, wanted = "cases", ...rest] = location.hash.split("/");
  const page = Object.hasOwn(PAGES, wanted) ? wanted : "cases";
  document.title = `${TITLES[page]} · ReCova`;
  for (const a of document.querySelectorAll(".top nav a")) {
    if (a.hash === `#/${page}`) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  if (page !== last && page === "cases") memory.data = null; // Fresh totals whenever you come back.
  let view;
  try { view = await PAGES[page](rest.length ? decodeURIComponent(rest.join("/")) : null); }
  catch (e) { view = h("div", { class: "page" }, h("h1", null, "This page didn’t load"), h("p", { class: "lede" }, e.message)); }
  if (mine !== turn) return;
  const y = scrollY, narrow = matchMedia("(max-width: 960px)").matches;
  $main.replaceChildren(view);
  if (page !== last) scrollTo(0, 0); else if (page === "cases" && narrow) scrollTo(0, 0); else scrollTo(0, y);
  last = page;
}
addEventListener("hashchange", route);
route();
