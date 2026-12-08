import React, { useEffect, useRef, useState } from "react";
import { Send, Plus, Square, Trash2 } from "lucide-react";
import { api } from "../api/client";

const CARD = "bg-[#121215] border border-[#27272A] rounded-lg";
const STORE = "logpulse.advisor.chats";
const SUGGESTIONS = [
  "What is wrong in my logs?",
  "What should I fix first?",
  "Which component has the most problems?",
  "Explain incident INC-0001",
  "How can I improve this system?",
];

const newChat = () => ({ id: String(Date.now()), title: "New conversation", messages: [] });

function loadChats() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE));
    if (Array.isArray(saved) && saved.length) return saved;
  } catch {
    // unreadable history: start over
  }
  return [newChat()];
}

const inline = (text) =>
  text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith("**")) return <strong key={i} className="text-zinc-100">{part.slice(2, -2)}</strong>;
    if (part.startsWith("`")) return <code key={i} className="px-1 rounded bg-[#18181B] text-sky-300">{part.slice(1, -1)}</code>;
    return part;
  });

/** Small renderer for the headings, lists and code blocks the model produces. */
function Markdown({ text }) {
  return text.split("```").map((block, b) =>
    b % 2 ? (
      <pre key={b} className="bg-[#050507] border border-[#27272A] rounded p-2 text-[11px] whitespace-pre-wrap break-words">
        {block.replace(/^\w*\n/, "")}
      </pre>
    ) : (
      <div key={b}>
        {block.split("\n").map((line, i) => {
          const heading = line.match(/^#{1,4}\s+(.*)/);
          const bullet = line.match(/^(\s*)([-*]|\d+\.)\s+(.*)/);
          if (heading) return <div key={i} className="font-semibold text-zinc-100 mt-2">{inline(heading[1])}</div>;
          if (bullet)
            return (
              <div key={i} className="flex gap-2" style={{ paddingLeft: bullet[1].length * 6 }}>
                <span className="text-zinc-500">{/\d/.test(bullet[2]) ? bullet[2] : "•"}</span>
                <span>{inline(bullet[3])}</span>
              </div>
            );
          return line.trim() ? <p key={i}>{inline(line)}</p> : <div key={i} className="h-2" />;
        })}
      </div>
    )
  );
}

export default function Advisor({ onTokenUsage }) {
  const [chats, setChats] = useState(loadChats);
  const [activeId, setActiveId] = useState(() => chats[0].id);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [dataset, setDataset] = useState(null);
  const [llmStatus, setLlmStatus] = useState(null);
  const abort = useRef(null);
  const bottom = useRef(null);
  const chat = chats.find((c) => c.id === activeId) || chats[0];

  useEffect(() => {
    localStorage.setItem(STORE, JSON.stringify(chats.slice(0, 20)));
  }, [chats]);
  useEffect(() => {
    api.advisorDataset().then(setDataset).catch(() => setDataset(null));
    api.advisorStatus().then(setLlmStatus).catch(() => setLlmStatus({ online: false, model: "qwen3:8b" }));
    return () => abort.current?.abort();
  }, []);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "nearest" });
  }, [chat.messages]);

  const update = (id, change) => setChats((all) => all.map((c) => (c.id === id ? change(c) : c)));

  const send = async (text) => {
    const message = text.trim();
    if (!message || busy) return;
    const id = chat.id;
    const history = chat.messages
      .filter((m) => m.content)
      .slice(-6)
      .map(({ role, content }) => ({ role, content: content.slice(0, 8000) }));
    const progress = [...chat.messages].reverse().find((m) => m.progress)?.progress;
    setInput("");
    setBusy(true);
    update(id, (c) => ({
      ...c,
      title: c.messages.length ? c.title : message.slice(0, 40),
      messages: [...c.messages, { role: "user", content: message }, { role: "assistant", content: "" }],
    }));
    const patch = (change) =>
      update(id, (c) => ({
        ...c,
        messages: c.messages.map((m, i) => (i === c.messages.length - 1 ? change(m) : m)),
      }));
    abort.current = new AbortController();
    try {
      await api.advisorChat(
        { message, history, ...(progress && { progress }) },
        (event) => {
          if (event.type === "meta")
            patch((m) => ({
              ...m,
              sources: event.sources,
              progress: event.progress,
              decisionTrace: event.decision_trace,
            }));
          if (event.type === "token") patch((m) => ({ ...m, content: m.content + event.text }));
          if (event.type === "done") {
            patch((m) => ({
              ...m,
              source: event.source,
              tokenUsage: event.token_usage,
              error: event.error,
            }));
            if (event.token_usage?.total_tokens > 0) onTokenUsage?.();
          }
          if (event.type === "error") patch((m) => ({ ...m, error: event.error }));
        },
        abort.current.signal
      );
    } catch (err) {
      patch((m) => ({ ...m, error: err.name === "AbortError" ? "Stopped." : err.message }));
    } finally {
      setBusy(false);
    }
  };

  const doneProblems = [...chat.messages].reverse().find((m) => m.progress)?.progress?.done || [];

  const startNew = () => {
    const fresh = newChat();
    setChats((all) => [fresh, ...all.filter((c) => c.messages.length)]);
    setActiveId(fresh.id);
  };

  const remove = (id) => {
    const rest = chats.filter((c) => c.id !== id);
    const next = rest.length ? rest : [newChat()];
    setChats(next);
    if (id === activeId) setActiveId(next[0].id);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 lg:h-[calc(100vh-150px)]">
      <aside className={`${CARD} lg:col-span-2 p-3 space-y-2 overflow-y-auto`}>
        <button onClick={startNew} disabled={busy} className="w-full flex items-center justify-center gap-1.5 py-1.5 text-xs rounded-md border border-sky-500/30 bg-sky-500/15 text-sky-300 disabled:opacity-50">
          <Plus className="w-3.5 h-3.5" /> New conversation
        </button>
        {chats.map((c) => (
          <div key={c.id} className={`flex items-center gap-1 rounded-md ${c.id === chat.id ? "bg-[#27272A]" : ""}`}>
            <button onClick={() => !busy && setActiveId(c.id)} className="flex-1 text-left truncate px-2 py-1.5 text-[11px] text-zinc-300">
              {c.title}
            </button>
            <button onClick={() => !busy && remove(c.id)} aria-label="Delete conversation" className="px-1.5 text-zinc-600 hover:text-rose-400">
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        ))}
      </aside>

      <section className={`${CARD} lg:col-span-7 flex flex-col min-h-[520px] lg:min-h-0`}>
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {!chat.messages.length && (
            <div className="space-y-3 py-6 text-center">
              <h2 className="text-sm font-semibold text-zinc-100">LogPulse Advisor</h2>
              <p className="text-xs text-zinc-400">
                Ask about the log file you ingested. Runs on a local model; nothing leaves this machine.
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button key={s} onClick={() => send(s)} className="px-2.5 py-1.5 text-[11px] rounded-md border border-[#27272A] bg-[#09090B] text-zinc-300 hover:border-sky-500/40">
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {chat.messages.map((m, i) =>
            m.role === "user" ? (
              <div key={i} className="ml-auto max-w-[80%] w-fit px-3 py-2 rounded-lg bg-sky-500/15 border border-sky-500/30 text-xs text-zinc-100">
                {m.content}
              </div>
            ) : (
              <div key={i} className="text-xs text-zinc-300 leading-relaxed space-y-1">
                {m.content ? <Markdown text={m.content} /> : !m.error && <p className="text-zinc-500">{busy ? "Reading your logs…" : "No answer."}</p>}
                {m.error && !m.source && <p className="text-rose-400">{m.error}</p>}
                {(m.source || m.sources?.length > 0 || m.tokenUsage?.total_tokens > 0 || m.decisionTrace) && (
                  <div className="text-[10px] font-mono-tabular text-zinc-600 pt-1 space-y-0.5">
                    <p>
                      {m.source && `${m.source} · `}
                      {m.tokenUsage?.total_tokens > 0 && (
                        <span className="text-emerald-400/80">
                          {m.tokenUsage.input_tokens} in / {m.tokenUsage.output_tokens} out ({m.tokenUsage.total_tokens} tok) ·{" "}
                        </span>
                      )}
                      context: {(m.sources || []).join(", ")}
                    </p>
                    {m.decisionTrace && (
                      <p className="text-zinc-500">
                        trace: {(m.decisionTrace.route || []).join(" → ")} — {m.decisionTrace.why_chosen}
                      </p>
                    )}
                  </div>
                )}
              </div>
            )
          )}
          <div ref={bottom} />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
          className="border-t border-[#27272A] p-3 flex gap-2"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            maxLength={2000}
            placeholder="Ask about your log, or reply: done · still failing · how? · next"
            className="flex-1 bg-[#09090B] border border-[#27272A] rounded-md px-3 py-2 text-xs text-zinc-100 outline-none focus:border-sky-500/50"
          />
          {busy ? (
            <button type="button" onClick={() => abort.current?.abort()} className="px-3 rounded-md border border-[#27272A] text-zinc-300" aria-label="Stop">
              <Square className="w-3.5 h-3.5" />
            </button>
          ) : (
            <button type="submit" disabled={!input.trim()} className="px-3 rounded-md border border-sky-500/30 bg-sky-500/15 text-sky-300 disabled:opacity-40" aria-label="Send">
              <Send className="w-3.5 h-3.5" />
            </button>
          )}
        </form>
      </section>

      <aside className={`${CARD} lg:col-span-3 p-3 overflow-y-auto space-y-3`}>
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#27272A]">
          <span className="text-[11px] font-medium text-zinc-300">Local AI</span>
          {llmStatus ? (
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#09090B] border border-[#27272A] text-[10px] font-mono-tabular text-zinc-300">
              <span className={`w-1.5 h-1.5 rounded-full ${llmStatus.online ? "bg-emerald-400" : "bg-amber-400"}`} />
              {llmStatus.online ? `${llmStatus.model} ready` : "offline · report-only"}
            </span>
          ) : (
            <span className="text-[10px] font-mono-tabular text-zinc-500">checking…</span>
          )}
        </div>
        <div>
          <h3 className="text-xs font-semibold text-zinc-100">Your ingested log</h3>
          <p className="text-[10px] text-zinc-500">The advisor answers from this file only.</p>
        </div>
        {dataset?.total_lines ? (
          <>
            <div className="text-[11px] text-zinc-300 space-y-0.5">
              <p className="font-mono-tabular text-sky-300 break-all">{(dataset.files || []).join(", ")}</p>
              <p>{dataset.total_lines.toLocaleString()} lines</p>
              <p>{dataset.error_lines.toLocaleString()} errors · {dataset.warning_lines.toLocaleString()} warnings</p>
              <p className="text-zinc-500">{dataset.start} to {dataset.end}</p>
            </div>
            <div>
              <h4 className="text-[11px] font-semibold text-zinc-300 mb-1">Biggest problems (click to ask)</h4>
              {dataset.problems.map((p) => (
                <button
                  key={`${p.service}-${p.message}`}
                  onClick={() => send(`Why is ${p.service} failing with "${p.message.slice(0, 80)}"?`)}
                  className="w-full text-left py-1.5 text-[11px] border-t border-[#27272A] hover:bg-[#18181B]"
                >
                  {doneProblems.includes(`${p.service}|${p.message}`) && (
                    <span className="text-emerald-400">✓ done </span>
                  )}
                  <span className="text-rose-300 font-mono-tabular">{p.count}×</span>{" "}
                  <span className="text-zinc-400">{p.service}</span>
                  <span className="block text-zinc-300 line-clamp-2">{p.message}</span>
                </button>
              ))}
            </div>
          </>
        ) : (
          <p className="text-[11px] text-zinc-500">No log file ingested yet.</p>
        )}
      </aside>
    </div>
  );
}
