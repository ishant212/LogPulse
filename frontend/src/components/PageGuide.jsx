import React, { useState } from "react";
import { Info, ChevronDown, ChevronUp } from "lucide-react";

const GUIDES = {
  explore: {
    title: "What is happening in your system?",
    intro: "Everything read from your log file: how busy it is, how many errors there are, and which parts are unhealthy.",
    points: [
      ["Top cards", "Quick totals for the whole file."],
      ["Big chart", "Each point is one minute. Blue is how many lines were written, red is the share that were errors."],
      ["Component health", "One card per part of the system. Red means more than 5% of its lines are errors. Click one to see only its logs."],
      ["Message types", "Similar lines grouped together. <*> marks a part that changes, such as a number or address."],
      ["Log lines", "The raw lines. Click one for its details."],
    ],
  },
  anomalies: {
    title: "Which moments look wrong, and why?",
    intro: "An anomaly is a one-minute slice of logs that behaves unlike normal. Pick one on the left to see the reason and the proof.",
    points: [
      ["Severity", "Critical and High need attention first. Low is often harmless."],
      ["Combined score", "0–100%. Higher means more unusual. It is not the chance of a failure."],
      ["Why it was flagged", "Plain explanation first, with the exact detector output underneath."],
      ["Explain with AI", "A local AI model suggests a cause and next steps. It can be wrong, so check the log lines."],
      ["Log lines", "The real lines from your file that support the finding."],
    ],
  },
  graph: {
    title: "Are these problems connected?",
    intro: "Shows which services had trouble at about the same time, which one probably started it, and where a measure is heading.",
    points: [
      ["Graph", "Each box is a service. An arrow points from the likely source to the affected service, with confidence and delay."],
      ["Evidence graph", "Links each service to its unusual minutes and the log lines that show the problem."],
      ["Correlated groups", "Anomalies that happened close together. Click one to focus on it."],
      ["Forecast chart", "Solid blue is what happened, dashed blue is the simple projection, grey is what really happened next."],
      ["Usual limit", "A level the service rarely passes (95% of the time it stays below)."],
      ["Remember", "A link means 'probably related', not proven cause."],
    ],
  },
  predictions: {
    title: "What could go wrong next, and what should we do?",
    intro: "A risk rating for each service from its recent trend, with suggested actions.",
    points: [
      ["High / Medium / Low", "How urgent it is to look at the service."],
      ["Risk score", "0 to 1. A rule-based rating, not a probability."],
      ["Time to breach", "Minutes until a measure passes its warning limit, if the trend continues."],
      ["Confidence", "How much data supports the rating. Below 50% means treat it with caution."],
      ["Updates", "Recalculated each time you upload a log file."],
    ],
  },
  advisor: {
    title: "Ask about your log file",
    intro: "The advisor reads only the file you ingested and tells you what is wrong and what to do.",
    points: [
      ["Facts first", "Counts, messages, line numbers and advice are worked out by code from your file."],
      ["Advisor's view", "A short comment from a local AI model. It can be wrong."],
      ["Your ingested log", "The panel on the right shows which file is being discussed."],
    ],
  },
};

const KEY = "logpulse.guide.";

function Guide({ tab, summary }) {
  const guide = GUIDES[tab];
  const [open, setOpen] = useState(() => {
    const saved = localStorage.getItem(KEY + tab);
    return saved === null ? tab !== "advisor" : saved === "open";
  });
  const toggle = () => {
    localStorage.setItem(KEY + tab, open ? "closed" : "open");
    setOpen(!open);
  };

  return (
    <section className="mb-4 bg-[#0c1420] border border-sky-500/25 rounded-lg p-4">
      <div className="flex items-start gap-3">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <div className="flex-1 min-w-0">
          <h2 className="text-sm font-semibold text-zinc-100">{guide.title}</h2>
          <p className="text-xs text-zinc-400 mt-0.5">{guide.intro}</p>
          {summary && <p className="text-xs text-sky-200 mt-2">In short: {summary}</p>}
        </div>
        <button onClick={toggle} aria-expanded={open} className="flex items-center gap-1 text-[11px] text-sky-300 shrink-0">
          How to read this {open ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
        </button>
      </div>
      {open && (
        <dl className="mt-3 pl-7 grid gap-x-6 gap-y-1.5 md:grid-cols-2">
          {guide.points.map(([term, meaning]) => (
            <div key={term} className="text-[11px]">
              <dt className="inline font-semibold text-zinc-200">{term}: </dt>
              <dd className="inline text-zinc-400">{meaning}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}

export default function PageGuide({ tab, summary }) {
  return <Guide key={tab} tab={tab} summary={summary} />;
}
