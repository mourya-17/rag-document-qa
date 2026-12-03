import { useState } from "react";

// Turn "[1]" markers in the answer into clickable citation chips.
function AnswerText({ text, sourceCount, onCite }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer">
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        const index = match ? Number(match[1]) : null;
        if (index && index >= 1 && index <= sourceCount) {
          return (
            <button key={i} className="cite" onClick={() => onCite(index - 1)} title={`Show source ${index}`}>
              {index}
            </button>
          );
        }
        return <span key={i}>{part}</span>;
      })}
    </p>
  );
}

function Source({ source, number, open, onToggle }) {
  return (
    <div className={`source ${open ? "open" : ""}`}>
      <button className="source-head" onClick={onToggle} aria-expanded={open}>
        <span className="source-num">{number}</span>
        <span className="source-title">{source.source}, page {source.page}</span>
        <span className="muted small">score {source.score.toFixed(3)}</span>
      </button>
      {open && <p className="source-text">{source.text}</p>}
    </div>
  );
}

export default function Message({ message }) {
  const [openIndex, setOpenIndex] = useState(null);

  if (message.role === "user") {
    return <div className="msg user"><div className="bubble">{message.text}</div></div>;
  }
  if (message.role === "error") {
    return <div className="msg assistant"><div className="bubble error">⚠ {message.text}</div></div>;
  }

  const sources = message.sources || [];
  return (
    <div className="msg assistant">
      <div className="bubble">
        <AnswerText
          text={message.text}
          sourceCount={sources.length}
          onCite={(i) => setOpenIndex((cur) => (cur === i ? null : i))}
        />
        {message.latency && (
          <p className="muted small">
            retrieval {Math.round(message.latency.retrieval)} ms · generation {Math.round(message.latency.generation)} ms
          </p>
        )}
        {sources.length > 0 && (
          <div className="sources">
            <p className="muted small">Sources</p>
            {sources.map((s, i) => (
              <Source
                key={s.id}
                source={s}
                number={i + 1}
                open={openIndex === i}
                onToggle={() => setOpenIndex((cur) => (cur === i ? null : i))}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
