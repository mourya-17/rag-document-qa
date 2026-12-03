import { useEffect, useRef, useState } from "react";
import Message from "./Message.jsx";

export default function ChatPanel({ messages, asking, hasDocuments, llmConfigured, onAsk, onClear }) {
  const [draft, setDraft] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, asking]);

  const submit = () => {
    const question = draft.trim();
    if (!question || asking || !hasDocuments) return;
    setDraft("");
    onAsk(question);
  };

  return (
    <div className="chat">
      <div className="chat-scroll">
        {!llmConfigured && (
          <div className="notice">GROQ_API_KEY is not set on the backend, so answers cannot be generated.</div>
        )}

        {messages.length === 0 && (
          <div className="empty">
            <h2>{hasDocuments ? "Ask about your documents" : "Add a document to get started"}</h2>
            <p className="muted">
              {hasDocuments
                ? "Answers are generated only from your PDFs and cite their sources, e.g. [1]."
                : "Upload a PDF in the sidebar, then ask questions about it."}
            </p>
          </div>
        )}

        {messages.map((m, i) => <Message key={i} message={m} />)}

        {asking && (
          <div className="msg assistant">
            <div className="bubble"><span className="typing"><i /><i /><i /></span></div>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="composer">
        <textarea
          rows={1}
          value={draft}
          placeholder={hasDocuments ? "Ask a question…" : "Upload a PDF first"}
          disabled={!hasDocuments}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <button className="btn primary" onClick={submit} disabled={asking || !draft.trim() || !hasDocuments}>
          Send
        </button>
        {messages.length > 0 && (
          <button className="btn" onClick={onClear} disabled={asking}>Clear</button>
        )}
      </div>
      <p className="hint muted small">Enter to send · Shift+Enter for a new line</p>
    </div>
  );
}
