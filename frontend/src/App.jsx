import { useCallback, useEffect, useState } from "react";
import { askQuestion, deleteDocument, getHealth, listDocuments, uploadDocument } from "./api.js";
import DocumentPanel from "./components/DocumentPanel.jsx";
import SettingsPanel from "./components/SettingsPanel.jsx";
import ChatPanel from "./components/ChatPanel.jsx";

const DEFAULT_SETTINGS = { strategy: "recursive", method: "hybrid", k: 5, useRerank: false };

export default function App() {
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selected, setSelected] = useState([]); // document ids to restrict the search to
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [messages, setMessages] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [banner, setBanner] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([getHealth(), listDocuments()]);
      setHealth(h);
      setDocuments(docs);
      setSelected((current) => current.filter((id) => docs.some((d) => d.id === id)));
      setBanner(null);
    } catch (err) {
      setHealth(null);
      setBanner(err.message);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleUpload = async (file) => {
    setUploading(true);
    setBanner(null);
    try {
      await uploadDocument(file);
      await refresh();
    } catch (err) {
      setBanner(`Could not index ${file.name}: ${err.message}`);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id) => {
    try {
      await deleteDocument(id);
      await refresh();
    } catch (err) {
      setBanner(err.message);
    }
  };

  const toggleSelected = (id) =>
    setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  const handleAsk = async (question) => {
    setMessages((cur) => [...cur, { role: "user", text: question }]);
    setAsking(true);
    try {
      const result = await askQuestion({
        question,
        strategy: settings.strategy,
        method: settings.method,
        k: settings.k,
        use_rerank: settings.useRerank,
        doc_ids: selected.length ? selected : null,
      });
      setMessages((cur) => [
        ...cur,
        { role: "assistant", text: result.answer, sources: result.sources, latency: result.latency_ms },
      ]);
    } catch (err) {
      setMessages((cur) => [...cur, { role: "error", text: err.message }]);
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="app">
      <header className="topbar">
        <button className="icon-btn menu-btn" onClick={() => setSidebarOpen((o) => !o)} aria-label="Toggle sidebar">
          ☰
        </button>
        <h1>📄 RAG Document Q&amp;A</h1>
        <div className="status">
          <span className={`dot ${health ? "ok" : "bad"}`} />
          <span className="status-text">{health ? "Backend connected" : "Backend offline"}</span>
        </div>
      </header>

      {banner && (
        <div className="banner" role="alert">
          {banner}
          <button className="icon-btn" onClick={() => setBanner(null)} aria-label="Dismiss">✕</button>
        </div>
      )}

      <div className="layout">
        <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
          <DocumentPanel
            documents={documents}
            selected={selected}
            uploading={uploading}
            onUpload={handleUpload}
            onDelete={handleDelete}
            onToggle={toggleSelected}
          />
          <SettingsPanel settings={settings} onChange={setSettings} health={health} />
        </aside>

        <main className="main">
          <ChatPanel
            messages={messages}
            asking={asking}
            hasDocuments={documents.length > 0}
            llmConfigured={health ? health.llm_configured : true}
            onAsk={handleAsk}
            onClear={() => setMessages([])}
          />
        </main>
      </div>
    </div>
  );
}
