export default function SettingsPanel({ settings, onChange, health }) {
  const set = (patch) => onChange({ ...settings, ...patch });
  const rerankAvailable = Boolean(health && health.rerank_available);

  return (
    <section className="panel">
      <h2>Retrieval settings</h2>

      <label className="field">
        <span>Chunking</span>
        <select value={settings.strategy} onChange={(e) => set({ strategy: e.target.value })}>
          <option value="recursive">Recursive</option>
          <option value="fixed">Fixed size</option>
        </select>
      </label>

      <label className="field">
        <span>Retrieval</span>
        <select value={settings.method} onChange={(e) => set({ method: e.target.value })}>
          <option value="hybrid">Hybrid (dense + BM25)</option>
          <option value="dense">Dense only</option>
          <option value="bm25">BM25 only</option>
        </select>
      </label>

      <label className="field">
        <span>Passages used: {settings.k}</span>
        <input type="range" min="1" max="10" value={settings.k} onChange={(e) => set({ k: Number(e.target.value) })} />
      </label>

      <label className={`check ${rerankAvailable ? "" : "disabled"}`} title={rerankAvailable ? "" : "Add COHERE_API_KEY to .env to enable"}>
        <input
          type="checkbox"
          disabled={!rerankAvailable}
          checked={settings.useRerank && rerankAvailable}
          onChange={(e) => set({ useRerank: e.target.checked })}
        />
        Rerank with Cohere
      </label>
    </section>
  );
}
