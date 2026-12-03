import { useRef, useState } from "react";

export default function DocumentPanel({ documents, selected, uploading, onUpload, onDelete, onToggle }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const pick = (file) => {
    if (file) onUpload(file);
    if (inputRef.current) inputRef.current.value = ""; // allow re-selecting the same file
  };

  return (
    <section className="panel">
      <h2>Documents</h2>

      <div
        className={`dropzone ${dragging ? "dragging" : ""} ${uploading ? "busy" : ""}`}
        onClick={() => !uploading && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); if (!uploading) pick(e.dataTransfer.files[0]); }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === "Enter" && !uploading && inputRef.current?.click()}
      >
        {uploading ? (
          <>
            <span className="spinner" /> Indexing… the first upload downloads the embedding model
          </>
        ) : (
          <>Drop a PDF here or <u>browse</u></>
        )}
        <input ref={inputRef} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => pick(e.target.files[0])} />
      </div>

      {documents.length === 0 ? (
        <p className="muted">No documents yet.</p>
      ) : (
        <>
          <p className="muted small">Tick documents to limit answers to them (none ticked = search all).</p>
          <ul className="doc-list">
            {documents.map((doc) => (
              <li key={doc.id}>
                <label className="doc-item">
                  <input type="checkbox" checked={selected.includes(doc.id)} onChange={() => onToggle(doc.id)} />
                  <span className="doc-name" title={doc.source}>{doc.source}</span>
                  <span className="muted small">{doc.chunks} chunks</span>
                </label>
                <button className="icon-btn" onClick={() => onDelete(doc.id)} aria-label={`Delete ${doc.source}`} title="Delete">
                  ✕
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
