import { useRef, useState, useEffect } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function UploadPanel({ onDocUploaded, docs }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);

  // Fetch existing docs on mount
  useEffect(() => {
    fetch(`${API}/documents`)
      .then((r) => r.json())
      .then((data) => {
        data.documents?.forEach((d) => onDocUploaded(d));
      })
      .catch(() => {});
  }, []);

  const uploadFile = async (file) => {
    const allowed = [".pdf", ".md", ".txt", ".text"];
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!allowed.includes(ext)) {
      setError(`Unsupported file type: ${ext}. Allowed: PDF, MD, TXT`);
      return;
    }

    setUploading(true);
    setError(null);
    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(`${API}/upload`, { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }
      const data = await res.json();
      onDocUploaded({ name: data.filename, chunks: data.chunks });
    } catch (e) {
      setError(e.message);
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files);
    files.forEach(uploadFile);
  };

  const onInputChange = (e) => {
    Array.from(e.target.files).forEach(uploadFile);
    e.target.value = "";
  };

  return (
    <aside className="upload-panel">
      <h2 className="panel-title">Documents</h2>

      <div
        className={`drop-zone ${dragging ? "drop-zone--active" : ""} ${uploading ? "drop-zone--uploading" : ""}`}
        onClick={() => !uploading && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.md,.txt,.text"
          multiple
          style={{ display: "none" }}
          onChange={onInputChange}
        />
        {uploading ? (
          <span className="drop-zone-text">⏳ Ingesting…</span>
        ) : (
          <>
            <span className="drop-zone-icon">📂</span>
            <span className="drop-zone-text">
              Drop PDF / MD / TXT here<br />
              <small>or click to browse</small>
            </span>
          </>
        )}
      </div>

      {error && <p className="upload-error">{error}</p>}

      <div className="doc-list">
        {docs.length === 0 ? (
          <p className="doc-list-empty">No documents ingested yet.</p>
        ) : (
          docs.map((doc) => (
            <div key={doc.name} className="doc-item">
              <span className="doc-icon">📄</span>
              <div className="doc-info">
                <span className="doc-name">{doc.name}</span>
                <span className="doc-chunks">{doc.chunks} chunks</span>
              </div>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
