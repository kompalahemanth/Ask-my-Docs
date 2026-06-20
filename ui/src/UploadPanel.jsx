import { useRef, useState, useEffect } from "react";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function UploadPanel({ onDocUploaded, docs }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);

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
      setError(`Unsupported file type: ${ext}`);
      return;
    }

    setUploading(true);
    setError(null);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(`${API}/upload`, {
        method: "POST",
        body: form,
      });

      // IMPORTANT: safe parsing
      let data;
      try {
        data = await res.json();
      } catch {
        throw new Error("Server returned invalid response");
      }

      if (!res.ok || data.status === "error") {
        throw new Error(data.message || "Upload failed");
      }

      onDocUploaded({
        name: data.filename,
        chunks: data.chunks,
      });

    } catch (e) {
      setError(e.message);
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    Array.from(e.dataTransfer.files).forEach(uploadFile);
  };

  const onInputChange = (e) => {
    Array.from(e.target.files).forEach(uploadFile);
    e.target.value = "";
  };

  return (
    <aside className="upload-panel">
      <h2 className="panel-title">Documents</h2>

      <div
        className={`drop-zone ${dragging ? "active" : ""} ${uploading ? "uploading" : ""}`}
        onClick={() => !uploading && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.md,.txt,.text"
          style={{ display: "none" }}
          onChange={onInputChange}
        />

        {uploading ? (
          <p>Uploading & Processing...</p>
        ) : (
          <p>
            📂 Drop files here or click to upload
          </p>
        )}
      </div>

      {error && <p style={{ color: "red" }}>{error}</p>}

      <div className="doc-list">
        {docs.length === 0 ? (
          <p>No documents yet</p>
        ) : (
          docs.map((doc) => (
            <div key={doc.name}>
              📄 {doc.name} ({doc.chunks} chunks)
            </div>
          ))
        )}
      </div>
    </aside>
  );
}