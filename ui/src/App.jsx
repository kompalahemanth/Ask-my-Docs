import { useState, useCallback } from "react";
import UploadPanel from "./UploadPanel";
import ChatPanel from "./ChatPanel";
import "./index.css";

export default function App() {
  const [sessionId] = useState(() => crypto.randomUUID());
  const [uploadedDocs, setUploadedDocs] = useState([]);

  const handleDocUploaded = useCallback((doc) => {
    setUploadedDocs((prev) => {
      const exists = prev.find((d) => d.name === doc.name);
      if (exists) return prev.map((d) => (d.name === doc.name ? doc : d));
      return [...prev, doc];
    });
  }, []);

  return (
    <div className="app-root">
      <header className="app-header">
        <span className="app-logo">📄</span>
        <h1>Ask My Docs</h1>
        <span className="app-subtitle">RAG · BM25 + Vector · Citations</span>
      </header>
      <main className="app-main">
        <UploadPanel onDocUploaded={handleDocUploaded} docs={uploadedDocs} />
        <ChatPanel sessionId={sessionId} />
      </main>
    </div>
  );
}
