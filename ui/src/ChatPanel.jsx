import { useState, useRef, useEffect } from "react";
import SourcePreview from "./SourcePreview";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function ChatPanel({ sessionId }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [hoveredCitation, setHoveredCitation] = useState(null);
  const [previewPos, setPreviewPos] = useState({ x: 0, y: 0 });
  const bottomRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendMessage = async () => {
    const q = input.trim();
    if (!q || loading) return;

    setInput("");
    setLoading(true);

    const userMsg = { role: "user", content: q, id: Date.now() };
    const assistantMsg = {
      role: "assistant",
      content: "",
      citations: [],
      streaming: true,
      id: Date.now() + 1,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    try {
      const url = `${API}/ask/stream?question=${encodeURIComponent(q)}`;
      const res = await fetch(url, {
        headers: { "X-Session-ID": sessionId },
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw) continue;
          try {
            const event = JSON.parse(raw);
            if (event.type === "token") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsg.id
                    ? { ...m, content: m.content + event.content }
                    : m
                )
              );
            } else if (event.type === "citations") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsg.id
                    ? { ...m, citations: event.data, streaming: false }
                    : m
                )
              );
            } else if (event.type === "done") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsg.id
                    ? { ...m, streaming: false }
                    : m
                )
              );
            }
          } catch {}
        }
      }
    } catch (e) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsg.id
            ? { ...m, content: "Error: " + e.message, streaming: false }
            : m
        )
      );
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <section className="chat-panel">
      <h2 className="panel-title">Chat</h2>

      <div className="messages">
        {messages.length === 0 && (
          <div className="chat-empty">
            <span>💬</span>
            <p>Upload a document and ask anything about it.</p>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`message message--${msg.role}`}>
            <span className="message-avatar">
              {msg.role === "user" ? "👤" : "🤖"}
            </span>
            <div className="message-body">
              {msg.role === "assistant" ? (
                <AssistantMessage
                  msg={msg}
                  onHoverCitation={(citation, e) => {
                    setHoveredCitation(citation);
                    setPreviewPos({ x: e.clientX, y: e.clientY });
                  }}
                  onLeaveCitation={() => setHoveredCitation(null)}
                />
              ) : (
                <p>{msg.content}</p>
              )}
              {msg.streaming && <span className="cursor-blink">▌</span>}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <div className="chat-input-row">
        <textarea
          ref={inputRef}
          className="chat-input"
          placeholder="Ask a question about your documents…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
          disabled={loading}
        />
        <button
          className="chat-send-btn"
          onClick={sendMessage}
          disabled={loading || !input.trim()}
        >
          {loading ? "…" : "Send"}
        </button>
      </div>

      {hoveredCitation && (
        <SourcePreview citation={hoveredCitation} position={previewPos} />
      )}
    </section>
  );
}

function AssistantMessage({ msg, onHoverCitation, onLeaveCitation }) {
  const { content, citations } = msg;

  if (!citations || citations.length === 0) {
    return <p>{content}</p>;
  }

  // Split into sentences and annotate each with its citation
  return (
    <p>
      {citations.map((cit, i) => (
        <span
          key={i}
          className="cited-sentence"
          onMouseEnter={(e) => onHoverCitation(cit, e)}
          onMouseLeave={onLeaveCitation}
          title={`Source: ${cit.source}`}
        >
          {cit.sentence}{" "}
        </span>
      ))}
    </p>
  );
}
