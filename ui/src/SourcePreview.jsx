import { useEffect, useRef } from "react";

export default function SourcePreview({ citation, position }) {
  const ref = useRef(null);

  useEffect(() => {
    if (!ref.current) return;
    const el = ref.current;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const rect = el.getBoundingClientRect();

    // Nudge left if overflowing right edge
    if (position.x + rect.width > vw - 16) {
      el.style.left = `${vw - rect.width - 16}px`;
    } else {
      el.style.left = `${position.x}px`;
    }
    // Nudge up if overflowing bottom
    if (position.y + rect.height > vh - 16) {
      el.style.top = `${position.y - rect.height - 8}px`;
    } else {
      el.style.top = `${position.y + 12}px`;
    }
  }, [position]);

  return (
    <div
      ref={ref}
      className="source-preview"
      style={{ position: "fixed", left: position.x, top: position.y + 12 }}
    >
      <div className="source-preview-header">
        <span className="source-preview-icon">📄</span>
        <strong className="source-preview-name">{citation.source || "Source"}</strong>
        <span className="source-preview-sim">
          {Math.round((citation.similarity || 0) * 100)}% match
        </span>
      </div>
      <p className="source-preview-text">{citation.chunk_text}</p>
    </div>
  );
}
