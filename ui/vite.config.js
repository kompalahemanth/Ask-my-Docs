import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      "/ask": "http://localhost:8000",
      "/upload": "http://localhost:8000",
      "/documents": "http://localhost:8000",
      "/history": "http://localhost:8000",
      "/session": "http://localhost:8000",
      "/health": "http://localhost:8000",
    },
  },
});
