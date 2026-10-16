import React from "react";
import { createRoot } from "react-dom/client";
import "./index.css";

function App() {
  return <main className="flex h-dvh items-center justify-center">Loading Kaplumba…</main>;
}

const root = document.getElementById("root");
if (!root) throw new Error("Missing application root");
createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
