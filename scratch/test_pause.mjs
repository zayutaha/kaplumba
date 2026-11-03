const res = await fetch("http://127.0.0.1:9222/json");
const targets = await res.json();
const page = targets.find(t => t.type === "page" && t.url.includes("/chat"));
if (!page) {
  console.error("Page target not found!");
  process.exit(1);
}
console.log("Connecting to:", page.webSocketDebuggerUrl);
const ws = new WebSocket(page.webSocketDebuggerUrl);

ws.onopen = () => {
  console.log("WebSocket connected. Enabling Debugger and pausing...");
  ws.send(JSON.stringify({ id: 1, method: "Debugger.enable" }));
  ws.send(JSON.stringify({ id: 2, method: "Debugger.pause" }));
};

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  console.log("CDP message:", msg.method || `id ${msg.id}`);
  if (msg.method === "Debugger.paused") {
    console.log("PAUSED AT CALL FRAMES:");
    for (const frame of msg.params.callFrames.slice(0, 10)) {
      console.log(`  at ${frame.functionName} (${frame.url}:${frame.location.lineNumber}:${frame.location.columnNumber})`);
    }
    process.exit(0);
  }
};

setTimeout(() => {
  console.error("Timed out waiting for Debugger.paused!");
  process.exit(2);
}, 6000);
