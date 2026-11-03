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
  console.log("WebSocket connected. Enabling Runtime and Console...");
  ws.send(JSON.stringify({ id: 1, method: "Runtime.enable" }));
  ws.send(JSON.stringify({ id: 2, method: "Console.enable" }));
  ws.send(JSON.stringify({ id: 3, method: "Page.enable" }));
  setTimeout(() => {
    console.log("Sending Runtime.evaluate...");
    ws.send(JSON.stringify({
      id: 4,
      method: "Runtime.evaluate",
      params: { expression: "document.title" }
    }));
  }, 500);
};

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id === 4) {
    console.log("Runtime.evaluate result:", msg.result);
    process.exit(0);
  }
  if (msg.method === "Console.messageAdded") {
    console.log("Console message:", msg.params.message.text);
  } else if (msg.method === "Runtime.consoleAPICalled") {
    console.log("Console API:", msg.params.type, msg.params.args?.map(a => a.value || a.description));
  } else if (msg.method === "Runtime.exceptionThrown") {
    console.error("Exception thrown:", msg.params.exceptionDetails);
  } else if (msg.id) {
    console.log("Response id", msg.id, msg.result ? "ok" : msg.error);
  }
};

setTimeout(() => {
  console.error("Timed out waiting for Runtime.evaluate response!");
  process.exit(2);
}, 5000);
