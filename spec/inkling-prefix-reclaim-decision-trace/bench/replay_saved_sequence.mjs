import fs from "node:fs";

const [bodiesPath, outputPath] = process.argv.slice(2);
if (!bodiesPath || !outputPath) {
  throw new Error("usage: node replay_saved_sequence.mjs REQUEST_BODIES.json OUTPUT.log");
}

const saved = JSON.parse(fs.readFileSync(bodiesPath, "utf8"));
fs.writeFileSync(outputPath, "");
for (let index = 0; index < saved.length; index++) {
  const response = await fetch("http://127.0.0.1:18821/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(saved[index].body),
  });
  fs.appendFileSync(outputPath, `\nREQUEST ${index + 1} STATUS ${response.status}\n`);
  if (!response.ok || !response.body) {
    fs.appendFileSync(outputPath, await response.text());
    throw new Error(`request ${index + 1} failed with HTTP ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    fs.appendFileSync(outputPath, decoder.decode(value, { stream: true }));
  }
  fs.appendFileSync(outputPath, decoder.decode());
}
