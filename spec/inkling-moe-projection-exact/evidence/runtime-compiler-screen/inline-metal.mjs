import fs from "node:fs";
import path from "node:path";

const [root, output] = process.argv.slice(2);
if (!root || !output) throw Error("Usage: node inline-metal.mjs <Splash runtime directory> <output.metal>");
function inline(file) {
  return fs.readFileSync(file, "utf8").replace(/^\s*#include\s+"([^"]+)"[ \t]*$/gm, (_, name) => {
    const found = [path.resolve(path.dirname(file), name), path.join(root, name)].find(p => fs.existsSync(p));
    if (!found) throw Error("Missing local Metal header: " + name);
    const guard = "KAPLUMBA_INLINE_" + path.relative(root, found).replace(/\W/g, "_");
    return `\n#ifndef ${guard}\n#define ${guard}\n${inline(found)}\n#endif\n`;
  });
}
fs.writeFileSync(output, inline(path.join(root, "metal/kernels/shared/moe_gguf.metal")));
