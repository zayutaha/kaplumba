// spec/studio-boot-warm T1 browser check (test helper): cover shows at load, disappears after the prefix warm-up.
//   NODE_PATH=<selenium node_modules> STUDIO_URL=http://127.0.0.1:18823 node browser.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const { Builder } = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");
(async () => {
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless", "--width=1100", "--height=760").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js = (fn) => driver.executeScript(fn);
  fs.mkdirSync(path.join(__dirname, "results"), { recursive: true });
  try {
    const t0 = Date.now();
    await driver.get(process.env.STUDIO_URL || "http://127.0.0.1:18823");
    const atLoad = await js(() => { const c = document.querySelector("#bootCover"); return c && !c.classList.contains("gone") ? document.querySelector("#bootMsg").textContent : null; });
    console.log("cover at load:", atLoad);
    assert.ok(atLoad, "cover visible at load");
    fs.writeFileSync(path.join(__dirname, "results/cover.png"), await driver.takeScreenshot(), "base64");
    await driver.wait(() => js(() => !document.querySelector("#bootCover")), 150000);
    console.log("cover gone after", Date.now() - t0, "ms");
    fs.writeFileSync(path.join(__dirname, "results/after.png"), await driver.takeScreenshot(), "base64");
    console.log("BOOT OK");
  } finally { await driver.quit(); }
})().catch((e) => { console.error(e); process.exit(1); });
