// spec/studio-image-downscale T4 browser check (test helper): attach images, check what the page will send.
//   NODE_PATH=<selenium node_modules> STUDIO_URL=http://127.0.0.1:18823 IMGQ=<dir> node browser.cjs
const assert = require("node:assert/strict");
const path = require("node:path");
const { Builder } = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");
(async () => {
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const page = (code) => driver.executeScript((c) => { const t = document.createElement("script"); t.textContent = "window.__t = JSON.stringify((() => (" + c + "))());"; document.head.append(t); t.remove(); return JSON.parse(window.__t); }, code);
  try {
    await driver.get(process.env.STUDIO_URL || "http://127.0.0.1:18823");
    await driver.wait(() => driver.executeScript(() => !document.querySelector("#bootCover")), 150000);
    const dir = process.env.IMGQ;
    const cases = [["p2_full.jpg", "image/jpeg", 1536], ["small.jpg", "image/jpeg", 1000], ["big.png", "image/png", 1536]];
    for (const [name, mime, long] of cases) {
      await page("(() => { files.length = 0; return 1; })()");
      await driver.findElement({ css: 'input[type="file"]' }).sendKeys(path.join(dir, name));
      await driver.wait(async () => (await page("files.length")) === 1, 10000);
      const info = await driver.executeAsyncScript(function (done) {
        const t = document.createElement("script");
        t.textContent = "window.__u = files[0].dataUrl;"; document.head.append(t); t.remove();
        const u = window.__u, img = new Image();
        img.onload = () => done({ w: img.naturalWidth, h: img.naturalHeight, mime: u.slice(5, u.indexOf(";")), kb: Math.round(u.length * 0.75 / 1024) });
        img.src = u;
      });
      console.log(name, info);
      assert.equal(Math.max(info.w, info.h), long, name + " long side");
      assert.equal(info.mime, mime, name + " type");
    }
    console.log("SHRINK OK");
  } finally { await driver.quit(); }
})().catch((e) => { console.error(e); process.exit(1); });
