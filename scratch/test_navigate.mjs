import { spawn } from 'node:child_process';
import http from 'node:http';

async function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

async function getJson(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let data = '';
      res.on('data', chunk => data += chunk);
      res.on('end', () => {
        try { resolve(JSON.parse(data)); } catch (e) { reject(e); }
      });
    }).on('error', reject);
  });
}

async function main() {
  const mock = spawn('./target/debug/examples/mock_web', ['3300'], { stdio: 'ignore' });
  await sleep(1000);

  const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
    '--headless=new',
    '--no-sandbox',
    '--remote-debugging-port=9222',
    '--user-data-dir=/tmp/test-profile-' + Date.now(),
    'data:,',
  ], { stdio: 'ignore' });

  await sleep(2000);

  const targets = await getJson('http://127.0.0.1:9222/json/list');
  const page = targets.find(t => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });

  let id = 1;
  function call(method, params = {}) {
    const curId = id++;
    return new Promise((resolve) => {
      const handler = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.id === curId) {
          ws.removeEventListener('message', handler);
          resolve(msg);
        }
      };
      ws.addEventListener('message', handler);
      ws.send(JSON.stringify({ id: curId, method, params }));
    });
  }

  async function step(name, fn) {
    process.stdout.write(`Step: ${name}... `);
    const start = Date.now();
    const res = await Promise.race([
      fn(),
      sleep(5000).then(() => ({ timeout: true }))
    ]);
    if (res?.timeout) {
      console.log(`TIMEOUT (>5s)`);
    } else {
      console.log(`OK (${Date.now() - start}ms)`);
    }
    return res;
  }

  await step('Page.enable', () => call('Page.enable'));
  await step('Runtime.enable', () => call('Runtime.enable'));
  await step('Page.navigate to /chat', () => call('Page.navigate', { url: 'http://127.0.0.1:3300/chat' }));
  await step('Page.getFrameTree', () => call('Page.getFrameTree'));
  
  await sleep(1000);
  await step('Runtime.evaluate 1', () => call('Runtime.evaluate', { expression: '1' }));
  await step('Runtime.evaluate document.body.innerText', () => call('Runtime.evaluate', { expression: 'document.body.innerText' }));
  await step('Block resize event', () => call('Runtime.evaluate', {
    expression: `window.addEventListener('resize', e => e.stopImmediatePropagation(), true)`
  }));

  for (const [name, width, height] of [
    ['desktop', 1440, 1000],
    ['tablet', 768, 1024],
    ['mobile', 360, 800],
  ]) {
    await step(`Resize ${name} (${width}x${height})`, async () => {
      const win = await call('Browser.getWindowForTarget');
      await call('Browser.setWindowBounds', {
        windowId: win.result.windowId,
        bounds: { width, height }
      });
    });
    await sleep(250);
    await step(`Screenshot ${name}`, () => call('Page.captureScreenshot', { format: 'png' }));
  }

  ws.close();
  chrome.kill();
  mock.kill();
}

main().catch(console.error);
