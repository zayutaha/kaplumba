import subprocess
import time
import json
import urllib.request
import websocket

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def main():
    mock_proc = subprocess.Popen(["./target/debug/examples/mock_web", "3300"])
    chrome_proc = None
    try:
        time.sleep(1)
        chrome_proc = subprocess.Popen([
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9222",
            "--remote-allow-origins=*",
            "--window-size=1440,1000",
            "about:blank",
        ])
        time.sleep(1.5)
        
        resp = urllib.request.urlopen("http://127.0.0.1:9222/json").read()
        targets = json.loads(resp)
        page_ws = targets[0]["webSocketDebuggerUrl"]
        
        ws = websocket.create_connection(page_ws, timeout=10)
        ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
        ws.recv()
        ws.send(json.dumps({"id": 2, "method": "Page.enable"}))
        ws.recv()
        ws.send(json.dumps({"id": 3, "method": "Network.enable"}))
        ws.recv()
        
        def evaluate(expr):
            ws.send(json.dumps({"id": 100, "method": "Runtime.evaluate", "params": {"expression": expr, "returnByValue": True}}))
            while True:
                m = json.loads(ws.recv())
                if m.get("id") == 100:
                    return m.get("result", {}).get("result", {}).get("value")
                elif m.get("method") == "Runtime.consoleAPICalled":
                    args = [str(a.get("value") if "value" in a else a.get("description", str(a))) for a in m["params"].get("args", [])]
                    print("CONSOLE:", " ".join(args))
                elif m.get("method") == "Network.responseReceived":
                    resp = m["params"]["response"]
                    print(f"NET: {resp['status']} {resp['url']}")
                elif m.get("method") == "Page.navigatedWithinDocument":
                    print("NAV WITHIN DOC:", m["params"])
                elif m.get("method") == "Page.frameNavigated":
                    print("FRAME NAVIGATED:", m["params"]["frame"]["url"])

        ws.send(json.dumps({"id": 4, "method": "Page.navigate", "params": {"url": "http://127.0.0.1:3300/chat"}}))
        ws.recv()
        
        time.sleep(3)
        print("Page URL after load:", evaluate("window.location.href"))
        
        # Test steps
        print("Clicking .new-chat...")
        evaluate("document.querySelector('.new-chat').click()")
        time.sleep(1)
        
        print("Opening sampling settings...")
        evaluate("document.querySelector('button[aria-label=\"Open sampling settings\"]').click()")
        time.sleep(1)
        
        print("Closing sampling settings...")
        evaluate("document.querySelector('button[aria-label=\"Close sampling settings\"]').click()")
        time.sleep(0.5)
        
        print("Setting message text...")
        res = evaluate("""
            const e = document.querySelector('textarea.aui-composer-input') || document.querySelector('textarea[aria-label*="Message"]') || document.querySelector('textarea');
            if (!e) 'NO TEXTAREA';
            Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(e, 'browser acceptance');
            e.dispatchEvent(new Event('input', {bubbles: true}));
            e.dispatchEvent(new Event('change', {bubbles: true}));
            'OK: ' + e.value;
        """)
        print("Set message result:", res)
        time.sleep(0.5)
        
        print("Finding send button...")
        send_btn_info = evaluate("""
            const btns = Array.from(document.querySelectorAll('button[aria-label="Send message"]'));
            btns.map(b => ({
                tag: b.tagName,
                type: b.type,
                className: b.className,
                disabled: b.disabled,
                visible: b.offsetParent !== null
            }))
        """)
        print("Send buttons found:", send_btn_info)
        
        print("Clicking send button...")
        evaluate("document.querySelector('button[aria-label=\"Send message\"]').click()")
        
        time.sleep(4)
        print("LAST CONSOLE ERRORS:")
        print(evaluate("JSON.stringify(window.__last_console_errors)"))
        print("ADAPTER ERROR:")
        print(evaluate("window.__last_adapter_error"))
        print("RUN ERROR:")
        print(evaluate("window.__run_caught_error"))
        print("REACT FIBER DETAILS:")
        fiber_info = evaluate("""
            (() => {
                const el = document.querySelector('.aui-assistant-message-root');
                if (!el) return 'NO ASSISTANT EL';
                const key = Object.keys(el).find(k => k.startsWith('__reactFiber') || k.startsWith('__reactInternalInstance'));
                if (!key) return 'NO FIBER KEY';
                let fiber = el[key];
                let msgs = [];
                let curr = fiber;
                while (curr) {
                    if (curr.memoizedProps?.message) {
                        return { foundIn: 'memoizedProps.message', message: curr.memoizedProps.message };
                    }
                    if (curr.memoizedProps?.part) {
                        return { foundIn: 'memoizedProps.part', part: curr.memoizedProps.part };
                    }
                    curr = curr.return;
                }
                return 'NOT FOUND IN FIBER ANCESTORS';
            })()
        """)
        print("RAW AUI THREAD KEYS:")
        raw_keys = evaluate("""
            (() => {
                if (!window.__aui) return 'NO AUI';
                const th = window.__aui.thread ? window.__aui.thread() : null;
                if (!th) return 'NO THREAD';
                const st = th.getState ? th.getState() : 'NO GETSTATE';
                return {
                    threadKeys: Object.keys(th),
                    stateKeys: st ? Object.keys(st) : null,
                    st: st
                };
            })()
        """)
        print("Raw keys:", json.dumps(raw_keys, indent=2))
        print("BODY INNERTEXT:")
        print(evaluate("document.body.innerText"))
                
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()
        subprocess.run(["killall", "-9", "Google Chrome", "Google Chrome Helper"], capture_output=True)

if __name__ == "__main__":
    main()
