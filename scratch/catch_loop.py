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
        ws.send(json.dumps({"id": 1, "method": "Debugger.enable"}))
        ws.recv()
        ws.send(json.dumps({"id": 10, "method": "Runtime.enable"}))
        ws.recv()
        
        ws.send(json.dumps({"id": 2, "method": "Page.navigate", "params": {"url": "http://127.0.0.1:3300/chat"}}))
        ws.recv()
        
        print("Waiting 1.5s for page to render/loop...")
        time.sleep(1.5)
        
        print("Pausing debugger...")
        ws.send(json.dumps({"id": 3, "method": "Debugger.pause"}))
        
        t0 = time.time()
        while time.time() - t0 < 5:
            msg = ws.recv()
            data = json.loads(msg)
            if data.get("method") == "Runtime.consoleAPICalled":
                args = [str(a.get("value")) for a in data["params"].get("args", [])]
                print("CONSOLE:", " ".join(args))
                if "stackTrace" in data["params"]:
                    st = data["params"]["stackTrace"]
                    print("CONSOLE TRACE:")
                    for f in st.get("callFrames", [])[:10]:
                        print(f"   {f.get('functionName')} at {f.get('url', '').split('/')[-1]}:{f.get('lineNumber')}:{f.get('columnNumber')}")
            if data.get("method") == "Debugger.paused":
                call_frames = data["params"]["callFrames"]
                print(f"PAUSED! Stack depth: {len(call_frames)}")
                for i, frame in enumerate(call_frames):
                    fn = frame.get("functionName") or "(anonymous)"
                    url = frame.get("url", "")
                    loc = frame.get("location", {})
                    sid = loc.get("scriptId")
                    print(f"  #{i:2d} {fn} at sid={sid} url={url}:{loc.get('lineNumber')}:{loc.get('columnNumber')}")
                # Get script source for sid of frame 7 and frame 6 and frame 0
                for sid in set(f.get("location", {}).get("scriptId") for f in call_frames):
                    ws.send(json.dumps({"id": 1000 + int(sid), "method": "Debugger.getScriptSource", "params": {"scriptId": sid}}))
                    while True:
                        m = ws.recv()
                        d = json.loads(m)
                        if d.get("id") == 1000 + int(sid):
                            src = d["result"]["scriptSource"]
                            first_line = src.split("\n")[0][:150]
                            print(f"\nScript {sid} (len={len(src)}): {first_line}")
                            break
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()
        subprocess.run(["killall", "-9", "Google Chrome", "Google Chrome Helper"], capture_output=True)

if __name__ == "__main__":
    main()
