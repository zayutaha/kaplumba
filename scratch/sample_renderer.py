import subprocess
import time
import os
import signal

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def main():
    mock_proc = subprocess.Popen(["./target/debug/examples/mock_web", "3300"])
    chrome_proc = None
    try:
        time.sleep(1)
        print("Starting Chrome...")
        chrome_proc = subprocess.Popen([
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--window-size=1440,1000",
            "http://127.0.0.1:3300/chat",
        ])
        time.sleep(2)
        # Find renderer PID
        ps_out = subprocess.check_output(["ps", "aux"]).decode("utf-8")
        renderer_pids = []
        for line in ps_out.splitlines():
            if "Google Chrome Helper (Renderer)" in line and "--type=renderer" in line and "--top-chrome-webui" not in line:
                parts = line.split()
                renderer_pids.append(int(parts[1]))
        print("Found renderer PIDs:", renderer_pids)
        if renderer_pids:
            target_pid = renderer_pids[0]
            print(f"Sampling PID {target_pid} for 1 second...")
            subprocess.run(["sample", str(target_pid), "1", "-file", "/tmp/renderer_sample.txt"], timeout=5)
            print("Sample saved to /tmp/renderer_sample.txt")
    except Exception as e:
        print("Error:", e)
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()
        subprocess.run(["killall", "-9", "Google Chrome", "Google Chrome Helper"], capture_output=True)

if __name__ == "__main__":
    main()
