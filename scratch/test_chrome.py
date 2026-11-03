import subprocess
import time
import urllib.request
import json
import os
import signal

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROMEDRIVER = "/tmp/kaplumba-chromedriver-155/chromedriver-mac-arm64/chromedriver"

def main():
    mock_proc = subprocess.Popen(["./target/debug/examples/mock_web", "3300"])
    try:
        time.sleep(1)
        print("Mock web started. Testing headless Chrome directly with --dump-dom at 1440x1000...")
        t0 = time.time()
        res = subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--enable-logging=stderr",
                "--window-size=1440,1000",
                "--dump-dom",
                "http://127.0.0.1:3300/chat",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        print(f"--dump-dom finished in {time.time()-t0:.2f}s, returncode={res.returncode}, output len={len(res.stdout)}")
    except subprocess.TimeoutExpired as exc:
        print("TIMED OUT running Chrome --dump-dom!")
        if exc.stderr:
            print("STDERR:", exc.stderr)
        if exc.stdout:
            print("STDOUT:", exc.stdout[:500])
    finally:
        mock_proc.terminate()
        mock_proc.wait()

if __name__ == "__main__":
    main()
