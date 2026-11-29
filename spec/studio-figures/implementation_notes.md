# Notes
## Live SVG baseline

The dipole and incline demos both timed out on the first run. On the retry, the engine stopped during the dipole request and was still recovering when the incline request started. Neither run produced a figure. The logs and screenshots are in `../studio-rich-components/evidence/` under `demo-phys1.log`, `demo-phys2.log`, `demophys1/` and `demophys2/`. The demo harness accepts `TIMEOUT` in milliseconds for longer waits.
