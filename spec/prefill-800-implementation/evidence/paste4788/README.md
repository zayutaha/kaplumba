# Canonical prompt evidence

The table in [the feasibility specification](../../feasibility-4788.md) distinguishes live-model measurements, the isolated disk replay, and projections. The frozen model, launch environment and corpus must exist on the specified Mac. Set `splash` to the isolated control checkout of Splash commit `deaa890` and `ev` to this evidence directory. The output directory for each driver invocation must be new.

```sh
make -C "$splash" -j8
python3 "$ev/reproduce.py" "$splash" "$out/control"
python3 "$ev/recount.py"
python3 "$ev/payload.py"
```

The unchanged-model control is the default. To reproduce the tile census, apply `census.patch` to a separate checkout, rebuild, and run the driver with `KAPLUMBA_TILE_CENSUS="$out/tiles"`. Exclude the single-part warmup records. The canonical request ends in 48 layers × three parts. To capture the file ranges, apply `read-ranges.patch` to that isolated checkout, rebuild, and execute:

```sh
KAPLUMBA_READ_CENSUS="$out/readranges" python3 "$ev/reproduce.py" "$probe" "$out/ranges-run"
python3 "$ev/pack-ranges.py" "$out"
clang++ -O2 -std=c++17 "$ev/read-replay.cpp" -o "$out/replay"
"$out/replay" "$HOME/.kaplumba/models/splash-iq3-packed/experts.bin" 32 < "$out/ranges-0"
```

Rebuild these replay inputs from the archived trace without loading a model:

```sh
mkdir -p "$out/ranges-run"
gzip -dc "$ev/readranges.txt.gz" > "$out/readranges"
cp "$ev/range-run.json" "$out/ranges-run/result.json"
python3 "$ev/pack-ranges.py" "$out"
```

The read-only replay uses the union of the actual byte intervals, reads in ascending file order, issues up to 4 MiB per request and sets macOS `F_NOCACHE`. Readers share a descriptor unless the final argument is `separate`. Output columns are reader count, range count, transferred bytes, elapsed seconds and decimal GB/s. In `replay32.txt` the extra first two columns are repetition and maximum bridged gap in bytes. Both gap settings generated identical inputs on this trace. Reader counts were screened sequentially; no simultaneous model inference. These measurements characterize this file, workload and host state. They are not a hardware maximum.
