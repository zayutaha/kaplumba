# Reproducing the Inkling Studio setup

This file is the setup handoff for an AI agent on another Mac. It describes the Inkling 2 Mini GGUF setup used with the local Studio gateway. Do not put model weights in this repository.

## Machine and runtime

- macOS on Apple Silicon; the current machine is an M4 Pro.
- The server needs an Inkling 2 compatible `llama-server` build. The local launcher expects it at `~/.kaplumba/dev/llama.cpp-inkling/build/bin/llama-server` (the ordinary upstream build may not support Inkling 2 loop layers or its DSpark draft).
- The local launcher is `~/.kaplumba/bin/inkling-studio`. It starts the llama.cpp backend and the shared Studio gateway, and opens `http://127.0.0.1:18821/`.
- The gateway package currently lives at `~/.kaplumba/bin/stack-s93/root`; the Python environment is `~/.kaplumba/splash-runtime/.venv`.
- The gateway package must include this setup's rich-answer skill, component renderer, and always-available display tools. These are gateway/UI files, not part of the GGUF downloads; preserve them when installing the gateway.
- The launcher uses one shared model disk lock so two model servers do not load at once.

These runtime files are outside this repository. On a new machine, first inspect the checked-out project and available local setup scripts; do not assume the paths above already exist. Recreate/install the compatible backend, gateway package, and launcher before trying to start Studio.

## Download the two model files

Store both files in `~/.kaplumba/models/inkling-2-mini/`:

1. Target model: `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf` from [ISTA-DASLab on Hugging Face](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF?show_file_info=Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf).
2. Draft model: `dspark-Inkling-2-Mini-Q8_0.gguf` from [ISTA-DASLab on Hugging Face](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF?show_file_info=dspark-Inkling-2-Mini-Q8_0.gguf).

For example, with the Hugging Face CLI installed and logged in if required:

```sh
python3 -m pip install -U huggingface_hub
mkdir -p "$HOME/.kaplumba/models/inkling-2-mini"
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF \
  Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf \
  --local-dir "$HOME/.kaplumba/models/inkling-2-mini"
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir "$HOME/.kaplumba/models/inkling-2-mini"
```

Keep the exact filenames. Confirm both files exist before launching:

```sh
ls -lh "$HOME/.kaplumba/models/inkling-2-mini/"
```

The files are large; make sure there is enough free disk space. Do not commit or copy the weights into the repository.

## Configure and launch

The existing local launcher currently points at a different target filename, `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`. This handoff requests the `IQ3_XXS` target above. Before launch, update the launcher's `TARGET` to:

```text
~/.kaplumba/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf
```

and update its displayed model name to match. Keep the draft path as:

```text
~/.kaplumba/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf
```

Do not rename one quantization to look like another. If the compatible backend rejects IQ3_XXS, inspect its supported quantizations and report the incompatibility instead of silently substituting another file.

Once the compatible backend, gateway, and launcher are installed and the paths are correct, start Studio with:

```sh
"$HOME/.kaplumba/bin/inkling-studio"
```

Useful launcher options include `--no-open`, `--no-draft`, and `--ctx 65536`. `--no-draft` is a troubleshooting option that disables the Q8 draft model. Stop the server with Ctrl-C. Check `~/.kaplumba/bin/inkling-server.log` if startup fails.

## Verify the setup

1. Confirm the launcher starts the backend and Studio gateway without model-load errors.
2. Open `http://127.0.0.1:18821/` and send a short ordinary question.
3. Try a prompt that should use a rich answer component, such as asking for a small comparison table or a simple chart. Check that ordinary questions still receive plain answers.
4. If the UI loads but generation fails, inspect the backend log and confirm it loaded the intended IQ3_XXS target and Q8_0 DSpark draft.

The separate native Splash launcher (`~/.kaplumba/bin/splash-studio`) uses a packaged model directory under `~/.kaplumba/verify/`; it does not use these two GGUF files. Use `inkling-studio` for this GGUF target/draft pair.
