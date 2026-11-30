# Kaplumba

Kaplumba is a local language-model inference project for Apple Silicon. It includes a Rust and Metal inference engine, server, and chat UI, with work focused on fast responses and practical memory use.

The current Studio setup uses Inkling 2 Mini with rich answer components for things like comparisons, statistics, and charts. It has only been tested on an M4 Pro so far.

## Inkling 2 Mini model files

Download both GGUF files into `~/.kaplumba/models/inkling-2-mini/`:

- [Target model: IQ3_XXS](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF?show_file_info=Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf)
- [DSpark draft model: Q8_0](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF?show_file_info=dspark-Inkling-2-Mini-Q8_0.gguf)

Using the Hugging Face CLI:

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

## Run Studio

Studio needs an Inkling 2 compatible `llama-server` build and the Studio gateway. On the original setup, they are launched by `~/.kaplumba/bin/inkling-studio` and Studio opens at `http://127.0.0.1:18821/`. The launcher must point to the IQ3_XXS target file above and the Q8_0 draft file. Its current target setting uses IQ3_S, so update that path when reproducing this setup.

The rich answer components and their skill instructions are part of the gateway/UI setup; model downloads alone do not provide them.
