# Implementation notes

- Local IQ3 target: ~/.kaplumba/models/splash-iq3-abliterated/IQ3_S (two existing shards), with DFlash2 under ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2. Native reference starts from the tested protocol-17 source at Splash 4956d35.
- DSpark revision 3f74bdfa4a1b9deaaa56cc7c1377440ec5095fad, expected model.safetensors size 1,329,146,274 bytes, SHA-256 fb41acdeaeaa6e434099edc2cb04ad40e0e052ec168b6509cfd858d186f2c67a. Config states mask 248070, five full-attention layers, seven draft positions, rank 256, and captures at 1,12,23,34,45. DFlash2's mask is 248077 and captures differ.
- Architectural reference: reference/llama.cpp/src/models/dflash.cpp:294 for the serial Markov projection and confidence math. Existing Splash runtime/model/ModelDescriptor.mm:666 only accepts DFlash2 and requires sliding attention, dynamic convolution, shortlist selector, and a fixed eight-row graph. A configuration rename cannot make the checkpoint compatible.
