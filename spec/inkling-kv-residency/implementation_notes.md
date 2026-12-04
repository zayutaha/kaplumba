# Implementation notes

The 18k Studio snapshot showed 372 Full, 213 Slim, and 21 MiB of reclaimable KV. The estimated opportunity above one live 32-page window is 1,700 MiB of page payload. Start with safe replay from surviving restore points and leave running readers and the normal resume point protected.
