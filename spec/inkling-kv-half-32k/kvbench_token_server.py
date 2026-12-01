"""Expose native token IDs in usage for deterministic benchmark runs."""

from server.backend import NativeBackend
from server.dialects import openai
from server.server import main


def enable_token_usage():
    finalize = NativeBackend._finalize
    usage_dict = openai.usage_dict

    def record_tokens(backend, state, call):
        state.job.benchmark_token_ids = tuple(state.streamer.token_ids)
        return finalize(backend, state, call)

    def usage_with_tokens(result, job):
        return usage_dict(result, job) | {"benchmark_token_ids": job.benchmark_token_ids}

    NativeBackend._finalize = record_tokens
    openai.usage_dict = usage_with_tokens


if __name__ == "__main__":
    enable_token_usage()
    main()
