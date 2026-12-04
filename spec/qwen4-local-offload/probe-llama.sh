#!/bin/bash
set -euo pipefail

if [[ $# != 1 || ! -f $1 ]]; then
    echo "usage: probe-llama.sh PROMPT_FILE" >&2
    exit 2
fi
port=${QWEN4_PORT:-19341}
token_limit=${QWEN4_OUTPUT_TOKENS:-96}
body=$(jq -n --rawfile prompt "$1" --argjson n "$token_limit" \
    '{prompt:$prompt,n_predict:$n,temperature:0,seed:123,cache_prompt:false,stream:true,return_tokens:true}')
start=$(perl -MTime::HiRes=time -e 'print time')
curl -fsSN --connect-timeout 3 --max-time 600 "http://127.0.0.1:$port/completion" \
    -H 'Content-Type: application/json' --data-binary "$body" |
    QWEN4_REQUEST_START="$start" perl -MTime::HiRes=time -MJSON::PP -ne '
        next unless /^data: (\{.*\})\s*$/;
        my $event = decode_json($1);
        die encode_json($event->{error}) if $event->{error};
        if (!$event->{stop}) {
            if (@{$event->{tokens} // []} || length($event->{content} // "")) {
                $ttft //= (time - $ENV{QWEN4_REQUEST_START}) * 1000;
            }
            $text .= $event->{content} // "";
            push @ids, @{$event->{tokens} // []};
            next;
        }
        die "completion stopped without token timings\n" unless defined($ttft) && $event->{timings} && @ids;
        $result = {ttft_ms => $ttft, timings => $event->{timings}, text => $text, token_ids => \@ids};
        END {
            die "stream ended before final completion\n" unless $result;
            print encode_json($result), "\n";
        }
    '
