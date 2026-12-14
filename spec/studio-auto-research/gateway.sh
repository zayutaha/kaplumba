#!/bin/sh
# Manager starts one gateway per model. Never block the gateway on prefill.
case " $* " in
  *" --port 18821 "*) "$STUDIO_NODE" "$HOME/.kaplumba/bin/studio-prefix/warm.cjs" >>"$HOME/.kaplumba/bin/studio-prefix.log" 2>&1 & ;;
esac
exec "$STUDIO_GATEWAY_EXEC" "$@"
