# First resident-trace integration attempt

The first full-model trace-on screen ran before Splash `b794cf2` coalesced the
resident probe with the existing route-trace callback. Bootstrap failed before
serving a request with `Metal command's event steps take more command buffers
than its queue holds`: a second host callback per MoE block exceeded the
command-queue boundary budget. The token and resident trace files contain only
headers and have no footer or records; they are intentionally incomplete. This
failure motivated the shared callback. The focused GPU test passes with the
shared callback, both traces enabled, and output parity checked.
