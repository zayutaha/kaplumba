"""Spec 112: SPLASH_KEEP_CANCELLED_LANE=1 lets keepEligible keep a cancelled request's lane (default off)."""
import sys
p = sys.argv[1]; s = open(p).read()
old = "  return config_.keepLane && !active.idleReplay && reason != EngineFinishReason::Cancelled &&"
new = ("  // Spec 112 (SPLASH_KEEP_CANCELLED_LANE=1, default off): a cancel is settled only at a cycle\n"
       "  // boundary (settle defers it to pendingEnd while a command is in flight), so a cancelled lane\n"
       "  // stands where a finished one would; every other condition below still applies.\n"
       "  static const bool keepCancelled = [] {\n"
       "    const char *flag = std::getenv(\"SPLASH_KEEP_CANCELLED_LANE\");\n"
       "    return flag && *flag && *flag != '0';\n"
       "  }();\n"
       "  return config_.keepLane && !active.idleReplay &&\n"
       "         (reason != EngineFinishReason::Cancelled || keepCancelled) &&")
assert s.count(old) == 1, "anchor not found"
open(p, "w").write(s.replace(old, new))
print("patched", p)
