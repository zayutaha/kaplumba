# implementation notes
- Root-cause hypothesis for ft3 +0.8%: loss.py uses batch["unary"] = stored dump logits (no gradient to body unary path).
