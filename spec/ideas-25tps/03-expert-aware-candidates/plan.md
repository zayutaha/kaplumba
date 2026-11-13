# plan
At each draft position DFlash yields 16 candidates (ExecutionGeometry.h:46). Add a tiny token->expert prior (online table from observed routing, bounded ~16 MB carved from expert budget) and, among candidates within epsilon of the top probability, prefer the one whose predicted experts are resident. Record the modified proposal q so acceptance stays exact. Sweep epsilon.
