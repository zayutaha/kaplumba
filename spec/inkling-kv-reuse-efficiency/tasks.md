# Draft implementation checklist
- [ ] T1 Audit installed build and replay fixtures. In a diagnostic build, attribute lost tokens, bytes and first-token delay. Record the go/no-go decision.
- [ ] T2 Only after T1 passes, amend the design and implement one evidenced improvement in the owning cache module with a targeted regression test.
- [ ] T3 Run correctness, memory and timing gates from the spec. Record raw paired observations, negative results and rollback status.
