# Implementation notes

- 2026-11-28: User requested research and implementation of ChatGPT-like tool-invoked UI components for the existing Studio, with model guidance to use them only when helpful. Spec committed before worker deployment.
- Research is pending. Do not implement until T2 closes the protocol-versus-local-renderer question.
- One live model service is running at port 9321 behind the Studio gateway on port 18821. Keep model requests serialized with the other active Studio task.
