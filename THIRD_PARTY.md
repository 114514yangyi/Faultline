# THIRD_PARTY

Upstream code used as a **reference only**. Nothing here is vendored or modified;
`third_party/` is fetched at a pinned commit by `scripts/fetch_third_party.sh` and is
not tracked by this repository.

| Project | Upstream | Licence | Pinned commit | Used for |
|---|---|---|---:|---|
| tau2-bench | sierra-research/tau2-bench | MIT | `768f3d8fe8528b4f32a5096f9ed008ae50f48ead` | Reading only: task spec layout, deterministic state-based reward, environment reset conventions |

## Boundaries

- Task definitions, tool sets and state checkers in `src/faultline/tasks/` are original.
  tau2-bench is consulted for *format*, not copied.
- No tau2-bench code is imported at runtime, so its Python version requirement does not
  constrain this project.
- Scores published by any upstream benchmark are never reported as results of this project.
