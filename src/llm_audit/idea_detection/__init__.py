"""Step2: embedding-based member detection (user idea).

This package implements a black-box, I/O-only member detector that
measures how sensitive the model's *outputs* are to small, meaning-
preserving perturbations of the *inputs*.

Core intuition (aligned with VeilProbe/CAP-style consistency ideas):
- For memorized / seen text, the continuation tends to be more brittle:
  small prompt perturbations can induce disproportionately large
  changes in the continuation.
- For non-member text, outputs are more "generic" and less tied to
  the specific input, yielding smaller changes.

We operationalize this using an encoder embedding model and a small
classifier over distance-based features.
"""

from .pipeline import run_idea_member_detection

__all__ = ["run_idea_member_detection"]
