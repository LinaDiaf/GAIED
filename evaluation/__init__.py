"""Evaluation of the shared memory on the GAIED case study (docs/EVALUATION.md)."""
import os as _os

# The evaluation is the GAIED case study: its memory uses the chemistry domain, in this process and in the campaigns
# and analysis agents it starts (pgmem/domain.py).
_os.environ.setdefault("PGMEM_DOMAIN", "domains.chemistry")
