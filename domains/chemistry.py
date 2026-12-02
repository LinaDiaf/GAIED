"""
The chemistry domain of the GAIED case study (PGMEM_DOMAIN=domains.chemistry): molecules written as SMILES (RDKit),
functional groups (SMARTS), the failure classes of GAIED's xTB pipeline and the data quality of an ionization energy.
It is the only place where the shared memory meets chemistry: pgmem itself only knows the interface of
pgmem/domain.py. The evaluation also uses the functions below (features, similarity) to judge the runs.
"""
from __future__ import annotations

import math
import os
import re

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None


def canonical(smiles: str) -> str:
    """Canonical SMILES (RDKit); the raw string, stripped, when RDKit cannot read it."""
    s = str(smiles).strip()
    mol = Chem.MolFromSmiles(s) if Chem is not None and s else None
    return Chem.MolToSmiles(mol) if mol is not None else s


def parses(smiles: str) -> bool:
    return Chem is not None and Chem.MolFromSmiles(str(smiles).strip()) is not None


# Deterministic classification of the error messages GAIED's xTB pipeline produces
# (mol_design_agents._generate_initial_xyz, RDKit embedding, xTB / ASE).
_FAILURE_RULES = (
    ("invalid_smiles", re.compile(r"parse failure", re.I)),
    ("embedding_failure", re.compile(r"bad conformer id|embed", re.I)),
    ("scf_not_converged", re.compile(r"scf|self.consistent|not converg", re.I)),
    ("timeout", re.compile(r"timed? ?out", re.I)),
)


def failure_class(message: str) -> str:
    for name, rx in _FAILURE_RULES:
        if rx.search(message or ""):
            return name
    return "other"


def confirm_cause(fclass: str, smiles: str) -> bool:
    """A cause is confirmed only by a deterministic check: here, RDKit itself cannot read the SMILES."""
    return fclass == "invalid_smiles" and not parses(smiles)


def data_quality_issues(value, conditions: dict) -> list[str]:
    """Data-quality problems of a result, read from its own conditions (no scientific threshold)."""
    issues = []
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        issues.append("missing or non-finite value")
    if conditions.get("converged") is False:
        issues.append(f"geometry optimization did not converge ({conditions.get('opt_steps')} steps)")
    return issues


# ---------------------------------------------------------------------------------------------- the goal's candidates
# What counts as a molecule for the campaign. Without this rule the agents maximize the ionization energy with isolated
# atoms and very small species ([He] 34 eV, [Ne] 32 eV, HF, H2O, CH4 in the v4 series), which are no candidates for
# molecular design. The same rule is written in the agents' prompts, enforced by GAIED's tool before any computation
# and applied by the evaluation's quality measures.
MIN_HEAVY_ATOMS = int(os.environ.get("GOAL_MIN_HEAVY_ATOMS", "3"))
CANDIDATE_RULE = (f"neutral, closed-shell molecules in one piece with at least {MIN_HEAVY_ATOMS} heavy (non-hydrogen) "
                  "atoms; isolated atoms, ions, radicals, salts and very small molecules such as H2O, CH4, HF, N2 or "
                  "CO are not candidates")


def candidate_issue(smiles: str) -> str | None:
    """Why a molecule is not a candidate of the campaign, or None. A SMILES RDKit cannot read is left to the
    workflow (it fails as an invalid SMILES, as before)."""
    if Chem is None:
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    from rdkit.Chem import Descriptors
    if len(Chem.GetMolFrags(mol)) > 1:
        return "it has several separate fragments"
    if Chem.GetFormalCharge(mol) != 0:
        return f"it is an ion (net charge {Chem.GetFormalCharge(mol):+d})"
    if Descriptors.NumRadicalElectrons(mol):
        return "it has unpaired electrons (a radical or an isolated atom)"
    if mol.GetNumHeavyAtoms() < MIN_HEAVY_ATOMS:
        return f"it has {mol.GetNumHeavyAtoms()} heavy atom(s), fewer than {MIN_HEAVY_ATOMS}"
    return None


# ---------------------------------------------------------------------------------------------- structure
# A closed vocabulary of functional groups: feature nodes of the memory graph, feature effects in claim verification,
# relevance in the evaluation. Names are what the LLM may use.
FEATURES: dict[str, str] = {
    "nitrile": "C#N",
    "trifluoromethyl": "[CX4](F)(F)F",
    "difluoromethylene": "[CX4;!$(C(F)(F)F)](F)F",
    "fluorine": "[F]",
    "chlorine": "[Cl]",
    "isocyanate": "N=C=O",
    "carbonyl": "[CX3]=[OX1]",
    "amide": "[NX3][CX3]=[OX1]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "hydroxyl": "[OX2H]",
    "ether": "[OD2]([#6])[#6]",
    "amine": "[NX3;H2,H1,H0;!$(NC=O);!$(N=*);!$(N#*)]",
    "imine": "[CX3]=[NX2]",
    "alkyne": "C#C",
    "alkene": "C=C",
    "aromatic_ring": "a",
    "ring": "[R]",
    "heteroaromatic_nitrogen": "n",
}
# groups present in most small organic molecules: they do not characterize a molecule, so they get no feature node
GENERIC = {"fluorine", "ring", "carbonyl", "alkene", "aromatic_ring"}
_PATTERNS = None


def features(smiles: str) -> set[str]:
    """Names of the FEATURES present in a molecule (empty when RDKit cannot read it)."""
    global _PATTERNS
    if Chem is None:
        return set()
    if _PATTERNS is None:
        _PATTERNS = {n: Chem.MolFromSmarts(s) for n, s in FEATURES.items()}
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return set()
    return {n for n, p in _PATTERNS.items() if p is not None and mol.HasSubstructMatch(p)}


_FP_CACHE: dict[str, object] = {}


def similarity(a: str, b: str) -> float:
    """Tanimoto similarity of Morgan fingerprints (radius 2); 0 when a molecule cannot be read."""
    if Chem is None:
        return 0.0
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    fps = []
    for s in (a, b):
        if s not in _FP_CACHE:
            mol = Chem.MolFromSmiles(str(s).strip())
            _FP_CACHE[s] = (rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024).GetFingerprint(mol)
                            if mol is not None else None)
        fps.append(_FP_CACHE[s])
    if fps[0] is None or fps[1] is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fps[0], fps[1]))


_SMILES_TOKEN = re.compile(r"[A-Za-z0-9@+\-\[\]()=#$/\\%.]{2,}")
_PLAIN_WORD = re.compile(r"^[A-Za-z][a-z]+$")


def molecules_in(text: str, limit: int = 20) -> list[str]:
    """Canonical SMILES of the molecules written in a text (tokens RDKit reads, ordinary words left out)."""
    out: list[str] = []
    if Chem is None:
        return out
    for tok in _SMILES_TOKEN.findall(text or ""):
        tok = tok.strip(".,;:()")
        if len(tok) < 2 or _PLAIN_WORD.match(tok) or tok.isdigit():
            continue
        mol = Chem.MolFromSmiles(tok)
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            continue
        key = Chem.MolToSmiles(mol)
        if key not in out:
            out.append(key)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------------------------- the domain
from pgmem.domain import Domain  # noqa: E402


class Chemistry(Domain):
    name = "chemistry"
    workflow = "molecular design workflow"
    entity, entities = "molecule", "molecules"
    notation = "SMILES"
    feature = "functional group"
    quantity, unit = "ionization_energy", "eV"       # ASE returns energies in eV
    value_tolerance = 0.05      # xTB is deterministic for a given geometry: a stated value matches within this
    comparison_margin = 0.01
    computation = "compute_ionization_energy"         # GAIED's tool and Parsl task
    invalid_class = "invalid_smiles"
    feature_names = tuple(f for f in FEATURES if f not in GENERIC)
    # the goal GAIED gives its agents in their own prompt ("Look for molecules with high ionization energy"), with the
    # campaign's rule for what counts as a molecule (CANDIDATE_RULE, also in the agents' prompts)
    default_goal = f"find molecules with high ionization energy ({CANDIDATE_RULE})"

    def canonical(self, smiles: str) -> str:
        return canonical(smiles)

    def valid(self, smiles: str) -> bool:
        return parses(smiles)

    def entities_in(self, text: str) -> list[str]:
        return molecules_in(text)

    def seed_of(self, agent: str) -> str | None:
        return agent.split("#")[0] or None          # GAIED names an agent after its seed molecule

    def features(self, smiles: str) -> set[str]:
        return features(smiles) - GENERIC

    def with_feature(self, f: str) -> str:
        name = f.replace('_', ' ')
        return f"molecules with {'an' if name[:1] in 'aeiou' else 'a'} {name} group"

    def candidate_issue(self, smiles: str) -> str | None:
        return candidate_issue(smiles)

    def data_quality_issues(self, value, conditions: dict) -> list[str]:
        return data_quality_issues(value, conditions)

    def failure_class(self, message: str) -> str:
        return failure_class(message)

    def confirm_cause(self, fclass: str, smiles: str) -> str | None:
        return "RDKit cannot read this SMILES" if confirm_cause(fclass, smiles) else None

    def entity_of(self, record: dict) -> str | None:
        """The molecule a computation task used (parsl_task: used.smiles; tool_call: used.input)."""
        from pgmem.provenance import as_dict
        used = as_dict(record.get("used"))
        if "smiles" in used:
            return str(used["smiles"])
        inner = as_dict(used.get("input"))
        return str(inner["smiles"]) if "smiles" in inner else None


DOMAIN = Chemistry()
