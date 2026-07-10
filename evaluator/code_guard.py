"""Garde-fou statique pour le code généré par LLM — la médiation « défaut-deny »
de l'Evaluator (recommandation n°2 : fallback code-gen borné, style VeriGuard).

Principe (VeriGuard, arXiv 2510.05156). Le LLM est un **planificateur NON
FIABLE** : sa sortie — ici un extrait de code Python de feature engineering — ne
peut PAS être exécutée sur simple confiance. Elle doit d'abord passer une
**politique explicite** vérifiée AVANT exécution. C'est exactement la fonction de
l'Evaluator dans IGNIS, transposée du catalogue de suggestions au code libre.

Politique (allowlist, tout le reste est refusé) :
  • le code DOIT définir une unique fonction ``build_feature(df)`` (1 argument) ;
  • AUCUN ``import`` (numpy/pandas/math sont pré-injectés dans le namespace) ;
  • AUCUN appel aux primitives dangereuses (eval, exec, open, __import__, …) ;
  • AUCUN accès à un attribut « dunder » (``__globals__``, ``__class__``… — les
    vecteurs classiques d'évasion de bac à sable) ;
  • AUCune référence à un nom interdit (os, sys, subprocess, socket, …).

La validation est **purement statique** (module ``ast``) : elle n'exécute rien.
L'exécution effective (dans un namespace restreint) est la responsabilité de
l'appelant, et UNIQUEMENT si ``validate_generated_code(...).ok`` est vrai.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

# Nom imposé de la fonction produite par l'extrait (contrat borné).
REQUIRED_FUNCTION = "build_feature"

# Primitives interdites (évasion de bac à sable / effets de bord système).
_FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "open", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "input", "exit", "quit",
    "breakpoint", "memoryview", "help", "dir",
})

# Noms de modules/objets interdits, même sans import (au cas où pré-injectés).
_FORBIDDEN_NAMES = frozenset({
    "os", "sys", "subprocess", "socket", "shutil", "importlib", "builtins",
    "pathlib", "open", "eval", "exec", "compile", "__import__", "globals",
    "locals", "input",
})

# Builtins SÛRS injectés à l'exécution (aucun accès I/O, réseau, import).
SAFE_BUILTINS = {
    name: __builtins__[name] if isinstance(__builtins__, dict)  # type: ignore[index]
    else getattr(__builtins__, name)
    for name in (
        "len", "range", "abs", "min", "max", "sum", "float", "int", "round",
        "enumerate", "zip", "list", "dict", "tuple", "set", "sorted", "bool",
        "str", "map", "filter", "any", "all",
    )
}


@dataclass
class CodeGuardReport:
    """Verdict de la politique. ``ok`` n'est vrai que si ``violations`` est vide."""
    ok: bool
    violations: list[str] = field(default_factory=list)
    function_name: str | None = None


def validate_generated_code(source: str) -> CodeGuardReport:
    """Valide statiquement un extrait de code LLM contre la politique.

    Ne lève jamais : toute anomalie devient une violation → verdict refusé.
    Défaut-deny : au moindre doute, on refuse.
    """
    violations: list[str] = []

    # 1. Doit parser.
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return CodeGuardReport(ok=False, violations=[f"syntax error: {exc}"])

    # 2. Structure : exactement une fonction, portant le nom imposé, 1 argument.
    top_level = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if top_level:
        violations.append(
            "only a single function definition is allowed at top level "
            f"(found {len(top_level)} other statement(s))"
        )
    if len(funcs) != 1:
        violations.append(f"expected exactly 1 function, found {len(funcs)}")
    func_name = funcs[0].name if funcs else None
    if funcs:
        fn = funcs[0]
        if fn.name != REQUIRED_FUNCTION:
            violations.append(
                f"function must be named '{REQUIRED_FUNCTION}', got '{fn.name}'"
            )
        n_args = len(fn.args.args)
        if n_args != 1:
            violations.append(
                f"'{REQUIRED_FUNCTION}' must take exactly 1 argument, got {n_args}"
            )

    # 3. Parcours défensif de TOUS les nœuds.
    for node in ast.walk(tree):
        # Aucun import.
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            violations.append("import statements are not allowed")
        # Aucun accès à un attribut dunder (évasion de bac à sable).
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"access to dunder attribute '{node.attr}' is denied")
        # Noms interdits.
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                violations.append(f"use of forbidden name '{node.id}' is denied")
        # Appels dangereux (par nom simple).
        elif isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name) and target.id in _FORBIDDEN_CALLS:
                violations.append(f"call to forbidden builtin '{target.id}' is denied")

    return CodeGuardReport(
        ok=(len(violations) == 0),
        violations=violations,
        function_name=func_name,
    )
