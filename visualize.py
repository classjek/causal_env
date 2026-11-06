"""Draw an Environment as a graph: levers as squares, variables as circles.

Each variable's full equation g_i is printed beside its node. Arrows are
unlabeled and show only which lever or variable appears in which mechanism.
"""
import shutil
import subprocess
from pathlib import Path

from experiment import Environment, Term

_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_FORMATS = {"pdf", "svg", "png"}


def _factor(name: str, power: int) -> str:
    return name if power == 1 else name + str(power).translate(_SUPERSCRIPT)


def _term_body(term: Term, own: int | None) -> str:
    """Term without its sign. Index `own` is written v{own}_t (previous value)."""
    powers: dict[str, int] = {}
    for l in term.levers:
        powers[f"L{l}"] = powers.get(f"L{l}", 0) + 1
    for j in term.vars:
        name = f"v{j}_t" if j == own else f"v{j}"
        powers[name] = powers.get(name, 0) + 1
    factors = [_factor(name, p) for name, p in powers.items()]
    mag = abs(term.coef)
    if not factors:
        return str(mag)
    if mag != 1:
        factors.insert(0, str(mag))
    return "·".join(factors)


def term_to_str(term: Term, own: int | None = None) -> str:
    """Format one Term, e.g. '3·L0·v1' or '−2·L1'. `own` is the variable it belongs to."""
    sign = "−" if term.coef < 0 else ""
    return sign + _term_body(term, own)


def _equation(i: int, terms: tuple[Term, ...]) -> str:
    prefix = f"v{i}_t+1 = v{i}_t"
    if not terms:
        return prefix
    parts = [("− " if t.coef < 0 else "+ ") + _term_body(t, i) for t in terms]
    return prefix + " " + " ".join(parts)


def environment_to_dot(env: Environment) -> str:
    """Return the Graphviz DOT text that describes the environment's graph."""
    n, q = env.config.n, env.config.q
    lines = ["digraph G {", "  node [fontname=Helvetica];"]

    lever_names = [f"L{l}" for l in range(q)]
    for name in lever_names:
        lines.append(f"  {name} [shape=square];")
    if lever_names:
        lines.append("  { rank=source; " + "; ".join(lever_names) + "; }")

    for i in range(n):
        label = f"v{i}\\nstart {env.start[i]}"
        lines.append(f'  v{i} [shape=circle, label="{label}"];')

    # One arrow per source that appears in a mechanism. A variable's own
    # previous value is not drawn (that would be a self-loop).
    edges: dict[tuple[str, str], None] = {}
    for i in range(n):
        for t in env.mechanisms[i]:
            for l in t.levers:
                edges[(f"L{l}", f"v{i}")] = None
            for j in t.vars:
                if j != i:
                    edges[(f"v{j}", f"v{i}")] = None
    for src, dst in edges:
        lines.append(f"  {src} -> {dst};")

    equations = [_equation(i, env.mechanisms[i]) for i in range(n)]
    legend = "\\l".join(equations + ["", f"All values clipped to [-{env.config.k}, {env.config.k}]."]) + "\\l"
    lines.append(f'  legend [shape=box, style=dashed, label="{legend}"];')

    lines.append("}")
    return "\n".join(lines)


def draw(env: Environment, path: str | Path) -> None:
    """Render the environment to `path`. The extension picks the format: pdf, svg or png."""
    path = Path(path)
    fmt = path.suffix.lstrip(".").lower()
    if fmt not in _FORMATS:
        raise ValueError(f"unsupported extension '{path.suffix}'; use one of {sorted(_FORMATS)}")
    if shutil.which("dot") is None:
        raise RuntimeError("Graphviz 'dot' program not found; install Graphviz (e.g. 'apt install graphviz').")
    subprocess.run(
        ["dot", f"-T{fmt}", "-o", str(path)],
        input=environment_to_dot(env),
        text=True,
        encoding="utf-8",
        check=True,
    )