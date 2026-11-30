"""Draw an Environment as a graph: intervenable variables as filled, double-circled
nodes; ordinary variables as plain, unfilled circles -- shape and color both carry
the distinction, so it still reads in black-and-white print.

Each variable's full equation g_i is printed in a legend box, with real subscripts/
superscripts (HTML-like labels) instead of plain underscored text, laid out as an HTML
table so the rows have real spacing instead of being crammed together. Arrows are plain
black, uniform thickness -- existence only, no sign/magnitude encoding.
"""
import shutil
import subprocess
from pathlib import Path

from experiment import Environment, Term

_FORMATS = {"pdf", "svg", "png"}

_INTERVENABLE_FILL = "#AED6F1"
_ORDINARY_FILL = "#EAECEE"


def _var(j: int, own: int | None) -> str:
    """HTML-like fragment for one variable factor: v_j, or v_i^(t) for the equation's
    own previous value (every other variable is implicitly its already-updated value)."""
    sup = "<SUP>(t)</SUP>" if j == own else ""
    return f"v<SUB>{j}</SUB>{sup}"


def _factor(name: str, power: int) -> str:
    return name if power == 1 else name + f"<SUP>{power}</SUP>"


def _term_body(term: Term, own: int | None) -> str:
    """Term without its sign. Index `own` is the equation's own previous value."""
    powers: dict[str, int] = {}
    for j in term.vars:
        name = _var(j, own)
        powers[name] = powers.get(name, 0) + 1
    factors = [_factor(name, p) for name, p in powers.items()]
    mag = float(abs(term.coef))
    if not factors:
        return str(mag)
    if mag != 1:
        factors.insert(0, str(mag))
    return "·".join(factors)


def term_to_str(term: Term, own: int | None = None) -> str:
    """Format one Term as an HTML-like fragment, e.g. '3·v<SUB>0</SUB>·v<SUB>1</SUB>'."""
    sign = "−" if term.coef < 0 else ""
    return sign + _term_body(term, own)


def _equation(i: int, terms: tuple[Term, ...]) -> str:
    prefix = f"{_var(i, None)}<SUP>(t+1)</SUP> = {_var(i, i)}"
    if not terms:
        return prefix
    parts = [("− " if t.coef < 0 else "+ ") + _term_body(t, i) for t in terms]
    return prefix + " " + " ".join(parts)


def environment_to_dot(env: Environment) -> str:
    """Return the Graphviz DOT text that describes the environment's graph."""
    n = env.config.n
    lines = ["digraph G {", '  bgcolor="white";', "  node [fontname=Helvetica];"]

    for i in range(n):
        rows = (
            f'<TR><TD ALIGN="CENTER"><FONT POINT-SIZE="20">v<SUB>{i}</SUB></FONT></TD></TR>'
            f'<TR><TD ALIGN="CENTER">start {float(env.start[i])}</TD></TR>'
        )
        label = f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="4" CELLPADDING="2">{rows}</TABLE>'
        shape = "doublecircle" if env.intervenable[i] else "circle"
        fill = _INTERVENABLE_FILL if env.intervenable[i] else _ORDINARY_FILL
        lines.append(f'  v{i} [shape={shape}, style=filled, fillcolor="{fill}", label=<{label}>];')

    # One arrow per source that appears in a mechanism, plain and uniform. A
    # variable's own previous value is not drawn (that would be a self-loop).
    edges: dict[tuple[str, str], None] = {}
    for i in range(n):
        for t in env.mechanisms[i]:
            for j in t.vars:
                if j != i:
                    edges[(f"v{j}", f"v{i}")] = None
    for src, dst in edges:
        lines.append(f"  {src} -> {dst};")

    equations = [_equation(i, env.mechanisms[i]) for i in range(n)]
    legend_lines = equations + [f"v<SUB>i</SUB> values clipped to [-{env.config.k}, {env.config.k}]."]
    rows = "".join(
        f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="18">{line}</FONT></TD></TR>' for line in legend_lines
    )
    legend = f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="6" CELLPADDING="3">{rows}</TABLE>'
    lines.append(f'  legend [shape=box, style=dashed, label=<{legend}>];')

    # Pin the legend to its own row below every variable node, and center it there
    # with invisible edges from each node -- without these, a node with no real
    # edges to it would be placed arbitrarily rather than centered under the graph.
    lines.append("  {rank=sink; legend;}")
    for i in range(n):
        lines.append(f"  v{i} -> legend [style=invis];")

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