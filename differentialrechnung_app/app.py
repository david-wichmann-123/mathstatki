"""Interaktive Streamlit-App zur Taylor-Entwicklung und zum Newton-Verfahren."""

import re
from math import isfinite

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sympy import (
    E,
    Float,
    Function,
    Integer,
    Rational,
    Symbol,
    diff,
    exp,
    factorial,
    lambdify,
    log,
    pi,
    sin,
    cos,
    sqrt,
    tan,
)
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


st.set_page_config(
    page_title="Differentialrechnung",
    page_icon="📈",
    layout="wide",
)

X = Symbol("x")
TRANSFORMATIONS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d"],
}


def parse_function(formula: str):
    """Liest eine Funktion von x mit einem bewusst kleinen Symbolvorrat ein."""
    normalized = formula.replace(",", ".")
    allowed_names = {
        "x": X,
        "sin": sin,
        "cos": cos,
        "tan": tan,
        "exp": exp,
        "log": log,
        "ln": log,
        "sqrt": sqrt,
        "pi": pi,
        "e": E,
    }
    names = re.findall(r"[A-Za-z_]\w*", normalized)
    if any(name not in allowed_names for name in names):
        raise ValueError("Unbekannte Funktion oder Variable")

    expression = parse_expr(
        normalized,
        local_dict=allowed_names,
        global_dict={
            "__builtins__": {},
            "Integer": Integer,
            "Float": Float,
            "Rational": Rational,
            "Symbol": Symbol,
            "Function": Function,
        },
        transformations=TRANSFORMATIONS,
        evaluate=True,
    )
    if expression.free_symbols - {X}:
        raise ValueError("Die Funktion darf nur von x abhängen")
    return expression


def sample_expression(expression, left: float, right: float) -> tuple[np.ndarray, np.ndarray]:
    """Wertet einen SymPy-Ausdruck robust für einen Plot aus."""
    function = lambdify(X, expression, modules=["numpy"])
    x_values = np.linspace(left, right, 1400)
    with np.errstate(all="ignore"):
        y_values = np.asarray(function(x_values), dtype=float)
    if y_values.ndim == 0:
        y_values = np.full_like(x_values, float(y_values))
    y_values[~np.isfinite(y_values)] = np.nan
    y_values[np.abs(y_values) > 1e8] = np.nan
    return x_values, y_values


def base_figure(title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        title=title,
        height=570,
        margin={"l": 55, "r": 25, "t": 70, "b": 50},
        hovermode="x unified",
        dragmode="pan",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    figure.update_xaxes(title="x", zeroline=True, zerolinewidth=1, zerolinecolor="#64748b")
    figure.update_yaxes(title="y", zeroline=True, zerolinewidth=1, zerolinecolor="#64748b")
    return figure


def add_function_trace(
    figure: go.Figure, expression, left: float, right: float
) -> np.ndarray:
    x_values, y_values = sample_expression(expression, left, right)
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="f(x)",
            line={"color": "#2563eb", "width": 3},
        )
    )
    return y_values


def function_y_range(values: np.ndarray, include_zero: bool = False) -> list[float]:
    """Bestimmt die y-Grenzen nur aus der Funktion, nicht aus dem Taylorpolynom."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [-1.0, 1.0]
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if include_zero:
        minimum = min(minimum, 0.0)
        maximum = max(maximum, 0.0)
    span = maximum - minimum
    if span <= 1e-12:
        padding = max(abs(maximum) * 0.25, 1.0)
        return [minimum - padding, maximum + padding]
    return [minimum, maximum + 0.25 * span]


def numeric_value(expression, x_value: float) -> float:
    value = complex(expression.subs(X, Float(str(x_value))).evalf())
    if abs(value.imag) > 1e-10 or not isfinite(value.real):
        raise ValueError("Die Funktion ist an dieser Stelle nicht reell definiert.")
    return float(value.real)


def course_information() -> None:
    st.sidebar.divider()
    st.sidebar.markdown(
        """
        **Mathematik 1 für Wirtschaftsingenieure**  
        App zur Vorlesung  
        Hochschule Esslingen  
        Prof. Dr. David Wichmann
        """
    )


def formula_help() -> None:
    st.caption(
        "Beispiele: `x^2`, `sin(x)`, `exp(x)`, `ln(x)`, `sqrt(x)`, "
        "`2x + 1` oder `e^x`."
    )


def subscript(number: int) -> str:
    return str(number).translate(str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋"))


def taylor_formula_latex(expression, point: float, order: int) -> str:
    """Zeigt Ableitungswerte numerisch, Fakultäten und Potenzen aber symbolisch."""
    displayed_point = 0.0 if abs(point) < 0.0005 else point
    point_operator = "-" if displayed_point >= 0 else "+"
    point_text = f"{abs(displayed_point):.3f}"
    factor = rf"\left(x{point_operator}{point_text}\right)"
    signed_terms: list[str] = []
    for degree in range(order + 1):
        derivative_value = numeric_value(diff(expression, X, degree), point)
        if abs(derivative_value) < 0.0005:
            derivative_value = 0.0
        sign = "-" if derivative_value < 0 else "+"
        coefficient = f"{abs(derivative_value):.3f}"
        if degree == 0:
            term = coefficient
        elif degree == 1:
            term = coefficient + factor
        else:
            term = rf"\frac{{{coefficient}}}{{{degree}!}}{factor}^{{{degree}}}"
        if degree == 0:
            signed_terms.append(("-" if sign == "-" else "") + term)
        else:
            signed_terms.append(rf"\mathbin{{{sign}}} {term}")

    lines = [
        " ".join(signed_terms[index : index + 3])
        for index in range(0, len(signed_terms), 3)
    ]
    body = r" \\ & ".join(lines)
    return rf"\begin{{aligned}}T_{{{order}}}(x) = {{}} & {body}\end{{aligned}}"


def render_taylor_page() -> None:
    st.title("Taylor-Entwicklung")
    st.write(
        "Vergleiche eine Funktion mit ihrem Taylorpolynom. Erhöhe die Ordnung, "
        "um zu beobachten, wie sich das Polynom in der Nähe des Entwicklungspunktes annähert."
    )

    with st.sidebar:
        st.subheader("Taylor-Entwicklung")
        formula = st.text_input("Funktion f(x)", value="exp(x)", key="taylor_formula")
        formula_help()
        interval = st.slider(
            "Anzeigeintervall",
            min_value=-20.0,
            max_value=20.0,
            value=(-4.0, 4.0),
            step=0.1,
            key="taylor_interval",
            help="Funktion und Taylorpolynom werden nur in diesem Intervall gezeichnet.",
        )
        left, right = float(interval[0]), float(interval[1])
        if "taylor_point" not in st.session_state:
            st.session_state.taylor_point = 0.0
        st.session_state.taylor_point = min(
            max(float(st.session_state.taylor_point), left),
            right,
        )
        point = st.number_input(
            "Entwicklungspunkt p",
            min_value=left,
            max_value=right,
            step=0.25,
            format="%.4g",
            key="taylor_point",
        )
        order = st.number_input(
            "Ordnung",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
            key="taylor_order",
        )
        st.info("Mit dem Mausrad zoomen, durch Ziehen den Ausschnitt verschieben.")

    try:
        expression = parse_function(formula)
        exact_point = Float(str(point))
        polynomial = sum(
            diff(expression, X, degree).subs(X, exact_point)
            / factorial(degree)
            * (X - exact_point) ** degree
            for degree in range(int(order) + 1)
        ).expand()

        if polynomial.has(
            *[
                atom
                for atom in polynomial.atoms()
                if getattr(atom, "is_finite", None) is False
            ]
        ):
            raise ValueError("Taylorpolynom nicht definiert")

        figure = base_figure("Funktion und Taylorpolynom")
        function_y = add_function_trace(figure, expression, left, right)
        figure.update_xaxes(range=[left, right])
        figure.update_yaxes(range=function_y_range(function_y))
        taylor_x, taylor_y = sample_expression(polynomial, left, right)
        figure.add_trace(
            go.Scatter(
                x=taylor_x,
                y=taylor_y,
                mode="lines",
                name=rf"T_{int(order)}(x)",
                line={"color": "#dc2626", "width": 3, "dash": "dash"},
            )
        )
        point_value = numeric_value(expression, float(point))
        figure.add_trace(
            go.Scatter(
                x=[point],
                y=[point_value],
                mode="markers",
                name="Entwicklungspunkt",
                marker={"color": "#111827", "size": 11},
                hovertemplate="p = %{x:.6g}<br>f(p) = %{y:.6g}<extra></extra>",
            )
        )

        st.latex(taylor_formula_latex(expression, float(point), int(order)))
        st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG)
        st.caption(
            f"Taylorpolynom {int(order)}. Ordnung um p = {point:g}. "
            "Funktion und Polynom werden ausschließlich im gewählten Intervall angezeigt."
        )
    except Exception:
        st.error(
            "Für diese Eingabe konnte am gewählten Punkt kein Taylorpolynom berechnet werden."
        )
        st.info(
            "Prüfe die Funktion und ob sie am Entwicklungspunkt ausreichend oft "
            "differenzierbar ist, zum Beispiel `exp(x)` bei p = 0."
        )


def reset_newton_sequence(start: float, signature: tuple[str, float]) -> None:
    st.session_state.newton_signature = signature
    st.session_state.newton_values = [float(start)]
    st.session_state.newton_error = ""


def render_newton_page() -> None:
    st.title("Newton-Verfahren")

    with st.sidebar:
        st.subheader("Newton-Verfahren")
        formula = st.text_input("Funktion f(x)", value="x^2 - 2", key="newton_formula")
        formula_help()
        interval = st.slider(
            "Anzeigeintervall",
            min_value=-20.0,
            max_value=20.0,
            value=(-4.0, 4.0),
            step=0.1,
            key="newton_interval",
            help="Der Funktionsgraph wird nur in diesem x-Intervall angezeigt.",
        )
        left, right = float(interval[0]), float(interval[1])
        if "newton_start" not in st.session_state:
            st.session_state.newton_start = 2.0
        st.session_state.newton_start = min(
            max(float(st.session_state.newton_start), left),
            right,
        )
        start = st.number_input(
            "Startwert x₀",
            min_value=left,
            max_value=right,
            step=0.25,
            format="%.6g",
            key="newton_start",
        )

    signature = (formula.replace(" ", ""), float(start))
    if st.session_state.get("newton_signature") != signature:
        reset_newton_sequence(float(start), signature)

    expression = None
    derivative = None
    parse_error = ""
    try:
        expression = parse_function(formula)
        derivative = diff(expression, X)
    except Exception:
        parse_error = "Diese Eingabe konnte nicht als Funktion von x gelesen werden."

    with st.sidebar:
        current_index = len(st.session_state.newton_values) - 1
        calculate = st.button(
            f"Berechne x{subscript(current_index + 1)}",
            type="primary",
            width="stretch",
            disabled=bool(parse_error),
        )
        if st.button("Neu starten", width="stretch"):
            reset_newton_sequence(float(start), signature)
            st.rerun()
        st.info("Mit jedem Klick wird genau ein weiterer Newton-Schritt berechnet.")

    if parse_error:
        st.error(parse_error)
        st.info("Probiere zum Beispiel `x^2 - 2`, `cos(x) - x` oder `exp(x) - 3`.")
        return

    if calculate:
        current = st.session_state.newton_values[-1]
        try:
            function_value = numeric_value(expression, current)
            derivative_value = numeric_value(derivative, current)
            if abs(derivative_value) < 1e-12:
                raise ZeroDivisionError
            next_value = current - function_value / derivative_value
            if not isfinite(next_value) or abs(next_value) > 1e12:
                raise ArithmeticError
            st.session_state.newton_values.append(float(next_value))
            st.session_state.newton_error = ""
            st.rerun()
        except ZeroDivisionError:
            st.session_state.newton_error = (
                "Der nächste Schritt ist nicht definiert, weil f′(xₙ) = 0 ist."
            )
        except Exception:
            st.session_state.newton_error = (
                "Der nächste Newton-Schritt konnte an dieser Stelle nicht berechnet werden."
            )

    values = st.session_state.newton_values
    if st.session_state.newton_error:
        st.warning(st.session_state.newton_error)

    current = values[-1]
    current_y = np.nan
    derivative_value = np.nan
    next_preview = np.nan
    try:
        current_y = numeric_value(expression, current)
        derivative_value = numeric_value(derivative, current)
        if abs(derivative_value) >= 1e-12:
            candidate = current - current_y / derivative_value
            if isfinite(candidate) and abs(candidate) <= 1e12:
                next_preview = float(candidate)
    except ValueError:
        pass

    figure = base_figure("Funktionsgraph")
    function_y = add_function_trace(figure, expression, left, right)
    figure.update_xaxes(range=[left, right])
    figure.update_yaxes(range=function_y_range(function_y, include_zero=True))

    axis_points_x = [values[0]]
    axis_points_text = ["x₀"]
    axis_points_colors = ["#f59e0b"]
    axis_points_sizes = [11]
    if len(values) > 1:
        axis_points_x.append(current)
        axis_points_text.append(f"x{subscript(len(values) - 1)}")
        axis_points_colors.append("#dc2626")
        axis_points_sizes.append(13)
    figure.add_trace(
        go.Scatter(
            x=axis_points_x,
            y=np.zeros(len(axis_points_x)),
            mode="markers+text",
            text=axis_points_text,
            textposition="bottom center",
            name="Start und aktueller Wert",
            marker={
                "color": axis_points_colors,
                "size": axis_points_sizes,
            },
            hovertemplate="x = %{x:.10g}<extra></extra>",
        )
    )

    if isfinite(current_y):
        figure.add_trace(
            go.Scatter(
                x=[current],
                y=[current_y],
                mode="markers",
                name="(xₙ, f(xₙ))",
                marker={"color": "#dc2626", "size": 11},
            )
        )

    if isfinite(next_preview):
        figure.add_trace(
            go.Scatter(
                x=[current, next_preview],
                y=[current_y, 0],
                mode="lines",
                name="Tangente im aktuellen Punkt",
                line={"color": "#16a34a", "width": 2, "dash": "dash"},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[next_preview],
                y=[0],
                mode="markers+text",
                text=[f"x{subscript(len(values))}"],
                textposition="top center",
                name="nächster Schnittpunkt",
                marker={
                    "color": "#16a34a",
                    "size": 13,
                    "symbol": "circle-open",
                    "line": {"width": 3},
                },
                hovertemplate="x = %{x:.10g}<extra>nächster Wert</extra>",
            )
        )

    sequence_figure = go.Figure()
    iteration_numbers = list(range(len(values)))
    sequence_figure.add_trace(
        go.Scatter(
            x=iteration_numbers,
            y=values,
            mode="markers",
            marker={"size": 11, "color": "#7c3aed"},
            hovertemplate="n = %{x}<br>xₙ = %{y:.10g}<extra></extra>",
        )
    )
    sequence_figure.update_layout(
        height=330,
        margin={"l": 55, "r": 25, "t": 35, "b": 50},
        showlegend=False,
        dragmode="pan",
    )
    sequence_figure.update_xaxes(
        title="Iteration n",
        dtick=1,
        tickmode="linear",
        rangemode="tozero",
    )
    sequence_figure.update_yaxes(title="xₙ")

    st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG)
    st.plotly_chart(sequence_figure, width="stretch", config=PLOT_CONFIG)


with st.sidebar:
    st.title("Differentialrechnung")
    page = st.radio(
        "Seite",
        ("Taylor-Entwicklung", "Newton-Verfahren"),
        label_visibility="collapsed",
    )

if page == "Taylor-Entwicklung":
    render_taylor_page()
else:
    render_newton_page()

course_information()
