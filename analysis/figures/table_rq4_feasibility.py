import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent
PATH_OUT = DIR / "output_tables"

TARGET_TASKS = ["summarization", "translation"]
N_REPS = 30
MIN_WORD_SHARE = 0.5
MIN_DISTINCT_SHARE = 0.1
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*[.,;:!?]?")
COLUMNS = [
    ("i8mm", "Q4_K_M"),
    ("i8mm", "IQ4_XS"),
    ("gpu", "Q4_K_M"),
    ("gpu", "IQ4_XS"),
]
NOT_RUN = {("gpu", "IQ4_XS")}
MODELS = [
    ("qwen2-0_5b", "Qwen2-0.5B", "Qwen2-0\\_5B"),
    ("qwen2.5-1.5b", "Qwen2.5-1.5B", "Qwen2.5-1.5B"),
    ("phi-2", "Phi-2", "Phi-2"),
    ("qwen2.5-3b", "Qwen2.5-3B", "Qwen2.5-3B"),
    ("OLMoE", "OLMoE-1B-7B", "OLMoE-1B-7B-0125"),
    ("qwen2.5-7b", "Qwen2.5-7B", "Qwen2.5-7B"),
    ("llama", "Meta-Llama-3.1-8B", "Meta-Llama-3.1-8B"),
    ("gemma", "Gemma-2-9B", "Gemma-2-9B"),
    ("granite", "Granite-4.0-H-Tiny", "Granite-4.0-H-Tiny"),
    ("lfm2", "LFM2-8B-A1B", "LFM2-8B-A1B"),
]
GARBAGE_NOTE = {
    "Gemma-2-9B": "a",
    "OLMoE-1B-7B": "b",
    "Granite-4.0-H-Tiny": "b",
    "LFM2-8B-A1B": "b",
}


def is_garbage(text):
    tokens = text.split()
    words = sum(bool(WORD.fullmatch(t)) for t in tokens)
    return (
        words / len(tokens) < MIN_WORD_SHARE
        or len(set(tokens)) / len(tokens) < MIN_DISTINCT_SHARE
    )


def status_of(device, task, key, quant):
    files = list((ROOT / "data/runs").glob(f"{device}_{task}_*_{key}_{quant}.csv"))
    if (device, quant) in NOT_RUN:
        assert not files, files
        return "Not run", ""
    assert len(files) == 1, (device, task, key, quant, files)
    runs = pd.read_csv(files[0])
    assert len(runs) == N_REPS and (runs["__done"] == "DONE").all(), files[0]
    assert runs["model_response"].nunique() == 1, files[0]
    text = str(runs["model_response"].iloc[0])
    return "Unusable" if is_garbage(text) else "OK", text.replace("\n", " ")[:90]


rows = []
for key, label, _ in MODELS:
    row = {"Model": label}
    for device, quant in COLUMNS:
        col = f"{device} {quant}"
        per_task = {task: status_of(device, task, key, quant) for task in TARGET_TASKS}
        statuses = {s for s, _ in per_task.values()}
        assert len(statuses) == 1, (key, col, per_task)
        row[col] = statuses.pop()
        row[col + " excerpt"] = per_task["summarization"][1]
    rows.append(row)

df_out = pd.DataFrame(rows)
print(df_out[["Model"] + [f"{d} {q}" for d, q in COLUMNS]].to_string(index=False))
for r in rows:
    for device, quant in COLUMNS:
        col = f"{device} {quant}"
        if r[col] == "Unusable":
            print(f"{r['Model']} {col}: {r[col + ' excerpt']}")

PATH_OUT.mkdir(exist_ok=True)
df_out.to_csv(PATH_OUT / "tabella_rq4_feasibility.csv", index=False)


def rev(x):
    return f"\\rev{{{x}}}"


def cell(r, device, quant):
    s = r[f"{device} {quant}"]
    if s == "Unusable":
        return f"\\ding{{55}}\\textsuperscript{{{GARBAGE_NOTE[r['Model']]}}}"
    if s == "Not run":
        return "\\ding{55}\\textsuperscript{c}"
    return "\\checkmark"


header = " & ".join(
    f"\\textcolor{{white}}{{\\textbf{{{h}}}}}"
    for h in [
        "Model",
        "i8mm Q4",
        "i8mm IQ4",
        "GPU Q4",
        "GPU IQ4",
    ]
)
latex = [
    "\\begin{table}[t]",
    "\\centering",
    "\\caption{"
    + rev(
        "Feasibility of the i8mm and GPU OpenCL backends (Q4 = Q4\\_K\\_M, IQ4 = IQ4\\_XS). "
        "\\checkmark{}: 30 repetitions completed with readable output on both tasks; "
        "\\ding{55}{}: not usable (backend bug or not run)."
    )
    + "}",
    "\\label{tab:rq4_feasibility}",
    "\\small",
    "\\renewcommand{\\arraystretch}{1.3}",
    "\\begin{tabular}{lcccc}",
    "\\hline",
    "\\rowcolor{charcoal}",
    header + " \\\\",
    "\\hline",
]
for i, (r, (_, _, latex_label)) in enumerate(zip(rows, MODELS)):
    if i % 2 == 1:
        latex.append("\\rowcolor{lightgray!40}")
    latex.append(
        latex_label + " & " + " & ".join(cell(r, d, q) for d, q in COLUMNS) + " \\\\"
    )
latex += [
    "\\hline",
    "\\end{tabular}",
    "",
    "\\vspace{2pt}",
    "\\begin{minipage}{\\columnwidth}",
    "\\footnotesize",
    "\\textsuperscript{a}Likely the optimized \\texttt{q4\\_K} OpenCL kernel (coopk/dp4a). "
    "\\textsuperscript{b}4-bit \\texttt{MUL\\_MAT\\_ID} (MoE) output corrupted on Adreno. "
    "\\textsuperscript{c}No IQ4\\_XS kernel in OpenCL: falls back to the CPU.",
    "\\end{minipage}",
    "\\end{table}",
]
(PATH_OUT / "tabella_rq4_feasibility.tex").write_text("\n".join(latex) + "\n")
