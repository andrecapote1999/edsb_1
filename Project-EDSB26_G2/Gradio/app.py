import tempfile

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from model import ChurnProject, monthly_revenue, topk_table

# ZeroGPU Spaces (free accounts) require at least one @spaces.GPU function to start.
# This app runs on CPU only, so the function below is never called.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass

project = ChurnProject()
BLACK, GRAY = "#000000", "#A6A6A6"
BY_VALUE = "Expected value (probability × monthly revenue)"
BY_RISK = "Churn probability only"


def save_csv(table, name):
    path = f"{tempfile.mkdtemp()}/{name}"
    table.to_csv(path, index=False)
    return path


def display_table(table):
    t = table.copy()
    t["Churn probability"] = (t["Churn probability"] * 100).round(1)
    t = t.rename(columns={"Churn probability": "Churn probability (%)"})
    return t.round(2)


def rank(scored, rule):
    col = "Expected value at risk ($/month)" if rule == BY_VALUE else "Churn probability"
    return scored.sort_values(col, ascending=False, kind="mergesort")


# ---------- Tab 1: who leaves ----------
SEGMENTS = ["Contract", "Tenure band", "Internet Type", "Offer", "Payment Method",
            "Online Security", "Premium Tech Support"]


def churn_by(segment):
    d = project.df.copy()
    d["churn"] = project.y
    d["Tenure band"] = pd.cut(d["Tenure in Months"], [0, 6, 12, 24, 48, 72],
                              labels=["1-6 m", "7-12 m", "13-24 m", "25-48 m", "49-72 m"])
    d["Internet Type"] = d["Internet Type"].fillna("No Internet")
    g = d.groupby(segment, observed=True)["churn"].agg(["mean", "size"])
    if segment != "Tenure band":
        g = g.sort_values("mean", ascending=False)
    avg = d["churn"].mean()
    fig = Figure(figsize=(8, 0.55 * len(g) + 1.4), layout="constrained")
    ax = fig.subplots()
    ax.barh([str(i) for i in g.index], g["mean"], color=[BLACK if v > avg else GRAY for v in g["mean"]])
    for i, (rate, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(rate + 0.01, i, f"{rate:.1%}  (n = {n:,})", va="center")
    ax.axvline(avg, ls="--", lw=1, color=BLACK)
    ax.invert_yaxis()
    ax.set_xlim(0, g["mean"].max() + 0.25)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_title(f"Churn rate by {segment.lower()} (black = above the {avg:.1%} average)",
                 loc="left", fontweight="bold")
    return fig


# ---------- Tab 2: priority list ----------
test_scored = project.score(project.test)
test_scored["Actually churned"] = np.where(project.y_test == 1, "Yes", "No")


def priority_list(percent, rule):
    k = int(np.ceil(percent / 100 * len(test_scored)))
    ranked = rank(test_scored, rule)
    top = ranked.head(k)
    caught = top["Actually churned"].eq("Yes")
    total = int(project.y_test.sum())
    revenue = top.loc[caught, "Avg monthly revenue ($)"].sum()
    summary = (
        f"### Contacting {k} of {len(ranked):,} customers ({percent:.0f}%)\n"
        f"| Churners found | Precision | Recall | Lift vs random | Monthly revenue of churners found |\n"
        f"|---|---|---|---|---|\n"
        f"| **{caught.sum()}** of {total} | {caught.mean():.1%} | {caught.sum() / total:.1%} "
        f"| {caught.mean() / project.y_test.mean():.2f}× | **${revenue:,.0f}** |"
    )

    n = len(ranked)
    share = np.arange(1, n + 1) / n
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    ax = fig.subplots()
    for r, style in ((BY_VALUE, "-"), (BY_RISK, ":")):
        y = rank(test_scored, r)["Actually churned"].eq("Yes").cumsum() / total
        ax.plot(share * 100, y * 100, style, color=BLACK, lw=2, label=r)
    ax.plot([0, 100], [0, 100], "--", color=GRAY, label="Random")
    ax.axvline(percent, color="#1B5EB8", lw=1)
    ax.set(xlabel="% of customers contacted", ylabel="% of churners found", xlim=(0, 100), ylim=(0, 102))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    out = top.copy()
    out.insert(0, "Rank", range(1, k + 1))
    return summary, fig, display_table(out), save_csv(display_table(out), "priority_list_test.csv")


# ---------- Tab 3: single customer ----------
FIELDS = [f for f in project.features]
CHOICES = {c: sorted(project.df[c].dropna().unique().tolist())
           for c in FIELDS if not pd.api.types.is_numeric_dtype(project.df[c])}
CHOICES["Internet Type"] = ["None"] + CHOICES["Internet Type"]
FORM = {
    "Contract and billing": ["Contract", "Offer", "Payment Method", "Paperless Billing",
                             "Tenure in Months", "Monthly Charge", "Total Charges"],
    "Services": ["Internet Type", "Phone Service", "Multiple Lines", "Online Security", "Online Backup",
                 "Device Protection Plan", "Premium Tech Support", "Streaming TV", "Streaming Movies",
                 "Streaming Music", "Unlimited Data"],
}
FORM_FIELDS = [f for group in FORM.values() for f in group]
INTERNET_ADDONS = ["Online Security", "Online Backup", "Device Protection Plan", "Premium Tech Support",
                   "Streaming TV", "Streaming Movies", "Streaming Music", "Unlimited Data"]
test_ids = test_scored.sort_values("Expected value at risk ($/month)", ascending=False)["Customer ID"].tolist()


def load_customer(customer_id):
    row = project.df.loc[project.df["Customer ID"] == customer_id].iloc[0]
    values = []
    for f in FORM_FIELDS:
        v = row[f]
        if f == "Internet Type" and pd.isna(v):
            v = "None"
        values.append(v.item() if hasattr(v, "item") else v)
    return values


def consistent(row):
    """Keep the service columns coherent with each other."""
    if row["Internet Type"] == "None":
        row["Internet Type"] = np.nan  # same encoding as the training data
        row.update({c: "No" for c in INTERNET_ADDONS})
        row["Avg Monthly GB Download"] = 0
        row["Total Extra Data Charges"] = 0
    if row["Phone Service"] == "No":
        row["Multiple Lines"] = "No"
        row["Avg Monthly Long Distance Charges"] = 0.0
        row["Total Long Distance Charges"] = 0.0
    return row


def predict_customer(customer_id, *values):
    entered = dict(zip(FORM_FIELDS, values))
    if any(v is None for v in entered.values()):
        raise gr.Error("Please fill in every field.")
    if entered["Tenure in Months"] < 1:
        raise gr.Error("Tenure must be at least 1 month.")
    # Columns that are not on the form come from the loaded customer
    base = project.df.loc[project.df["Customer ID"] == customer_id].iloc[0]
    row = {f: base[f] for f in project.features}
    row.update(entered)
    # If tenure or monthly charge changed but Total Charges was not edited, recompute it
    changed = any(row[c] != base[c] for c in ("Tenure in Months", "Monthly Charge"))
    if changed and row["Total Charges"] == base["Total Charges"]:
        row["Total Charges"] = row["Tenure in Months"] * row["Monthly Charge"]
    if row["Internet Type"] != "None":
        if pd.isna(base["Internet Type"]):  # internet added: use a typical download volume
            row["Avg Monthly GB Download"] = project.df.loc[
                project.df["Internet Type"].notna(), "Avg Monthly GB Download"].median()
    if row["Phone Service"] == "Yes" and base["Phone Service"] == "No":
        row["Avg Monthly Long Distance Charges"] = project.df.loc[
            project.df["Phone Service"] == "Yes", "Avg Monthly Long Distance Charges"].median()
    if row["Tenure in Months"] != base["Tenure in Months"] or row["Phone Service"] != base["Phone Service"]:
        row["Total Long Distance Charges"] = row["Avg Monthly Long Distance Charges"] * row["Tenure in Months"]
    row = consistent(row)

    scenarios = {"Current profile": {}}
    if row["Contract"] == "Month-to-Month":
        scenarios["Move to a one-year contract"] = {"Contract": "One Year"}
        scenarios["Move to a two-year contract"] = {"Contract": "Two Year"}
    if isinstance(row["Internet Type"], str):
        for c in ("Online Security", "Premium Tech Support"):
            if row[c] == "No":
                scenarios[f"Add {c}"] = {c: "Yes"}
    if row["Payment Method"] != "Credit Card":
        scenarios["Pay by credit card"] = {"Payment Method": "Credit Card"}
    if row["Offer"] == "Offer E":
        scenarios["Remove Offer E"] = {"Offer": "None"}

    table = pd.DataFrame([{**row, **change} for change in scenarios.values()])
    p = project.predict(table)
    revenue = row["Total Charges"] / row["Tenure in Months"]
    value = p[0] * revenue
    cut = test_scored["Expected value at risk ($/month)"].quantile(0.90)
    verdict = ("🔴 **Inside the top 10% by expected value: contact this month.**" if value >= cut
               else "⚪ Outside the top 10% by expected value.")
    summary = (f"## Churn probability: {p[0]:.1%}\n"
               f"Average monthly revenue **${revenue:,.2f}** · Expected value at risk **${value:,.2f}/month** "
               f"(top 10% starts at ${cut:,.2f})\n\n{verdict}")
    what_if = pd.DataFrame({"Scenario": list(scenarios), "Churn probability (%)": (p * 100).round(1),
                            "Change (points)": ((p - p[0]) * 100).round(1)})
    return summary, what_if


# ---------- Tab 4: score a file ----------
template_path = save_csv(project.test[["Customer ID"] + project.features].head(50), "template.csv")


def score_file(path, percent, rule):
    if path is None:
        raise gr.Error("Upload a CSV file first.")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = [c for c in ["Customer ID"] + project.features if c not in df.columns]
    if missing:
        raise gr.Error(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise gr.Error("The file has no rows.")
    df["Offer"] = df["Offer"].fillna("None")
    df["Internet Type"] = df["Internet Type"].replace(["None", "No Internet"], np.nan)
    for c in project.features:
        if pd.api.types.is_numeric_dtype(project.df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[["Tenure in Months", "Total Charges"]].isna().any().any() or (df["Tenure in Months"] < 1).any():
        raise gr.Error("Every row needs numeric Total Charges and Tenure in Months (at least 1).")
    ranked = rank(project.score(df), rule)
    top = ranked.head(int(np.ceil(percent / 100 * len(ranked)))).copy()
    top.insert(0, "Rank", range(1, len(top) + 1))
    top = display_table(top)
    return top, save_csv(top, "priority_list.csv")


# ---------- Tab 5: model ----------
test_table = pd.DataFrame({"Metric": list(project.test_metrics),
                           "Test set": [round(v, 3) for v in project.test_metrics.values()]})


def topk_by_rule(rule):
    """Top 5/10/20% of the test set under one ranking rule, with the revenue of the churners found."""
    ranked = rank(test_scored, rule)
    churned = ranked["Actually churned"].eq("Yes")
    table = topk_table(churned.astype(int), np.arange(len(ranked), 0, -1))
    table["$ / month"] = [
        f"{ranked.head(n).loc[churned.head(n), 'Avg monthly revenue ($)'].sum():,.0f}"
        for n in table["Customers"]]
    return table


topk_probability = topk_by_rule(BY_RISK)
topk_value = topk_by_rule(BY_VALUE)


with gr.Blocks(title="Telco Customer Churn") as demo:
    gr.Markdown(
        "# Telco Customer Churn: who should we contact first?\n"
        "Enterprise Data Science Bootcamp 2026 · Group 2 · NOVA IMS · "
        "André Capote, João Gonçalves, Paulo Amaro, Tomás Ramos"
    )

    with gr.Tab("Who leaves"):
        gr.Markdown(f"**{project.y.sum():,}** of **{len(project.y):,}** existing customers churned "
                    f"(**{project.y.mean():.1%}**). The 454 customers who joined in the quarter are excluded.")
        segment = gr.Dropdown(SEGMENTS, value="Contract", label="Segment")
        segment_plot = gr.Plot()
        segment.change(churn_by, segment, segment_plot)
        gr.Markdown("These are associations, not causes.")

    with gr.Tab("Priority list"):
        gr.Markdown("Test set (1,318 customers never used for training), so the real outcome is known.")
        with gr.Row():
            percent = gr.Slider(1, 50, value=10, step=1, label="Contact capacity (% of customers)")
            rule = gr.Radio([BY_VALUE, BY_RISK], value=BY_VALUE, label="Rank by")
        summary = gr.Markdown()
        gains = gr.Plot()
        ranked_table = gr.Dataframe(interactive=False, max_height=420)
        download = gr.File(label="Download list (CSV)")
        outputs = [summary, gains, ranked_table, download]
        percent.release(priority_list, [percent, rule], outputs)
        rule.change(priority_list, [percent, rule], outputs)

    with gr.Tab("Customer simulator"):
        gr.Markdown("Load a test customer, change contract, billing or service fields and estimate the risk. "
                    "All other information is kept from the loaded customer.")
        customer = gr.Dropdown(test_ids, value=test_ids[0], label="Customer (ordered by expected value)",
                               filterable=True)
        inputs = {}
        initial = dict(zip(FORM_FIELDS, load_customer(test_ids[0])))
        for title, fields in FORM.items():
            with gr.Accordion(title, open=title == "Contract and billing"):
                for start in range(0, len(fields), 4):
                    with gr.Row():
                        for f in fields[start:start + 4]:
                            if f in CHOICES:
                                inputs[f] = gr.Dropdown(CHOICES[f], value=initial[f], label=f)
                            else:
                                inputs[f] = gr.Number(value=initial[f], label=f, minimum=0)
        form = [inputs[f] for f in FORM_FIELDS]
        button = gr.Button("Estimate churn risk", variant="primary")
        result = gr.Markdown()
        what_if = gr.Dataframe(label="What-if scenarios", interactive=False)
        gr.Markdown("Scenarios show how the **model's estimate** changes. They do not prove that an action "
                    "will retain the customer: measure that with a control group. If you change tenure or "
                    "monthly charge and leave Total Charges as it was, it is recalculated as tenure × charge.")
        customer.change(load_customer, customer, form).then(predict_customer, [customer] + form, [result, what_if])
        button.click(predict_customer, [customer] + form, [result, what_if])

    with gr.Tab("Score a file"):
        gr.Markdown("Upload a CSV with the same columns as the template and get the ranked contact list. "
                    "Do not upload real personal data to a public Space.")
        gr.File(value=template_path, label="Template (50 customers)")
        upload = gr.File(label="Your CSV", file_types=[".csv"], type="filepath")
        with gr.Row():
            file_percent = gr.Slider(1, 100, value=10, step=1, label="Contact capacity (%)")
            file_rule = gr.Radio([BY_VALUE, BY_RISK], value=BY_VALUE, label="Rank by")
        run = gr.Button("Score file", variant="primary")
        file_table = gr.Dataframe(interactive=False, max_height=420)
        file_download = gr.File(label="Download list (CSV)")
        run.click(score_file, [upload, file_percent, file_rule], [file_table, file_download])

    with gr.Tab("Model"):
        gr.Markdown("**Gradient Boosting calibrated + FE**, chosen by PR-AUC on validation "
                    "(train 60% / validation 20% / test 20%). Churn Score, CLTV, Satisfaction Score and "
                    "post-churn variables are not predictors.")
        gr.Dataframe(project.experiments, label="Candidates", interactive=False)
        gr.Dataframe(test_table, label="Winner on the test set", interactive=False)
        with gr.Row():
            gr.Dataframe(topk_probability, label="Top-k: probability only", interactive=False)
            gr.Dataframe(topk_value, label="Top-k: churn risk × average monthly revenue", interactive=False)
        gr.Markdown("Test set. Average monthly revenue = Total Charges / Tenure in Months. "
                    "Revenue is summed over the churners found in each list.")

    demo.load(churn_by, segment, segment_plot)
    demo.load(priority_list, [percent, rule], [summary, gains, ranked_table, download])
    demo.load(predict_customer, [customer] + form, [result, what_if])

if __name__ == "__main__":
    demo.launch()
