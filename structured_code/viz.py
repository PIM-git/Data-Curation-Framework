from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

class Visualizer:
    def __init__(self, show: bool = True):
        self.show = show

    def _maybe_show(self):
        if self.show:
            plt.show(block=False)
            input("Press Enter to close all plots...")
    
    
    def top_alarms(self, summary: pd.DataFrame, top_n: int = 10):
        top = summary.head(top_n)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=top, y="alarm_type", x="impact_score", palette="Reds")
        plt.title("Top Alarms Leading to Faults")
        plt.xlabel("Impact Score (Frequency / Avg Delay)")
        plt.ylabel("Alarm Type")
        plt.tight_layout()
        self._maybe_show()
    
    """ 
    def precision_recall(self, summary: pd.DataFrame):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            data=summary,
            x="precision",
            y="recall",
            size="impact_score",
            hue="alarm_type",
            palette="tab10",
            legend=False,
        )
        plt.title("Alarm Effectiveness: Precision vs Recall")
        plt.xlabel("Precision (Alarm → Fault Accuracy)")
        plt.ylabel("Recall (Coverage of Faults)")
        plt.grid(True)
        plt.tight_layout()
        self._maybe_show()

    """
    """
    def precision(self, summary: pd.DataFrame, top_n: int = 60):
        top = summary.sort_values(by="precision", ascending=False).head(top_n)
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(data=top, x="precision", y="alarm_type", palette="Blues_r")
        for bar in ax.containers[0]:
            width = bar.get_width()
            y = bar.get_y() + bar.get_height() / 2
            ax.text(x=width + 0.01, y=y, s=f"{width:.2f}", ha="left", va="center", fontsize=9)
        plt.title(f"Top {top_n} Alarms by Precision")
        plt.xlabel("Precision")
        plt.ylabel("Alarm Type")
        plt.xlim(0, 1.1)
        plt.grid(True, axis="x")
        plt.tight_layout()
        self._maybe_show()

    def recall(self, summary: pd.DataFrame, top_n: int = 10):
        top = summary.sort_values(by="recall", ascending=False).head(top_n)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=top, y="alarm_type", x="recall", palette="Greens_r")
        plt.title(f"Top {top_n} Alarms by Recall (Coverage of Faults)")
        plt.xlabel("Recall")
        plt.ylabel("Alarm Type")
        plt.xlim(0, 1)
        plt.grid(True, axis="x")
        plt.tight_layout()
        self._maybe_show()

    def alarm_combo_graph(self, rules_df: pd.DataFrame, summary_df: pd.DataFrame, top_n: int = 10):
        recall_map = summary_df.set_index("alarm_type")["recall"].to_dict()
        G = nx.DiGraph()
        fault_node = "FAULT"
        G.add_node(fault_node, color="red")

        for _, row in rules_df.head(top_n).iterrows():
            alarms = sorted(row["antecedents"])
            confidence = row["confidence"]
            support = row["support"]

            formatted = [(f"[{a}]" if recall_map.get(a, 0) > 0.4 else a) for a in alarms]
            combo_node = " + ".join(formatted)
            label = f"Conf: {confidence:.2f}, Supp: {support:.2f}"
            G.add_node(combo_node, color="lightblue")
            G.add_edge(combo_node, fault_node, label=label)

        pos = nx.spring_layout(G, k=0.7, seed=42)
        node_colors = [G.nodes[n].get("color", "gray") for n in G.nodes]
        plt.figure(figsize=(12, 8))
        nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=2500,
                font_size=9, font_weight="bold", arrows=True)
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
        plt.title("Alarm Combinations Leading to FAULT\n[alarm] = high recall")
        plt.axis("off")
        plt.tight_layout()
        self._maybe_show()

    def rule_heatmap(self, rules_df: pd.DataFrame, top_n: int = 20):
        rules_df = rules_df.sort_values(by="lift", ascending=False).head(top_n).copy()
        rules_df["antecedent_str"] = rules_df["antecedents"].apply(lambda x: ", ".join(x))
        plt.figure(figsize=(12, 6))
        pivot = rules_df.pivot_table(index="antecedent_str", values="lift", columns="consequents", fill_value=0)
        sns.heatmap(pivot, annot=True, cmap="YlGnBu", fmt=".2f")
        plt.title("Lift of Alarm Combinations (Top Rules)")
        plt.tight_layout()
        self._maybe_show()

    def transition_heatmap(self, merged_df: pd.DataFrame):
        df = merged_df.sort_values(["machine", "alarm_time"]).copy()
        df["next"] = df.groupby("machine")["alarm_type"].shift(-1)
        trans = df.groupby(["alarm_type", "next"]).size().unstack(fill_value=0)
        trans_probs = trans.div(trans.sum(axis=1).replace(0, 1), axis=0)
        plt.figure(figsize=(14, 10))
        sns.heatmap(trans_probs, cmap="YlGnBu")
        plt.title("Alarm → Next Alarm Transition Probabilities")
        plt.xlabel("Next alarm")
        plt.ylabel("Current alarm")
        plt.tight_layout()
        self._maybe_show()
    """
    """
    def top_sequences_by_pf(self, seq_results: pd.DataFrame, top_n: int = 15):
        df = seq_results.sort_values(["P(Fault)", "Support"], ascending=[False, False]).head(top_n).copy()
        df["Sequence_str"] = df["Sequence"].apply(lambda t: " → ".join(map(str, t)))
        plt.figure(figsize=(12, 7))
        ax = sns.barplot(data=df, x="P(Fault)", y="Sequence_str", hue="seq_len", dodge=False)
        ax.legend(title="Seq length", loc="lower right")
        for p, spct in zip(ax.patches, df["support_pct"]):
            ax.text(p.get_x() + p.get_width() + 0.01, p.get_y() + p.get_height() / 2, f"{spct:.1f}% sup", va="center", fontsize=9)
        plt.xlim(0, 1.05)
        plt.xlabel("P(Fault | sequence)")
        plt.ylabel("Sequence")
        plt.title(f"Top {top_n} Sequences by Fault Probability")
        plt.tight_layout()
        self._maybe_show()
     """
    
    """
    def support_vs_pf(self, seq_results: pd.DataFrame): 
        df = seq_results.copy()
        plt.figure(figsize=(10, 7))
        ax = plt.gca()
        sc = ax.scatter(df["support_pct"], df["P(Fault)"], s=df["Support"] * 12, alpha=0.7)
        for _, r in df.iterrows():
            label = " → ".join(map(str, r["Sequence"]))[:50]
            ax.annotate(label, (r["support_pct"], r["P(Fault)"]), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Support (%)")
        ax.set_ylabel("P(Fault | sequence)")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, ls="--", alpha=0.4)
        plt.title("Sequences: Support vs Fault Probability (bubble size = count)")
        plt.tight_layout()
        self._maybe_show()
    """

 
  
  
    