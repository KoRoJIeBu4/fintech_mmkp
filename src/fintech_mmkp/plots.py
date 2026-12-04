import matplotlib.pyplot as plt
import pandas as pd


def plot_balances(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(8):
        ax.plot(
            df["t"],
            df[f"b_{i}"],
            label=rf"$b_{i}(t)$",
            linewidth=2,
        )

    ax.set_title("Динамика кредитного портфеля", fontsize=15)
    ax.set_xlabel("Время")
    ax.set_ylabel("Задолженность, руб.")

    ax.legend(title="Группа задолженности")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    plt.show()
