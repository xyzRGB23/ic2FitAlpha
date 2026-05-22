import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import re
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import expit
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def sigmoid(u, a, c, b, d):
    """
    alpha(u) = a / (1 + exp(-(u - c)/b)) + d
    """
    return a * expit((u - c) / b) + d


class SigmoidFitGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sigmoidaler Fit für alpha(u)")

        main = ttk.Frame(root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")

        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=0)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        input_frame = ttk.LabelFrame(main, text="Messwerttabelle einfügen")
        input_frame.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        input_frame.rowconfigure(0, weight=1)

        self.input_text = scrolledtext.ScrolledText(input_frame, width=42, height=28)
        self.input_text.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

        ttk.Button(button_frame, text="Fit berechnen", command=self.fit_and_plot).grid(row=0, column=0, sticky="ew", pady=2)
        ttk.Button(button_frame, text="Leeren", command=self.clear_input).grid(row=1, column=0, sticky="ew", pady=2)
        ttk.Button(button_frame, text="Beispiel Seesand", command=self.load_seesand).grid(row=2, column=0, sticky="ew", pady=2)
        ttk.Button(button_frame, text="Beispiel Al2O3", command=self.load_al2o3).grid(row=3, column=0, sticky="ew", pady=2)

        plot_frame = ttk.LabelFrame(main, text="Plot und Fitparameter")
        plot_frame.grid(row=0, column=1, sticky="nsew")
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.fig, self.ax = plt.subplots(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.result_text = tk.Text(plot_frame, height=11, width=85)
        self.result_text.grid(row=1, column=0, sticky="ew", padx=0, pady=(10, 0))

        self.load_default_input()

    def load_default_input(self):
        example = (
            "u\talpha\n"
            "0,014030188\t129,0576286\n"
            "0,017537735\t141,4920223\n"
            "0,026306602\t136,3406137\n"
            "0,03507547\t140,2555127\n"
            "0,043844337\t139,2127208\n"
            "0,052613204\t186,619046\n"
            "0,070150939\t248,8253947\n"
            "0,087688674\t291,8043265\n"
            "0,105226409\t309,9163192\n"
        )

        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", example)

    def clear_input(self):
        self.input_text.delete("1.0", tk.END)
        self.ax.clear()
        self.canvas.draw()
        self.result_text.delete("1.0", tk.END)

    def parse_number(self, text):
        return float(text.strip().replace(",", "."))

    def parse_input_table(self):
        text = self.input_text.get("1.0", tk.END)

        u_values = []
        alpha_values = []

        number_pattern = re.compile(
            r"^[+-]?\d+(?:[,.]\d+)?(?:[eE][+-]?\d+)?$"
        )

        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()

            if not line:
                continue

            cleaned_line = line.replace("\t", " ").replace(";", " ")
            parts = cleaned_line.split()

            numeric_parts = [
                part for part in parts
                if number_pattern.fullmatch(part)
            ]

            if len(numeric_parts) == 0:
                continue

            if len(numeric_parts) < 2:
                raise ValueError(
                    f"In Zeile {line_number} wurde nur ein Zahlenwert gefunden."
                )

            u_values.append(self.parse_number(numeric_parts[0]))
            alpha_values.append(self.parse_number(numeric_parts[1]))

        if len(u_values) < 5:
            raise ValueError(
                "Für einen stabilen sigmoidalen Fit sollten mindestens 5 Messpunkte vorhanden sein."
            )

        u = np.array(u_values, dtype=float)
        alpha = np.array(alpha_values, dtype=float)

        if np.max(u) == np.min(u):
            raise ValueError("Die u-Werte dürfen nicht alle identisch sein.")

        if np.max(alpha) == np.min(alpha):
            raise ValueError("Die alpha-Werte dürfen nicht alle identisch sein.")

        sort_idx = np.argsort(u)

        return u[sort_idx], alpha[sort_idx]

    def initial_guess(self, u, alpha):
        d0 = np.min(alpha)
        a0 = np.max(alpha) - np.min(alpha)

        alpha_mid = d0 + a0 / 2
        c0 = u[np.argmin(np.abs(alpha - alpha_mid))]

        u_range = np.max(u) - np.min(u)
        b0 = u_range / 8

        return [a0, c0, b0, d0]

    def fit_and_plot(self):
        try:
            u, alpha = self.parse_input_table()

            p0 = self.initial_guess(u, alpha)

            u_min = np.min(u)
            u_max = np.max(u)
            u_span = u_max - u_min

            lower_bounds = [
                0,
                u_min - u_span,
                u_span * 1e-6,
                -np.inf
            ]

            upper_bounds = [
                np.inf,
                u_max + u_span,
                u_span * 100,
                np.inf
            ]

            popt, pcov = curve_fit(
                sigmoid,
                u,
                alpha,
                p0=p0,
                bounds=(lower_bounds, upper_bounds),
                maxfev=50000
            )

            a, c, b, d = popt

            if pcov is not None and np.all(np.isfinite(pcov)):
                perr = np.sqrt(np.diag(pcov))
            else:
                perr = np.full_like(popt, np.nan)

            alpha_fit_points = sigmoid(u, *popt)
            residuals = alpha - alpha_fit_points

            n = len(alpha)
            p = len(popt)
            dof = max(1, n - p)

            rss = np.sum(residuals ** 2)
            tss = np.sum((alpha - np.mean(alpha)) ** 2)

            r2 = 1 - rss / tss if tss > 0 else np.nan
            residual_std = np.sqrt(rss / dof)

            u_pad = 0.08 * u_span

            u_plot = np.linspace(u_min - u_pad, u_max + u_pad, 500)
            alpha_plot = sigmoid(u_plot, *popt)

            self.ax.clear()

            self.ax.scatter(u, alpha, label="Messwerte")
            self.ax.plot(u_plot, alpha_plot, label="sigmoidaler Fit")

            self.ax.set_xlabel("Strömungsgeschwindigkeit u [m/s]")
            self.ax.set_ylabel(r"Wärmeübergangskoeffizient $\alpha$ [W/(K m²)]")
            self.ax.set_title("Sigmoidaler Fit von alpha(u)")
            self.ax.grid(True)
            self.ax.legend()

            alpha_min = min(np.min(alpha), np.min(alpha_plot))
            alpha_max = max(np.max(alpha), np.max(alpha_plot))
            alpha_span = alpha_max - alpha_min
            alpha_pad = 0.08 * alpha_span if alpha_span > 0 else 1

            self.ax.set_xlim(u_min - u_pad, u_max + u_pad)
            self.ax.set_ylim(alpha_min - alpha_pad, alpha_max + alpha_pad)

            self.fig.tight_layout()
            self.canvas.draw()

            self.result_text.delete("1.0", tk.END)

            result = (
                "Fitfunktion:\n"
                "alpha(u) = a / (1 + exp(-(u - c)/b)) + d\n\n"
                f"a = {a:.8g} ± {perr[0]:.3g} W/(K m²)\n"
                f"c = {c:.8g} ± {perr[1]:.3g} m/s\n"
                f"b = {b:.8g} ± {perr[2]:.3g} m/s\n"
                f"d = {d:.8g} ± {perr[3]:.3g} W/(K m²)\n\n"
                f"Wendepunkt: u = c = {c:.8g} m/s\n"
                f"Residual standard error = {residual_std:.8g}\n"
                f"R² = {r2:.8g}\n\n"
                "Protokollform:\n"
                f"alpha(u) = {a:.8g} / (1 + exp(-(u - {c:.8g}) / {b:.8g})) + {d:.8g}\n"
            )

            self.result_text.insert(tk.END, result)

        except Exception as e:
            messagebox.showerror("Fehler beim Fit", str(e))

    def load_seesand(self):
        data = (
            "u\talpha\n"
            "0,0175377347759664\t135,600079314334\n"
            "0,0263066021639496\t131,243768355054\n"
            "0,0350754695519329\t139,471962398419\n"
            "0,0526132043278993\t176,781535345281\n"
            "0,0701509391038657\t222,025031051237\n"
            "0,0876886738798321\t268,446035153945\n"
            "0,1052264086557990\t300,788930955625\n"
            "0,1227641434317650\t335,357211080377\n"
        )

        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", data)

    def load_al2o3(self):
        data = (
            "u\talpha\n"
            "0,052613204328\t128,393903670773\n"
            "0,070150939104\t129,578622505105\n"
            "0,087688673880\t132,795113134664\n"
            "0,105226408656\t133,982904844277\n"
            "0,122764143432\t199,016236867894\n"
            "0,140301878208\t282,628089841324\n"
            "0,157839612984\t315,132302137240\n"
            "0,175377347760\t362,402147457826\n"
            "0,192915082536\t389,409586523141\n"
        )

        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", data)


if __name__ == "__main__":
    root = tk.Tk()
    app = SigmoidFitGUI(root)
    root.mainloop()
