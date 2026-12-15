import os
import glob

from main import run_analysis, HERE, OUT


def launch_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext

    root = tk.Tk()
    root.title("Аналіз зайнятості населення України (2017–2021)")
    root.geometry("1150x780")
    path_var = tk.StringVar()
    found = sorted(glob.glob(os.path.join(HERE, "*.csv")))
    if found:
        path_var.set(found[0])
    images = []                                 

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    ttk.Label(top, text="Файл CSV:").pack(side="left")
    ttk.Entry(top, textvariable=path_var).pack(side="left", fill="x", expand=True, padx=6)
    status = ttk.Label(root, text="Оберіть CSV і натисніть «Запустити аналіз».", padding=(8, 0))
    status.pack(fill="x")
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)
    report = scrolledtext.ScrolledText(nb, font="TkFixedFont", wrap="none")
    nb.add(report, text="Звіт")
    titles = ["1 Динаміка", "2 Розподіл", "3 Довірчі інтервали", "4 ANOVA", "5 Прогноз", "6 Монте-Карло"]

    def choose():
        p = filedialog.askopenfilename(title="Оберіть CSV", filetypes=[("CSV", "*.csv"), ("Усі файли", "*.*")])
        if p:
            path_var.set(p)

    def run():
        if not os.path.isfile(path_var.get()):
            messagebox.showerror("Помилка", "Спочатку оберіть існуючий файл CSV.")
            return
        status.config(text="Рахую…")
        root.update_idletasks()
        try:
            text, figs = run_analysis(path_var.get())
        except Exception as e:
            status.config(text="Помилка.")
            messagebox.showerror("Помилка аналізу", f"{type(e).__name__}: {e}")
            return
        report.delete("1.0", "end")
        report.insert("1.0", text)
        for tab in nb.tabs()[1:]:              
            nb.forget(tab)
        images.clear()
        for title, fp_ in zip(titles, figs):
            img = tk.PhotoImage(file=fp_)
            img = img.subsample(max(1, -(-img.width() // 1050)))
            images.append(img)
            frame = ttk.Frame(nb)
            ttk.Label(frame, image=img).pack(expand=True)
            nb.add(frame, text=title)
        status.config(text=f"Готово. Звіт і рисунки збережено в папку: {OUT}")

    ttk.Button(top, text="Обрати CSV…", command=choose).pack(side="left")
    ttk.Button(top, text="Запустити аналіз", command=run).pack(side="left", padx=6)
    root.mainloop()


if __name__ == "__main__":
    try:
        launch_gui()
    except ImportError:
        print("Tkinter недоступний. Запустіть розрахунки без вікна: python main.py файл.csv")