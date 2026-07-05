import tkinter as tk
from tkinter import ttk, messagebox
from deep_translator import GoogleTranslator

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

LANGUAGES = GoogleTranslator().get_supported_languages(as_dict=True)
LANGUAGE_NAMES = sorted(name.title() for name in LANGUAGES.keys())


def language_code(name):
    return LANGUAGES[name.lower()]


class TranslatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Language Translation Tool")
        self.geometry("700x500")

        tk.Label(self, text="Enter text:").pack()
        self.input_text = tk.Text(self, height=8)
        self.input_text.pack(fill="both", expand=True, padx=10, pady=5)

        controls = tk.Frame(self)
        controls.pack(pady=5)

        tk.Label(controls, text="From:").grid(row=0, column=0)
        self.source_lang = ttk.Combobox(controls, values=["Auto Detect"] + LANGUAGE_NAMES, state="readonly")
        self.source_lang.set("Auto Detect")
        self.source_lang.grid(row=0, column=1, padx=5)

        tk.Label(controls, text="To:").grid(row=0, column=2)
        self.target_lang = ttk.Combobox(controls, values=LANGUAGE_NAMES, state="readonly")
        self.target_lang.set("French")
        self.target_lang.grid(row=0, column=3, padx=5)

        tk.Button(controls, text="Translate", command=self.translate_text).grid(row=0, column=4, padx=10)

        tk.Label(self, text="Translated text:").pack()
        self.output_text = tk.Text(self, height=8, state="disabled", bg="#f0f0f0")
        self.output_text.pack(fill="both", expand=True, padx=10, pady=5)

        bottom = tk.Frame(self)
        bottom.pack(pady=5)
        tk.Button(bottom, text="Copy", command=self.copy_result).pack(side="left", padx=5)
        tk.Button(bottom, text="Speak", command=self.speak_result).pack(side="left", padx=5)
        tk.Button(bottom, text="Clear", command=self.clear_all).pack(side="left", padx=5)

    def translate_text(self):
        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty", "Enter text to translate.")
            return

        src = self.source_lang.get()
        tgt = self.target_lang.get()
        src_code = "auto" if src == "Auto Detect" else language_code(src)
        tgt_code = language_code(tgt)

        try:
            result = GoogleTranslator(source=src_code, target=tgt_code).translate(text)
            self.output_text.config(state="normal")
            self.output_text.delete("1.0", "end")
            self.output_text.insert("1.0", result)
            self.output_text.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def copy_result(self):
        text = self.output_text.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)

    def speak_result(self):
        text = self.output_text.get("1.0", "end").strip()
        if text and TTS_AVAILABLE:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()

    def clear_all(self):
        self.input_text.delete("1.0", "end")
        self.output_text.config(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.config(state="disabled")


if __name__ == "__main__":
    TranslatorApp().mainloop()