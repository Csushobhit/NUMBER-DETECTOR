#!/usr/bin/env python3
# mnist_gui.py — Tkinter drawing app for MNIST CNN model
# Run:  python mnist_gui.py            (expects models/mnist_cnn.keras)
#    or python mnist_gui.py --model path/to/your_model.keras

import argparse
import os
import sys
import numpy as np

# GUI & imaging
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageOps, ImageTk

# Lazy import TensorFlow/Keras so the UI can start first
try:
    import tensorflow as tf  # noqa: F401
    from tensorflow import keras
except Exception:
    keras = None

# ---- Config ----
CANVAS_SIZE   = 280    # px; drawing canvas is square
BRUSH_SIZE    = 18     # stroke thickness
PREVIEW_SIZE  = 140    # px; shows 28x28 scaled up 5x
INVERT_INPUT  = True   # MNIST is white digit on black bg; we invert by default


class MNISTApp(tk.Tk):
    def __init__(self, model_path: str):
        super().__init__()
        self.title("MNIST Digit Predictor")
        self.resizable(False, False)

        # Check TF/Keras
        if keras is None:
            messagebox.showerror(
                "Missing TensorFlow",
                "TensorFlow is not installed in this environment.\n\n"
                "Install with:\n    pip install tensorflow"
            )
            self.after(100, self.destroy)
            return

        # Load model
        if not os.path.exists(model_path):
            messagebox.showerror("Model not found",
                                 f"Could not find model file:\n{os.path.abspath(model_path)}")
            self.after(100, self.destroy)
            return
        try:
            self.model = keras.models.load_model(model_path)
        except Exception as e:
            messagebox.showerror("Failed to load model", str(e))
            self.after(100, self.destroy)
            return

        # Offscreen image we draw into (single-channel “L”), white background
        self.img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
        self.draw = ImageDraw.Draw(self.img)

        self._last_xy = None
        self._preview_imgtk = None  # keep reference

        self._build_ui()
        self.update_preview()

    # ---------- UI ----------
    def _build_ui(self):
        main = ttk.Frame(self, padding=12)
        main.grid(row=0, column=0, sticky="nsew")

        # Left: drawing canvas + buttons
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsw")

        self.canvas = tk.Canvas(
            left, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="white", bd=1, relief="solid"
        )
        self.canvas.grid(row=0, column=0, columnspan=4)

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        ttk.Button(left, text="Predict", command=self.predict).grid(row=1, column=0, pady=(8,0), sticky="ew")
        ttk.Button(left, text="Clear", command=self.clear).grid(row=1, column=1, pady=(8,0), sticky="ew")
        ttk.Button(left, text="Save Drawing", command=self.save_drawing).grid(row=1, column=2, pady=(8,0), sticky="ew")
        ttk.Button(left, text="Save Preview", command=self.save_preview).grid(row=1, column=3, pady=(8,0), sticky="ew")

        # Right: preview + results
        right = ttk.Frame(main)
        right.grid(row=0, column=1, padx=(16,0), sticky="n")

        ttk.Label(right, text="Processed 28×28 Preview").grid(row=0, column=0, pady=(0,6))
        self.preview_lbl = ttk.Label(right)
        self.preview_lbl.grid(row=1, column=0)

        self.pred_var = tk.StringVar(value="Prediction: —")
        ttk.Label(right, textvariable=self.pred_var, font=("Segoe UI", 12, "bold")).grid(row=2, column=0, pady=(12,0))

        self.top3_var = tk.StringVar(value="Top-3: —")
        ttk.Label(right, textvariable=self.top3_var).grid(row=3, column=0, pady=(6,0))

        self.status_var = tk.StringVar(value=f"Loaded model: {os.path.basename(sys.argv[0])}")
        ttk.Label(main, textvariable=self.status_var, foreground="#555").grid(row=2, column=0, columnspan=2, sticky="w", pady=(10,0))

    # ---------- Drawing handlers ----------
    def _on_press(self, event):
        self._last_xy = (event.x, event.y)
        self._draw_dot(event.x, event.y)

    def _on_drag(self, event):
        if self._last_xy is None:
            self._last_xy = (event.x, event.y)
        x0, y0 = self._last_xy
        x1, y1 = event.x, event.y
        # Draw on the Tk canvas
        self.canvas.create_line(x0, y0, x1, y1, width=BRUSH_SIZE, capstyle=tk.ROUND, smooth=True)
        # Draw on the PIL image (stroke is black on white)
        self.draw.line([x0, y0, x1, y1], fill=0, width=BRUSH_SIZE, joint="curve")
        self._last_xy = (x1, y1)

    def _on_release(self, _):
        self._last_xy = None
        self.update_preview()

    def _draw_dot(self, x, y):
        r = BRUSH_SIZE // 2
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", outline="black")
        self.draw.ellipse((x-r, y-r, x+r, y+r), fill=0, outline=0)

    # ---------- Utilities ----------
    def clear(self):
        self.canvas.delete("all")
        self.img.paste(255, (0, 0, CANVAS_SIZE, CANVAS_SIZE))
        self.update_preview()
        self.pred_var.set("Prediction: —")
        self.top3_var.set("Top-3: —")

    def save_drawing(self):
        out = "drawing.png"
        try:
            self.img.save(out)
            messagebox.showinfo("Saved", f"Saved current drawing as {out}")
        except Exception as e:
            messagebox.showerror("Save failed", str(e))

    def save_preview(self):
        """Save the 28x28 processed image (as PNG)."""
        _, inv_or_small = self._preprocess28(return_pil=True)
        out = "preview_28x28.png"
        try:
            inv_or_small.save(out)
            messagebox.showinfo("Saved", f"Saved 28x28 preview as {out}")
        except Exception as e:
            messagebox.showerror("Save failed", str(e))

    def _preprocess28(self, return_pil=False):
        """
        Convert current drawing to MNIST-style 28x28, float32 in [0,1], shape (1,28,28,1).
        Steps:
          - Resize from 280x280 to 28x28 (LANCZOS).
          - Invert if INVERT_INPUT=True (MNIST digits are white on black).
          - Normalize to [0,1] and add batch+channel dims.
        """
        small = self.img.resize((28, 28), Image.LANCZOS).convert("L")
        if INVERT_INPUT:
            small = ImageOps.invert(small)
        arr = np.array(small, dtype="float32") / 255.0
        arr = arr.reshape(1, 28, 28, 1)
        return (arr, small) if return_pil else arr

    def update_preview(self):
        # get processed 28x28 (as PIL) and scale up for display
        _, small = self._preprocess28(return_pil=True)
        vis = small.resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.NEAREST)
        self._preview_imgtk = ImageTk.PhotoImage(vis)
        self.preview_lbl.configure(image=self._preview_imgtk)

    def predict(self):
        x = self._preprocess28()
        try:
            probs = self.model.predict(x, verbose=0)[0]
        except Exception as e:
            messagebox.showerror("Prediction failed", str(e))
            return

        pred = int(np.argmax(probs))
        top3_idx = probs.argsort()[-3:][::-1]
        top3 = ", ".join(f"{i}: {probs[i]*100:.1f}%" for i in top3_idx)

        self.pred_var.set(f"Prediction: {pred}")
        self.top3_var.set(f"Top-3: {top3}")
        self.status_var.set("Ready")


def main():
    parser = argparse.ArgumentParser(description="Tkinter MNIST digit predictor")
    parser.add_argument(
        "--model", type=str, default="models/mnist_cnn.keras",
        help="Path to saved Keras model (.keras or .h5)"
    )
    args = parser.parse_args()

    # Helpful warning if someone names the file tkinter.py/gui.py
    bad_names = {"tkinter.py", "gui.py"}
    this_file = os.path.basename(sys.argv[0]).lower()
    if this_file in bad_names:
        print(
            f"[Warning] Your script is named '{this_file}'. "
            "This can shadow imports or cause odd errors. "
            "Please rename to 'mnist_gui.py'.",
            file=sys.stderr
        )

    app = MNISTApp(args.model)
    try:
        app.mainloop()
    except tk.TclError as e:
        # Handle headless environments (no display)
        messagebox.showerror("Tkinter error", str(e))


if __name__ == "__main__":
    main()