import nbformat as nbf
import os

notebook_path = "/Users/mahir/multilingual-review-intelligence-nlp/nlp.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Look for the cell containing plt.rcParams['font.family'] = 'Noto Sans Devanagari'
for cell in nb.cells:
    if cell.cell_type == 'code':
        if "plt.rcParams['font.family'] = 'Noto Sans Devanagari'" in cell.source:
             cell.source = cell.source.replace(
                 "plt.rcParams['font.family'] = 'Noto Sans Devanagari'",
                 "# Using Kohinoor Devanagari which is available on macOS\nplt.rcParams['font.family'] = 'Kohinoor Devanagari'\nplt.rcParams['axes.unicode_minus'] = False"
             )
             print("Updated font setting.")

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
