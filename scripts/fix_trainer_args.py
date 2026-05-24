import nbformat as nbf
import os

notebook_path = "/Users/mahir/multilingual-review-intelligence-nlp/nlp.ipynb"

if not os.path.exists(notebook_path):
    print(f"File not found: {notebook_path}")
    exit(1)

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

updated = False
for cell in nb.cells:
    if cell.cell_type == 'code':
        if "evaluation_strategy" in cell.source:
             cell.source = cell.source.replace("evaluation_strategy", "eval_strategy")
             print(f"Updated 'evaluation_strategy' to 'eval_strategy' in a cell.")
             updated = True

if updated:
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook updated successfully.")
else:
    print("No occurrences of 'evaluation_strategy' found in code cells.")
