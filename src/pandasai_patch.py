"""
Monkey-patch for PandasAI Python 3.14 compatibility.
Fixes deprecated AST nodes (ast.Num, ast.Index, ast.Str) used in code_cleaning.py.
"""
import ast
import sys

# Restore deprecated AST node types for backward compatibility
if not hasattr(ast, 'Num'):
    ast.Num = ast.Constant

if not hasattr(ast, 'Str'):
    ast.Str = ast.Constant

if not hasattr(ast, 'Index'):
    # ast.Index was removed - subscripts are now direct
    class Index:
        def __init__(self, value):
            self.value = value
    ast.Index = Index

print("✅ PandasAI Python 3.14 compatibility patch applied.")
