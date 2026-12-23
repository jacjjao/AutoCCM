from __future__ import annotations

import ast
import json
import re
import textwrap

from .contracts import DeviceFeature
from .models import GeneratedDeviceCode, GeneratedJoinFunction

MAX_SOURCE_CHARS = 60_000


class OutputContractError(ValueError):
    """The model answered, but not with what was asked for.

    The message describes the violated rule and is safe to return to the caller.
    """


class InvalidBehaviorError(ValueError):
    """The model reported that the feature cannot perform the requested behavior."""


# =============================================================================
# 共用底層解析與 AST 工具
# =============================================================================

def parse_url_list(raw_output: str) -> list[str]:
    """Read a JSON list of HTTP(S) URLs from a search answer; anything else is no result."""
    cleaned = raw_output.strip()
    match = re.search(r"```(?:python|json)?\s*(.*?)\s*```", cleaned, flags=re.S | re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    urls = [item.strip() for item in parsed if isinstance(item, str)]
    return list(dict.fromkeys(url for url in urls if re.fullmatch(r"https?://[^\s\"'<>]{1,1990}", url)))


def _clean_nbsp(content: str) -> str:
    """
    替換字串中的不換行空格 (NBSP, \xa0) 為一般空格。
    防止 Python AST 解析器遇到 NBSP 時拋出 SyntaxError。
    """
    return content.replace("\xa0", " ")


def _extract_code_blocks(
    content: str,
    fallback_generic_fence: bool = False,
) -> list[str]:
    """
    從 Markdown 文字中逐行擷取 Python 程式碼區塊，並自動相容未閉合的尾端區塊。
    若 fallback_generic_fence 為 True，在找不到 ```python 區塊時會退回尋找無語言標籤的 ``` 區塊。
    """
    lines = content.splitlines()

    def _scan(open_pattern: str) -> list[str]:
        blocks: list[str] = []
        current: list[str] = []
        inside = False

        for line in lines:
            stripped = line.strip()
            if not inside and re.match(open_pattern, stripped, re.IGNORECASE):
                inside = True
                current = []
            elif inside and stripped == "```":
                blocks.append(textwrap.dedent("\n".join(current)))
                inside = False
            elif inside:
                current.append(line)

        if inside and current:
            blocks.append(textwrap.dedent("\n".join(current)))

        return blocks

    blocks = _scan(r"^```(?:python|py)$")
    if not blocks and fallback_generic_fence:
        blocks = _scan(r"^```$")

    return blocks


def _is_main_guard(node: ast.AST) -> bool:
    """判斷 AST 節點是否為 if __name__ == '__main__': 區塊。"""
    if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
        left = node.test.left
        if isinstance(left, ast.Name) and left.id == "__name__":
            return True
    return False


def _extract_node_snippet(node: ast.stmt, source_lines: list[str]) -> str:
    """依據 AST 節點行號（含 decorator）還原乾淨的原始碼片段。"""
    start_line = node.lineno
    decorators = getattr(node, "decorator_list", None)
    if decorators:
        start_line = min(start_line, decorators[0].lineno)

    start = start_line - 1
    end = getattr(node, "end_lineno", None) or node.lineno
    return textwrap.dedent("\n".join(source_lines[start:end]))


# =============================================================================
# Join Function 程式碼解析
# =============================================================================

def _clean_jf_ast_code(tree: ast.Module, source_lines: list[str]) -> list[str]:
    """
    Join Function 專用（白名單策略）：
    保留函式/類別定義、import、賦值、try、非 main guard 的 if 以及物件方法呼叫，
    自動過濾最外層純函式呼叫（例如模型附帶的測試範例呼叫）。
    """
    snippets = []

    for node in tree.body:
        keep_node = False

        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
                ast.Assign,
                ast.AnnAssign,
                ast.Try,
            ),
        ):
            keep_node = True
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            # 物件方法呼叫 (如 logging.basicConfig(...)) 保留；純函式呼叫捨棄
            if isinstance(node.value.func, ast.Attribute):
                keep_node = True
        elif isinstance(node, ast.If) and not _is_main_guard(node):
            keep_node = True

        if keep_node:
            snippets.append(_extract_node_snippet(node, source_lines))

    return snippets


def find_main_functions(source_code: str, target_name: str = "run") -> list[str]:
    """
    從 Python 原始碼中找出主函式名稱。
    優先檢查是否包含 target_name；若無則透過 AST 找出未被其他函式內部呼叫的頂層函式。
    """
    class _MainFunctionFinder(ast.NodeVisitor):
        def __init__(self) -> None:
            self.defined_funcs: set[str] = set()
            self.called_funcs: set[str] = set()
            self.in_function_depth = 0

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.defined_funcs.add(node.name)
            self.in_function_depth += 1
            self.generic_visit(node)
            self.in_function_depth -= 1

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.defined_funcs.add(node.name)
            self.in_function_depth += 1
            self.generic_visit(node)
            self.in_function_depth -= 1

        def visit_Call(self, node: ast.Call) -> None:
            if self.in_function_depth > 0 and isinstance(node.func, ast.Name):
                self.called_funcs.add(node.func.id)
            self.generic_visit(node)

    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    finder = _MainFunctionFinder()
    finder.visit(tree)

    if target_name in finder.defined_funcs:
        return [target_name]

    main_funcs = finder.defined_funcs - finder.called_funcs
    return sorted(main_funcs)


def parse_join_function_output(content: str, target_name: str = "run") -> GeneratedJoinFunction:
    """
    從 LLM 原始回應中逐區塊抽取、清理並驗證 Join Function 程式碼，同時辨識主函式名稱。
    輸出不符合要求時引發 OutputContractError。
    """
    cleaned_content = _clean_nbsp(content)
    code_blocks = _extract_code_blocks(
        cleaned_content, fallback_generic_fence=True)
    candidates = code_blocks if code_blocks else [
        textwrap.dedent(cleaned_content)]

    func_snippets: list[str] = []
    syntax_errors: list[str] = []

    for idx, source in enumerate(candidates, start=1):
        source = source.strip()
        if not source:
            continue

        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            syntax_errors.append(
                f"Block {idx}: {e}" if code_blocks else str(e))
            continue

        # 略過沒有任何函式、類別或變數定義的零碎片段
        has_structure = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                       ast.ClassDef, ast.Assign))
            for n in tree.body
        )
        if not has_structure:
            continue

        source_lines = source.splitlines()
        func_snippets.extend(_clean_jf_ast_code(tree, source_lines))

    clean_code = "\n\n".join(func_snippets).strip()

    if not clean_code:
        if syntax_errors:
            err_msg = "; ".join(
                syntax_errors[:5]) if code_blocks else syntax_errors[0]
            raise OutputContractError(f"[SyntaxError] 無法解析 Join Function 程式碼: {err_msg}")
        raise OutputContractError("[FunctionNotFound] 回應中未包含有效的 Python 函式定義")

    main_functions = find_main_functions(clean_code, target_name=target_name)
    if not main_functions:
        raise OutputContractError(f"[FunctionNotFound] 找不到可用的主函式（預期 '{target_name}'）")

    return GeneratedJoinFunction(code=clean_code, function_name=main_functions[0])


# =============================================================================
# Device Feature (IDF / ODF) 單一函式契約
# =============================================================================


def parse_device_code(content: str, feature: DeviceFeature) -> GeneratedDeviceCode:
    """Validate a structured answer against the single-function contract."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise OutputContractError("the answer is not valid JSON") from exc
    if not isinstance(data, dict):
        raise OutputContractError("the answer is not a JSON object")
    if str(data.get("invalid_behavior") or "").strip():
        raise InvalidBehaviorError("the feature cannot perform the requested behavior")
    source, imports = data.get("function_source"), data.get("module_imports")
    if not isinstance(source, str) or not isinstance(imports, str):
        raise OutputContractError("function_source and module_imports must be strings")
    if len(source) + len(imports) > MAX_SOURCE_CHARS:
        raise OutputContractError("the generated source is too large")
    source, hoisted = _single_function(source, feature)
    return GeneratedDeviceCode(
        function_source=source,
        module_imports=_import_lines("\n".join([imports, *hoisted])),
        python_packages=_string_list(data.get("python_packages"), "python_packages"),
        missing_connection_info=_missing_info(data.get("missing_connection_info")),
    )


def _parse(source: str, label: str) -> ast.Module:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        reason = exc.msg if isinstance(exc, SyntaxError) else "invalid source"
        raise OutputContractError(f"{label} syntax error: {reason}") from exc


def _single_function(source: str, feature: DeviceFeature) -> tuple[str, list[str]]:
    cleaned = _clean_nbsp(source)
    blocks = _extract_code_blocks(cleaned, fallback_generic_fence=True)
    cleaned = textwrap.dedent(blocks[0] if len(blocks) == 1 else cleaned).strip("\n")
    lines = cleaned.splitlines()
    functions, hoisted = [], []
    for node in _parse(cleaned, "function_source").body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # The model put an import beside the function; it belongs in module_imports.
            hoisted.append(ast.unparse(node))
        else:
            functions.append(node)
    if len(functions) != 1 or not isinstance(functions[0], ast.FunctionDef):
        raise OutputContractError("function_source must contain exactly one synchronous function")
    function = functions[0]
    if function.name != feature.function_name:
        raise OutputContractError(f"the function must be named {feature.function_name}")
    arguments = function.args
    names = [item.arg for item in arguments.args]
    extra = arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or arguments.kwarg or arguments.defaults
    if extra or names != ([] if feature.kind == "IDF" else ["data"]):
        raise OutputContractError(f"the {feature.kind} function has the wrong signature")
    return (_extract_node_snippet(function, lines) if hoisted else cleaned), hoisted


def _import_lines(source: str) -> str:
    nodes = _parse(_clean_nbsp(source).strip(), "module_imports").body
    if any(not isinstance(node, (ast.Import, ast.ImportFrom)) for node in nodes):
        raise OutputContractError("module_imports must contain only import statements")
    return "\n".join(dict.fromkeys(ast.unparse(node) for node in nodes))


def _string_list(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise OutputContractError(f"{label} must be a list of strings")
    return tuple(dict.fromkeys(item.strip()[:200] for item in value if item.strip()))


def _missing_info(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("name"), str) for item in value
    ):
        raise OutputContractError("missing_connection_info must be a list of name and hint objects")
    return tuple((item["name"].strip()[:200], str(item.get("hint") or "").strip()[:500]) for item in value)
