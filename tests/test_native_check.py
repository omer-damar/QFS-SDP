"""The app's compiler check (native_check): compile user code, compare McCabe with GCC and PMD.

Tests that need gcc / javac / PMD are skipped on a machine without them.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from qfs_sdp import native, native_check

ROOT = Path(__file__).resolve().parents[1]
needs_gcc = pytest.mark.skipif(native.find_gcc() is None, reason="gcc not installed")
needs_jdk = pytest.mark.skipif(native.find_jdk() is None, reason="JDK (javac) not installed")
needs_all = pytest.mark.skipif(
    None in (native.find_gcc(), native.find_jdk(), native.find_pmd()),
    reason="gcc, javac and PMD needed",
)


def test_difference_hints_name_what_the_compiler_sees_but_the_text_does_not():
    assert "makro" in native_check.c_difference_hint("int f(int a) { return CLAMP(a); }")
    ifdef = "int f(void) {\n#ifdef X\n if (a) b();\n#endif\n}"
    assert "#if" in native_check.c_difference_hint(ifdef)
    grouped = "switch (c) {\n case 1:\n case 2:\n  x++; break;\n}"
    assert "case" in native_check.c_difference_hint(grouped)
    assert "?:" in native_check.c_difference_hint("return a > 0 ? 1 : 0;")
    # inside a comment or a string these do not count
    assert native_check.c_difference_hint('/* MAX(a) ? */ puts("A ? B");').startswith("kaynakta")


def test_pmd_rule_counts_find_throws_and_boolean_operators_outside_conditions():
    lines = [
        "boolean f(int a, int b) {",
        "  if (a > 0 && b > 0) throw new IllegalStateException();",
        "  // throw && || in a comment",
        "  return a > b || b == 3;",
        "}",
    ]
    assert native_check.pmd_rule_counts(lines, 1, 5) == (1, 1)


def test_java_result_separates_pmds_definition_from_real_differences():
    row = SimpleNamespace(our_cc=3, pmd_cc=4, throws=1, bool_ops_outside_conditions=0,
                          our_cc_pmd_rules=4)  # fmt: skip
    assert native_check.java_result(row)[0] == "PMD tanımı"
    row.pmd_cc = 6
    assert native_check.java_result(row)[0] == "farklı"
    row.pmd_cc = row.our_cc = 3
    assert native_check.java_result(row) == ("aynı", "")


def test_compiler_messages_show_short_file_names(tmp_path):
    f = tmp_path / "src" / "a.c"
    text = f"{f}:1:2: error: x\n{f.resolve().as_posix()}:3: warning: y"
    assert native_check.shorten_paths(text, [(f, "src/a.c")]) == (
        "src/a.c:1:2: error: x\nsrc/a.c:3: warning: y"
    )


@needs_all
def test_examples_compile_cleanly_and_match_gcc_and_pmd(tmp_path):
    res = native_check.check_sources([ROOT / "examples"], ROOT, tmp_path)
    comp = res["compile"]
    assert len(comp) == 2 and comp.ok.all() and comp.errors.sum() == 0
    assert (res["c"].result == "aynı").all() and len(res["c"]) == 8
    # the only Java difference is PMD's +1 for the `throw` in read()
    assert set(res["java"].result) == {"aynı", "PMD tanımı"} and len(res["java"]) == 8
    assert not res["c_failed"] and not res["pmd_errors"]


@needs_all
def test_examples_check_works_in_a_folder_with_turkish_characters(tmp_path):
    # regression: the app copied to ...\OneDrive\Masaüstü; javac read its file list in the
    # Windows code page and PMD wrote its report in it
    import shutil

    project = tmp_path / "Masaüstü çalışma"
    shutil.copytree(ROOT / "examples", project / "examples")
    work = tmp_path / "work"
    work.mkdir()
    res = native_check.check_sources([project / "examples"], project, work)
    comp = res["compile"]
    assert len(comp) == 2 and comp.ok.all(), res["messages"]
    assert len(res["c"]) == 8 and len(res["java"]) == 8 and not res["pmd_errors"]


@needs_gcc
def test_user_c_code_errors_warnings_headers_and_macros(tmp_path):
    code = tmp_path / "code"
    (code / "inc").mkdir(parents=True)
    (code / "src").mkdir()
    (code / "inc" / "util.h").write_text(
        "#define CLAMP(x) ((x) < 0 && (x) > -100 ? 0 : (x))\nint helper(int a);\n"
    )
    (code / "src" / "main.c").write_text(
        '#include <stdio.h>\n#include "util.h"\n'
        "int helper(int a) { int unused; return CLAMP(a); }\n"
        'int main(void) { printf("%d\\n", helper(3)); return 0; }\n'
    )
    (code / "src" / "broken.c").write_text("int f(int a) { return a + ; }\n")
    files = native_check.native_files([code], code)
    comp, messages = native_check.compile_sources(files, tmp_path / "w")
    comp = comp.set_index("file")
    assert comp.loc["src/main.c", "ok"] and comp.loc["src/main.c", "warnings"] == 1  # header found
    assert not comp.loc["src/broken.c", "ok"] and comp.loc["src/broken.c", "errors"] == 1
    msg = messages["src/broken.c"]
    assert "src/broken.c:1:" in msg and str(code) not in msg  # short names, not full paths

    c, failed = native_check.compare_c(files, tmp_path / "g")
    assert [name for name, _ in failed] == ["src/broken.c"]
    helper = c.set_index("function").loc["helper"]
    # the macro hides && and ?: from the text; GCC sees them after expansion
    assert (helper.our_cc, helper.gcc_cc, helper.result) == (1, 3, "farklı")
    assert "makro" in helper.hint


@needs_jdk
def test_user_java_compile_errors_are_reported_per_file(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    (code / "Bad.java").write_text("public class Bad { int f(int a) { return a + ; } }\n")
    (code / "Uses.java").write_text("public class Uses { int g() { return new Bad().f(1); } }\n")
    comp, messages = native_check.compile_sources(native_check.native_files([code], code), tmp_path)
    comp = comp.set_index("file")
    assert comp.loc["Bad.java", "errors"] == 1 and not comp.loc["Bad.java", "ok"]
    assert comp.loc["Uses.java", "errors"] == 0
    assert "Bad.java:1: error" in next(iter(messages.values()))


def test_hint_names_lowercase_macros_and_their_decisions():
    source = (
        "#define can(b, i) ((b != NULL) && ((b)->n > i))\n"
        "#define cannot(b, i) \\\n    (!can(b, i))\n"
        "#define at(b) ((b)->p)\n"
    )
    macros = native_check.function_macros(source)
    assert macros == {"can": 1, "cannot": 1, "at": 0}  # `cannot` inherits `can`'s &&, line joined
    body = "static int f(B *b) {\n  if (cannot(b, 0)) return 0;\n  while (can(b, 1)) at(b);\n}"
    hint = native_check.c_difference_hint(body, macros, gap=2)
    assert "can, cannot" in hint and "2 karar" in hint and "farkın tamamı" in hint
    assert "farkın tamamı" not in native_check.c_difference_hint(body, macros, gap=3)
    # a macro in the signature (CJSON_PUBLIC(int)) is not a reason
    assert native_check.c_difference_hint("API_PUBLIC(int) g(int a) { return a; }").startswith(
        "kaynakta"
    )
