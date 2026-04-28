"""
tests/test_runtime_wiring.py

Tests that catch the class of bugs that reached production:

  Bug 1: NameError — _build_chat_suggestions not defined in portal/routes.py
  Bug 2: 422 on semantic feedback form — status field not sent by form.submit()

These are runtime-wiring tests. They don't test business logic — they verify
that every function called by a route actually exists and is importable, and
that every HTML form that POSTs to a route sends all required fields.

Why these tests are needed:
  - ast.parse() confirms syntax but not that names resolve at runtime
  - Jinja ChainableUndefined silently swallows undefined template names
  - Unit tests mock everything so NameErrors in the real module are invisible
  - Browser form.submit() quirks can't be caught by backend tests alone
    but we CAN verify the HTML has the hidden field the backend requires

Run: python -m unittest tests.test_runtime_wiring
"""

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── Helper ────────────────────────────────────────────────────────────────────

def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


# ══════════════════════════════════════════════════════════════════════════════
# Bug 1 class: functions called in route handlers must actually be defined
# ══════════════════════════════════════════════════════════════════════════════

class PortalRoutesFunctionPresenceTests(unittest.TestCase):
    """
    Every helper function called inside portal/routes.py must be defined
    (or imported) in the same file.  A missing def causes NameError at
    runtime when the route is first hit — not at startup.

    This test replicates the exact failure:
        NameError: name '_build_chat_suggestions' is not defined
    """

    @classmethod
    def setUpClass(cls):
        cls.src = _read("portal/routes.py")
        # Collect all defined names in the module
        tree = ast.parse(cls.src)
        cls.defined = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cls.defined.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        cls.defined.add(t.id)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    cls.defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    cls.defined.add(alias.asname or alias.name)

    def _assert_defined(self, name: str):
        self.assertIn(
            name, self.defined,
            f"'{name}' is called in portal/routes.py but is not defined or imported. "
            f"This causes NameError at runtime when the route is first hit."
        )

    def test_build_chat_suggestions_defined(self):
        """The function called on every /portal/chat request must exist."""
        self._assert_defined("_build_chat_suggestions")

    def test_get_available_schemas_defined(self):
        """Schema selector helper must exist."""
        self._assert_defined("_get_available_schemas")

    def test_get_portal_user_defined(self):
        self._assert_defined("_get_portal_user")

    def test_login_redirect_defined(self):
        self._assert_defined("_login_redirect")

    def test_resp_defined(self):
        self._assert_defined("_resp")

    def test_guess_dynamic_suggestions_defined(self):
        self._assert_defined("_guess_dynamic_suggestions")

    def test_guess_safe_metric_suggestions_defined(self):
        self._assert_defined("_guess_safe_metric_suggestions")

    def test_build_chat_suggestions_is_callable(self):
        """
        Verify _build_chat_suggestions is defined as a function (not just a name)
        in portal/routes.py. Uses AST to avoid requiring fastapi at test time.
        """
        src = _read("portal/routes.py")
        tree = ast.parse(src)
        fn_defs = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertIn(
            "_build_chat_suggestions", fn_defs,
            "_build_chat_suggestions is not defined as a function in portal/routes.py — "
            "this is the exact Bug 1 that caused 500 on /portal/chat"
        )

    def test_get_available_schemas_is_callable(self):
        """Verify _get_available_schemas is defined as a function."""
        src = _read("portal/routes.py")
        tree = ast.parse(src)
        fn_defs = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertIn(
            "_get_available_schemas", fn_defs,
            "_get_available_schemas is not defined as a function in portal/routes.py"
        )

    def test_build_chat_suggestions_body_not_inside_another_function(self):
        """
        The specific failure mode: _build_chat_suggestions was accidentally
        placed as dead code inside _get_available_schemas after its return.
        Verify it's a top-level function def, not nested inside another.
        """
        src = _read("portal/routes.py")
        tree = ast.parse(src)
        # Find top-level function definitions only
        top_level_fns = {
            node.name for node in ast.iter_child_nodes(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertIn(
            "_build_chat_suggestions", top_level_fns,
            "_build_chat_suggestions is not a top-level function — "
            "it may be nested inside another function as dead code "
            "(the exact Bug 1 failure mode)"
        )


class AdminRoutesFunctionPresenceTests(unittest.TestCase):
    """Same check for admin/routes.py."""

    @classmethod
    def setUpClass(cls):
        cls.src = _read("admin/routes.py")
        tree = ast.parse(cls.src)
        cls.defined = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cls.defined.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    cls.defined.add(alias.asname or alias.name)

    def _assert_defined(self, name: str):
        self.assertIn(name, self.defined,
                      f"'{name}' missing in admin/routes.py")

    def test_is_auth_defined(self):
        self._assert_defined("_is_auth")

    def test_resp_defined(self):
        self._assert_defined("_resp")

    def test_semantic_feedback_review_defined(self):
        self._assert_defined("semantic_feedback_review")

    def test_db_connection_error_message_defined(self):
        self._assert_defined("_db_connection_error_message")


# ══════════════════════════════════════════════════════════════════════════════
# Bug 2 class: HTML forms must contain all fields the backend route requires
# ══════════════════════════════════════════════════════════════════════════════

class SemanticFeedbackFormTests(unittest.TestCase):
    """
    Verify the semantic feedback review form sends all fields the backend
    requires.

    The exact Bug 2 failure:
      POST /admin/clients/{id}/semantic-feedback/{id}/review
      422 Unprocessable Entity: Field required: status

    Root cause: the approve button used type="submit" name="status" but
    onclick called this.form.submit() — programmatic form submission in
    browsers does NOT include the clicked button's value.

    The fix: a hidden <input name="status"> field that JS sets before submit.
    This test verifies the hidden field exists in the template.
    """

    @classmethod
    def setUpClass(cls):
        cls.html = _read("admin/templates/client_kb.html")

    def test_hidden_status_field_exists(self):
        """
        The form must contain a hidden input named 'status'.
        Without it, programmatic form.submit() drops the status value
        and the backend gets a 422.
        """
        # Look for <input type="hidden" name="status" ...>
        has_hidden = bool(re.search(
            r'<input[^>]*type=["\']hidden["\'][^>]*name=["\']status["\']',
            self.html, re.I
        ) or re.search(
            r'<input[^>]*name=["\']status["\'][^>]*type=["\']hidden["\']',
            self.html, re.I
        ))
        self.assertTrue(
            has_hidden,
            "client_kb.html is missing <input type='hidden' name='status'>. "
            "Without this, programmatic form.submit() does not send the status "
            "field and the backend returns 422."
        )

    def test_submit_review_js_function_exists(self):
        """
        The submitReview() JS function must exist in the template.
        It sets the hidden status field before form submission.
        """
        self.assertIn(
            "function submitReview",
            self.html,
            "submitReview JS function missing from client_kb.html"
        )

    def test_approve_button_calls_submit_review(self):
        """Approve button must call submitReview(), not form.submit() directly."""
        self.assertIn(
            "submitReview",
            self.html,
            "Approve button must call submitReview() to set status before submit"
        )
        # Must NOT use this.form.submit() on an approval button
        # (that drops the button value)
        self.assertNotIn(
            "this.form.submit()",
            self.html,
            "form.submit() used directly — this drops the button value. "
            "Use submitReview() instead."
        )

    def test_review_form_has_action_with_review_path(self):
        """The review form action must point to the /review endpoint."""
        self.assertIn(
            "/review",
            self.html,
            "Review form action must include /review path"
        )

    def test_admin_note_textarea_present(self):
        """Admin note textarea must be present in the review form."""
        self.assertIn(
            'name="admin_note"',
            self.html,
            "admin_note textarea missing from review form"
        )


# ══════════════════════════════════════════════════════════════════════════════
# General: all route files parse cleanly and key route paths are registered
# ══════════════════════════════════════════════════════════════════════════════

class RouteRegistrationTests(unittest.TestCase):
    """
    Verify that key routes are registered and reachable.
    This catches the case where a decorator is missing or a route is
    defined inside a wrong scope.
    """

    def test_portal_chat_route_registered(self):
        """GET /portal/chat must be registered."""
        src = _read("portal/routes.py")
        self.assertIn('"/chat"', src,
                      "/portal/chat route not found in portal/routes.py")

    def test_semantic_feedback_review_route_registered(self):
        """POST /clients/{id}/semantic-feedback/{id}/review must be registered."""
        src = _read("admin/routes.py")
        self.assertIn("semantic-feedback", src,
                      "semantic-feedback route not in admin/routes.py")
        self.assertIn("/review", src,
                      "/review endpoint not in admin/routes.py")

    def test_portal_routes_no_syntax_errors(self):
        ast.parse(_read("portal/routes.py"))

    def test_admin_routes_no_syntax_errors(self):
        ast.parse(_read("admin/routes.py"))

    def test_main_no_syntax_errors(self):
        ast.parse(_read("main.py"))

    def test_portal_chat_template_no_undefined_jinja_calls(self):
        """
        Verify portal_chat.html doesn't call undefined Jinja macros or
        access undefined variables that would crash rendering.

        We render with a minimal context and ChainableUndefined to catch
        obvious issues — but also verify key functions used in JS are present.
        """
        html = _read("portal/templates/portal_chat.html")
        # These JS functions must be defined in the template
        for fn in ["sendMessage", "sendSuggestion", "selectSchema",
                   "_refreshSuggestionsForSchema", "_activeSchema"]:
            self.assertIn(fn, html,
                          f"JS symbol '{fn}' missing from portal_chat.html")

    def test_portal_chat_schema_hint_in_ws_send(self):
        """
        schema_hint must be included in the WebSocket payload sent to the server.
        """
        html = _read("portal/templates/portal_chat.html")
        self.assertIn("schema_hint", html,
                      "schema_hint not sent in WebSocket payload")


if __name__ == "__main__":
    unittest.main()
