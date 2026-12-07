"""The prompt must warn about the two traps that silently lose work.

Both were learned from a real session: the model assigned ``.Shape`` on a
parametric ``Part::Cut`` (undone by ``recompute()``) and placed a tangent-plane
text cutter that removed nothing, then reported success. The prompt is the only
place to prevent that before the code is generated.
"""

import pytest

from freecad_ai.core import system_prompt


@pytest.fixture(scope="module")
def code_rules():
    return system_prompt.CODE_CONVENTIONS


class TestParametricShapeAssignment:
    def test_forbids_assigning_shape_on_a_parametric_feature(self, code_rules):
        assert "NEVER assign `.Shape` on a parametric feature" in code_rules
        assert "recomputed" in code_rules or "recompute()" in code_rules

    def test_names_the_boolean_feature_alternative(self, code_rules):
        assert 'Part::Cut' in code_rules
        assert "Base" in code_rules and "Tool" in code_rules


class TestCutsMustRemoveMaterial:
    def test_says_to_compare_the_volume(self, code_rules):
        assert "shape.Volume" in code_rules

    def test_warns_about_a_tangent_plane_missing_the_surface(self, code_rules):
        assert "tangent" in code_rules.lower()

    def test_the_tool_mode_prompt_carries_the_same_rules(self):
        tools = system_prompt.CODE_CONVENTIONS_TOOLS
        assert "Never assign `.Shape`" in tools
        assert "Volume" in tools
