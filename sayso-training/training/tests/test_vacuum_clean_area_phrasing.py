from __future__ import annotations

from generators.utterances import _VACUUM_CLEAN_AREA

CAUSATIVE_TEMPLATES = (
    "have {0} clean the {area}",
    "have {0} vacuum the {area}",
    "get {0} to clean the {area}",
    "send {0} to clean the {area}",
    "make {0} vacuum the {area}",
    "have {0} go clean the {area}",
)


def test_causative_templates_present_in_clean_area_tuple():
    for template in CAUSATIVE_TEMPLATES:
        assert template in _VACUUM_CLEAN_AREA


def test_causative_templates_render_with_name_and_area():
    for template in CAUSATIVE_TEMPLATES:
        rendered = template.format("RoboVac", area="kitchen")
        assert "RoboVac" in rendered
        assert "kitchen" in rendered
