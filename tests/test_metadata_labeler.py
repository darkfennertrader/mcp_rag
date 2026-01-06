import pytest
from pydantic import ValidationError

from src.server.metadata_labeler import label_chunks
from src.server.schemas import LabelSet


def test_labelset_rejects_invalid_doc_type() -> None:
    with pytest.raises(ValidationError):
        LabelSet(doc_type=["not-valid"])


@pytest.mark.asyncio
async def test_label_chunks_stub_uses_manifest_doc_type_and_version() -> None:
    manual_meta = {
        "services": ["rules_and_system", "extra_service"],
        "domains": ["wargame"],
        "family": ["tactical_scale"],
    }
    labeler_conf = {"max_services": 1, "max_domains": 1, "max_family": 1}

    labels = await label_chunks(
        chunks=["example chunk"],
        manual_meta=manual_meta,
        taxonomies={},
        model="stub",
        api_key="",
        client=None,
        labeler_conf=labeler_conf,
        doc_type="pdf",
        version="v1.0",
    )

    assert len(labels) == 1
    labeled = labels[0]

    # Respects limits and preserves manifest doc_type/version.
    assert labeled["service"] == ["rules_and_system"]
    assert labeled["domain"] == ["wargame"]
    assert labeled["family"] == ["tactical_scale"]
    assert labeled["doc_type"] == ["pdf"]
    assert labeled["version"] == ["v1.0"]
    # Stub path leaves language empty when not provided/inferred.
    assert labeled["language"] == []
