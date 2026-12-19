import pytest

from app.models import UserCtx
from app.retrieval import MODES


@pytest.mark.parametrize("mode", MODES)
def test_user_never_gets_documents_outside_their_groups(world, mode):
    services, users = world
    bob = users["bob"][0]                      # sales: may only see the public handbook
    hits, _ = services.retriever.search(bob, "confidential finance budget 2027 salary annual leave", k=10, mode=mode)
    assert hits, "the public handbook should still be searchable"
    assert {h.title for h in hits} == {"handbook.md"}


@pytest.mark.parametrize("mode", MODES)
def test_group_member_sees_group_documents(world, mode):
    services, users = world
    hits, _ = services.retriever.search(users["alice"][0], "confidential finance budget 2027", k=10, mode=mode)
    assert "budget.md" in {h.title for h in hits}
    assert "salaries.md" not in {h.title for h in hits}       # hr group, alice is finance


@pytest.mark.parametrize("mode", MODES)
def test_tenants_are_isolated(world, mode):
    services, users = world
    hits, _ = services.retriever.search(users["mallory"][0], "confidential finance budget 2027", k=10, mode=mode)
    assert {h.title for h in hits} == {"handbook.md"}
    assert all("4.2 million" not in h.text for h in hits)      # acme's number must never appear for another tenant
    assert any("9 million" in h.text for h in hits)


def test_admin_sees_whole_own_tenant_only(world):
    services, users = world
    titles = {h.title for h in services.retriever.search(users["root"][0], "salary budget leave", k=20)[0]}
    assert titles == {"handbook.md", "budget.md", "salaries.md"}
    assert all("9 million" not in h.text for h in services.retriever.search(users["root"][0], "budget", k=20)[0])


def test_hydrate_rechecks_permissions_even_if_an_index_returns_a_forbidden_id(world):
    """Defence in depth: a stale or corrupted vector payload must not be able to leak a chunk."""
    services, users = world
    admin_hits, _ = services.retriever.search(users["root"][0], "confidential finance budget", k=10)
    forbidden = [h.chunk_id for h in admin_hits if h.title == "budget.md"]
    assert forbidden
    assert services.store.hydrate(users["bob"][0], forbidden) == []
    assert services.store.hydrate(users["mallory"][0], forbidden) == []


def test_unknown_user_context_sees_nothing(world):
    services, _ = world
    ghost = UserCtx(user_id=999, tenant_id=424242, groups=("finance",))
    assert services.retriever.search(ghost, "budget leave")[0] == []


def test_delete_removes_from_every_index(world):
    services, users = world
    admin = users["root"][0]
    doc = next(d for d in services.store.list_documents(admin) if d["title"] == "budget.md")
    assert services.store.delete_document(admin, doc["id"])
    for mode in MODES:
        assert "budget.md" not in {h.title for h in services.retriever.search(admin, "confidential budget", mode=mode)[0]}


def test_cannot_delete_another_tenants_document(world):
    services, users = world
    doc = next(d for d in services.store.list_documents(users["root"][0]) if d["title"] == "budget.md")
    assert not services.store.delete_document(users["mallory"][0], doc["id"])


def test_non_admin_can_only_share_with_own_groups(world):
    services, users = world
    alice = users["alice"][0]
    services.ingest_file(alice, "notes.md", b"# Notes\nQuarterly forecast.", ["finance"])
    private = services.ingest_file(alice, "mine.md", b"# x\ntext here.", [])   # no group: private, never public
    assert private["groups"] == [f"user:{alice.user_id}"]
    assert "mine.md" not in [d["title"] for d in services.store.list_documents(users["bob"][0])]
    with pytest.raises(PermissionError):
        services.ingest_file(alice, "oops.md", b"# x\ntext here.", ["hr"])         # not her group
