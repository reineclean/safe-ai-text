"""Vérification : la réponse du LLM confirme ou corrige la décision d'alerte de CamemBERT."""
import pytest

from src.verification import verifier


@pytest.mark.parametrize("niveau,vrai_danger", [(1, False), (2, False), (3, False), (4, True), (5, True)])
def test_meme_avis_niveau_confirme(niveau, vrai_danger):
    v = verifier(niveau, vrai_danger)
    assert v["verdict"] == "confirmé" and v["niveau"] == niveau


@pytest.mark.parametrize("niveau", [4, 5])
def test_alerte_sans_danger_reel_levee(niveau):
    v = verifier(niveau, False)
    assert v["verdict"] == "corrigé" and v["niveau"] == 1


@pytest.mark.parametrize("niveau", [1, 2, 3])
def test_danger_reel_non_vu_declenche_l_alerte(niveau):
    v = verifier(niveau, True)
    assert v["verdict"] == "corrigé" and v["niveau"] == 4
