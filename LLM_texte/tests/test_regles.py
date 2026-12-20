"""Garde-fou : repérage des appels à l'aide explicites, sans les expressions banales."""
import pytest

from src.regles import contient_appel_aide


@pytest.mark.parametrize("phrase", ["Au secours !", "À l'aide !", "Aidez-moi, vite", "Au feu !",
                                    "Appelez le SAMU", "Appelle les pompiers", "Je vais mourir"])
def test_appels_a_l_aide_reconnus(phrase):
    assert contient_appel_aide(phrase)


@pytest.mark.parametrize("phrase", ["Tourne à gauche au feu rouge", "J'ai réparé l'étagère à l'aide d'un tournevis",
                                    "Je meurs de faim", "Aidez-moi à porter ce carton",
                                    "Laissez-moi finir ma phrase", "On a vu un feu d'artifice"])
def test_expressions_banales_ignorees(phrase):
    assert not contient_appel_aide(phrase)
