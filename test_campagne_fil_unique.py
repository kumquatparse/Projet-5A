import csv
import json
from pathlib import Path
import tempfile
import unittest

from reproductibilite_fil import empreinte_fichier, enregistrer_json, ecriture_atomique, verrou_campagne
from tester_fil_unique_volume import echantillonner_coupes, ecrire_bilan, executer_campagne, split_par_zone


class CampagneTests(unittest.TestCase):
    def test_repartition_et_coupes_de_reference(self):
        numeros = echantillonner_coupes(2660, 60, [400, 1000, 1600, 1801, 2200])
        self.assertEqual(len(numeros), 65)
        self.assertEqual(numeros, sorted(set(numeros)))
        self.assertEqual((numeros[0], numeros[-1]), (1, 2660))
        self.assertIn(1801, numeros)
        with self.assertRaises(ValueError):
            echantillonner_coupes(2660, 60, [3000])

    def test_blocs_z_separes_meme_apres_moyenne(self):
        groupes = {k: [] for k in ("train", "validation", "test", "garde")}
        for n in range(1, 2661):
            groupes[split_par_zone(n, 2660)].append(n)
        self.assertLess(max(groupes["train"])+3, min(groupes["validation"])-3)
        self.assertLess(max(groupes["validation"])+3, min(groupes["test"])-3)
        self.assertTrue(groupes["garde"])

    def test_rejets_et_propositions_ne_deviennent_pas_des_annotations(self):
        lignes = [{"coupe_fiji": i+1, "statut": statut, "split_z": "train", "dossier": f"coupe_{i+1:05d}"}
                  for i, statut in enumerate(("proposition_a_verifier", "rejete_par_modele", "erreur_technique"))]
        with tempfile.TemporaryDirectory() as temp:
            bilan = ecrire_bilan(temp, lignes, {})
            self.assertEqual(bilan["propositions_topologie_valide"], 1)
            self.assertEqual(bilan["rejets_modele"], 1)
            self.assertEqual(bilan["erreurs_techniques"], 1)
            self.assertEqual(bilan["annotation_humaine_validee"], 0)
            with (Path(temp)/"annotations_a_corriger.csv").open(encoding="utf-8", newline="") as f:
                annotations = list(csv.DictReader(f))
            self.assertTrue(all(x["validation_humaine"] == "non" and not x["masque_corrige"] for x in annotations))
            self.assertFalse(annotations[1]["masque_propose"])

    def test_reprise_conserve_les_corrections_humaines(self):
        lignes = [{"coupe_fiji": 400, "statut": "proposition_a_verifier", "split_z": "train", "dossier": "coupe_00400"}]
        with tempfile.TemporaryDirectory() as temp:
            ecrire_bilan(temp, lignes, {})
            path = Path(temp)/"annotations_a_corriger.csv"
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                champs, annotations = reader.fieldnames, list(reader)
            annotations[0].update(masque_corrige="corriges/400.png", validation_humaine="oui")
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=champs)
                writer.writeheader()
                writer.writerows(annotations)
            bilan = ecrire_bilan(temp, lignes, {})
            with path.open(encoding="utf-8", newline="") as f:
                annotation = next(csv.DictReader(f))
            self.assertEqual(annotation["masque_corrige"], "corriges/400.png")
            self.assertEqual(annotation["validation_humaine"], "oui")
            self.assertEqual(bilan["annotation_humaine_validee"], 1)

    def test_reprise_refuse_un_resultat_modifie_ou_un_autre_calcul(self):
        with tempfile.TemporaryDirectory() as temp:
            racine = Path(temp)
            configuration = {"identifiant_calcul": "v1", "numeros_fiji": [1]}
            enregistrer_json(racine/"configuration_campagne.json", configuration)
            dossier = racine/"coupe_00001"
            dossier.mkdir()
            fichier = dossier/"reponse_filtre.tif"
            fichier.write_bytes(b"carte calculee")
            enregistrer_json(dossier/"resultat_campagne.json", {"coupe_fiji": 1, "identifiant_calcul": "v1",
                "fichiers_sha256": {fichier.name: empreinte_fichier(fichier)}})
            with self.assertRaisesRegex(ValueError, "diffèrent"):
                executer_campagne(dict(configuration, identifiant_calcul="v2"), racine, 1)
            fichier.write_bytes(b"modification")
            with self.assertRaisesRegex(ValueError, "a changé"):
                executer_campagne(configuration, racine, 1)

    def test_bilan_atomique_et_verrou_libere_apres_echec(self):
        with tempfile.TemporaryDirectory() as temp:
            racine = Path(temp)
            chemin = racine/"bilan.json"
            enregistrer_json(chemin, {"complet": True})
            with self.assertRaises(RuntimeError), verrou_campagne(racine):
                with self.assertRaisesRegex(ValueError, "déjà"):
                    with verrou_campagne(racine):
                        self.fail("Verrou concurrent acquis")
                with ecriture_atomique(chemin) as fichier:
                    fichier.write('{"incomplet": ')
                    raise RuntimeError("interruption")
            with verrou_campagne(racine):
                self.assertEqual(json.loads(chemin.read_text(encoding="utf-8")), {"complet": True})


if __name__ == "__main__":
    unittest.main()
