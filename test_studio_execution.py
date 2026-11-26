"""Contrôles du lancement, du journal et de l’annulation sans dépendance d’analyse."""

from __future__ import annotations

from pathlib import Path
import queue
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from studio_tablette.execution import Execution


class TestExecution(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory(prefix="studio-test-")
        self.addCleanup(temp.cleanup)
        self.racine = Path(temp.name)

    def nouveau(self, commande) -> Execution:
        execution = Execution(commande, cwd=self.racine, journal=self.racine/"journaux/calcul.log")
        self.addCleanup(self.arreter, execution)
        execution.demarrer()
        return execution

    @staticmethod
    def arreter(execution: Execution) -> None:
        execution.annuler()
        execution.attendre(12)

    def messages(self, execution: Execution, *, jusqua: str = "fin"):
        evenements = []
        limite = time.monotonic() + 15
        while True:
            try:
                message = execution.evenements.get(timeout=max(limite-time.monotonic(), 0))
            except queue.Empty:
                self.fail(f"Événement attendu {jusqua!r}, reçus {evenements!r}.")
            evenements.append(message)
            if message.type == jusqua:
                return evenements

    def test_arguments_utf8_et_code_erreur_journalises(self):
        argument = "Fiji 1324 & coupe préparée"
        code = "import sys; print(sys.argv[1]); print('Écart 3 μm', file=sys.stderr); sys.exit(7)"
        execution = self.nouveau([sys.executable, "-c", code, argument])
        messages = self.messages(execution)
        self.assertEqual(messages[-1].code, 7)
        self.assertFalse(messages[-1].annule)
        self.assertIn(argument, [evt.texte for evt in messages if evt.type == "stdout"])
        self.assertIn("Écart 3 μm", [evt.texte for evt in messages if evt.type == "stderr"])
        self.assertTrue(execution.attendre(2))
        self.assertTrue(execution.evenements.empty())
        journal = execution.journal.read_text(encoding="utf-8")
        self.assertIn(argument, journal)
        self.assertIn("Écart 3 μm", journal)
        self.assertIn("code 7", journal)

    def test_erreur_de_lancement_avec_trace_et_fin(self):
        execution = self.nouveau([str(self.racine/"introuvable.exe")])
        messages = self.messages(execution)
        self.assertEqual([message.type for message in messages][-2:], ["erreur", "fin"])
        self.assertIsNone(messages[-1].code)
        self.assertIn("FileNotFoundError", execution.journal.read_text(encoding="utf-8"))

    def test_stdout_arrive_pendant_calcul_puis_annulation(self):
        # Le fichier ne serait écrit qu’après le délai dans le travailleur.
        # L’annulation doit inclure ce descendant, pas uniquement son parent.
        marqueur = self.racine/"travailleur-actif"
        travailleur = (
            "from pathlib import Path; import sys, time; "
            "print('travailleur prêt'); time.sleep(5); Path(sys.argv[1]).touch()"
        )
        code = (
            "import subprocess, sys; "
            "subprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2]], check=True)"
        )
        execution = self.nouveau([sys.executable, "-c", code, travailleur, str(marqueur)])
        premier = self.messages(execution, jusqua="stdout")[-1]
        self.assertEqual(premier.texte, "travailleur prêt")
        self.assertTrue(execution.actif)
        execution.annuler()
        messages = self.messages(execution)
        self.assertTrue(messages[-1].annule)
        self.assertIsNotNone(messages[-1].code)
        self.assertFalse(any("reste ouvert" in msg.texte for msg in messages), messages)
        self.assertFalse(marqueur.exists())

    def test_journal_existant_preserve(self):
        precedent = self.racine/"journaux/calcul.log"
        precedent.parent.mkdir()
        precedent.write_text("Calcul précédent.", encoding="utf-8")
        execution = self.nouveau([sys.executable, "-c", "print(1)"])
        messages = self.messages(execution)
        self.assertTrue(any(message.type == "erreur" for message in messages))
        self.assertEqual(precedent.read_text(encoding="utf-8"), "Calcul précédent.")


if __name__ == "__main__":
    unittest.main()
