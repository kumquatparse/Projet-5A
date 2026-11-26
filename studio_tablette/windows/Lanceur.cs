// Petit lanceur Windows. Le code de l'interface reste dans le paquet Python.
// Après une modification de Python, le prochain démarrage utilise le code mis à jour.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Studio Tablette")]
[assembly: AssemblyDescription("Lanceur Windows du Studio Tablette")]
[assembly: AssemblyVersion("1.0.0.0")]

internal static class Lanceur
{
    private const string Titre = "Studio Tablette";
    private const string VerificationPython =
        "-X utf8 -c \"import sys; from importlib.util import find_spec; print(sys.executable); " +
        "print(sys.version.split()[0]); " +
        "sys.exit(0 if sys.version_info >= (3, 10) and find_spec('studio_tablette') is not None else " +
        "'Python 3.10 et le paquet studio_tablette sont nécessaires.')\"";

    private sealed class Interpreteur
    {
        public readonly string Test;
        public readonly string Interface;
        public readonly string Prefixe;

        public Interpreteur(string test, string execution, string prefixe)
        {
            Test = test;
            Interface = execution;
            Prefixe = prefixe;
        }
    }

    [STAThread]
    private static int Main(string[] arguments)
    {
        bool diagnostic = arguments.Length == 1 &&
                          (arguments[0] == "--diagnostic" || arguments[0] == "--check");
        bool sansNavigateur = arguments.Length == 1 && arguments[0] == "--sans-navigateur";
        string cheminJournal = null;
        try
        {
            if (arguments.Length != 0 && !diagnostic && !sansNavigateur)
                throw new ArgumentException("Paramètre attendu : --diagnostic ou --sans-navigateur.");

            string racine = TrouverRacine();
            string dossierJournaux = Path.Combine(racine, "output", "studio_tablette", "lanceur");
            Directory.CreateDirectory(dossierJournaux);
            cheminJournal = Path.Combine(dossierJournaux, diagnostic ? "diagnostic.txt" :
                "session_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + "_" +
                Process.GetCurrentProcess().Id + ".txt");

            // Les deux flux de Python arrivent sur des threads distincts.
            // Le TextWriter synchronisé conserve des lignes lisibles dans le journal.
            using (StreamWriter fichier = new StreamWriter(cheminJournal, false, new UTF8Encoding(false)))
            using (TextWriter journal = TextWriter.Synchronized(fichier))
            {
                fichier.AutoFlush = true;
                journal.WriteLine("Studio Tablette · " + DateTimeOffset.Now.ToString("o"));
                journal.WriteLine("Racine : " + racine);
                try
                {
                    Interpreteur python = ChoisirPython(racine, journal);
                    journal.WriteLine("Python retenu : " + python.Interface);
                    if (diagnostic)
                    {
                        journal.WriteLine("Lanceur, Python et paquet studio_tablette vérifiés.");
                        return 0;
                    }

                    // Le lanceur reste en arrière-plan pour recueillir les exceptions.
                    // Python ouvre la fenêtre native Tkinter par défaut.
                    string commande = python.Prefixe + "-u -X utf8 -m studio_tablette";
                    if (sansNavigateur)
                        commande += " --sans-navigateur";
                    int code = Executer(python.Interface, commande,
                                        racine, journal, 0);
                    journal.WriteLine("Code de sortie : " + code);
                    if (code != 0)
                        throw new InvalidOperationException("L’application Python s’est arrêtée avec le code " + code + ".");
                    return 0;
                }
                catch (Exception erreur)
                {
                    journal.WriteLine(erreur);
                    throw;
                }
            }
        }
        catch (Exception erreur)
        {
            // Le mode diagnostic ne bloque jamais sur une boîte de dialogue.
            string message = erreur.Message;
            if (cheminJournal != null && File.Exists(cheminJournal))
                message += "\r\n\r\nJournal du lanceur\r\n" + cheminJournal;
            if (diagnostic)
                Console.Error.WriteLine(message);
            else
                MessageBox.Show(message, Titre, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    private static string TrouverRacine()
    {
        // Chercher depuis l'exécutable permet aussi de le placer dans output/.
        // Le répertoire courant de l'explorateur peut être différent.
        DirectoryInfo dossier = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        for (; dossier != null; dossier = dossier.Parent)
        {
            if (File.Exists(Path.Combine(dossier.FullName, "studio_tablette", "__main__.py")) &&
                File.Exists(Path.Combine(dossier.FullName, "volume_raw.py")))
                return dossier.FullName;
        }
        throw new DirectoryNotFoundException(
            "Dossier Python du projet introuvable. Place StudioTablette.exe à la racine du projet.");
    }

    private static IEnumerable<Interpreteur> Candidats(string racine)
    {
        string bin = Path.Combine(racine, ".venv", "Scripts");
        string python = Path.Combine(bin, "python.exe");
        string pythonw = Path.Combine(bin, "pythonw.exe");
        if (File.Exists(python))
            yield return new Interpreteur(python, File.Exists(pythonw) ? pythonw : python, "");

        // Le lanceur officiel de Python peut trouver une installation locale
        // même si le dossier python.exe n'apparaît pas dans PATH.
        string py = PathDansSysteme("py.exe");
        if (py != null)
            yield return new Interpreteur(py, py, "-3 ");
        python = PathDansSysteme("python.exe");
        if (python != null)
            yield return new Interpreteur(python, python, "");
    }

    private static string PathDansSysteme(string fichier)
    {
        foreach (string entree in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
        {
            string dossier = entree.Trim().Trim('"');
            if (!Path.IsPathRooted(dossier))
                continue;
            // Un alias du Microsoft Store peut ouvrir une fenêtre d'installation.
            // Les vérifications du lanceur doivent rester locales et silencieuses.
            if (dossier.TrimEnd('\\', '/').EndsWith("\\Microsoft\\WindowsApps", StringComparison.OrdinalIgnoreCase))
                continue;
            string candidat = Path.Combine(dossier, fichier);
            if (File.Exists(candidat))
                return candidat;
        }
        return null;
    }

    private static Interpreteur ChoisirPython(string racine, TextWriter journal)
    {
        foreach (Interpreteur candidat in Candidats(racine))
        {
            journal.WriteLine("Vérification : " + candidat.Test);
            try
            {
                if (Executer(candidat.Test, candidat.Prefixe + VerificationPython, racine, journal, 8000) == 0)
                    return candidat;
                journal.WriteLine("Cet interpréteur a renvoyé une erreur.");
            }
            catch (Exception erreur)
            {
                journal.WriteLine(erreur.Message);
            }
        }
        throw new InvalidOperationException(
            "Python 3.10 ou une version plus récente est requis. Prépare l’environnement .venv du projet et relance.");
    }

    private static int Executer(string executable, string arguments, string racine, TextWriter journal, int delaiMs)
    {
        ProcessStartInfo depart = new ProcessStartInfo(executable, arguments);
        depart.WorkingDirectory = racine;
        depart.UseShellExecute = false;
        depart.CreateNoWindow = true;
        depart.RedirectStandardOutput = true;
        depart.RedirectStandardError = true;
        depart.StandardOutputEncoding = Encoding.UTF8;
        depart.StandardErrorEncoding = Encoding.UTF8;

        using (Process enfant = new Process())
        {
            enfant.StartInfo = depart;
            enfant.OutputDataReceived += (emetteur, ligne) =>
            {
                if (ligne.Data != null)
                    journal.WriteLine(ligne.Data);
            };
            enfant.ErrorDataReceived += (emetteur, ligne) =>
            {
                if (ligne.Data != null)
                    journal.WriteLine("[stderr] " + ligne.Data);
            };
            enfant.Start();
            enfant.BeginOutputReadLine();
            enfant.BeginErrorReadLine();
            if (delaiMs > 0 && !enfant.WaitForExit(delaiMs))
            {
                if (!enfant.HasExited)
                    enfant.Kill();
                enfant.WaitForExit();
                throw new TimeoutException("Python n’a pas répondu au diagnostic dans le délai prévu.");
            }
            // Attend aussi la livraison des dernières lignes des flux redirigés.
            enfant.WaitForExit();
            return enfant.ExitCode;
        }
    }
}
