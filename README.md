# Aufgabenversion

Die KI-Funktionen sind jetzt Übungen mit TODOs. Beginne mit **AUFGABEN.md**.
Starte main.py in PyCharm. Offene Funktionen melden ihre Aufgabennummer.
Die folgende Beschreibung dokumentiert das Ziel der fertigen Demo.

# CVAI GAN Visualization · Latent Lab

Starte `main.py` in PyCharm oder mit `python main.py`. Das Programm öffnet die Oberfläche im Browser und lauscht auf der lokalen Loopback-Adresse. Zum Ausführen reichen Python und seine Standardbibliothek.

1. Zeichne mit Maus oder Touch, lade eine Vorlage oder importiere eine Bilddatei bzw. eine direkte öffentliche Bildadresse (max. 10 MB). Importierte Bilder werden proportional eingepasst und in Graustufen umgewandelt. Du kannst sie danach weiter bemalen oder den Import rückgängig machen. Wähle unter **Raster** zwischen 16 × 16 und 64 × 64 Pixeln. Die App tastet die vorhandene Skizze beim Wechsel neu ab.
2. Öffne **CNN-Inspektor**. Wähle Faltung, eine der beiden Pooling-Operationen oder Flatten. Mit dem Regler oder einem Klick auf eine Zielzelle siehst du, welche Eingabezellen ihren Wert bestimmen. Mit **Alle Schritte abspielen** durchläuft die Animation Faltung, Max-Pooling, Average-Pooling und Flatten. Der Inspektor erklärt den Zweck jeder Operation und zeigt die Werte des markierten Fensters neben dem Ergebnis.
3. Starte **GAN-Training**. Wähle 1–16 Trainingsrunden. Generator und Diskriminator zeigen in jeder Runde einen Entwurf und dessen Echt-Scores. Der Regler erlaubt den direkten Vergleich der Runden. **Diffusion** nutzt den trainierten Denoiser mit 1–50 einstellbaren Entrauschungsschritten. Beide Ansichten können das gezeigte Bild als PNG speichern.

## Modelle

Der CNN-Encoder verwendet vier feste 3×3-Kerne und bildet den Betrag ihrer Antwort. Max-Pooling und Average-Pooling halbieren jeweils Breite und Höhe. Flatten ordnet die Werte zellenweise an, jeweils mit vier Kanälen pro Zelle. Bei 32 × 32 Eingabepixeln sind das 256 Werte.

Das bedingte GAN initialisiert beide Netze für jede Skizze neu. Der Generator erhält den CNN-Vektor und Zufallsrauschen. Der Diskriminator lernt in einem abwechselnden Trainingsschritt, echte 3×3-Patches aus der Skizze von generierten Patches zu unterscheiden. Der Gradient fließt über die generierten Pixel zurück zum Generator. Ein zusätzlicher Rekonstruktionsverlust hält das Ergebnis bei der Eingabeskizze. Die Gesprächszeilen veranschaulichen die berechneten Ergebnisse. Echt-Scores sind Mittelwerte über ausgewählte Patches und können sich in beide Richtungen bewegen. Es handelt sich um Training auf einer einzelnen Skizze.

Das Diffusionsmodell nutzt DDIM. Der Denoiser wurde mit 32 × 32 Pixeln trainiert. Da er lokale Pixelfenster und Merkmale verarbeitet, kann die Demo ihn auch auf den anderen Rastergrössen ausführen. Grössere Raster und mehr Schritte benötigen mehr Rechenzeit. `weights.json` enthält die mitgelieferten Gewichte des Denoisers. Für ein erneutes Training des Denoisers benötigt `train.py` NumPy und Pillow.

Die animierte CNN-Ansicht orientiert sich an [Visualizing a Neural Network From the Ground Up](https://okdalto.github.io/en/neural-network-visualization/).

## Zeichnung erkennen

Der CNN-Encoder zeigt unter **Was ist gezeichnet?** die wahrscheinlichste unterstützte Klasse an. Trainiert wurde die Erkennung auf synthetischen Skizzen von Smileys, Katzenköpfen, Saturn, Wellen und Bergen sowie auf Beispielen anderer Formen. Bei widersprüchlichen Klassenscores oder einer leeren Zeichnung verzichtet die App auf eine Zuordnung. Die Modellwerte sind relative Klassenscores und keine Garantie für eine richtige Erkennung. Fotos, komplexe Zeichnungen und sehr grobe Raster können zu falschen Ergebnissen führen.

Ein trainierter Klassifikationskopf liest denselben latenten CNN-Vektor, den der Inspektor anzeigt. Dazu zentriert er die gepoolten Merkmale und bringt sie auf eine einheitliche Eingabegrösse. `recognition_weights.json` enthält die Gewichte. Sie lassen sich mit `train_recognition.py`, NumPy und Pillow neu erzeugen.
