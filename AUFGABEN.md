# Deine Aufgaben im Neural Lab

Starte mit A1 in models.py. Suche in PyCharm nach „TODO A“.
Jede Aufgabe enthält eine Funktionssignatur und beschreibt ihre Ein- und Ausgaben.
Ersetze die jeweilige NotImplementedError-Zeile durch deine Implementierung.

main.py startet die Oberfläche. Beim Verwenden einer offenen Funktion zeigt sie
deren Aufgabennummer an. Nach Änderungen am Python-Code den Server neu starten.
In den Trainingsskripten ist die Trainingslogik ebenfalls als Aufgabe vorbereitet.
Für Training brauchst du NumPy und Pillow im verwendeten Python-Interpreter.

## Eingabedaten

Ein Bild ist eine flache Liste, zeilenweise von links oben nach rechts unten.
Der Pixel an (x, y) hat den Index y * size + x.
Pixelwerte liegen zwischen 0 und 255. encode normalisiert sie für dich auf 0 bis 1.

Vier Kanäle bedeuten vier Listen mit derselben räumlichen Form.
Nach zweimaligem 2×2-Pooling ist jede Seite viermal kleiner.
Der Vektor enthält pro Zelle die vier Kanäle nacheinander.

| Aufgabe | Datei und Funktion | Ergebnis |
| --- | --- | --- |
| A1 | models.py · convolve | Vier Merkmalskarten mit Nullpadding und Betrag |
| A2 | models.py · pool_maps | Max- und Average-Pooling über 2×2-Fenster |
| A3 | models.py · flatten_maps | Vektor in festgelegter Kanalreihenfolge |
| A4 | train_recognition.py · train | Gewichte eines Klassifikators trainieren und speichern |
| A5 | models.py · interpolate | Merkmale zwischen Rasterzellen interpolieren |
| A6 | recognition.py · recognition_features | Merkmale zentrieren und auf 256 Werte bringen |
| A7 | recognition.py · SketchClassifier.predict | Klassen mit Dense, ReLU und Softmax bewerten |
| A8a | gan.py · Network.forward | Netz vorwärts auswerten |
| A8b | gan.py · Network.backward | Gradienten mit der Kettenregel berechnen |
| A8c | gan.py · Network.apply | Adam-Gewichtsupdate |
| A9 | gan.py · train_dialogue | Generator und Diskriminator abwechselnd trainieren |
| A10 | models.py · generate | Entrauschen mit dem vorhandenen Denoiser |
| A11 | train.py · train | Denoiser selbst trainieren |

## Sinnvolle Reihenfolge

1. Implementiere A1 bis A3. Damit werden die CNN-Merkmalskarten und die Animation nutzbar.
2. Implementiere A5 bis A7 für die Erkennung. A4 trainiert anschliessend eigene Klassifikatorgewichte.
3. Implementiere A8a bis A8c und A9 für das GAN.
4. Implementiere A10 und danach A11 für die Diffusion.

Die Nummern benennen Aufgaben. Du kannst A4 bearbeiten, sobald A1 bis A3 und A5/A6
fertig sind. Die Datenerzeugung in den Trainingsskripten ist vorbereitet.

## Kleine Checks für den Anfang

Diese Aufrufe kannst du nach dem Implementieren in der Python-Konsole ausführen.

```python
from models import convolve, pool_maps, flatten_maps

identity = [(0, 0, 0, 0, 1, 0, 0, 0, 0)]
assert convolve([0, 0, 0, 0, 1, 0, 0, 0, 0], 3, identity) == [
    [0, 0, 0, 0, 1, 0, 0, 0, 0]
]
assert pool_maps([[1, 2, 3, 4]], 2, "max") == [[4]]
assert pool_maps([[1, 2, 3, 4]], 2, "average") == [[2.5]]
assert flatten_maps([[1, 2], [3, 4], [5, 6], [7, 8]]) == [
    1, 3, 5, 7, 2, 4, 6, 8
]
```

Bei einem 32×32-Bild muss encode Folgendes liefern:
vier Karten mit je 1024 Werten, vier gepoolte Karten mit je 256 Werten
und einen Vektor mit 256 Werten.

## Gewichte und ursprüngliche Demo

Die mitgelieferten JSON-Dateien enthalten trainierte Gewichte aus der Demo.
Du kannst sie für die Inferenzaufgaben verwenden oder mit den Trainingsaufgaben
durch eigene Gewichte ersetzen. Bei eigener Merkmalsnormalisierung trainiere den
Klassifikationskopf erneut, damit Trainings- und Eingabedaten zusammenpassen.

Die funktionierende Ausgangsversion liegt als ZIP im Codex-Chat.
