# Welche Zellzustände muss ein lokaler Lernschritt berücksichtigen?

**123 von 750** Ausgangskonfigurationen erreichen die geforderte
Trennlücke bei einem lokalen Update am zweiten Reiz. Bei vollständiger
Ableitung über beide Schritte sind es **89 von 750**. Wir haben die
[Regeln und Kriterien](cell-learning-protocol.md) vor den Läufen festgelegt.

Die Zelle aus dem [Beispiel mit festen Parametern](cell-interaction.md)
startet hier mit wechselnden Parametern. Sie verarbeitet ab Ruhe einen
positiven und einen negativen Strom. Die beiden Kombinationen
„kleiner mit kleiner“ und „größer mit größer“ sollen eine höhere
Aktivität auslösen als die gekreuzten Kombinationen. Das Training gibt
der Zelle für jede Antwort einen Zielwert vor. Beide Regeln verwenden
die gleichen Zellableitungen. Lokal geht nur der letzte Übergang in die
Parameteränderung ein. Die zweite Regel verwendet zusätzlich die
Wirkung der Parameter auf den vorherigen Zustand.

## Gepaarte Ergebnisse

Die Zahlen sind Fälle mit einer Trennlücke ab 0,05 auf dem gesamten
Stärkegitter. Alle Spalten beziehen sich auf dieselben 750 Startpunkte.
Die letzte Spalte verlangt bei Schritt 2.048 korrekte Vorzeichen auf
allen 1.764 Fällen mit der festen Schwelle null.

| Regel | 64 | 512 | 2.048 | Richtige Vorzeichen |
|---|---:|---:|---:|---:|
| Lokal | 6 | 28 | 123 | 98 |
| Beide Schritte | 6 | 16 | 89 | 73 |
| Ohne Gedächtnisfaktor m | 0 | 0 | 0 | 0 |
| Ohne Zustandskoeffizient r | 0 | 0 | 0 | 0 |

Kein unveränderter Startpunkt erreicht die Trennung. 76 gelingen mit
beiden Verfahren, 47 nur lokal und 13 nur mit beiden Schritten.
Beim Ausschluss der vier trainierten Stärkevariationen stimmen alle
Erfolgszahlen mit dem vollständigen Gitter überein. Das prüft nur
kleine Intensitätsänderungen der vier bekannten Klassen.
Die beste gemessene Trennlücke beträgt 0,19047 lokal und 0,18974 mit
beiden Schritten. Der Unterschied in der Zahl erfolgreicher Starts
ist hier aussagekräftiger als dieser geringe Unterschied der Maxima.

Bei anfänglich fehlendem Zustandseinfluss auf die Aktualisierung
(r = 0, andere Parameter variieren) gelingen lokal 27 und bei
beiden Schritten 15 der 150 Startpunkte. Sind gleichzeitig r, a und c
null, gelingen jeweils 0 von 6. Wird r oder m während des gesamten
Versuchs deaktiviert, gibt es wie [in Lean hergeleitet](https://github.com/SirGator/NERVA_Math/blob/0a234bc/docs/cell-update.md)
keinen Erfolg. Beim Abschalten fallen einige Startpunkte zusammen.

Ein kleineres Lernsignal hat in diesem endlichen Raster häufiger zum
Erfolg geführt. Es gibt keine allgemeine Rangordnung der Lernregeln.
Die angepassten Parameter sind Eigenschaften der einen Zelle.
Erregende und hemmende Ströme sind vorgegeben. Selbständige Bildung
dieser Pfade, Lernen ohne Zielwerte und Sprachtransfer bleiben offen.

## Reproduktion

~~~sh
cargo test --locked --release --example cell_learning --features training
cargo run --locked --release --example cell_learning --features training > /tmp/cell.tsv
python3 -B docs/research/cell-interaction/learning.py /tmp/cell.tsv
python3 -B docs/research/cell-interaction/learning.py
~~~

Der [Versuch](../../examples/cell_learning.rs) benötigt auf dem
Ryzen 9 7900X rund 5,04 s und maximal 11.676 KiB Prozess-RSS ohne
Kompilierung. Der zweite Lauf reproduzierte alle [9.750 Messzeilen](cell-interaction/learning.tsv.gz)
bytegenau. Die [unabhängige Nachrechnung](cell-interaction/learning.py)
mit NumPy und FP64 prüft die gespeicherten Zustände, alle Antworten
der Stärkegitter, Erfolgsgrenzen und Fehlerzahlen mit Rundungstoleranz.
Die größte Abweichung einer Lücke lag bei 4,26 · 10⁻⁷ oder darunter.
Die Ableitungen beider Lernregeln sind separat mit zentralen Differenzen
für eine Zelle geprüft.
