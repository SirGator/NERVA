# Unregelmäßige Reize und lokale Wechsel

**Die global ausgeglichene Auswahl reicht bei kurzen Fenstern nicht.**
Nach [dem Versuchsprotokoll](local-change-protocol.md) sollte die
Schaltung in den beiden gleichgerichtet verschobenen Bedingungen jeweils
auf mindestens 32 von 40 Startwerten alle 484 Fälle lösen.
Das Ergebnis verfehlt diese Mindestzahl in beiden Bedingungen.

| Häufigkeit A / B | Alle | Mindestens ein Wechsel | Beide wechseln | Zufall gleicher Anzahl | Mittlere Fallquote beider Wechsel |
|---|---:|---:|---:|---:|---:|
| 25 / 25 % | 4 | 1 | 17 | 6 | 79,01 % |
| 50 / 50 % | 21 | 25 | 22 | 26 | 86,88 % |
| 75 / 75 % | 14 | 14 | 19 | 7 | 84,11 % |
| 25 / 75 % | 17 | 19 | 22 | 10 | 85,78 % |

Jede Zahl bis 40 zählt vollständig richtige Graphen. Nach Blockieren
der erregenden oder der hemmenden Pfade blieb bei der Bedingung
„Beide wechseln“ in keiner Reizverteilung eine vollständige Lösung.

Für zwei unabhängige binäre Eingänge in unabhängigen Beobachtungen
hat jede Richtung des gleichzeitigen Wechsels die
[gleiche Wahrscheinlichkeit](https://github.com/SirGator/NERVA_Math/blob/e25c137/src/NERVA/Development/LocalDecorrelation.lean).
Bei 25 / 25 % wurden über alle 40 Folgen 22.990 von 163.840
Gelegenheiten ausgewählt, darunter 5.741 stille, 5.779 A-, 5.738 B-
und 5.732 Doppelereignisse. Beim Ziehen derselben Anzahl ohne
Wechselkriterium waren es 12.919, 4.379, 4.344 und 1.348.
Die Vorteile bei diesen Häufigkeiten gehen mit weniger genutzten
Lerngelegenheiten einher. Alle Reize werden im Netzwerk verarbeitet.

Selbst bei 50 / 50 % löst das Lernen nach jeder Gelegenheit nur
21/40 Graphen vollständig. Die [frühere Untersuchung](local-decorrelation.md)
mit exakt ausgeglichenen Fenstern erreichte 40/40 auf anderen
Startwerten und mit weniger Ereignissen. Deshalb prüfen wir die
Schwankungen kleiner Lernfenster getrennt.

## Reproduktion

```sh
python3 -B docs/research/local-circuit/run.py change /tmp/nerva-change
python3 -B docs/research/local-circuit/change.py /tmp/nerva-change
```

Der zweite Befehl prüft ohne Verzeichnisargument das
[Archiv](local-circuit/change.tsv). Er erzeugt alle Eingangspaare und
die zugehörigen Zufallskontrollen erneut und prüft die Messungen
aus den Endgewichten mit NumPy. CPU-Zeit als verstrichene Prozesszeit
einschließlich der Auswertung 33,13 s, maximaler RSS 12.760 KiB.

[Fortsetzung mit beiden Seiten jedes gemeinsamen Wechsels](local-window.md)
