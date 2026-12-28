# Welche früheren Reize sollen zur synaptischen Änderung beitragen?

Die [Wahl des jüngsten passenden Reizes](local-eligibility.md)
verschob den Anteil der Wechsel zwischen Einzelreizen. Bei
unabhängigen Eingaben ergibt dagegen die [Summe über alle passenden
Abstände](https://github.com/SirGator/NERVA_Math/blob/d06b693/docs/local-eligibility.md)
für jede der vier Richtungen dieselbe erwartete Masse. Wir prüfen
die Wirkung dieser Unterscheidung auf den ausgebildeten Graphen.

## Zeitskalen und Lerngelegenheiten

Wie zuvor werden während der Entwicklung nur die letzten $h$
lokalen Messwerte aufbewahrt. Alle passenden Vorgänger tragen
zusammen mit der aktuellen Beobachtung bei, geordnet vom jüngsten
zum ältesten. Die Aktivität wird jeweils nur einmal vom Netzwerk
berechnet. Paare bleiben unverändert, auch wenn zwischen ihnen
eine Gewichtsänderung liegt. Die Änderung findet nach genau $m$
Paaren statt. Wir wählen $h\le m$, sodass bei einer Beobachtung
höchstens eine Gewichtsänderung am Empfänger möglich ist.
In der Prüfung stehen die Lernspuren nicht zur Verfügung.

Auf zehn Graphen 15891 bis 15900 vergleichen wir $h$ aus 2, 4,
8 und $m$ aus 8, 16, 32. Wie zuvor maximieren wir zunächst das
Minimum über die sieben Verteilungen, dann die Summe vollständiger
Lösungen, dann die mittlere Fallquote, dann bevorzugen wir die
kürzere Spur und das längere Lernfenster.

## Bestätigung

Auf weiteren 40 Graphen 15901 bis 15940 prüfen wir bei ansonsten
identischem Verlauf des [vorherigen Versuchs](local-eligibility-protocol.md)

1. alle passenden Vorgänger mit den gewählten Zeitskalen,
2. nur den jüngsten passenden Vorgänger mit denselben Zeitskalen,
3. den jüngsten passenden Vorgänger so oft wie passende Vorgänger
   vorhanden sind. Diese Kontrolle hat genau dieselben Änderungszeitpunkte,
   Lernmengen und Anteile zwischen Einzelreizen wie die erste Variante,
4. den unmittelbaren Vorgänger bei acht Paaren je Fenster,
5. den jüngsten von vier Vorgängern bei 16 Paaren je Fenster,
6. separate Sperre der neuen Erregung und Hemmung der ersten Variante.

Identische Bedingungen werden nur einmal ausgeführt.
Die Lerngelegenheiten mit früheren Reizen sind keine unabhängigen
Wiederholungen. Wir zählen auch die tatsächlich eingegangenen
Abstände und den Anteil von Einzelreizpaaren. Letzterer soll mit
allen Abständen in jeder Verteilung über die 40 Graphen zusammen
zwischen 47 % und 53 % liegen.

Wir verlangen wie zuvor mindestens 30 vollständige Lösungen je
Verteilung und mindestens 25 mehr als nach jeder Sperre. Für die
drei extremen Verteilungen soll die Auswahl jeweils mindestens
vier zusätzliche Lösungen gegenüber dem jüngsten von vier
Vorgängern bei 16 Paaren erreichen. Bei den übrigen vier dürfen
es höchstens vier weniger sein. Einen zusätzlichen Nutzen der
**verschiedenen** früheren Beobachtungen gegenüber der bloßen
Wiederholung nehmen wir erst bei insgesamt mindestens 15 zusätzlichen
vollständigen Lösungen über die 120 Durchgänge der drei extremen
Verteilungen an. Die drei Durchgänge eines Graphen sind abhängig.
