# Zwei Seiten eines Wechsels

Nach [dem Fehlschlag bei unregelmäßiger Darbietung](local-change.md)
fragen wir, wie stark lokale Schätzfehler das Ergebnis beeinflussen.
Jeder gemeinsame Wechsel enthält pro Rezeptor genau einmal den Zustand
0 und einmal 1. Wenn beide Seiten zur Plastizität beitragen, ist jeder
Rezeptor bereits in jedem Fenster exakt ausgeglichen. Der Anteil an
Einzel- und Doppelreizen kann trotzdem schwanken. Für die zusätzliche
Beobachtung genügt pro Quelle eine verzögerte Aktivität. Diese
Lerninformation wird beim Test nicht gebraucht.

Startwerte 15541 bis 15550 erhalten je 8.192 unabhängige Paare binärer
Ereignisse. Wir prüfen die vier Verteilungen aus dem
[vorigen Protokoll](local-change-protocol.md). Nach einem gemeinsamen
Wechsel trägt entweder nur die zweite oder auch die erste Beobachtung
bei. Die Anzahl zugelassener Paare pro Lernfenster beträgt 16, 32 oder
64. Die Regel bleibt bei κ = 8 und η = 0,1. Vergleiche beider Seiten
bei gleicher Fensterbreite haben exakt gleich viele Reize, Zeitpunkte
für Änderungen und Möglichkeiten zur Synapsenbildung.

Auswahl einer gemeinsamen Einstellung nach dem kleinsten Anteil
vollständiger Graphen über die vier Verteilungen. Dann zählen Summe,
Median der kleinsten Abstände zur Entscheidungsschwelle, kürzeres
Fenster, weniger Beobachtungen. Erreichen alle vier Verteilungen
mindestens 8/10, prüfen wir 15551 bis 15590. Wir verlangen dort
jeweils 32/40 vollständig richtige Graphen. Bei gleichgerichtet
verschobenen Häufigkeiten muss der Vorsprung vor der Zufallsauswahl
gleicher Paarzahl mindestens acht vollständige Graphen betragen.
Die andere Seitenwahl bei gleicher Breite, alle Gelegenheiten und
die Sperre je einer Polarität werden parallel berichtet.
