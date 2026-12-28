# Seltene Reize und seltene Lerngelegenheiten

[Die bisherige Regel](local-background.md) nutzt ein Reizpaar,
wenn beide Vergleichszellen die Seite ihres lokalen Bezugswertes
wechseln. Bei unabhängigen binären Signalen mit Häufigkeiten
p und q beträgt die Wahrscheinlichkeit eines echten gemeinsamen
Wechsels 4 p (1−p) q (1−q). Bei p = q = 1/16 erwarten wir
in 8.064 Paaren rund 111 Wechsel. Das reicht im Mittel für
sechs bis sieben abgeschlossene Lernfenster. Je Fenster kann
höchstens eine Synapse der bis zu 16 entstehen.

## Test

40 neue Graphen 15751 bis 15790. Kanäle unabhängig wie zuvor,
diesmal mit Häufigkeiten in Sechzehnteln. Wir prüfen die Paare
(8,8), (2,2), (14,14), (2,14), (1,1), (15,15) und (1,15).
Die ersten 256 Einzelreize der insgesamt 16.384 dienen allen
Verfahren zur Einstellung der Eingangskontakte und Messung der
Vergleichsniveaus. Sie tragen noch nicht zum Wachstum bei.
Alle Reizstärken, Rauschbänder, Zell- und Lerngleichungen,
Prüfgitter und Ausgabeschwellen bleiben wie zuvor.

1. Abgabe der vorgeschalteten Zellen im Vergleich zum Mittelwert
   des letzten abgeschlossenen 64er-Fensters wie zuvor.
2. Dieselbe Abgabe mit der Mitte aus kleinstem und größtem Wert
   des letzten 64er-Fensters.
3. Rohaktivität der Rezeptorzellen mit dieser Mitte über 64 Reize.
4. Rohaktivität mit Mitte über 256 Reize. Ein längeres Fenster
   soll wahrscheinlicher beide Zustände enthalten.
5. Zusätzlich lernen die beiden Eingangskontakte ab Reiz 257
   nur bei Überschreiten ihrer jeweiligen Mitte. Wir setzen den
   Beitrag der übrigen Beobachtungen zur Änderung und zur
   Signalenergie auf null. Diese Variante ist die Hauptbedingung.
6. Kontrolle mit bekannten Anwesenheitsbits für alle drei
   Entscheidungen über Vergleich, Eingangsanpassung und Schätzung
   der Antwort. Auch hier lernen die Eingangskontakte während des
   ersten Fensters aus allen Beobachtungen.

Abgesehen von der letzten Kontrolle liest die Antwortschätzung
weiterhin die beiden stetigen Abgaben. Keine dieser Regeln erhält
als Ziel den gewünschten Ausgang. In der Hauptbedingung sperren
wir nach dem Lernen getrennt die neu entstandenen erregenden
und hemmenden Kontakte.

## Entscheidung

Wir prüfen zwei Aussagen getrennt. Zur zuverlässigen Erkennung
der Lerngelegenheiten müssen in jeder Verteilung bei den 40 Graphen
zusammen mindestens 99 % der echten Wechsel erkannt und mindestens
99 % aller ausgewählten Wechsel echt sein. Für den funktionalen
Erfolg verlangen wir in jeder Verteilung mindestens 30 vollständige
Lösungen auf 40 Graphen und mindestens 25 mehr als nach jeder
der beiden Sperren. Eine Lösung verlangt wie zuvor alle 3.072
Entscheidungen. Wir berichten die Zahl der Lerngelegenheiten und
entstandenen Kontakte, die mittlere fallgewichtete Leistung sowie
die Prüfung der Eingangssignale gegen die analytischen Grenzen.
Dadurch können wir gute Erkennung bei dennoch fehlender Funktion
feststellen.
