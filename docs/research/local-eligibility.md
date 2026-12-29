# Die Lebensdauer der Lernspur verändert die Zusammensetzung der Paare

Auf 40 neuen Graphen liefern vier mögliche Vorgänger und 16 Paare
pro Anpassung bei den drei extremen Eingabeverteilungen **21, 25
und 22 vollständige Lösungen**. Mit einem Vorgänger und acht
Paaren waren es auf denselben Graphen 20, 22 und 23. Ein größerer
Zeitraum allein erreicht den [geforderten Zuwachs](local-eligibility-protocol.md)
nicht. Die Anzahl der Lerngelegenheiten steigt, auch die
Zusammensetzung der zugelassenen Paare ändert sich.

## Messung

Jeder Empfänger berücksichtigt bei der Entwicklung höchstens
den letzten passenden Vorgänger. Bei einem passenden Paar
wechseln beide lokalen Vergleichszellen die Seite ihres
jeweiligen Bezugswertes. Die [Entwicklungsmenge](local-circuit/eligibility-development)
mit zehn Startgraphen 15841 bis 15850 wählt eine Frist von vier
Beobachtungen und 16 Paaren pro Fenster. Der schwächste Wert über
die sieben Verteilungen liegt bei sieben vollständigen Lösungen
auf zehn Graphen. Eine Prüfung umfasst sämtliche 3.072
Entscheidungen wie im [Vergleich der Anpassungsfrequenz](local-frequency.md).

Die Tabelle zählt vollständige Lösungen auf den
[40 weiteren Graphen](local-circuit/eligibility-confirmation)
15851 bis 15890. Die beiden Zähler jeder Spalte bezeichnen
Eingangshäufigkeiten in Sechzehnteln.

| Mögliche Vorgänger und Paare je Fenster | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 und 8 | 32 | 30 | 33 | 29 | 20 | 22 | 23 |
| 1 und 16 | 30 | 37 | 34 | 35 | 3 | 1 | 0 |
| 4 und 8 | 28 | 26 | 25 | 29 | 21 | 22 | 21 |
| **4 und 16** | **34** | **32** | **31** | **36** | **21** | **25** | **22** |
| 4 und 16, jeder Reiz nur einmal | 38 | 30 | 27 | 24 | 4 | 7 | 14 |
| 4 und 16, Spuren nach Änderung löschen | 29 | 31 | 32 | 34 | 15 | 22 | 24 |
| 4 und 16, neue Erregung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 und 16, neue Hemmung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

An den Extremen liegt die mittlere gleichgewichtete Fallquote der
Auswahl bei 86,16 %, 89,76 % und 88,49 %. Alle ausgewählten Netze
haben 16 Kontakte gebildet. Bei höchstens einmaligem Einsatz
jedes Reizes fallen die Fensterzahlen an den Extremen von rund
42 auf 23 je Graph. Auch die Paarverteilung verschiebt sich noch
stärker. Dieser Eingriff isoliert daher den Einfluss der mehrfachen
Verwendung auf die Leistung nur teilweise.

## Anteil von Wechseln zwischen zwei Einzelreizen

Bei unabhängigen Eingaben mit Wahrscheinlichkeiten $p$ und $q$
liegt der erwartete Anteil bei einem Vorgänger bei 1/2.
Die [Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/d06b693/docs/local-eligibility.md)
zeigt, wie bereits bei zwei möglichen Vorgängern die Bevorzugung
des jüngsten passenden Ereignisses die Massen verschiebt.

| Verfahren | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ein Vorgänger | 50,1 % | 49,9 % | 49,7 % | 50,0 % | 50,6 % | 50,0 % | 50,5 % |
| Vier Vorgänger | 50,1 % | 56,6 % | 56,4 % | 43,3 % | 60,0 % | 58,8 % | 41,4 % |
| Vier, jeder Reiz nur einmal | 50,0 % | 77,2 % | 77,1 % | 22,8 % | 83,8 % | 83,0 % | 17,1 % |

Jeder einzelne Vergleichskanal bleibt bei Verwendung beider Seiten
eines Paars genau zur Hälfte aktiv. Die Wirkung der beobachteten
Verschiebung auf die Funktion muss getrennt geprüft werden.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/eligibility.py /tmp/new-eligibility --run
python3 -B docs/research/local-circuit/eligibility.py
~~~

Die [Prüfung](local-circuit/eligibility.py) rekonstruiert mit
einer separaten Verfügbarkeitsmaske die Paarzahlen, Abstände,
Einzelreizanteile, Änderungszahlen und Entscheidungen aus den
entwickelten Kontakten. Es gab in der unabhängigen Prüfung keine
zusätzlichen oder versäumten Wechsel gegenüber bekannten
Anwesenheitsbits bei gleicher Auswahlregel. Die [Lernspuren](../../examples/local_circuit/eligibility.rs)
sind auf die Entwicklungsphase begrenzt. Sie belegen Speicher
pro Kandidat proportional zur festen Frist. Die Prüfungen
verwenden nur das ausgebildete Netz. Die gemessenen Laufzeiten
betrugen 186,78 und 280,57 s, die größten RSS-Werte 13.096
und 32.692 KiB. Die vorherige Bestätigung zur Anpassungsfrequenz
ist nach der Änderung bytegleich reproduziert.

Der [Folgeversuch](local-lags.md) hält die Anzahl der Lernpaare
fest und variiert, welcher frühere Messwert in sie eingeht.
