# Die Häufigkeit der Gewichtsänderungen begrenzt das Lernen mit seltenen Reizen

Bei identischen 16.384 Eingaben pro Graph und Verteilung löst
die gewählte lokale Regel die schwierigsten Fälle auf **21, 23
und 12 von 40** neuen Graphen. Zuvor waren es in denselben
Versuchen jeweils null. Die [festgelegten Anforderungen](local-frequency-protocol.md)
bleiben in diesen drei Verteilungen verfehlt. Bei den übrigen
vier Frequenzpaaren gelingt die vollständige Lösung auf 32 bis
35 Graphen.

## Wahl auf zehn Graphen

Jeder Empfänger kann beim Lernen eine Beobachtung bis zum nächsten
Reiz halten. Bei getrennten Paaren wird nur jeder zweite Übergang
untersucht. Bei fortlaufenden Paaren zählt jeder Übergang.
Für beide Verfahren sind zwei gleichzeitig wechselnde Kanäle nötig.
Je abgeschlossenem Fenster kann ein Kontakt entstehen und jedes
vorhandene Gewicht am Empfänger einmal angepasst werden.
Das vorherige abgeschlossene Fenster steuert die Schätzung der
Antwort. Der [Vergleich](local-scarcity.md) an den zwei
Eingangskontakten bleibt gleich.

Auf den [Entwicklungsgraphen](local-circuit/frequency-development)
15791 bis 15800 liefern acht fortlaufende Paare je Fenster in jeder
Verteilung wenigstens fünf Lösungen. Der nächstbeste Mindestwert
liegt bei vier. Ein einziges Paar pro Fenster liefert über alle
sieben Verteilungen und beide Paarbildungen nur eine Lösung von
140. Schnellere Anpassung hat hier eine Grenze.

## Bestätigung

Alle Angaben zählen vollständige Lösungen von 40 auf den
[Graphen 15801 bis 15840](local-circuit/frequency-confirmation).
Die Überschriften geben die beiden Aktivierungshäufigkeiten in
Sechzehnteln an. Eine vollständige Lösung erfordert sämtliche
3.072 Entscheidungen über alle Hintergründe und Stärken.

| Paarbildung und Fenster | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Getrennt, 16 | 31 | 21 | 19 | 18 | 0 | 0 | 0 |
| Getrennt, 8 | 33 | 31 | 34 | 32 | 1 | 1 | 0 |
| Fortlaufend, 16 | 36 | 32 | 36 | 32 | 1 | 0 | 0 |
| **Fortlaufend, 8** | **35** | **33** | **33** | **32** | **21** | **23** | **12** |
| Danach neu entstandene Erregung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Danach neu entstandene Hemmung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

An den Extremen ermöglichen die beiden Änderungen zusammen im
Mittel 27,2 bis 27,45 vollständige Lernfenster gegenüber 6,35 bis
6,6 zuvor. Jede Änderung für sich ergibt dort rund 13 Fenster.
Alle ausgewählten Schaltungen entwickeln 16 Kontakte. Die mittlere
gleichgewichtete Fallquote an den Extremen liegt bei 84,22 %,
83,05 % und 77,92 %. Es gibt in keiner Bedingung Fehler bei der
Erkennung der untersuchten gemeinsamen Wechsel. Überlappende
Beobachtungen sind voneinander abhängig. Insbesondere können zwei
Zählungen desselben seltenen Reizes zur Anpassung beitragen.

Die Sperren zeigen, dass die beiden Polaritäten zur Lösung
beitragen. Ein Unterschied zwischen den Versuchsbedingungen kann
sowohl über die Wachstumsgelegenheiten als auch über die
veränderte Zahl der Gewichtsanpassungen und die Genauigkeit der
Antwortschätzung entstehen. Die vorhandenen Befunde trennen
diese drei Wirkungen noch nicht vollständig.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/frequency.py /tmp/new-frequency --run
python3 -B docs/research/local-circuit/frequency.py
~~~

Die [Prüfung](local-circuit/frequency.py) rekonstruiert die Auswahl,
Eingangsgewichte, Wechselzahlen und alle Prüfausgaben der beiden
Stufen. Auswahl und unabhängige Prüfung brauchten 116,71 und
191,83 s mit 12.328 und 32.324 KiB maximalem RSS. Die Zahl der
Netzwerkübergänge pro Reiz ist in allen Verfahren identisch.
Fortlaufende Vergleiche und mehr Updates kosten zusätzliche Rechenzeit.
Die vorherige Tabelle zu seltenen Reizen ist nach der
[Umstellung](../../examples/local_circuit/background.rs)
bytegleich reproduziert.

[Zeitlich begrenzte Lernspuren](local-eligibility.md) prüfen die
Verteilung bei mehreren möglichen Vorgängern.
