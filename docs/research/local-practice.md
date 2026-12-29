# Mehr lokale Vergleiche können die Schaltung verschlechtern

Bei unveränderten Kontakten senkt die Ausweitung von vier auf
16 mögliche Vorgänger die Zahl der vollständigen Lösungen von
**654 auf 514 von 700**. Auch mit der bloßen Wiederholung des
jüngsten geeigneten Vorgängers gehen viele Lösungen verloren.
Keine der drei [vorab gesetzten Marken](local-practice-protocol.md)
ist erreicht.

## Eingriff nach der Kontaktbildung

Alle vier Entwicklungen auf jedem Graphen stimmen bis einschließlich
der 16. Aktualisierung überein. Alle 700 Vergleiche haben auch am
Ende dieselben 16 Partner mit identischen Geburtszeiten und gleichen
Rezeptoreinstellungen. Die 16.384 Reize je Durchgang bleiben gleich.
Keine vorher verfallene Beobachtung wird nachträglich verwendet.
Der Empfänger schätzt seine eigene Antwort auf je 16 zulässigen
Paaren und ändert seine Kontaktstärken lokal. Für die Hauptmessung
gilt [gemeinsame Mittelung](local-consolidation.md) mit Teiler zwei.

| Mögliche Vorgänger | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 | Summe | Alle sieben | Vor Mittelung |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 100 | 100 | 100 | 100 | 82 | 86 | 86 | **654** | 72 | 627 |
| 8 | 99 | 90 | 96 | 100 | 79 | 82 | 90 | 636 | 53 | 586 |
| 16 | 87 | 69 | 75 | 87 | 54 | 74 | 68 | 514 | 15 | 438 |
| 16, jüngster wiederholt | 93 | 74 | 78 | 87 | 62 | 72 | 67 | 533 | 17 | 450 |

Die Häufigkeiten der beiden Kanäle sind in Sechzehnteln angegeben.
Eine Lösung erfordert alle 3.072 Antworten. Bei den drei seltenen
Verteilungen gewinnt die Ausweitung auf 16 gegenüber vier Vorgängern
18 Lösungen und verliert 76. Auf elf der 100 Graphen ist der Saldo
dort positiv, auf 48 negativ. In den übrigen vier Bedingungen liegt
der Saldo bei −82. Bei 16 gegenüber der Wiederholung sind es −5 und
−14. Eine akute Sperre aller neuen E- oder aller neuen I-Kontakte
bei 16 lässt jeweils keine vollständige Lösung übrig.

## Was ändert sich in einem Lernfenster?

Protokolliert sind insgesamt 2.805.206, 5.428.288 und 10.674.716
Paare bei vier, acht und 16 Vorgängern. Die Paarentscheidungen decken
sich mit den unabhängig rekonstruierten Reizwechseln. Beim Vergleich
16 gegen Wiederholung stimmen alle Aktualisierungszeitpunkte überein.
Für 1/1 wächst die mittlere Zahl der Änderungen von 54,35 über 93,34
auf 171,07. Gleichzeitig sinkt die Zahl verschiedener aktueller
Beobachtungen je Fenster nach der Partnerwahl.

Ein Paar verbindet entweder zwei unterschiedliche Einzelreize oder
Stille und Doppelreiz. Beide Möglichkeiten sind im gesamten Verlauf
annähernd gleich häufig. Die [nachträgliche Analyse](local-circuit/practice_spread.py)
zeigt für 1/1 starke Unterschiede innerhalb der Lernfenster.

| Vorgänger / Paare je Fenster | Verschiedene aktuelle Zeitpunkte | Anteil Einzelreizpaare | Fenster mit nur einer der zwei Paararten |
|---|---:|---:|---:|
| 4 / 16 | 12,68 | 50,34 % | 8,97 % |
| 8 / 16 | 11,40 | 50,51 % | 24,27 % |
| 16 / 16 | 9,89 | 50,53 % | 47,59 % |
| 16 / 64, rechnerisch umgruppiert | 38,30 | 50,44 % | 5,96 % |

Bei 15/15 und 1/15 haben mit 16 Vorgängern ebenfalls über 46 %
der Fenster nur eine Paarart. Die letzte Tabellenzeile beruht auf
demselben Paarstrom. Sie liefert noch keine Aussage zur Lernleistung
nach der Umgruppierung. Die [Rechnung zur gemeinsamen Mittelung](https://github.com/SirGator/NERVA_Math/blob/eba25ad/docs/local-consolidation.md)
garantiert ebenfalls keinen Ausgleich mehrerer ungeeigneter Gewichte.

## Reproduktion

~~~sh
cargo test --release --locked --features development --example local_circuit
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/practice.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/practice_spread.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/practice.py --run NEU --jobs 4
~~~

Die vier [Messungen](local-circuit/practice/) liefen parallel für
128,29, 129,62, 162,86 und 131,98 s bei je 15.560 KiB maximalem RSS.
Der 16er-Lauf umfasst zwei zusätzliche Auswertungen nach Sperre.
Die Lernspur endet vor der Prüfung. Frühere Reize oder
die Mittelungsbeträge werden für die fertige Schaltung nicht benötigt.

Der [Gruppierungsversuch](local-grouping.md) prüft diese Erklärung
mit identischer Paarfolge und unterschiedlichen Lernschritten.
