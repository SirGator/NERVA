# Lassen sich Lerngelegenheiten ohne exakte Stille erkennen?

Bislang ließen sich die beiden Kanäle anhand positiver Aktivität
von exakter Ruhe unterscheiden. Die [Erholung nach Sprüngen](local-recovery.md)
wurde zudem mit konstanter aktiver Stärke innerhalb eines Abschnitts
gelernt. Wir erschweren beides und behalten die 64 gemischten
Zellen und die lokale Entwicklung der E- und I-Pfade bei.

## Beobachtungen

40 neue Graphen 15711 bis 15750, vier bisherige
[Häufigkeitsverteilungen](local-window.md) und 8.192 Paare je
Graph und Verteilung. Jeder Kanal hat wie zuvor einen unbekannten
Maßstab d zwischen 0,4 und 1,6. Multiplikativ streut jedes
Ereignis unabhängig und gleichverteilt im Bereich 0,7 bis 1,3
für einen Reiz und 0,01 bis 0,08 für Hintergrund. Die verborgenen
Anwesenheitsbits dienen nur der Reizerzeugung, Auswertung und
ausdrücklich markierten Kontrolle.

Die zwei anfangs gleich starken Kontakte lernen ab dem ersten Reiz
mit der relativen Korrektur. Alle anderen Verbindungen lernen nach
der [beidseitigen Regel](local-window.md). Zwei lokale Mittelwerte
entstehen mit der vorhandenen Statistik für Nachbaraktivität,
jeweils über 64 aufeinanderfolgende Beobachtungen. Während des
ersten Fensters entstehen noch keine neuen Ausgangskontakte.
Jedes weitere Fenster verwendet die unmittelbar vorherigen
abgeschlossenen Mittelwerte. Ein Paar zählt, wenn beide Kanäle
ihre Seite des jeweiligen Mittels wechseln. Die Mittelwerte
beeinflussen allein das Lernen.

## Kontrollen

* **Lokal** vergleicht die tatsächliche Abgabe der beiden
  vorgeschalteten Zellen mit ihrem bisherigen Mittel. Die
  Schätzung der Empfängerantwort verwendet die beiden stetigen
  Abgaben, skaliert auf das Maximum zwei.
* **Roh** vergleicht die Rezeptoraktivitäten mit ihren Mitteln.
  Die stetigen Vergleichssignale zur Antwortschätzung bleiben
  dieselben wie bei Lokal.
* **Binär** wählt die Paare wie Lokal und verwendet die beiden
  aus den Mittelwerten berechneten Zustände auch für die
  Antwortschätzung.
* **Bekannt** verwendet die verborgenen Bits für Auswahl und
  Antwortschätzung. Das ist nur eine Kontrolle.
* **Positiv** verwendet dafür wie früher die Unterscheidung von
  null und positiver Aktivität.
* **Alle** und **Zufall** verwenden dieselbe stetige
  Antwortschätzung wie Lokal, mit allen Paaren bzw. gleich vielen
  zufällig gewählten Paaren wie bei Lokal nach dem ersten Fenster.
* **Fest** verwendet Lokal ohne Anpassung der zwei Eingangskontakte.
  **Steigung** verwendet Lokal mit der früheren Steigungsregel.
* Bei Lokal sperren wir getrennt die neu gebildeten erregenden
  und hemmenden Kontakte nach der Ausbildung.

## Vorab festgelegte Anforderungen

Alle intakten Graphen und beide Sperren werden ohne weiteres
Lernen auf dem Gitter der 1.024 Reizkombinationen bei 0, 4 und 8 %
Hintergrund je fehlendem Reiz geprüft. Primär zählt die vollständige
Lösung aller 3.072 Entscheidungen. Wir verlangen für Lokal in
jeder Häufigkeit mindestens 32 von 40 Lösungen, höchstens vier
weniger als bei bekannten Bits und mindestens acht mehr als bei
Positiv und Fest. Für die drei unausgeglichenen Verteilungen
verlangen wir zusätzlich jeweils acht mehr als bei Zufall.
Die getrennten Sperren müssen alle vollständigen Lösungen beseitigen.

Wir berichten auch fehlerhaft gewählte und übersehene Wechsel,
Einzelfallquoten, Ressourcen und alle Vergleichsbedingungen.
Ein Scheitern bei bekannten Bits wäre ein Hinweis auf Probleme
jenseits der bloßen Erkennung der Lerngelegenheiten. Die Studie
testet die neue Hintergrundbedingung auf einem abstrakten Graphen.
Bild- und Sprachdaten bilden eigene Prüfungen.
