# Wann sollte eine lokale Schaltung auf ihre Antwort reagieren?

In der [Prüfung mehrerer Vorgänger](local-lags.md) lösen nur
vier von 40 Graphen alle sieben Verteilungen vollständig. Die
fehlgeschlagenen Fälle wechseln stark mit der Reizfolge. Die
Korrektur der Kontaktstärken beruht bisher auf der
Antwortstatistik des letzten abgeschlossenen Fensters, während
die gemessenen Quellen zum nächsten Fenster gehören. Wir prüfen
einen möglichen zeitlichen Versatz getrennt von der Schrittweite.

## Konstantes Budget

Die Bedingungen übernehmen die 16.384 Reize je Durchgang,
Erkennung mit den vorherigen 256 Rezeptorantworten, Anpassung
des Zuflusses, alle passenden Vorgänger der letzten vier Reize,
16 Paare je Änderung und maximal 16 neu gebildete Kontakte.
Für einen Reiz bleiben bis zu vier frühere Beobachtungen
verfügbar. Bei einem Fensterwechsel werden ihre ursprünglichen
Messwerte weiterverwendet. Keine neue Ausgabe wird simuliert.
Die Prüfung erfolgt ohne Lernen an allen 3.072 Kombinationen
von Amplitude und Hintergrund.

* **Vorher** nutzt wie bisher die mittlere Antwort und beide
  regularisierten Steigungen aus dem vorherigen Fenster.
* **Aktuell** nutzt genau dieselben Größen aus dem gerade
  abgeschlossenen Fenster. Für den Vergleich werden im Versuch
  die 32 lokalen Messungen dieses Fensters bis zur Aktualisierung
  bereitgehalten. Der lernende Graph sieht keine Klassen oder
  späteren Reize. Der Test benötigt diesen Puffer nicht.

Für beide Zeitpunkte bleibt die Rate zunächst bei 0,1. Ab dem
17. Update prüfen wir die Faktoren 1, 1/2, 1/4 und 1/8.
Die Kontaktauswahl bleibt unabhängig vom Faktor. Die
Rezeptoranpassung bleibt immer gleich.

## Entscheidung

Auf 15941 bis 15950 wählen wir unter den acht Bedingungen
zuerst nach dem schlechtesten der sieben vollständigen
Lösungssummen, dann nach der Gesamtsumme, dann nach der mittleren
Trefferrate mit gleichen Gewichten je Reizart und Hintergrund.
Bei Gleichstand bevorzugen wir den größeren Faktor und die
bisherige Zeitlage. Wir bestätigen die Wahl auf 15951 bis
15990 mit beiden Zeitlagen bei Faktor 1 und dem gewählten
Faktor. Falls Faktor 1 gewinnt, prüfen wir zusätzlich 1/4.
Die neuen Kontakte der Hauptbedingung werden im fertigen
Graphen je einmal nach Vorzeichen gesperrt.

Ein belastbarer Fortschritt verlangt mindestens 30 vollständige
Lösungen auf 40 Graphen in **jeder** Verteilung, mindestens
25 zusätzliche vollständige Durchgänge über die 280 Durchgänge
gegenüber der bisherigen Regel, keinen Rückgang um mehr als
vier pro Verteilung und mindestens 25 Verluste pro Verteilung
bei jeder Sperre. Für die einzelnen Ursachen untersuchen wir
die gepaarten Gewinne bei gleicher Rate bzw. gleicher Zeitlage.
Wir nennen sie auffällig ab 20 zusätzlichen Durchgängen und
einem positiven Saldo auf mindestens 20 der 40 Graphen. Wir
berichten auch die Zahl der Graphen, die alle sieben
Verteilungen vollständig lösen. Jeder Graph wird pro
Verteilung von seinem eigenen Ausgangszustand neu entwickelt.
