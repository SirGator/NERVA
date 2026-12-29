# Welche Partnerwahl braucht die lokale E/I-Schaltung?

Die [aktuelle Schätzung mit kleinerer später Rate](local-timing.md)
war im Vergleich besonders erfolgreich. Wir prüfen diese Regel als
vorab gewählte Hauptbedingung auf 80 neuen Graphen 15991 bis 16070.
Jeder beginnt für jede der sieben Eingabeverteilungen neu.
Anfangs hat der Empfänger keine Kontakte. Die 32 erregenden
und 32 hemmenden Quellen haben zufällige Schwellen und Zuflüsse.
Das Budget bleibt bei 16 Kontakten, 16.384 Reizen und einer
Aktualisierung je 16 angenommenen Paaren mit allen passenden
Vorgängern in den letzten vier Beobachtungen. Die Rezeptoranpassung,
Schwellen und der Aktivitätssollwert 0,5 bleiben unverändert.

## Was wird kontrolliert?

Im Hauptlauf entscheidet die lokale Regel aus dem gerade
abgeschlossenen Fenster, welcher Partner wann hinzukommt.
Alle Beträge starten bei null. Die Rate sinkt von 0,1 nach
16 Änderungen auf 0,05. Wir sperren die neuen Verbindungen im
fertigen Graphen zusätzlich getrennt nach Vorzeichen.

Für jeden entstandenen Kontakt erzeugen wir eine zufällige
Alternative desselben Vorzeichens ohne Mehrfachbelegung.
Wir ziehen pro Graph eine Reihenfolge wie in `matched`. Vier
Versuche verwenden jeweils dieselben Geburtszeiten und dieselbe
Zahl von Kontakten je Vorzeichen.

| Versuch | Erregende Quellen | Hemmende Quellen |
|---|---|---|
| Hauptlauf | lokal | lokal |
| Nur E lokal | lokal | zufällig |
| Nur I lokal | zufällig | lokal |
| Beide zufällig | zufällig | zufällig |

Die Kontrollen entwickeln ihre Gewichte ab null mit ihren
eigenen Aktivitätsmessungen. Die gewählten Vorzeichen und Zeiten
aus dem Hauptlauf bleiben auch dann erhalten, wenn die abweichenden
Antworten eine andere Entscheidung nahegelegt hätten. Wir
überprüfen einen vollständigen Neuaufbau mit unveränderten
Partnern. Die Kontrollen sollen den Beitrag der Quellenwahl bei
festem Wachstumsplan messen. Sie erhalten diesen Plan von außen.
In zwei weiteren eigenständigen Läufen vergleichen wir die
vorherige Antwortschätzung mit Rate 0,05 ab Schritt 17 und die
aktuelle Schätzung mit unveränderter Rate 0,1.

## Vorab festgelegte Auswertung

Ein vollständiger Durchgang löst alle 3.072 Prüfungen ohne Lernen.
Wir verlangen mindestens 60 vollständige Durchgänge je Verteilung,
insgesamt 480 von 560 und einen Verlust von mindestens 50
je Verteilung durch jede der beiden akuten Sperren.

Wir berechnen je Graph die Zahl vollständiger Durchgänge.
Der Beitrag der E-Wahl ist das Mittel der beiden Vergleiche bei
fester I-Wahl, der I-Beitrag entsprechend umgekehrt. Die
Wechselwirkung ist der Unterschied des E-Beitrags bei lokaler und
zufälliger I-Wahl. Für einen auffälligen Beitrag, auch für die
beiden Vergleiche von Zeitlage und Rate, verlangen wir mindestens
40 zusätzliche Durchgänge und einen positiven Saldo auf wenigstens
40 der 80 Graphen. Wir berichten negative Ergebnisse mit derselben
Schwelle und die Häufigkeit vollständig gelöster Siebenergruppen.
Die Gesamtzahl der Kontakte eines Vorzeichens kann seinen
gemessenen Beitrag mitbestimmen.

Sollte sich die lokale Auswahl bestätigen, prüfen wir, ob sich die
Schätzung ohne die Aufbewahrung der 32 Messungen durch laufende
Summen ersetzen lässt. Das ist eine eigene technische Prüfung.
