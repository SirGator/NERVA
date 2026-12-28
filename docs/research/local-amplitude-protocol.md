# Bleiben lokal gewachsene Schaltungen bei veränderlicher Reizstärke funktionsfähig?

In der [beidseitigen Lernregel](local-window.md) haben die Reize während
der Entwicklung nur zwei Stufen. Die Prüfung deckte Abweichungen bis
zehn Prozent ab. Hier erweitern wir den Bereich auf dreißig Prozent.
Wir verwenden das vorhandene weiche Routing und unveränderte Lernregeln.
Die Leistung wird erst nach abgeschlossener Entwicklung beobachtet.

## Physikalische Größen im Graphen

Zwei Rezeptoren, 64 zufällige ReLU-Zellen mit festen erregenden
Eingängen und je zur Hälfte erregendem und hemmendem Ausgang, ein
anfangs unverbundener Empfänger. Alle Reize sind nichtnegativ.
Zur Reizstärke x gehört am Rezeptor die Aktivität d x. Vor der
Aufsummierung wird an jeder Quelle derselbe Faktor g(u) benutzt.
Die beiden Gewichte in jede innere Zelle werden durch d g(d)
geteilt. Damit sind die Eingangsströme bei Ruhe und bei nomineller
Reizung x = 1 bis auf Gleitkommarundung gleich. Die beiden lokalen
Vergleichssignale bleiben die beobachteten Rezeptoraktivitäten in
Einheiten von d. Rate 0,1, maximal 16 Kontakte, feste Zielaktivität
0,5 und alle weiteren Lerneinstellungen wie bei der beidseitigen Regel.

* static ist die unveränderte Referenz mit d = 1 und g = 1.
* half hat d = 4 und einen konstanten Faktor 0,5. Die Gewichte der
  Eingänge und die angebotenen Reize sind wie bei soft.
* soft hat d = 4 und g(u) = 1 / (1 + exp(u/2 − 2)).
  An möglichen und bestehenden Kontakten zählt die übertragene
  Aktivität u g(u).
* raw verwendet dasselbe soft im Netz und die Zellaktivität u
  vor der Übertragung im Lernsignal an den Kontakten.
* random übernimmt bei soft die Entstehungszeit und Polarität.
  Die Quellen werden ohne Zurücklegen ausgelost, ihre Gewichte
  mit denselben Beobachtungen über den eigenen Verlauf gelernt.

Am Rezeptor von soft ist die relative Übertragung 2x / (1 + exp(2x − 2)).
Bei x = 1 verschwindet ihre erste Ableitung. Die inneren Aktivitäten
liegen unter 2,8. In diesem Bereich wächst die übertragene Aktivität
noch streng mit der Zellaktivität. Allein erregende Pfade sollten die
Aufgabe also weiterhin verfehlen.

## Direkte Eingriffe in die gewachsene Schaltung

Die neuen erregenden bzw. hemmenden Kontakte werden jeweils getrennt
gesperrt. Anschließend wird die ursprüngliche Antwort wiederhergestellt.
Eine weitere Prüfung mit demselben soft-Netz senkt nur den
Rezeptorantrieb auf d = 1 und korrigiert die beiden eingehenden
Gewichte entsprechend. Amplituden bei nominaler Reizung bleiben
vergleichbar. Innere Zellen, alle gewachsenen Kontakte und das
Routing bleiben gleich. Damit lässt sich der Beitrag der flacheren
Übertragung am Rezeptor von der Lernwirkung trennen.

## Auswertung

15591 bis 15630, jeweils dieselben vier unabhängigen Aktivierungsraten
je Kanal wie zuvor (25/25, 50/50, 75/75 und 25/75 Prozent), je 8.192
Ereignispaare. Jede Beobachtung beansprucht drei neuronale Schritte.
Nur bei einem Wechsel beider Rezeptoren werden beide Beobachtungen
für die Entwicklung gewertet, nach jeweils 16 solchen Paaren wird
aktualisiert. Unvollständige letzte Fenster verändern den Graphen
nicht. Die Lösung verlangt eine Antwort über 0,5 bei genau einem
aktiven Reiz und unter 0,5 sonst. Gleichheit ist ein Fehler. Testgitter
je Kanal 0 sowie 0,70 bis 1,30 in Schritten von 0,02. Der primäre Wert
zählt Graphen mit 1.024 richtigen Entscheidungen.

Die Hypothese erfordert bei soft in jeder Verteilung mindestens 32
vollständige Lösungen von 40 und mindestens acht mehr als bei static,
half und der nachträglichen Absenkung des Antriebs, bei beiden
Sperren jeweils null. Den Beitrag der Quellwahl und der übertragenen
Aktivität bewerten wir getrennt mit jeweils mindestens acht weiteren
Lösungen gegenüber random bzw. raw in jeder Verteilung. Auch bei
Fehlschlag berichten wir die Quote pro Reizfall, kleinsten Abstand
zur Entscheidungsgrenze und Kontaktzahlen. Die vier Verteilungen
verwenden dieselben 40 Graphen. Diese Aufgabe enthält weder ein
Sprachmodell noch Zielantworten im Training.
