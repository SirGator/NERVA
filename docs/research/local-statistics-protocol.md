# Reichen laufende Summen für die Partnerwahl?

Die [aktuelle Schätzung](local-recruitment.md) bewahrt alle
32 angenommenen Messungen bis zum Ende eines Lernfensters auf,
damit sie die Antwort mit den Steigungen desselben Fensters
vorhersagen kann. Die Übertragung an der Synapse braucht diese
Liste nie. Wir prüfen, ob sich auch die Kontaktwahl und
Gewichtsanpassung allein aus laufenden Summen berechnen lassen.

## Getrennte Prüfungen

1. Über den reellen Zahlen vergleichen wir die Summe der lokalen
   Korrekturen mit einem Ausdruck aus den Mitteln, zentrierten
   Kreuzprodukten und der Anzahl der Messungen. Die Quellenergie
   für die Normierung wird separat unverändert aufsummiert.
2. Im Framework vergleichen wir die Evidenz aus dem Puffer und aus
   den laufenden Summen. Wir messen die Nutzdaten beider Erfassungen
   bei 64 Quellen und zwei Vergleichssignalen. Die kurze Historie
   von vier Vorgängern für die Auswahl der Reizpaare bleibt jeweils
   erhalten und gehört nicht zu diesem Unterschied.
3. Auf den Graphen 15991 bis 16070 vergleichen wir mit der bereits
   archivierten Hauptbedingung. Diese Wiederholung ist eine Diagnose.
   Auf 40 neuen Graphen 16071 bis 16110 führen wir beide Verfahren
   mit denselben sieben Reizverteilungen aus. Jede Variante bildet
   ihre Kontakte selbst. Die akut gesperrten Läufe prüfen wir
   zusätzlich für die neue Fassung.

## Maßstab

Wir verlangen dasselbe Paaraufkommen, dieselben Zeitpunkte,
Vorzeichen und Partner bei mindestens 99 % der 280 neuen Durchgänge
sowie höchstens drei vollständige Lösungen Differenz insgesamt
und je Verteilung. Auch bei gleicher Erfolgszahl berichten wir
abweichende Durchgänge, die größte Differenz vergleichbarer
Gewichte und die Zahl abweichender Gitterzählungen. Als zusätzliche
technische Bedingung muss der Nutzspeicher für das Lernfenster
bei 32 Messungen mindestens halbiert sein und bei größerem Fenster
gleich bleiben. Es wird keine exakte Gleichheit zwischen den
beiden Gleitkommarechnungen vorausgesetzt. Wir prüfen keine
Beschleunigung und keine Änderung der Inferenz.
