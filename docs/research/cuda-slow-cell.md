# Langsame Zellzustände bei aktivitätsabhängigen Schreibvorgängen

Der CUDA-Pfad für lokale Kurzzeitspuren unterstützt den vorhandenen
`ContinuousParams::slow`-Zustand zusammen mit der optionalen
[Zellaktualisierung](cuda-activity.md). Das Gleiche gilt für den
fortlaufenden Stream, unabhängige Stapel, Freisetzungen und die
Rückwärtsrechnung. Alle Zellen teilen drei Koeffizienten.
Zellspezifische Retentionsversätze werden ausdrücklich abgewiesen.

Der Eingangsstrom treibt den zweiten Zustand vor dem intrinsischen
Zellversatz. Bei aktivierter Aktualisierungsfunktion reagiert sie
weiterhin auf die alte Aktivität und diesen Eingangsstrom. Der
Kandidat erhält zusätzlich den neuen langsamen Zustand, gewichtet
mit seiner Kopplung. Der Rückweg führt einen separaten Gradienten
durch die Zeit und summiert die drei Parameterableitungen je Gruppe.
Die [Herleitung in Lean](https://github.com/SirGator/NERVA_Math/blob/491bb9a/docs/slow-cell.md)
gilt für kontinuierliche Variablen bei festen diskreten Entscheidungen.

## Speicher und Eingriffe

* Pro laufender Trajektorie kostet die Option vier weitere Bytes
  je Zelle und einmalig zwölf Bytes für die Parameter. Die
  Zustandssicherung auf der GPU enthält die zusätzliche Zellreihe.
* Das Löschen der Synapsenspuren lässt den langsamen Zustand intakt.
  Zurücksetzen der Zellen löscht ihn zusammen mit den Aktivitäten.
  Eine Wiederherstellung setzt auch die Freisetzungsdetektoren zurück
  auf die Werte zum Sicherungszeitpunkt.
* Für das Training speichert der Pfad alle langsamen Zellzustände
  und die Eingangsströme. Mit Zell-Gate liegt die Stromreihe bereits
  vor. Für die Rückwärtsrechnung benötigt die Option je Zelle und
  Beispiel einen laufenden Gradienten und drei Parametersummen.
  Diese vier zusätzlichen Werte wachsen nicht mit der Länge.
  Bei deaktivierten Optionen belegen unbenutzte CUDA-Puffer jeweils
  nur einen Platzhalter.

## Numerische Prüfung

Auf der RTX 3060 haben wir die vier Zellen und sieben Kontakte des
[CUDA-Tests](../../tests/cuda_activity.rs) für drei parallele Folgen
zu 27 Schritten mit aktiven Kurzzeitspuren geprüft. Bei 1, 8 und 32
Threads je Ziel war die maximale Differenz im langsamen Zustand zur
CPU jeweils $6,0\cdot10^{-8}$. Die Freisetzungszeitpunkte waren
gleich. Der Vergleich mit zentralen Differenzen in FP64 verwendet
die Freisetzungen der CPU und variiert jeden Parameter um $10^{-6}$.

| Variante | Ableitungen | Größte absolute Abweichung |
|---|---:|---:|
| Langsamer Zustand |18|0,000000804|
| Mit Zell-Gate |21|0,000000678|

Der Test prüft zusätzlich die getrennte Gruppierung der Gradienten
und die identischen Beobachtungen von Stream und Aufzeichnung.
Ein zweiter Test prüft die Fortsetzung über 64 Schritte nach
Wiederherstellung sowie beide Rücksetzarten. Alle 16 CUDA-Tests in
diesem Ziel liefen erfolgreich. Die Prüfung zur Sprachqualität
erfordert eigene Trainingsläufe.

~~~sh
RUST_TEST_THREADS=1 cargo test --release --locked --test cuda_activity \
  --features cuda,training,tensor -- --ignored --nocapture
~~~

## Änderungen des langsamen Beitrags während des Trainings

Die [gemeinsame Zelle](../../src/core/continuous/drift.rs) bietet mit
`SlowState::drift_bound` und `SlowState::limit_drift` eine optionale
Begrenzung des Parameterschritts. Grundlage ist die [in Lean geprüfte
Schranke](https://github.com/SirGator/NERVA_Math/blob/fa3e172/docs/slow-drift.md)
für identische Stromfolgen und Ruhestart. Die Größe ist normiert auf
eine gemeinsame Betragsgrenze der Eingangsströme. Ihre Berechnung
benötigt weder eine Folge von Referenzzuständen noch die Trainingsziele.

Das Verfahren prüft zuerst den ganzen vorgeschlagenen Schritt. Falls er
die Schranke überschreitet, halbiert es die drei Änderungen gemeinsam.
Jede Prüfung bezieht sich auf die tatsächlich gerundeten Koeffizienten.
Der Vergleich erfolgt in `f64`. Bei Retention eins ist die unendliche
geometrische Summe undefiniert. Daher muss die bisherige Retention
unter eins liegen und es wird kein Endwert eins akzeptiert.
Die Verbindungsgewichte und die kurzzeitigen synaptischen Zustände
bleiben von dieser Funktion unberührt. Individuelle Retentionsversätze
müssten separat berücksichtigt werden.

Der [Test](../../src/core/continuous/drift.rs) führt 150 Kombinationen
von Retentionen und Grenzen über jeweils 2.048 Schritte mit identischen
Strömen aus. Außerdem prüft er Änderungen mit gleichem Produkt aus
Eingangsverstärkung und Kopplung, benachbarte Maschinenzahlen,
Extremwerte und unzulässige Eingaben. Die Anwendung im Optimierer
ist eine gesonderte Entscheidung. Auswirkungen auf den gesamten Graphen
und die Qualität der Antworten sind empirische Fragen.

~~~sh
cargo test --release --locked --lib core::continuous
~~~
