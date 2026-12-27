# Kontinuierliche Aktivitätsfolgen auf der GPU

`CudaCompute::record_activity` übernimmt aus einer vorhandenen
`IterativeExecution` die Zeilen der Zellen und Synapsen, Polarität,
trainierten Gewichte, lokale Biaswerte und Zeitfaktoren. Es verarbeitet
mehrere gleich lange, unabhängige Folgen ab Ruhe. Eine feste Neuronen-ID
liefert den Reiz einer Periode. Auch Zeiträume ohne Reiz sind zulässig.
Die Beobachtung liest nach jeder Periode die Aktivitäten der gewünschten
Zellen. Auf dem Host bleiben der ursprüngliche Graph und sein laufender
Zustand unverändert.

Unterstützt werden FP32-Kanten mit erregendem oder hemmendem Vorzeichen,
Tanh, weiches Routing mit Bias 0 und Steigung 0,5 sowie unmittelbare
aktivitätsabhängige Freigaben ohne zusätzliche Schreibdämpfung.
Unpassende Konfigurationen werden abgelehnt. Die Berechnung verwendet
den [gemeinsamen CUDA-Backendcode](../../src/compute/cuda.rs) mit
[sechs zusätzlichen Kernen](../../src/compute/cuda/activity.cu).
Lernziel, Auswahl der Beobachtungszellen und Optimierung liegen beim
aufrufenden Modell. Das Verfahren ist auf unabhängige Trainingsfolgen
ausgerichtet. Für fortgesetzte Inferenz mit einem bereits laufenden
Zustand bleibt die iterative Laufzeit zuständig.

## Ablauf

Pro Zeitschritt sammelt ein Thread je Zelle die eingehenden Beiträge
in stabiler Kantenreihenfolge und aktualisiert Zelle und Freigabe.
Anschließend aktualisiert ein Thread je Synapse die Spur. Nur die
ausgewählten Beobachtungen müssen für die Verlustberechnung vom Gerät
gelesen werden. Die Methoden `states`, `release_origins` und
`terminal_traces` erlauben zusätzliche diagnostische Kopien.

Der Rückwärtslauf erhält die Gradienten nach den beobachteten
Aktivitäten. Die diskreten Freigabezeitpunkte bleiben dabei konstant.
Je Freigabe werden die Gradienten auf den damaligen Quellzustand und
den aktuellen Empfänger verteilt. Getrennte Schleifen über eingehende
und ausgehende Kanten vermeiden konkurrierende Schreibzugriffe.
Gradienten für Synapsen, Bias und Gedächtnisfaktoren werden in
Probenreihenfolge auf dem Host aufsummiert.

Für T Schritte, E Kanten je Graph, B parallele Folgen und
s = ⌊√T⌋ liegen B · E · (⌊T/s⌋ + s) FP32-Spurwerte auf dem Gerät.
Die Zwischenwerte eines Blocks entstehen im Rückwärtslauf mit
demselben Schreibkern aus den gespeicherten Zuständen und Freigaben.
Zellaktivitäten, Freigabeindizes und Zellgradienten benötigen zusätzlich
je B · (T+1) · N Einträge. Graph, Kantenindizes, Gradienten und
Arbeitsfelder kommen hinzu. Diese Rechnung ist keine Messung des
gesamten Videospeicherbedarfs.

## Prüfung auf einer RTX 3060

```sh
cargo test --locked --release --test cuda_activity --features cuda,training,tensor \
  -- --ignored --nocapture
```

Der [Vergleich](../../tests/cuda_activity.rs) verwendet einen rekurrenten
Graphen aus vier Zellen mit nicht aufeinanderfolgenden IDs und sieben
Kanten beider Vorzeichen. Zwei parallele Folgen dauern je 1, 9, 16, 20,
35 und 88 Schritte. Alle beobachteten Freigabezeitpunkte und ihre
Ursprünge stimmen mit der CPU überein. Die größte absolute Abweichung
bei den Zellaktivitäten beträgt 1,2 · 10⁻⁷ und bei den letzten
Synapsenspuren 6 · 10⁻⁸. Die 15 Ableitungen pro Versuch weichen höchstens
0,000461 von zentrierten finiten Differenzen auf der CPU ab. Störungen,
die das Freigabemuster ändern, werden verkleinert. Grenzfälle direkt
an diskreten Entscheidungen bleiben ausgenommen. Aus diesem kleinen
Test folgt keine Garantie für identische Verläufe in großen Graphen.
