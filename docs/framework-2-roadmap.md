# NERVA Framework 2.0

NERVA bleibt ein gemeinsames Forschungsframework für ereignisbasiertes
Sensory und iterative, alternative Sprachmodelle. Bestehende Zellphysik,
Graphen, Lernregeln und Laufzeiten bleiben die Implementierungsbasis.
Die [Framework-Roadmap](framework-roadmap.md) hält den bisherigen
gemeinsamen Stand fest.

| Paket | Liefergegenstand | Stand |
| --- | --- | --- |
| 1 | Mechanismenkatalog, Fähigkeits- und Kompatibilitätsmatrix | [Bestandsaufnahme](framework-2-inventory.md) |
| 2 | Verträge, Registrierung, typisierte Ports und Zustandsverwaltung | Offen |
| 3 | Deklarative Grammatik, Komposition und validierte Ausführungspläne | Offen, nach Paket 2 |
| 4 | Zell-, Synapsen-, Routing- und Topologievarianten | Bestehende Varianten erfasst |
| 5 | Austauschbare Gedächtnisfamilien | Bestehende Zellzustände und KV-Fenster erfasst |
| 6 | Attention, Selektion, Kompression, Rekonstruktion und Fusion | Vorhandene Tensorpfade erfasst |
| 7 | Kombinierbare Lern-, Entwicklungs- und Phasenregeln | Bestehende Übergaben erfasst |
| 8 | Kompositionsalgebra, Kompatibilität, Stabilität, Terminierung, Gradientenfluss, Informationsverlust und Kosten in Lean | Vorhandene Beweisfamilien erfasst |
| 9 | Wirkungen, Nebenwirkungen, Wechselwirkungen und Trade-offs | Bestehende Versuche als Referenz |
| 10 | Reproduzierbare Generierung, Ablationen und Pareto-Optimierung | Automatisierte Generierung und Auswertung offen |
| 11 | CPU-, CUDA-, Sparse-, Dense- und Tensor-Ausführung | Erst ausgewählte validierte Architekturen optimieren |
| 12 | Archive, Quantisierung, Export, Diagnostik und Skalierung | Vorhandene Formate und Messungen als Basis |

Die Kompositionsgrundlagen kommen vor neuen Mechanismenfamilien. Sie
müssen sequenzielle, parallele, bedingte, hierarchische und verschachtelte
Pläne sowie explizit begrenzte Rekurrenz ausdrücken. Token-Inferenz
friert Parameter und Topologie ein. Kontextzustände bleiben isolierbar
und zurücksetzbar. Autonome Aktivität und unbeschränkte Iteration sind
für diesen Inferenzmodus ausgeschlossen.

Experimente vergleichen mehrere Seeds auf getrennten Trainings-,
Validierungs- und Testdaten. Parameter-, Daten- und Rechenbudgets
werden angegeben, ebenso Verlust, Generalisierung, Speicher und
Informationsverlust, Trainings- und Inferenzaufwand, Durchsatz,
Latenz, Stabilität und Skalierbarkeit. Ergebnisse unterscheiden
Beweise, numerische Prüfungen und offene Hypothesen.

Neue Funktionen benötigen Unit-, Integrations-, Kompositions- und
Regressionstests. Differenzierbare Mechanismen erhalten numerische
Gradientenvergleiche. Diskrete Übergänge und Näherungen werden
dokumentiert. Je Paket werden die einschlägigen Rust-Tests, Clippy,
Lean-Builds und CPU-/GPU-Messungen ausgeführt und die Ergebnisse hier
oder im zugehörigen Paketdokument festgehalten.
