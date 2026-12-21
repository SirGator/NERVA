# Baby-0 in der Offline-VM

Der Integrationslauf verwendet Framework `481f1d1` und NERVA_Modell
`ca44e50`. Die native `ndm1`-Binärdatei wurde aus diesen Ständen
mit `cargo build --offline --locked --release --example ndm1`
in einem separaten Checkout gebaut. Das Modell verarbeitet Bilder
der dedizierten Debian-Live-VM und übermittelt seine Aktionen an
das virtuelle Eingabegerät. Der Gast startet ohne Netzwerkschnittstelle.

Die drei Arme verwenden Seed 86000, Sensorseed 8600, identische
Schrittziele und eigene neue Sitzungspfade. Nach Schritt 30 werden
Modell und Gast beendet und gemeinsam aus dem gespeicherten
Checkpoint wiederhergestellt. Das Audit überprüft den vollständigen
bestätigten Journalpräfix einschließlich Bildkontinuität,
Modellschritten, Aktionenzustellung und Zuordnung zwischen
Gast- und Modellcheckpoint.
[Baby-0-Startanleitung](https://github.com/SirGator/NERVA_Modell/blob/ca44e50/research/baby0/README.md)

Aus `NERVA_Modell/research` mit gesetztem `BABY0_BINARY` und
einem neuen Ausgabeverzeichnis in `RUN` ausführen.

```sh
for arm in joint frozen random; do
  python3 -m baby0.run "$RUN/$arm" --seed 86000 --sensor 8600 \
    --arm "$arm" --batch --steps 30 --every 15
  python3 -m baby0.run "$RUN/$arm" --resume --batch --steps 60 --every 15
  python3 -m baby0.audit "$RUN/$arm"
done
```

| Arm | Bestätigte Schritte | Gewichtsänderungen | Wachstumszähler | Ausgelöste Funktionen |
| --- | ---: | ---: | ---: | --- |
| Lernen und Entwicklung | 60 | 5.181 | 94 | Bilderbuch 10 |
| Eingefroren | 60 | 0 | 0 | Bilderbuch 13, Formen 1 |
| Zufall | 60 | 0 | 0 | Bilderbuch 6, Zeichnen 6 |

Alle drei Arme bestanden das Audit mit vier Checkpoints, einer
Wiederaufnahme und null unbestätigten Journalbytes. In allen
Manifesten stimmen die Binärdatei, das Abbild und die
Startkomponenten überein. Die Funktionenzähler messen ausgelöste
Gastaktionen. Der Lauf umfasst einen Seed und sechs Sekunden
Modellzeit je Arm. Er prüft die technische Integration und liefert
keinen Nachweis für gezielten Fähigkeitserwerb oder einen Vorteil
gegenüber Zufall.
[Auditdaten](baby0-integration.json)

## Fortsetzung bis Schritt 600

Die erste Serie bleibt als eigener Checkpoint erhalten. Für die
Fortsetzung wurden die drei Sitzungspfade kopiert und ab Schritt
60 mit derselben nativen Binärdatei fortgeführt. Die VM-Prozesse
der drei Arme liefen in separaten Gastinstanzen gleichzeitig.
Das Audit umfasst den gesamten Verlauf ab Schritt null.
Zeitwerte unter dieser Hostlast dienen der Dokumentation und
keinem isolierten Durchsatzvergleich.

```sh
python3 -m baby0.run "$FORK" --resume --batch --steps 600 --every 180
python3 -m baby0.audit "$FORK"
```

| Arm | Schritte | Gewichtsänderungen | Wachstumszähler | Funktionsauslösungen gesamt | Verschiedene Funktionen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lernen und Entwicklung | 600 | 429.320 | 312 | 104 | 3 |
| Eingefroren | 600 | 0 | 0 | 96 | 4 |
| Zufall | 600 | 0 | 0 | 79 | 7 |

Alle drei Arme bestanden das Audit mit acht Checkpoints, zwei
Wiederaufnahmen und null unbestätigten Journalbytes. Der
lernende Arm blätterte 73-mal und konzentrierte sich damit auf
eine Aktivität. Die Zufallskontrolle löste insgesamt weniger,
aber mehr verschiedene Funktionen aus. Beide Zahlen beschreiben
Verhalten ohne vorgegebene Aufgabe. Der Test umfasst einen
Seed und je 60 Sekunden Modellzeit. Ein erfolgreicher Transfer
auf neue Ausgangssituationen wurde nicht geprüft.
[Auditdaten der Fortsetzung](baby0-continuation.json)
