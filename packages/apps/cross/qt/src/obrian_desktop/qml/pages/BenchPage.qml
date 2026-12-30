import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/bench"

Item {
    id: page

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 16

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Text {
                text: "Benchmark Lab"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Measure load time, latency and memory of installed models — across one or more recordings, with saved runs and side-by-side comparison. Factual timings only, no quality claims."
                color: theme.text_secondary
                font.pixelSize: 13
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            ColumnLayout {
                spacing: 12
                Layout.fillHeight: true

                RecordingPicker {}
                ConfigPanel {}
                ModelPicker { Layout.fillHeight: true }
                RunsPanel { Layout.fillHeight: true }
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12

                CompareGrid {}
                ResultsGrid { Layout.fillWidth: true; Layout.fillHeight: true }
                ProbePanel {}
                LeaderboardPanel {}
            }
        }
    }
}
