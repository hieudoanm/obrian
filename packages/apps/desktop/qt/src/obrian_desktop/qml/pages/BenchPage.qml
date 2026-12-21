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
                text: "Measure load time, latency and memory of installed models on one recording — factual timings only, no quality claims."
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
                spacing: 16
                ConfigPanel {}
                ModelPicker { Layout.fillHeight: true }
            }

            ResultsGrid { Layout.fillWidth: true }
        }
    }
}
