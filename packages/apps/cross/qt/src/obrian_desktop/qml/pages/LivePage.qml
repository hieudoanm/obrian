import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/live"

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
                text: "Live"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Stream brain signals over LSL, encode them through a foundation model in real time, and watch embeddings arrive. Encode latency is shown against the stride budget — nothing is hidden."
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

            StreamPicker {}
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12

                LiveCanvas {}
                LatencyBar {}
                EmbeddingStrip { Layout.fillWidth: true }
            }
        }
    }
}
