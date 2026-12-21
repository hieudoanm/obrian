import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/studio"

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
                text: "Visualization Studio"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Render saved .obrian results, benchmark bundles, .npz arrays and recording waveforms as figures."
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

            SourceCard {}
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12
                SignalViewer {}
                FigureGrid { Layout.fillWidth: true; Layout.fillHeight: true }
            }
        }
    }
}
