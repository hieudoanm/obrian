import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/workbench"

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
                text: "Preprocessing Workbench"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Chain signal-processing steps — filters, referencing, crop, resample — on a library recording and export a re-importable .npy with provenance."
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

            SourcePanel {}

            OpList { Layout.fillWidth: true }
        }
    }
}
