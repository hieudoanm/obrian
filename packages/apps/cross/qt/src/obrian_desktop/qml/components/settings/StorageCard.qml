import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform
import ".."

// Storage section: output + results directories.
Card {
    id: root
    Layout.fillWidth: true
    Layout.preferredHeight: storageCol.implicitHeight + 24

    ColumnLayout {
        id: storageCol
        anchors.fill: parent
        anchors.margins: 14
        spacing: 12
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 5
            Text { text: "Output directory"; color: theme.text; font.pixelSize: 13 }
            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Input {
                    id: outInput
                    Layout.fillWidth: true
                    text: settingsCtl.outputDir
                    placeholderText: "(default: obrian results dir)"
                    onTextChanged: settingsCtl.setOutputDir(text)
                }
                AppButton {
                    text: "…"
                    kind: "ghost"
                    onClicked: outDirDialog.open()
                }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 16
            Text { text: "Results directory"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
            Text {
                Layout.fillWidth: true
                text: settingsCtl.resultsDir
                color: theme.text_muted
                font.pixelSize: 12
                font.family: "monospace"
                elide: Text.ElideMiddle
            }
        }
    }

    FolderDialog {
        id: outDirDialog
        title: "Output directory"
        onAccepted: settingsCtl.setOutputDir(selectedFolder)
    }
}
