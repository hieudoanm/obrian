import QtQuick
import QtQuick.Layouts
import Qt.labs.platform as Labs
import ".."

// Detail view for a selected .obrian result bundle.
Item {
    id: root

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 14

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Item {
                Layout.preferredWidth: 110
                Layout.preferredHeight: 32
                Row {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 4
                    Icon { name: "chevron-left"; iconSize: 15; color: theme.accent }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Experiments"
                        color: theme.accent
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                    }
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: experimentsCtl.selectResult(-1)
                }
            }
            Text {
                text: experimentsCtl.detail.title
                color: theme.text
                font.pixelSize: 20
                font.weight: Font.Bold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }

        Card {
            Layout.fillWidth: true
            Layout.fillHeight: true
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 12
                Text {
                    text: experimentsCtl.detail.meta
                    color: theme.text_secondary
                    font.pixelSize: 13
                    font.family: "monospace"
                    wrapMode: Text.WrapAnywhere
                    Layout.fillWidth: true
                }
                Text {
                    text: experimentsCtl.detail.prov
                    color: theme.text_muted
                    font.pixelSize: 12
                    wrapMode: Text.WrapAnywhere
                    Layout.fillWidth: true
                }
                Item { Layout.fillWidth: true }
                Row {
                    spacing: 8
                    AppButton {
                        text: "Open .obrian bundle…"
                        iconName: "experiments"
                        kind: "ghost"
                        onClicked: bundleOpenDialog.open()
                    }
                    AppButton {
                        text: "Export copy…"
                        iconName: "models"
                        onClicked: exportDialog.open()
                    }
                }
            }
        }
    }

    Labs.FileDialog {
        id: bundleOpenDialog
        title: "Open .obrian bundle"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["OBrian results (*.obrian)"]
        onAccepted: experimentsCtl.pickBundle(selectedFile)
    }
    Labs.FileDialog {
        id: exportDialog
        title: "Export result copy"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["OBrian results (*.obrian)"]
        onAccepted: experimentsCtl.confirmExport(selectedFile)
    }
}
